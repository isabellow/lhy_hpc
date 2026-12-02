'''
Flag which channels and cells sat in or near the lateral hypothalamus, using
the LHy boundaries and probe scars annotated in the GUI (lhy_roi_gui.py).

Channel positions are rebuilt from the ANNOTATED scar track rather than from
the insertion notes, so they and the LHy boundaries come from the same
histology and can be compared directly. Everything else reuses the existing
anatomy code: get_probe_coords_lhy.get_channel_cell_pos does the probe
geometry, exactly as step 3 does.

A shank with no scar (it never left one, or the scar cannot be traced) is
registered to a shank that has one: same direction, offset by the known shank
spacing -- see infer_missing_shanks. Such shanks are labelled 'inferred'.

Step 8 of build_data_dict:

    data_dict[bird]['lhy_dvs']      (n_shanks, 2) [shallowest, deepest] DV of
                                    the LHy along each shank, same units as
                                    cell_pos[:, -1] -- use like 'nucleus_dvs'
    data_dict[bird]['lhy_travel']   (n_shanks, 2) the same two points as
                                    distance along the track from the surface
    data_dict[bird]['lhy_segments'] per shank, (n_segments, 4):
                                    [dv_in, dv_out, travel_in, travel_out]
    data_dict[bird]['lhy_track_source'] per shank, where the track used here
                                    came from: 'annotation' (its own scar),
                                    'inferred' (registered to another shank's
                                    scar), 'none' or 'excluded'

    data_dict[bird][session]['lhy_ch_pos']  (n_channels, 3) from the scar track
    data_dict[bird][session]['lhy_cell_pos'](n_cells, 3)
    data_dict[bird][session]['lhy_dist_ch'] (n_channels,) um, negative inside
    data_dict[bird][session]['in_lhy_ch']   (n_channels,) bool
    data_dict[bird][session]['lhy_dist']    (n_cells,) um
    data_dict[bird][session]['in_lhy']      (n_cells,) bool
'''
import os

import numpy as np

import get_probe_coords_lhy
from estimate_target_coords import hist_rad_from_pitch
from lhy_roi_tools import load_lhy_rois

ANNOTATION_FMT = '{root}{bird}/histology_annotations/{bird}_lhy_rois.json'

# how far outside the annotated LHy a channel can sit and still count: a probe
# picks up spikes from cells some distance away, so this is deliberately loose
TOL_UM = 150.0


def probe_geometry(bird_data):
    '''
    The probe facts infer_missing_shanks needs, pulled out of a bird's entry
    in the data dict (as written by get_raw_anatomy_info). Missing fields come
    back as None / NaN, which simply switches the matching refinement off.
    '''
    head = np.ravel(np.asarray(bird_data.get('head_angle', [np.nan]), float))
    pitch_deg = head[-1]
    intended = bird_data.get('raw_intended_coords')
    return dict(
        shank_dist=bird_data.get('shank_dist', np.nan),
        intended_ml_um=(None if intended is None else
                        np.atleast_2d(np.asarray(intended, float))[:, 0] * 1000.0),
        hist_rad=0.0 if not np.isfinite(pitch_deg) else hist_rad_from_pitch(pitch_deg),
        final_depth=bird_data.get('final_depth'))


def infer_missing_shanks(insert_coords, tip_coords, shank_dist,
                         intended_ml_um=None, hist_rad=0.0, final_depth=None,
                         missing=None, reference=None):
    '''
    Register shanks that have no track of their own to a shank that does.

    The shanks of one probe are roughly rigid and parallel, so a missing shank is the
    the reference shank's track moved AP/ML by the shank spacing:

    - direction: the reference shank's
    - ML offset: the difference in intended ML between the two shanks 
      (measured during probe implant surgery).
    - AP offset: what is left of the shank spacing once the ML difference is
      accounted for, applied at the tips: ml_to_ap_dist(..., at_surface=False).
      Higher shank index = more anterior
    - TODO may update the below conventions to use annotated surface instead
    - track length: the reference track's, less the difference between the two
      shanks' final depths (final_ref - final_missing) -- the shanks break the
      surface at different points in the probe's travel, and that difference
      is how much later the missing shank went in. This keeps (track length -
      final depth) equal across shanks, so with per-shank session depths
      probe_to_brain puts matching channels of the two shanks exactly one
      rigid offset apart
    - insertion point: the tip carried back up the track by that length

    Params
    ------
    insert_coords : (n_shanks, 2) [ML, AP] um, NaN rows where unknown
    tip_coords : (n_shanks, 3) [ML, AP, DV] um, NaN rows where unknown
    shank_dist : distance between neighbouring shanks, um
    intended_ml_um : (n_shanks,) intended insertion ML per shank, um
        (None / NaN = shanks assumed to share an ML)
    hist_rad : head rotation relative to the atlas, hist_rad_from_pitch(pitch)
    final_depth : per-shank drive depth of the histology scar, um
    missing : bool (n_shanks,), shanks to fill. Default: every NaN row
    reference : bool (n_shanks,), shanks allowed as a reference. Default:
        every complete row that is not in `missing`

    Returns
    -------
    insert_coords, tip_coords : copies with the inferred shanks filled in
    inferred : bool (n_shanks,)
    ref_idx : int (n_shanks,), the reference shank of each inferred shank
        (-1 elsewhere)
    '''
    insert = np.atleast_2d(np.array(insert_coords, float))
    tip = np.atleast_2d(np.array(tip_coords, float))
    n_shanks = insert.shape[0]
    inferred = np.zeros(n_shanks, bool)
    ref_idx = np.full(n_shanks, -1)

    have = np.isfinite(insert).all(1) & np.isfinite(tip).all(1)
    missing = ~have if missing is None else np.ravel(np.asarray(missing, bool))
    reference = (have & ~missing if reference is None
                 else np.ravel(np.asarray(reference, bool)) & have & ~missing)
    if not missing.any() or not reference.any():
        return insert, tip, inferred, ref_idx

    shank_dist = float(np.asarray(shank_dist, float).ravel()[0]) \
        if shank_dist is not None else np.nan
    if not np.isfinite(shank_dist) or shank_dist <= 0:
        print("  cannot register the untraced shank(s) to a traced one: no "
              "'shank dist' in the anatomy sheet")
        return insert, tip, inferred, ref_idx

    ml_int = (np.full(n_shanks, np.nan) if intended_ml_um is None
              else np.ravel(np.asarray(intended_ml_um, float)))
    depth = (np.full(n_shanks, np.nan) if final_depth is None
             else get_probe_coords_lhy.parse_per_shank(final_depth, n_shanks,
                                                       name='final_depth'))

    refs = np.flatnonzero(reference)
    for j in np.flatnonzero(missing):
        i = refs[np.argmin(np.abs(refs - j))]          # nearest traced shank
        track = tip[i] - np.array([insert[i, 0], insert[i, 1], 0.0])
        length = np.linalg.norm(track)
        if length == 0 or track[2] <= 0:
            continue
        direction = track / length

        d_ml = ml_int[j] - ml_int[i]
        if not np.isfinite(d_ml):
            d_ml = 0.0
        span = shank_dist * abs(j - i)
        side = np.sign(j - i)                          # higher index = anterior
        d_ap = side * get_probe_coords_lhy.ml_to_ap_dist(
            0.0, d_ml, shank_dist=span, hist_rad=hist_rad, at_surface=False)

        d_len = depth[i] - depth[j]
        if np.isfinite(d_len):
            length_j = length - d_len
        else:
            # flat surface: the probe's across-shank axis has a DV component
            # of sin(hist_rad), which the track has to make up
            along_probe = np.sqrt(max(span ** 2 - d_ml ** 2, 0.0))
            length_j = length + side * along_probe * np.sin(hist_rad) / direction[2]
        if length_j <= 0:
            continue

        tip[j] = [tip[i, 0] + d_ml, tip[i, 1] + d_ap, length_j * direction[2]]
        insert[j] = (tip[j] - length_j * direction)[:2]
        inferred[j] = True
        ref_idx[j] = i
    return insert, tip, inferred, ref_idx


def load_probe_track(bird, data_root, shank_ids, exclude_shank=None,
                     annotation_fmt=ANNOTATION_FMT, shank_dist=None,
                     intended_ml_um=None, hist_rad=0.0, final_depth=None,
                     infer_missing=True, **roi_overrides):
    '''
    Load a bird's annotations and pull out the scar track.

    Returns (rois, insert_coords, tip_coords) in get_probe_coords_lhy's format,
    or (None, None, None) if the bird has no annotation file. Excluded shanks
    come back as NaN.

    A shank with no scar traced is registered to the nearest shank that has
    one (infer_missing_shanks), provided shank_dist is given -- pass
    **probe_geometry(data_dict[bird]) for shank_dist, intended_ml_um, hist_rad
    and final_depth. Without shank_dist, or with infer_missing=False, or when
    no shank at all is traced, untraced shanks come back as NaN, as before.
    Excluded shanks are never inferred and never used as a reference.

    Where each shank's track came from is left on the returned object:
        rois.shank_source : (n_shanks,) 'annotation' / 'inferred' / 'none' /
                            'excluded'
        rois.shank_ref    : (n_shanks,) label of the shank an inferred shank
                            was registered to, None elsewhere
    '''
    path = annotation_fmt.format(root=data_root, bird=bird)
    if not os.path.isfile(path):
        return None, None, None
    rois = load_lhy_rois(path, **roi_overrides)
    labels = [str(s) for s in np.ravel(shank_ids)]
    insert, tip = rois.probe_inputs(shanks=labels)
    drop = np.zeros(len(labels), bool)
    if exclude_shank is not None:
        flags = np.ravel(np.asarray(exclude_shank, bool))
        drop[:len(flags)] = flags[:len(drop)]
        insert[drop] = np.nan
        tip[drop] = np.nan

    traced = np.isfinite(insert).all(1) & np.isfinite(tip).all(1)
    source = np.where(traced, 'annotation', 'none')
    source[drop] = 'excluded'
    ref = np.full(len(labels), None, dtype=object)
    if infer_missing and shank_dist is not None and traced.any():
        insert, tip, inferred, ref_idx = infer_missing_shanks(
            insert, tip, shank_dist, intended_ml_um=intended_ml_um,
            hist_rad=hist_rad, final_depth=final_depth,
            missing=~traced & ~drop, reference=traced)
        for j in np.flatnonzero(inferred):
            source[j] = 'inferred'
            ref[j] = labels[ref_idx[j]]
    rois.shank_source = source
    rois.shank_ref = ref
    return rois, insert, tip


def fill_anatomy_from_annotations(data_dict, bird_ids, root_dir, data_root=None,
                                  tol_frac=0.1):
    '''
    Per shank, where the good-sessions spreadsheet has no histology, take the
    insertion point and tip from the GUI annotations instead. Shanks that DO 
    have spreadsheet histology are left as they were--the annotation is only 
    reported next to them, as a cross-check.

    A shank with no histology anywhere -- nothing in the spreadsheet and no
    scar traced -- is registered to a shank of the same probe that does have
    histology (infer_missing_shanks), as long as the bird has annotations with
    at least one shank traced. It is registered to that shank's coordinates as 
    used here (the spreadsheet's, if the spreadsheet has them), so the shanks
    of one probe stay rigid in cell_pos.

    Call between get_probe_coords_lhy.convert_anatomy_info() and
    save_cell_positions().

    Writes data_dict[bird]['anatomy_source'], one label per shank
    ('spreadsheet' / 'annotation' / 'inferred' / 'intended' / 'excluded'), so
    later steps can tell which frame a bird's positions are in. 'inferred'
    shanks also get data_dict[bird]['anatomy_ref_shank'], the label of the
    shank they were registered to (None for every other shank).
    '''
    data_root = root_dir if data_root is None else data_root
    for bird in bird_ids:
        bd = data_dict[bird]
        shank_ids = np.ravel(bd['shank_ids'])
        exclude = np.ravel(np.asarray(bd['exclude_shank'], bool))
        raw_insert = np.atleast_2d(np.asarray(bd['raw_insert_coords'], float))
        raw_tip = np.atleast_2d(np.asarray(bd['raw_tip_coords'], float))
        insert = np.atleast_2d(np.asarray(bd['insert_coords'], float)).copy()
        tip = np.atleast_2d(np.asarray(bd['tip_coords'], float)).copy()

        # what the spreadsheet actually measured (same test convert_anatomy_info
        # uses: tip DV is optional)
        sheet_insert = np.isfinite(raw_insert[:, :2]).all(axis=1)
        sheet_tip = np.isfinite(raw_tip[:, :2]).all(axis=1)
        source = np.where(sheet_insert | sheet_tip, 'spreadsheet', 'intended')
        source[exclude] = 'excluded'
        ref_shank = np.full(len(shank_ids), None, dtype=object)
        bd['anatomy_ref_shank'] = ref_shank

        need = ~(sheet_insert & sheet_tip) & ~exclude
        if not need.any() and not (sheet_tip & ~exclude).any():
            bd['anatomy_source'] = source
            continue

        geometry = probe_geometry(bd)
        rois, gui_insert, gui_tip = load_probe_track(
            bird, data_root, shank_ids, exclude_shank=exclude, **geometry)
        if gui_insert is None:
            if need.any():
                print(f'  {bird}: no histology annotations on file -- shanks '
                      f'{[str(x) for x in shank_ids[need]]} keep the '
                      f'intended-coords estimate')
            bd['anatomy_source'] = source
            continue

        final_depth = get_probe_coords_lhy.parse_per_shank(
            bd['final_depth'], len(shank_ids), name=f'{bird} final_depth')
        for s, sh in enumerate(shank_ids):
            if exclude[s]:
                continue
            gi, gt = gui_insert[s], gui_tip[s]
            if rois.shank_source[s] != 'annotation':
                continue        # no scar of its own: handled below

            if need[s]:
                insert[s], tip[s] = gi, gt
                source[s] = 'annotation'
                print(f'  {bird} shank {sh}: no histology in the spreadsheet -- '
                      f'using the GUI annotation: insert ML/AP = '
                      f'{gi[0]:.0f}/{gi[1]:.0f} um, tip ML/AP/DV = '
                      f'{gt[0]:.0f}/{gt[1]:.0f}/{gt[2]:.0f} um')
                # the same depth check convert_anatomy_info does for the sheet:
                # drive depth and annotation are still independent measurements
                hist_depth = get_probe_coords_lhy.estimate_depth_hist(
                    insert[[s]], tip[[s]])
                if np.isfinite(hist_depth) and np.isfinite(final_depth[s]) \
                        and final_depth[s] != 0:
                    pct = abs(hist_depth - final_depth[s]) / abs(final_depth[s])
                    if pct > tol_frac:
                        print(f'      noted final depth = {final_depth[s]:.0f} um '
                              f'vs annotation depth = {hist_depth:.0f} um '
                              f'-- check the scar trace and the insertion notes')
            else:
                # spreadsheet wins; report the disagreement as a cross-check
                d_ins = np.linalg.norm(insert[s] - gi)
                d_tip = np.linalg.norm(tip[s] - gt)
                if max(d_ins, d_tip) > 250:
                    print(f'  {bird} shank {sh}: spreadsheet vs annotation differ '
                          f'by {d_ins:.0f} um at the insertion and {d_tip:.0f} um '
                          f'at the tip (keeping the spreadsheet)')

        # shanks with no histology of their own, anywhere: register them to a
        # shank that has some, in the coordinates that shank ended up with
        todo = (need & ~(sheet_insert | sheet_tip)
                & (rois.shank_source == 'inferred'))
        if todo.any():
            insert, tip, inferred, ref_idx = infer_missing_shanks(
                insert, tip, missing=todo,
                reference=np.isin(source, ('spreadsheet', 'annotation')),
                **geometry)
            for s in np.flatnonzero(inferred):
                source[s] = 'inferred'
                ref_shank[s] = str(shank_ids[ref_idx[s]])
                print(f'  {bird} shank {shank_ids[s]}: no histology -- '
                      f'registered to shank {ref_shank[s]} '
                      f'({source[ref_idx[s]]}), parallel and '
                      f"{geometry['shank_dist']:.0f} um apart: insert ML/AP = "
                      f'{insert[s, 0]:.0f}/{insert[s, 1]:.0f} um, tip ML/AP/DV = '
                      f'{tip[s, 0]:.0f}/{tip[s, 1]:.0f}/{tip[s, 2]:.0f} um')
        for s in np.flatnonzero(need & (rois.shank_source != 'annotation')
                                & (source != 'inferred')):
            print(f'  {bird} shank {shank_ids[s]}: no scar traced in the '
                  f'annotations, and it could not be registered to another '
                  f'shank -- keeping the intended-coords estimate')

        bd['insert_coords'] = insert
        bd['tip_coords'] = tip
        bd['anatomy_source'] = source
    return data_dict


def lhy_track_bounds(rois, insert_coords, tip_coords, final_depth,
                     tol_um=TOL_UM, step_um=10.0, past_tip_um=1500.0,
                     hist_rad=0.0):
    '''
    Where each shank's track enters and leaves the LHy.

    This walks a dense set of virtual channels down each shank with
    probe_to_brain and tests each one with rois.distance -- the same
    positions and the same test used to flag real channels. The bounds and
    the per-channel flags therefore agree by construction: a channel is
    flagged in_lhy exactly when its DV falls inside one of the segments
    returned here, so the lines on a depth plot can be read as the in/out
    boundary without marking individual points.

    The walk continues past the traced tip so that sessions recorded deeper
    than the histology session are covered.

    Returns
    -------
    dvs      : (n_shanks, 2) [shallowest, deepest] DV the LHy reaches along
               each shank, in the same brain DV as lhy_ch_pos / lhy_cell_pos.
               NaN where the shank never enters
    travel   : (n_shanks, 2) the same two points as distance along the shank
               from the brain surface
    segments : list, one (n_segments, 4) array per shank:
               [dv_in, dv_out, travel_in, travel_out]. More than one row
               means the track leaves the LHy and re-enters, and only the
               rows -- not the overall dvs -- then describe where cells are
               in or out
    '''
    insert_coords = np.atleast_2d(np.asarray(insert_coords, float))
    tip_coords = np.atleast_2d(np.asarray(tip_coords, float))
    n_shanks = insert_coords.shape[0]
    dvs = np.full((n_shanks, 2), np.nan)
    travel = np.full((n_shanks, 2), np.nan)
    segments = [np.zeros((0, 4)) for _ in range(n_shanks)]

    traj_len = np.full(n_shanks, np.nan)
    for s in range(n_shanks):
        if np.isnan(insert_coords[s]).any() or np.isnan(tip_coords[s]).any():
            continue
        traj_len[s] = np.sqrt((insert_coords[s, 0] - tip_coords[s, 0]) ** 2
                              + (insert_coords[s, 1] - tip_coords[s, 1]) ** 2
                              + tip_coords[s, 2] ** 2)
    if not np.isfinite(traj_len).any():
        return dvs, travel, segments

    # a dense virtual probe: one column per shank, running from past the tip
    # (negative local dv) up to the brain surface. Driving it at the
    # histology depth makes local dv = 0 land on the traced tip.
    local_dv = np.arange(-float(past_tip_um),
                         np.nanmax(traj_len) + step_um, step_um)
    probe_coords = np.column_stack([
        np.repeat(np.arange(n_shanks) * 1000.0, len(local_dv)),
        np.tile(local_dv, n_shanks)])
    pos = get_probe_coords_lhy.probe_to_brain(
        insert_coords, tip_coords, final_depth, probe_coords,
        final_depth=final_depth, hist_rad=hist_rad)

    good = np.isfinite(pos).all(1)
    dist = np.full(len(pos), np.nan)
    if good.any():
        dist[good] = rois.distance(pos[good])['dist_um'].to_numpy()
    inside = np.isfinite(dist) & (dist <= tol_um)

    for s in range(n_shanks):
        sl = slice(s * len(local_dv), (s + 1) * len(local_dv))
        ins_s = inside[sl]
        if not ins_s.any():
            continue
        dv_s = pos[sl, 2]
        # distance along the shank from the surface
        trav_s = traj_len[s] - local_dv
        order = np.argsort(trav_s)          # surface -> deep
        ins_s, dv_s, trav_s = ins_s[order], dv_s[order], trav_s[order]

        edges = np.diff(np.concatenate(([0], ins_s.view(np.int8), [0])))
        starts = np.flatnonzero(edges == 1)
        stops = np.flatnonzero(edges == -1) - 1
        seg = np.column_stack([dv_s[starts], dv_s[stops],
                               trav_s[starts], trav_s[stops]])
        segments[s] = seg
        dvs[s] = [seg[:, :2].min(), seg[:, :2].max()]
        travel[s] = [seg[:, 2:].min(), seg[:, 2:].max()]
    return dvs, travel, segments


def collect_lhy_positions(data_dict, bird_ids, root_dir, data_root=None,
                          tol_um=TOL_UM, overwrite=False, **roi_overrides):
    '''
    Step 8: add the LHy boundaries and the in-LHy flags.

    -> needs: 'all_sessions', 'preprocessed_data' (step 1), 'keep_cells' (1b),
              'ephys_id', 'ks_folder', 'depth' (step 3)
    -> cell-level outputs are masked by 'keep_cells', like cell_pos
    -> needs: {bird}_lhy_rois.json from the annotation GUI

    Birds with no annotation file are skipped.
    '''
    data_root = root_dir if data_root is None else data_root

    for bird in bird_ids:
        bird_data = data_dict[bird]
        rois, insert, tip = load_probe_track(
            bird, data_root, bird_data['shank_ids'],
            exclude_shank=bird_data.get('exclude_shank'),
            **probe_geometry(bird_data), **roi_overrides)
        if rois is None:
            print(f'\n{bird}: no LHy annotations on file - skipped')
            continue
        print(f'\nlocating the LHy for {bird}')

        final_depth = bird_data['final_depth']
        pitch_deg = np.ravel(bird_data.get('head_angle', [np.nan]))[-1]
        hist_rad = 0.0 if not np.isfinite(pitch_deg) else hist_rad_from_pitch(pitch_deg)

        # where the track crosses the LHy: a property of the bird, not the
        # session, so it can be drawn onto a depth axis like nucleus_dvs
        dvs, travel, segments = lhy_track_bounds(
            rois, insert, tip, final_depth, tol_um=tol_um, hist_rad=hist_rad)
        bird_data['lhy_dvs'] = dvs
        bird_data['lhy_travel'] = travel
        bird_data['lhy_segments'] = segments
        bird_data['lhy_tol_um'] = float(tol_um)
        bird_data['lhy_track_source'] = rois.shank_source
        for s, shank in enumerate(np.ravel(bird_data['shank_ids'])):
            how = rois.shank_source[s]
            if how == 'inferred':
                how = f'inferred from shank {rois.shank_ref[s]}'
            if how in ('none', 'excluded'):
                # no track at all is not the same as a track that misses
                print(f'  shank {shank}: no track ({how}) -- its channels are '
                      f'NOT tested against the LHy')
            elif np.isnan(dvs[s]).all():
                print(f'  shank {shank} [{how}]: the track never enters the LHy')
            else:
                print(f'  shank {shank} [{how}]: LHy from DV {dvs[s, 0]:.0f} to '
                      f'{dvs[s, 1]:.0f} um')

        for session_id in bird_data['all_sessions']:
            session_data = data_dict[bird][session_id]
            if (not overwrite) and ('in_lhy_ch' in session_data):
                continue
            if 'ephys' not in session_data['preprocessed_data']:
                continue

            # same paths as step 3
            session_dir = f'{root_dir}{bird}/{bird}_{session_id}/'
            ephys_id = session_data['ephys_id']
            ks_dir = f"{bird}_{ephys_id}/{session_data['ks_folder']}/"
            ephys_dir = f'{session_dir}{bird}_{ephys_id}/'

            # channel and cell positions, but anchored to the ANNOTATED scar
            ch_pos, _, cell_pos, _ = get_probe_coords_lhy.get_channel_cell_pos(
                session_dir, ks_dir, ephys_dir, insert, tip,
                session_data['depth'], hist_rad=hist_rad,
                final_depth=final_depth)

            # cell-level arrays are masked by keep_cells, exactly as
            # save_cell_positions does, so 'in_lhy' lines up with cell_pos and
            # waveform_props. Channel-level arrays cover the whole probe.
            keep = get_probe_coords_lhy.get_keep_mask(data_dict, bird, session_id,
                                                      cell_pos.shape[0])
            if keep is None:
                print(f'  skipping {session_id}: keep_cells is stale '
                      f'(re-run flag_excluded_cells with overwrite=True)')
                continue
            cell_pos = cell_pos[keep]

            session_data['lhy_ch_pos'] = ch_pos
            session_data['lhy_cell_pos'] = cell_pos
            for pos, dist_key, flag_key in ((ch_pos, 'lhy_dist_ch', 'in_lhy_ch'),
                                            (cell_pos, 'lhy_dist', 'in_lhy')):
                dist = np.full(len(pos), np.nan)
                good = np.isfinite(pos).all(1)
                if good.any():
                    dist[good] = rois.distance(pos[good])['dist_um'].to_numpy()
                session_data[dist_key] = dist
                session_data[flag_key] = np.isfinite(dist) & (dist <= tol_um)

            print(f"  {session_id}: {session_data['in_lhy_ch'].sum()} channels "
                  f"and {session_data['in_lhy'].sum()} cells in or within "
                  f'{tol_um:.0f} um of the LHy')
    return data_dict

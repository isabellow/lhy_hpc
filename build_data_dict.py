'''
Create/update a data struct of good sessions for analysis and plotting.

Order of operations:
--------------------
1. make_data_dict.modify_data_dict()
   -> creates the dict if it doesn't exist, adds new birds/sessions,
    
    data_dict[bird]['all_sessions']
        list of existing sessions for this bird
    data_dict[bird][session]['preprocessed_data']  
        list of 'ephys', 'behavior', 'stim'
        if that data exists for this session

1b. get_probe_coords_lhy.flag_excluded_cells()
    -> assigns every sorted cell to a shank and flags the cells on shanks
       marked 'exclude' in the Anatomy sheet. Runs before everything else so
       that every later step can mask the same cells out.
    -> needs: 'all_sessions', 'preprocessed_data', 'ephys_id', 'ks_folder' (step 1)
    -> needs: good_sessions.xlsx (Anatomy sheet, 'bird ID' + 'exclude' columns)

    data_dict[bird]['n_shanks'], ['shank_ids'], ['exclude_shank']
    data_dict[bird][session]['keep_cells'], ['cluster_ids'], ['cell_shank_idx']

    Every cell-level field created after this point is masked by 'keep_cells'
    when it is created, including aligned_spikes.npy, so downstream scripts
    that load that file directly see the same cells as the data dict.

2. collect_waveform_data()
    -> ported from neural/save_all_wf_data.py
    -> needs: 'preprocessed_data', 'all_sessions' (step 1), 'keep_cells' (step 1b)
    
    data_dict[bird][session]['ephys_id'], ['waveform_props'], ['wf_features'], ['wf_features_v2']
    data_dict[bird][session]['ephys_id']['ks_path'] # todo
    data_dict[bird]['all_waveform_props']

    Slow (spike-train features: ACG fits); only sessions without features
    are computed unless overwrite=True.

2b. cluster_waveform_features
    -> waveform_analysis.cluster_waveform_features, with WF_CLUSTER_SETTINGS
    -> needs: 'wf_features_v2' (step 2), 'cluster_ids' (step 1b)

    data_dict[bird][session]['wf_cluster'], ['wf_cluster_prob'], ['wf_cluster_logpdf']
    data_dict[bird]['all_wf_cluster'], ['wf_cluster_info']

    Fast, and skips itself unless WF_CLUSTER_SETTINGS or the features have
    changed (or overwrite=True). To re-cluster without running anything
    else: recluster(). 'wf_cluster' replaces the old 'excitatory_idx' /
    'inhibitory_idx' k-means labels, which are removed when clustering runs.

3. get_probe_coords.get_anatomy_info() + save_cell_positions()
    -> existing functions, anatomy/get_probe_coords.py
    -> needs: 'all_sessions', 'preprocessed_data' (step 1), 'keep_cells' (step 1b)
    -> needs: good_sessions.xlsx spreadsheet (session depths + probe insertion coords)
    
    data_dict[bird]['insert_coords'],
    data_dict[bird][session]['depth'], ['channel_pos'], ['channel_shank_idx'],
    ['cell_pos'], ['shank_idx']

4. align_behavior_spikes()
    -> ported from behavior/save_aligned_spikes.py
    -> needs 'preprocessed_data'  (step 1), 'keep_cells' + 'cluster_ids' (step 1b)

    writes aligned_spikes.npy per session (does not modify the dict itself),
    masked to the kept cells, plus aligned_spikes_ids.npy holding the KS
    cluster ID of each saved row. Sessions are skipped when the saved IDs
    already match the dict, so this is cheap to re-run and still picks up
    new sessions; a file that no longer matches is always rebuilt.

5. collect_stim_data()
    -> ported from stim/save_all_stim_data.py
    -> needs: 'preprocessed_data', 'all_sessions' (step 1), 'channel_pos' (step 2)

    data_dict[bird][session]['worm_ch_idx'], ['stim_resp_idx_ch'], ['nucleus_dvs'], ['proj_cell_IDs'], ['proj_cell_idx']
    data_dict[bird]['nucleus_dvs']

6. collect_population_vectors()
    # todo update for all events (caches, retrievals, visits, checks)
    -> ported from neural/save_pop_vectors.py
    -> needs: 
        'pred_date' (step 1),
        'ephys_id' + 'waveform_props' (step 2)
        optionally 'channel_pos' (step 3, if proj_only=True) # todo check if also needs stim_resp_idx
    
    data_dict[bird][session]['barcode_dict'] 
        (cache/retrieve/visit population vectors + locations)

7. collect_cache_activity()
    -> ported from neural/shuffle_cache_activity.py
    -> needs: 'preprocessed_data', 'all_sessions' (step 1), 'waveform_props' (step 2),
        aligned_spikes.npy (step 4)

    data_dict[bird][session]['barcode_dict']
        adds: active_cache_frac, shuff_avg_cache, cache_modulated

8. collect_lhy_positions()   [optional; needs histology annotations]
    -> anatomy/lhy_boundaries.py
    -> needs: 'all_sessions', 'preprocessed_data' (step 1),
            'keep_cells' (step 1b),
            'ephys_id' + 'ks_folder' + 'depth' (step 3)
    -> needs: {bird}_lhy_rois.json from the annotation GUI

    Channel and cell positions are rebuilt from the annotated scar track, 
    so they and the LHy boundaries come from the same histology. 
    Birds with no annotations are skipped.

    data_dict[bird]['lhy_dvs']
    data_dict[bird][session]['lhy_dist_ch'], ['in_lhy_ch'], (by channel, negative = in LHy)
                              ['lhy_dist'], ['in_lhy'] (by cell)

Params:
-------
overwrite : bool
    default False skips sessions that already have the relevant field
    if True, recomputes all fields for each bird/session

TODO:
    - move each `collect_*` function below into the module it was ported from
        (e.g. `collect_waveform_data` -> neural/save_all_wf_data.py)
        so this master script just imports and calls them, and the individual
        scripts become thin CLI wrappers around the same functions
'''

import numpy as np
from scipy import stats
from scipy.io import loadmat
import os
import sys

# ---------------------------------------------------------------------------
# Set paths
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))  # adjust if this script lives outside the repo
for sub in ["utils", "neural", "behavior", "stim", "anatomy"]:
    sys.path.append(os.path.join(REPO_ROOT, sub))

import make_data_dict
import format_waveform_data
import waveform_analysis
import get_probe_coords_lhy
import lhy_boundaries
import format_behavior_data
import format_chronic_stim
import helpers
import neural_analysis
import spike_amplitudes

# ---------------------------------------------------------------------------
# Set root paths
# ---------------------------------------------------------------------------
ROOT_DIR = "Z:/Isabel/data/lhy_implants/"
DATA_FILE = f"{ROOT_DIR}good_session_data.npy"
SESSION_INFO_FILE = f"{ROOT_DIR}good_sessions.xlsx"

# only needed for collect_population_vectors
ARENA_DIR = "C:/Users/Isabel/Documents/code/il_rig_control/arena_alignment/"
ARENA_ITEMS_FILE = "arena_items_2.mat"

# only needed for get_lhy_bounds
lhy_tol_um = 50.0

# video frame rate, for the spike_amplitudes frame conventions
WF_FPS = 50

# ephys sample rate, for KS spike_times -> seconds
EPHYS_FS = 30000

# Cell-type clustering (waveform_analysis.cluster_waveform_features). Anything
# set here overrides the function's defaults (the WF_* constants at the top of
# its section in waveform_analysis.py); leave a key out to use the default.
#   features: list of (key, log10); n_clusters: int or None (lowest BIC);
#   polarities: (-1,) or (-1, 0, 1); spread_cutoff: (feature, max or None)
WF_CLUSTER_SETTINGS = dict(
    source='wf_features_v2',
    features=[
        ('stable_rate', True),       # firing rate while well recorded
        # ('max_rate', True),          # max firing rate across stable periods (default chunk = 60 sec)
        ('cv2', False),              # irregularity of firing
        ('pk_trough_ratio', True),   # polarity, as a continuous feature
        ('width_ms', False),         # dominant phase to opposite lobe
        ('deriv_ratio', False),      # already a log10 ratio, so no log flag
        ('lobe_log_ratio', False),   # asymmetry without the pile-up at +-1
    ],
    polarities=(-1, 0, 1),
    n_clusters=6,                 # read the BIC curve first, then fix it
    max_k=8,
    min_posterior=0.7,
    outlier_pct=1.0,
    min_frac_stable=0.05,
    spread_cutoff=('weighted_dist_um', 100),
)


# ---------------------------------------------------------------------------
# Step 1: create the dict / add birds & sessions
# ---------------------------------------------------------------------------
def get_or_create_data_dict(root_dir, data_file, new_bird_ids=None, exclude_bird_ids=None):
    '''
    Loads the existing dict (or creates a new one)
    Registers any new birds
    Session-level bookkeeping:
        ('all_sessions', 'preprocessed_data')
        is (re)computed for every bird currently in the dict,
        so this function also adds new sessions for existing birds.

    new_bird_ids : list of str, optional
        Birds to add that aren't in the dict yet
        If the dict doesn't exist yet, this must include every bird you want to add
    '''
    if os.path.isfile(data_file):
        data_dict = np.load(data_file, allow_pickle=True).item()
    else:
        data_dict = {}

    existing_birds = list(data_dict.keys())
    print(f"current birds with saved data: {existing_birds}")

    for bird in (new_bird_ids or []):
        if bird not in data_dict:
            data_dict[bird] = {}

    for bird in (exclude_bird_ids or []):
        if bird in data_dict:
            del data_dict[bird]

    bird_ids = list(data_dict.keys())
    if not bird_ids:
        raise ValueError("No birds in the dict yet! Pass new_bird_ids to add birds.")
    else:
        print(f"updated birds in dict: {bird_ids}")

    # check each bird's session folders for preprocessed data
    for bird in bird_ids:
        bird_dir = f"{root_dir}{bird}/"
        session_dirs = sorted(os.listdir(bird_dir))
        all_sessions, behavior_sessions = [], []
        ephys_sessions, waveform_sessions, stim_sessions = [], [], []

        for session_folder in session_dirs:
            if bird not in session_folder:
                continue
            session_id = session_folder.split('_')[1]
            all_sessions.append(session_id)
            if session_id not in data_dict[bird]:
                data_dict[bird][session_id] = {}

            # get file paths for preprocessed data
            data_list = []
            for folder in os.listdir(f'{bird_dir}/{session_folder}'):
                if f'{bird}_{session_id}' in folder:
                    # ephys data
                    # todo update logic for multiple recordings?
                    ephys_id = folder[-13:]
                    ephys_sessions.append(ephys_id)
                    for file in os.listdir(f'{bird_dir}/{session_folder}/{folder}'):
                        if 'kilosort4' in file:
                            for f in os.listdir(f'{bird_dir}/{session_folder}/{folder}/{file}'):
                                if 'waveformStruct' in f:
                                    waveform_sessions.append(session_id)
                                    data_list.append('ephys')
                                    data_dict[bird][session_id]['ephys_id'] = ephys_id
                                    data_dict[bird][session_id]['ks_folder'] = file
                        
                        # stim data
                        if 'raw_ephys_output' in file:
                            stim_sessions.append(session_id)
                            data_list.append('stim')
                
                # behavior data
                if 'behavior_data' in folder:
                    behavior_dir = f'{bird_dir}/{session_folder}/{folder}'
                    flag = 0
                    for file in sorted(os.listdir(behavior_dir)):
                        if 'annotatedSeeds' in file:
                            behavior_sessions.append(session_id)
                            data_list.append('behavior')
                        if 'posture_2stage_face.npy' in file:
                            if flag == 1:
                                print(f'Warning! 2 pose tracking files found for {bird}_{session_id}')
                            data_dict[bird][session_id]['pred_date'] = file[:6]
                            flag = 1

            # keep track of preprocessed data
            data_dict[bird][session_id]['preprocessed_data'] = data_list

        ephys_behavior_sessions = list(set(behavior_sessions) & set(waveform_sessions))
        print(f"{bird}: {len(all_sessions)} total sessions, {len(ephys_behavior_sessions)} have behavior & ephys, {len(stim_sessions)} have stim")

        data_dict[bird]['all_sessions'] = all_sessions

    np.save(data_file, data_dict)
    return data_dict, bird_ids


# ---------------------------------------------------------------------------
# Step 2: waveform properties (ported from neural/save_all_wf_data.py)
# ---------------------------------------------------------------------------
def _saved_spike_train(session_data, unit_ids):
    '''
    Spike-train features already in the session's feature dict, as full-length
    arrays aligned to unit_ids (nan for cells with nothing saved, e.g. cells
    outside the keep mask). None if there is nothing usable.
    '''
    for key in ('wf_features_v2', 'wf_features'):
        saved = session_data.get(key)
        if saved is not None and 'cluster_id' in saved and \
                all(k in saved for k in waveform_analysis.TRAIN_KEYS):
            break
    else:
        return None
    row = {int(c): i for i, c in enumerate(np.asarray(saved['cluster_id']).astype(int))}
    out = {k: np.full(len(unit_ids), np.nan) for k in waveform_analysis.TRAIN_KEYS}
    for u, uid in enumerate(np.asarray(unit_ids).astype(int)):
        i = row.get(int(uid))
        if i is not None:
            for k in out:
                out[k][u] = saved[k][i]
    return out


def collect_waveform_data(data_dict, bird_ids, root_dir, overwrite=False,
                          reuse_spike_train=False):
    '''
    Waveform, stability and spike-train features for every session.

    overwrite : recompute sessions that already have features
    reuse_spike_train : when recomputing, take the slow spike-train features
        (ISIs, CV2, ACG fits) from the session's saved features instead of
        refitting, matched by cluster ID; any cell without a saved value is
        computed. Use after changing only waveform-shape code. Don't use after
        re-curating in phy or changing the stability settings, since the
        saved values would no longer match the spike trains.
    '''
    for bird in bird_ids:
        print(f'\ncollecting waveform data for {bird}')
        bird_dir = f"{root_dir}{bird}/"
        session_list = data_dict[bird]['all_sessions']

        for session_id in session_list:
            if (not overwrite) and ('waveform_props' in data_dict[bird][session_id]):
                continue
            if 'ephys' not in data_dict[bird][session_id]['preprocessed_data']:
                continue

            # set paths
            session_dir = f'{bird_dir}/{bird}_{session_id}/'
            ephys_id = data_dict[bird][session_id]['ephys_id']
            ks_id = data_dict[bird][session_id]['ks_folder']
            ks_dir = f"{bird}_{ephys_id}/{ks_id}/"
            if 'lhy' in root_dir:
                ephys_dir = f"{session_dir}{bird}_{ephys_id}/"
            else:
                ephys_dir = f"{session_dir}{bird}_{ephys_id}/raw_ephys_output/"

            # load and format waveform struct
            waveform_struct = format_waveform_data.load_wf_data(session_dir, ks_dir=ks_dir)
            mean_waveforms, wf_channels, _, ch_names = format_waveform_data.sort_wf_by_channel(
                '', waveform_struct, data_dir=ephys_dir, return_ch_names=True)
            n_cells = mean_waveforms.shape[0]
            wf_ch_idx = np.asarray([ch_names.index(ch) for ch in wf_channels])

            # units getSessionWaveforms.m skipped (no spikes found for the ID)
            # have an all-NaN waveform; they get nan properties, and are left
            # out of the clustering
            best_wf = mean_waveforms[np.arange(n_cells), wf_ch_idx]
            no_wf = ~np.all(np.isfinite(best_wf), axis=1)
            if no_wf.any():
                ids = np.asarray(waveform_struct['goodIDs']).astype(int).ravel()[no_wf]
                n_spk = np.asarray(waveform_struct['nSpikes']).ravel()[no_wf]
                print(f'  WARNING {bird}_{session_id}: {int(no_wf.sum())}/{n_cells} units have '
                      f'no mean waveform: cluster IDs {ids}, nSpikes {n_spk}')

            # collect waveform properties
            fr = np.asarray(waveform_struct['meanRate'], dtype=float).ravel()
            with np.errstate(divide='ignore'):
                log_fr = np.log10(fr)
            log_fr[~np.isfinite(log_fr)] = np.nan       # 0 Hz -> nan, not -inf
            width = np.zeros(n_cells)
            asymm = np.zeros(n_cells)
            for wf_idx in range(n_cells):
                best_ch = wf_ch_idx[wf_idx]
                width[wf_idx] = waveform_analysis.calc_spike_width_polarity(mean_waveforms[wf_idx, best_ch])
                asymm[wf_idx] = waveform_analysis.calc_amp_assym(mean_waveforms[wf_idx, best_ch])

            # drop cells on excluded shanks (mask from flag_excluded_cells).
            # waveform_props is computed fresh here, so it is always full
            # length at this point and safe to mask on every run.
            waveform_props = np.row_stack([asymm, width, log_fr])
            keep = get_probe_coords_lhy.get_keep_mask(data_dict, bird, session_id, n_cells)
            if keep is None:
                print(f'  skipping {bird}_{session_id}: keep_cells is stale '
                      f'(re-run flag_excluded_cells with overwrite=True)')
                continue

            # Every row of waveformStruct is a unit in goodIDs order (all units,
            # or only 'good' ones if getSessionWaveforms ran with only_good).
            # get_keep_mask checks length only, so also check that the cells it
            # keeps are the ones the dict thinks it is keeping, by cluster ID.
            unit_ids = np.asarray(waveform_struct['goodIDs']).astype(int).ravel()
            if unit_ids.size != n_cells:
                print(f'  skipping {bird}_{session_id}: goodIDs ({unit_ids.size}) and '
                      f'waveFormsMean ({n_cells}) disagree')
                continue
            dict_ids = data_dict[bird][session_id].get('cluster_ids')
            if dict_ids is not None:
                dict_ids = np.asarray(dict_ids).astype(int).ravel()
                if not (np.array_equal(dict_ids, unit_ids[keep])
                        or np.array_equal(dict_ids, unit_ids)):
                    print(f'  skipping {bird}_{session_id}: cluster IDs in waveformStruct '
                          f"don't match the dict's cluster_ids (only_good / curation "
                          f'mismatch? re-run flag_excluded_cells or getSessionWaveforms)')
                    continue
            data_dict[bird][session_id]['waveform_props'] = waveform_props[:, keep]

            # stability over the behavior session, via spike_amplitudes (per-spike
            # KS files are loaded full length and cells picked by cluster ID).
            # Depends only on spikes, so it is shared by both waveform versions.
            data_dir = f"{session_dir}behavior_data/"
            frame_file = f"{data_dir}frame_times.npy"
            frame_t = None
            if os.path.isfile(frame_file):
                frame_t = np.squeeze(np.load(frame_file))
                n_frames = frame_t.size
                amp_data = spike_amplitudes.load_spike_amplitudes(
                    session_dir, data_dir, ks_dir, unit_ids, n_frames, fps=WF_FPS)
                no_spk = [uid for uid, (fr, _) in zip(unit_ids, amp_data) if fr.size == 0]
                if no_spk:
                    print(f'  WARNING {bird}_{session_id}: {len(no_spk)} units have no '
                          f'in-session spikes (re-curated in phy after getSessionWaveforms?): '
                          f'{no_spk[:10]}')
                stab = waveform_analysis.stability_for_units(amp_data, n_frames, 1 / WF_FPS)
            else:
                print(f'  {bird}_{session_id}: no frame_times.npy, stability left as nan')
                stab = {k: np.full(n_cells, np.nan) for k in
                        ['chunk_s', 'mean_rate', 'stable_rate', 'max_rate', 'frac_stable',
                         'presence_ratio', 'rate_amp_rho', 'amp_drop']}
                stab['chunks'] = [None] * n_cells
            chunks = stab.pop('chunks')

            # spike-train features (ISIs, CV2, ACG fit) from KS spike times, using
            # only each unit's stable stretches, so missed spikes during drift
            # don't lengthen ISIs; whole recording if there is no behavior
            ks_path = f"{session_dir}{ks_dir}"
            spike_s = np.squeeze(np.load(f"{ks_path}spike_times.npy")) / EPHYS_FS
            spike_clu = np.squeeze(np.load(f"{ks_path}spike_clusters.npy"))
            if frame_t is not None:
                intervals = [waveform_analysis.stable_intervals(c, frame_t, 1 / WF_FPS)
                             for c in chunks]
            else:
                intervals = None
            train = None
            if reuse_spike_train:
                train = _saved_spike_train(data_dict[bird][session_id], unit_ids)
            if train is None:
                train = waveform_analysis.spike_train_features_for_units(
                    spike_s, spike_clu, unit_ids, intervals)
            else:
                todo = ~np.isfinite(train['n_spikes_used'])   # cells with nothing saved
                if todo.any():
                    redo = waveform_analysis.spike_train_features_for_units(
                        spike_s, spike_clu, unit_ids[todo],
                        None if intervals is None else [iv for iv, t in zip(intervals, todo) if t])
                    for k in train:
                        train[k][todo] = redo[k]
                print(f'  {bird}_{session_id}: spike-train features reused for '
                      f'{int((~todo).sum())}/{n_cells} cells')

            # Shape + spatial features, once per waveform version present:
            #   'waveFormsMean'    -> 'wf_features'     (original extraction)
            #   'waveFormsMean_v2' -> 'wf_features_v2'  (high-pass only, re-aligned;
            #                                            addSessionWaveformsV2.m)
            # Computed in KS channel order (rows of channel_positions.npy); custom
            # probe order never enters. Shanks use the same rule as
            # flag_excluded_cells, so features and keep mask agree on shanks.
            versions = [('waveFormsMean', 'wf_features')]
            if 'waveFormsMean_v2' in waveform_struct:
                versions.append(('waveFormsMean_v2', 'wf_features_v2'))
            n_shanks = int(data_dict[bird].get('n_shanks', 1))
            n_ch_native = len(ch_names)
            native_to_custom = np.argsort(format_waveform_data.get_custom_sort_idx(ephys_dir))
            max_site_native = np.asarray(waveform_struct['max_site']).astype(int).ravel() - 1

            for wf_key, feat_name in versions:
                wfs_ks, ch_pos, chan_map = waveform_analysis.ks_channel_waveforms(
                    waveform_struct, ks_path, key=wf_key)
                ks_shank = get_probe_coords_lhy.get_channel_shank(ch_pos, n_shanks)
                feats = waveform_analysis.compute_unit_features(wfs_ks, ch_pos, shank=ks_shank)

                # peak channel in each convention, and how it compares with
                # max_site (MATLAB: whole 4 ms window; relocated to a sorted
                # channel by load_wf_data), which the keep mask and cell_pos use
                shank_native = np.full(n_ch_native, -1)
                shank_native[chan_map] = ks_shank
                pk_ks = feats['peak_ch_ks']
                has_pk = np.isfinite(pk_ks)
                pk_native = np.full(n_cells, -1)
                pk_native[has_pk] = chan_map[pk_ks[has_pk].astype(int)]
                feats['peak_ch_native'] = pk_native.astype(float)
                feats['peak_ch_custom'] = np.where(has_pk, native_to_custom[pk_native], -1).astype(float)
                feats['peak_matches_max_site'] = (pk_native == max_site_native).astype(float)
                feats['peak_shank_mismatch'] = (has_pk & (shank_native[pk_native] !=
                                                          shank_native[max_site_native])).astype(float)
                n_diff = int(np.sum(has_pk & (pk_native != max_site_native)))
                n_shank = int(feats['peak_shank_mismatch'].sum())
                if n_diff:
                    print(f'  {bird}_{session_id} ({wf_key}): peak channel differs from max_site '
                          f'for {n_diff}/{n_cells} cells ({n_shank} on a different shank)')

                # v2 only: fraction of each unit's averaged spikes that were
                # re-aligned by more than 2 samples (from the shift histograms)
                if wf_key == 'waveFormsMean_v2' and 'spike_shift' in waveform_struct:
                    shift = np.asarray(waveform_struct['spike_shift'], dtype=float)
                    if shift.ndim == 1:                     # single unit
                        shift = shift[:, None]
                    n_used = np.sum(np.isfinite(shift), axis=0)
                    with np.errstate(invalid='ignore'):
                        feats['frac_shifted'] = np.sum(np.abs(shift) > 2, axis=0) / n_used

                feats.update(stab)
                feats.update(train)
                feats['cluster_id'] = unit_ids.astype(float)
                wf_feat = {k: np.asarray(v)[keep] for k, v in feats.items()}
                wf_feat['stability_chunks'] = [chunks[i] for i in np.arange(n_cells)[keep]]
                data_dict[bird][session_id][feat_name] = wf_feat

    # per-bird concatenation across that bird's sessions
    for bird in bird_ids:
        bird_props = []
        for s in data_dict[bird]['all_sessions']:
            session_data = data_dict[bird][s]
            if 'waveform_props' not in session_data:
                continue
            bird_props.append(session_data['waveform_props'])

        if bird_props:
            data_dict[bird]['all_waveform_props'] = np.column_stack(bird_props)
        else:
            data_dict[bird]['all_waveform_props'] = np.asarray([])

    return data_dict


# ---------------------------------------------------------------------------
# Step 2b: cell-type clustering
# ---------------------------------------------------------------------------
def recluster(overwrite=False, data_file=DATA_FILE):
    '''
    Re-cluster from the saved dict without running any other step, e.g. after
    editing WF_CLUSTER_SETTINGS. Loads the dict, clusters, saves it.
    '''
    data_dict = np.load(data_file, allow_pickle=True).item()
    data_dict = waveform_analysis.cluster_waveform_features(
        data_dict, overwrite=overwrite, **WF_CLUSTER_SETTINGS)
    np.save(data_file, data_dict)
    return data_dict


# ---------------------------------------------------------------------------
# Step 4: behavior-aligned spikes per session (ported from behavior/save_aligned_spikes.py)
# ---------------------------------------------------------------------------
def align_behavior_spikes(data_dict, bird_ids, root_dir, overwrite=False):
    '''
    Write aligned_spikes.npy per session, masked to the kept cells.

    Alignment is slow, so this skips sessions whose file is already on disk
    and already matches the current set of kept cells. New sessions are
    always built, so overwrite=False still picks up newly added sessions.

    A session is rebuilt when:
    - overwrite=True
    - aligned_spikes.npy doesn't exist yet (new session)
    - the cluster ID sidecar is missing (file predates the masking, so it
      still holds every sorted cell)
    - the saved cluster IDs no longer match the dict (excluded shanks changed,
      or the session was re-sorted)

    The last two mean a stale file can't survive a run, whatever overwrite is.
    '''
    for bird in bird_ids:
        print(f'\naligning spikes to behavior for {bird}')
        for session_id in data_dict[bird]['all_sessions']:
            session_data = data_dict[bird][session_id]
            preprocessed = session_data['preprocessed_data']
            if not (('behavior' in preprocessed) and ('ephys' in preprocessed)):
                continue

            session_dir = f"{root_dir}{bird}/{bird}_{session_id}/"
            data_dir = f"{session_dir}behavior_data/"
            spike_file = f"{data_dir}aligned_spikes.npy"
            id_file = f"{data_dir}aligned_spikes_ids.npy"

            keep_cells = session_data.get('keep_cells')
            expected_ids = session_data.get('cluster_ids')

            # decide whether this session needs (re)building
            if overwrite:
                reason = 'overwrite=True'
            elif not os.path.isfile(spike_file):
                reason = 'no aligned spikes yet'
            elif expected_ids is None:
                reason = None                      # nothing to check against
            elif not os.path.isfile(id_file):
                reason = 'file predates excluded-shank masking'
            elif not np.array_equal(np.load(id_file), np.asarray(expected_ids).astype(int)):
                reason = 'saved cells no longer match the dict'
            else:
                reason = None

            if reason is None:
                continue
            print(f'  {session_id}: {reason}')
            neural_analysis.align_spikes_behavior(session_dir, keep_cells=keep_cells)


def load_aligned_spikes(data_dict, bird, session_id, data_dir):
    '''
    Load a session's behavior-aligned spikes.

    The file on disk is already masked to the kept cells by
    align_behavior_spikes, so nothing is masked here. The cluster ID sidecar
    is checked against the dict so that a file written for a different set of
    cells is caught rather than silently mis-paired with waveform_props.

    Returns
    -------
    spike_frame : ndarray, shape (n_cells, n_frames), or None
    reason : str or None
        why the session should be skipped, when spike_frame is None
    '''
    spike_file = f'{data_dir}aligned_spikes.npy'
    if not os.path.isfile(spike_file):
        return None, 'no aligned_spikes.npy (run align_behavior_spikes first)'
    spike_frame = np.load(spike_file)

    expected_ids = data_dict[bird][session_id].get('cluster_ids')
    if expected_ids is None:
        return spike_frame, None        # back-compat: no mask was ever applied

    id_file = f'{data_dir}aligned_spikes_ids.npy'
    if not os.path.isfile(id_file):
        return None, ('aligned_spikes.npy predates the excluded-shank masking '
                      '-- re-run align_behavior_spikes with overwrite=True')
    saved_ids = np.load(id_file)
    if not np.array_equal(saved_ids, np.asarray(expected_ids).astype(int)):
        return None, ('aligned_spikes.npy holds a different set of cells than the dict '
                      '-- re-run align_behavior_spikes with overwrite=True')
    if spike_frame.shape[0] != saved_ids.size:
        return None, 'aligned_spikes.npy and its cluster ID sidecar disagree'
    return spike_frame, None


# ---------------------------------------------------------------------------
# Step 5: stim / antidromic response data (ported from stim/save_all_stim_data.py)
# ---------------------------------------------------------------------------
def collect_stim_response_data(data_dict, bird_ids, root_dir, overwrite=False,
                                sampling_rate=30000, t_pre=0.02, t_post=0.03,
                                spk_thresh=25, start_t=5e-3, end_t=15e-3):
    start_idx = np.round((t_pre + start_t) * sampling_rate).astype(int)
    end_idx = np.round((t_pre + end_t) * sampling_rate).astype(int)

    # identify stim sessions and their ephys dirs
    stim_sessions, ephys_dirs = [], []
    for bird in bird_ids:
        for session_id in data_dict[bird]['all_sessions']:
            preprocessed = data_dict[bird][session_id]['preprocessed_data']
            if ('stim' in preprocessed) and ('ephys' in preprocessed):
                session_dir = f'{root_dir}{bird}/{bird}_{session_id}/'
                ephys_id = data_dict[bird][session_id]['ephys_id']
                if 'lhy' in root_dir:
                    ephys_dir = f"{session_dir}{bird}_{ephys_id}/"
                else:
                    ephys_dir = f"{session_dir}{bird}_{ephys_id}/raw_ephys_output/"
                ephys_dirs.append(ephys_dir)
                stim_sessions.append(f'{bird}_{session_id}')

    for bird in bird_ids:
        print(f'\ncollecting stim response data for {bird}')
        for session_id in data_dict[bird]['all_sessions']:
            if (not overwrite) and ('worm_ch_idx' in data_dict[bird][session_id]):
                continue
            key = f'{bird}_{session_id}'
            if key not in stim_sessions:
                continue
            ephys_dir = ephys_dirs[stim_sessions.index(key)]

            # get the stim params
            stim_params = []
            for file in sorted(os.listdir(ephys_dir)):
                if ('neg' in file) and ('amplifier' in file):
                    stim_pol = file.split(sep='_')[-1][:-4]
                    if 'neg' in stim_pol:
                        stim_params.append(stim_pol)

            # get the indices for stim-responsive channels
            worm_ch_idx = None
            for idx, stim_pol in enumerate(stim_params):
                raw_ephys = format_chronic_stim.load_stim(ephys_dir, stim_pol=stim_pol)
                ephys_data, ch_names = format_chronic_stim.sort_stim_by_channel(ephys_dir, raw_ephys)
                n_channels = ephys_data.shape[0]

                filt_data = format_chronic_stim.filter_stim_for_spikes(ephys_data)
                stim_hash = np.moveaxis(filt_data[:, start_idx:end_idx], -1, 0)
                avg_hash = np.mean(stim_hash, axis=0)

                if idx == 0:
                    worm_ch_idx = np.zeros(n_channels).astype(bool)
                for i in range(n_channels):
                    if any(np.abs(avg_hash[i]) >= spk_thresh):
                        worm_ch_idx[i] = True
            if worm_ch_idx is None:
                continue
            print(f'{session_id} has {np.sum(worm_ch_idx)} total channels with stim responses')

            # collision-verified projection cells
            all_sig_cells, all_sig_idx = np.asarray([]), np.asarray([])
            if 'lhy' in root_dir:
                collision_dir = ephys_dir   # no subfolder to strip in the new structure
            else:
                collision_dir = ephys_dir[:-17]
            for file in sorted(os.listdir(collision_dir)):
                if 'collision_props' in file:
                    collision_dict = np.load(f'{collision_dir}{file}', allow_pickle=True).item()
                    all_sig_cells = np.append(all_sig_cells, collision_dict['sig_cell_IDs'])
                    all_sig_idx = np.append(all_sig_idx, collision_dict['sig_cell_idx'])
            all_sig_cells, unique_idx = np.unique(all_sig_cells, return_index=True)
            all_sig_idx = all_sig_idx[unique_idx]
            print(f'{session_id} has {all_sig_cells.shape[0]} cells with significant collisions (p <= 0.01)')

            # the collision files index the full (unmasked) cell list, so
            # remap onto the kept cells and drop any that were excluded
            keep = data_dict[bird][session_id].get('keep_cells')
            if keep is not None and all_sig_cells.shape[0] > 0:
                idx_map = np.full(keep.size, -1, dtype=int)
                idx_map[keep] = np.arange(int(np.sum(keep)))
                remapped = idx_map[all_sig_idx.astype(int)]
                still_valid = remapped >= 0
                if np.any(~still_valid):
                    print(f'  {np.sum(~still_valid)} projection cell(s) were on an '
                          f'excluded shank and have been dropped')
                all_sig_cells = all_sig_cells[still_valid]
                all_sig_idx = remapped[still_valid]

            data_dict[bird][session_id]['worm_ch_idx'] = worm_ch_idx
            if all_sig_cells.shape[0] > 0:
                data_dict[bird][session_id]['proj_cell_IDs'] = all_sig_cells.astype(int)
                data_dict[bird][session_id]['proj_cell_idx'] = all_sig_idx.astype(int)

    # nucleus depth estimates (requires 'channel_pos' from step 3)
    # nucleus_dvs is (n_shanks, 2): [min DV, max DV] of the responsive span
    # on each shank. Excluded shanks have NaN channel_pos, so they drop out.
    for bird in bird_ids:
        print(f'\napproximating projection nucleus location for {bird}')
        session_list = data_dict[bird]['all_sessions']
        n_shanks = int(data_dict[bird].get('n_shanks', 1))
        bird_nucleus_dvs = np.full((len(session_list), n_shanks, 2), np.nan)
        for i, session_id in enumerate(session_list):
            key = f'{bird}_{session_id}'
            if key not in stim_sessions or 'worm_ch_idx' not in data_dict[bird][session_id]:
                continue
            if 'channel_pos' not in data_dict[bird][session_id]:
                print(f'  skipping {key}: no channel_pos yet (run the anatomy step first)')
                continue

            stim_idx = data_dict[bird][session_id]['worm_ch_idx']
            n_channels = stim_idx.shape[0]
            ch_pos = data_dict[bird][session_id]['channel_pos']

            # which shank each channel is on, from the anatomy step
            ch_shank = data_dict[bird][session_id].get('channel_shank_idx')
            if ch_shank is None:
                # back-compat: assume equal, contiguous shanks in channel order
                ch_shank = np.concatenate([np.full(len(part), s) for s, part
                                           in enumerate(np.array_split(np.arange(n_channels),
                                                                       n_shanks))])
            ch_shank = np.asarray(ch_shank).astype(int)

            # fill in non-responsive channels that sit between two responsive
            # channels on the same shank
            stim_idx_adj = np.zeros(n_channels).astype(bool)
            for s in range(n_shanks):
                ch_on_shank = np.where(ch_shank == s)[0]
                for j, ch in enumerate(ch_on_shank):
                    if stim_idx[ch]:
                        stim_idx_adj[ch] = True
                        continue
                    dorsal_resp = np.any(stim_idx[ch_on_shank[:j]])
                    ventral_resp = np.any(stim_idx[ch_on_shank[j + 1:]])
                    if dorsal_resp and ventral_resp:
                        stim_idx_adj[ch] = True
            stim_idx = stim_idx_adj

            nucleus_dvs = np.full((n_shanks, 2), np.nan)
            for s in range(n_shanks):
                shank_dv = ch_pos[stim_idx & (ch_shank == s), -1]
                shank_dv = shank_dv[np.isfinite(shank_dv)]
                if shank_dv.shape[0] > 0:
                    nucleus_dvs[s] = [np.min(shank_dv), np.max(shank_dv)]
            bird_nucleus_dvs[i] = nucleus_dvs

            data_dict[bird][session_id]['stim_resp_idx_ch'] = stim_idx
            data_dict[bird][session_id]['nucleus_dvs'] = nucleus_dvs

        nucleus_dvs_all = np.full((n_shanks, 2), np.nan)
        if not np.all(np.isnan(bird_nucleus_dvs)):
            for s in range(n_shanks):
                if np.all(np.isnan(bird_nucleus_dvs[:, s, :])):
                    continue
                nucleus_dvs_all[s] = [np.nanmin(bird_nucleus_dvs[:, s, 0]),
                                      np.nanmax(bird_nucleus_dvs[:, s, 1])]
        data_dict[bird]['nucleus_dvs'] = nucleus_dvs_all

    return data_dict


# ---------------------------------------------------------------------------
# Step 6: population vectors (ported from neural/save_pop_vectors.py)
# ---------------------------------------------------------------------------
def collect_population_vectors(data_dict, bird_ids, root_dir, arena_dir, arena_items_file,
                                proj_only=False, overwrite=False,
                                long_thresh=2, baseline_window=30, fps=50):
    from format_behavior_data import load_behavior_data, get_caches_refined, get_visits_refined, get_retrievals_refined
    from format_waveform_data import get_spike_times
    from format_chronic_stim import idx_cells_by_stim

    # get perch locations in the arena
    arena_data = loadmat(f'{arena_dir}{arena_items_file}', squeeze_me=True)
    n_sites = arena_data["perch_w_site"].shape[0]
    perch_loc = np.zeros((n_sites, 2))
    for site in range(n_sites):
        perch_loc[site] = arena_data["perch_w_site"][site]['Centroid']

    for bird in bird_ids:
        for session_id in data_dict[bird]['all_sessions']:
            if (not overwrite) and ('barcode_dict' in data_dict[bird][session_id]):
                continue
            preprocessed = data_dict[bird][session_id]['preprocessed_data']
            if not (('behavior' in preprocessed) and ('ephys' in preprocessed)):
                continue
            if 'pred_date' not in data_dict[bird][session_id] or 'ephys_id' not in data_dict[bird][session_id]:
                print(f'  skipping {bird}_{session_id}: missing pred_date/ephys_id '
                      f'(run collect_behavior_tracking / collect_waveform_data first)')
                continue
            print(f'collecting population vectors for {bird}_{session_id}')

            # set paths
            session_dir = f"{root_dir}{bird}/{bird}_{session_id}/"
            data_dir = f"{session_dir}/behavior_data/"

            # load spike times and get firing rate per cell.
            # the file is already masked to the kept cells
            dt = 1 / fps
            spike_frame, reason = load_aligned_spikes(data_dict, bird, session_id, data_dir)
            if spike_frame is None:
                print(f'  skipping {bird}_{session_id}: {reason}')
                continue
            n_cells, n_frames = spike_frame.shape
            inst_firing_rate = spike_frame / dt

            # get event onsets, offsets, and perch ids
            seed_struct, count_data = load_behavior_data(data_dir)
            cache_onsets, cache_offsets, cache_ids = get_caches_refined(count_data, seed_struct, n_frames)
            ret_onsets, ret_offsets, ret_ids = get_retrievals_refined(count_data, seed_struct, n_frames)
            visit_onsets, visit_offsets, visit_ids = get_visits_refined(count_data, n_frames)
            cache_ids, ret_ids, visit_ids = cache_ids - 1, ret_ids - 1, visit_ids

            # exclude feeder visits
            visit_onsets = visit_onsets[visit_ids < n_sites]
            visit_offsets = visit_offsets[visit_ids < n_sites]
            visit_ids = visit_ids[visit_ids < n_sites]

            # get event locations in XY arena coords
            n_caches, n_retrieve, n_visits = cache_onsets.shape[0], ret_onsets.shape[0], visit_onsets.shape[0]
            cache_loc = np.asarray([perch_loc[c] for c in cache_ids]).reshape(n_caches, 2)
            ret_loc = np.asarray([perch_loc[r] for r in ret_ids]).reshape(n_retrieve, 2)
            visit_loc = np.asarray([perch_loc[v] for v in visit_ids]).reshape(n_visits, 2)

            # set the window for long events 
            long_thresh_frames = long_thresh / dt
            long_window = int(long_thresh / 2 / dt)
            
            # get the normalized firing rate for each cell
            moving_avg_fr = np.zeros_like(inst_firing_rate)
            for cell in range(n_cells):
                moving_avg_fr[cell] = helpers.moving_avg(inst_firing_rate[cell], window=baseline_window)
            st_dev_fr = stats.tstd(inst_firing_rate, axis=1) + 0.6
            norm_fr = inst_firing_rate.copy() - moving_avg_fr
            for cell in range(n_cells):
                norm_fr[cell] /= st_dev_fr[cell]

            # get the raw population vectors
            def _vectors(onsets, offsets, n_events):
                vecs = np.zeros((n_events, n_cells))
                for i, (s, e) in enumerate(zip(onsets, offsets)):
                    if e - s < long_thresh_frames:
                        vecs[i] = np.mean(norm_fr[:, s:e], axis=1)
                    else:
                        activity = np.column_stack((norm_fr[:, s:s + long_window], norm_fr[:, e - long_window:e]))
                        vecs[i] = np.mean(activity, axis=1)
                return vecs
            visit_vectors_raw = _vectors(visit_onsets, visit_offsets, n_visits)
            cache_vectors_raw = _vectors(cache_onsets, cache_offsets, n_caches)
            ret_vectors_raw = _vectors(ret_onsets, ret_offsets, n_retrieve)

            # optionally filter by stim response - todo
            if proj_only:
                stim_idx_cell = idx_cells_by_stim(data_dict, bird, session_id)
                visit_vectors_raw = visit_vectors_raw[:, stim_idx_cell]
                cache_vectors_raw = cache_vectors_raw[:, stim_idx_cell]
                ret_vectors_raw = ret_vectors_raw[:, stim_idx_cell]

            # subtract off the average population vector
            visit_vectors = visit_vectors_raw - np.mean(visit_vectors_raw, axis=0, keepdims=True)
            cache_vectors = cache_vectors_raw - np.mean(cache_vectors_raw, axis=0, keepdims=True)
            retrieve_vectors = ret_vectors_raw - np.mean(ret_vectors_raw, axis=0, keepdims=True)

            # make a dictionary of cache-related data
            barcode_dict = data_dict[bird][session_id].get('barcode_dict', {})
            barcode_dict.update({
                'cache_vectors': cache_vectors, 'retrieve_vectors': retrieve_vectors, 'visit_vectors': visit_vectors,
                'cache_vectors_raw': cache_vectors_raw, 'retrieve_vectors_raw': ret_vectors_raw, 'visit_vectors_raw': visit_vectors_raw,
                'cache_loc': cache_loc, 'retrieve_loc': ret_loc, 'visit_loc': visit_loc,
            })
            data_dict[bird][session_id]['barcode_dict'] = barcode_dict

    return data_dict

# ---------------------------------------------------------------------------
# Step 7: shuffled cache activity / cache modulation (ported from neural/shuffle_cache_activity.py)
# ---------------------------------------------------------------------------
def collect_cache_shuffle_activity(data_dict, bird_ids, root_dir, overwrite=False,
                                    n_shuffles=1000, long_thresh=2, fps=50):
    '''
    Circularly permute cache times relative to neural data and recompute cache
    activity n_shuffles times, to get a null distribution of active_cache_frac
    per cell.

    Select a random number of frames, from 0 to n_frames with replacement,
    to shift the cache onset/offset times by. If the new "cache" extends past
    the beginning or end of the session, wrap activity around.

    -> needs: 'preprocessed_data', 'all_sessions' (step 1),
        'waveform_props' (step 2), aligned_spikes.npy (step 4)

    data_dict[bird][session_id]['barcode_dict']['active_cache_frac'],
        ['shuff_avg_cache'], ['cache_modulated']
        (cache_modulated: -1 = significantly suppressed, 1 = significantly
        enhanced, 0 = no change, relative to the shuffled null distribution)
    '''
    from format_behavior_data import load_behavior_data, get_caches_refined

    dt = 1 / fps
    long_thresh_frames = long_thresh / dt
    long_window = int(long_thresh / 2 / dt)  # frames

    for bird in bird_ids:
        print(f'\ncollecting shuffled cache activity for {bird}')
        for session_id in data_dict[bird]['all_sessions']:
            if (not overwrite) and ('cache_modulated' in data_dict[bird][session_id].get('barcode_dict', {})):
                continue
            preprocessed = data_dict[bird][session_id]['preprocessed_data']
            if not (('behavior' in preprocessed) and ('ephys' in preprocessed)):
                continue
            if 'waveform_props' not in data_dict[bird][session_id]:
                print(f'  skipping {bird}_{session_id}: missing waveform_props '
                      f'(run collect_waveform_data first)')
                continue

            print(f'  {bird}_{session_id}')

            # set paths
            session_dir = f"{root_dir}{bird}/{bird}_{session_id}/"
            data_dir = f"{session_dir}/behavior_data/"

            # load spike times and get firing rate per cell.
            # the file is already masked to the kept cells
            spike_frame, reason = load_aligned_spikes(data_dict, bird, session_id, data_dir)
            if spike_frame is None:
                print(f'  skipping {bird}_{session_id}: {reason}')
                continue
            n_cells, n_frames = spike_frame.shape
            waveform_props = data_dict[bird][session_id]['waveform_props']
            avg_firing_rate = 10 ** waveform_props[2]

            # get event onsets, offsets, and perch ids
            seed_struct, count_data = load_behavior_data(data_dir)
            cache_onsets, cache_offsets, cache_ids = get_caches_refined(count_data, seed_struct, n_frames)
            n_caches = cache_onsets.shape[0]
            if n_caches == 0:
                print(f'    no caches found, skipping')
                continue

            # get average cache activity for real cache times
            avg_cache = np.zeros((n_cells, n_caches))
            for i, (cache_on, cache_off) in enumerate(zip(cache_onsets, cache_offsets)):
                if cache_off - cache_on < long_thresh_frames:
                    spike_count = np.sum(spike_frame[:, cache_on:cache_off], axis=1)
                    occupancy = dt * (cache_off - cache_on)
                    avg_cache[:, i] = spike_count / occupancy
                else:
                    begin_count = np.sum(spike_frame[:, cache_on:cache_on + long_window], axis=1)
                    end_count = np.sum(spike_frame[:, cache_off - long_window:cache_off], axis=1)
                    avg_cache[:, i] = (begin_count + end_count) / long_thresh

            # fraction of caches w/ FR > session avg
            active_cache = np.zeros_like(avg_cache)
            for c_idx in range(n_cells):
                active_cache[c_idx] = avg_cache[c_idx] > avg_firing_rate[c_idx]
            active_cache_frac = np.sum(active_cache, axis=1) / n_caches

            # n frames to shift by, for each shuffle
            frame_shifts = np.random.choice(np.arange(n_frames), size=n_shuffles)
            shuff_onsets = np.zeros((n_caches, n_shuffles)).astype(int)
            shuff_offsets = np.zeros((n_caches, n_shuffles)).astype(int)
            for cache_idx, (cache_on, cache_off) in enumerate(zip(cache_onsets, cache_offsets)):
                shuff_onsets[cache_idx] = cache_on + frame_shifts
                shuff_offsets[cache_idx] = cache_off + frame_shifts

            # get average activity during each shuffled ("fake") cache window
            shuff_avg_cache = np.zeros((n_cells, n_caches, n_shuffles))
            for shuff_idx in range(n_shuffles):
                shuff_ons = shuff_onsets[:, shuff_idx]
                shuff_offs = shuff_offsets[:, shuff_idx]

                for cache_idx, (cache_on, cache_off) in enumerate(zip(shuff_ons, shuff_offs)):
                    if cache_on > n_frames:
                        cache_on = cache_on - n_frames
                        cache_off = cache_off - n_frames
                        spike_frame_cache = spike_frame[:, cache_on:cache_off]
                    elif cache_off > n_frames:
                        spike_frame_start = spike_frame[:, cache_on:]
                        spike_frame_end = spike_frame[:, :(cache_off - n_frames)]
                        spike_frame_cache = np.column_stack((spike_frame_start, spike_frame_end))
                    else:
                        spike_frame_cache = spike_frame[:, cache_on:cache_off]

                    if cache_off - cache_on < long_thresh_frames:
                        spike_count = np.sum(spike_frame_cache, axis=1)
                        occupancy = dt * (cache_off - cache_on)
                        shuff_avg_cache[:, cache_idx, shuff_idx] = spike_count / occupancy
                    else:
                        begin_count = np.sum(spike_frame_cache[:, :long_window], axis=1)
                        end_count = np.sum(spike_frame_cache[:, long_window:], axis=1)
                        spike_count = begin_count + end_count
                        shuff_avg_cache[:, cache_idx, shuff_idx] = spike_count / long_thresh

            # fraction of shuffled caches w/ FR > session avg
            active_cache_shuff = np.zeros_like(shuff_avg_cache)
            for c_idx in range(n_cells):
                active_cache_shuff[c_idx] = shuff_avg_cache[c_idx] > avg_firing_rate[c_idx]
            active_cache_frac_shuff = np.sum(active_cache_shuff, axis=1) / n_caches

            # compare real vs. shuffled: -1 = sig suppressed, 1 = sig enhanced, 0 = no change
            cache_modulated = np.zeros(n_cells).astype(int)
            for c_idx in range(n_cells):
                pcts = np.percentile(active_cache_frac_shuff[c_idx], [5, 95])
                if active_cache_frac[c_idx] < pcts[0]:
                    cache_modulated[c_idx] = -1
                elif active_cache_frac[c_idx] > pcts[1]:
                    cache_modulated[c_idx] = 1

            # save everything
            barcode_dict = data_dict[bird][session_id].get('barcode_dict', {})
            barcode_dict.update({
                'active_cache_frac': active_cache_frac,
                'shuff_avg_cache': shuff_avg_cache,
                'cache_modulated': cache_modulated,
            })
            data_dict[bird][session_id]['barcode_dict'] = barcode_dict

    return data_dict

# ---------------------------------------------------------------------------
# Build or update the data dictionary
# ---------------------------------------------------------------------------
def build_or_update_session_data(new_bird_ids=None, exclude_bird_ids=None,
                                    run_pop_vectors=True,
                                    get_stim_data=False, get_lhy_bounds=True,
                                    overwrite=False, overwrite_clusters=False,
                                    reuse_spike_train=False,
                                    drop_excluded_shanks=True):
    '''
    Full pipeline

    Pass new_bird_ids=['XYZ01', 'XYZ02'] to create the dict from scratch or register new birds.
    Call with new_bird_ids=None to just refresh session lists / pick up new sessions for existing birds.

    drop_excluded_shanks : bool
        default True drops every cell on a shank marked 'exclude' in the
        Anatomy sheet, so those cells never reach any downstream analysis.
        Set False to keep them; the shank assignment is still recorded either way.
        Changing this flag invalidates all cached per-cell fields, so re-run
        with overwrite=True after changing it.
    overwrite : recompute every step's cached results, including the slow
        waveform / spike-train features
    reuse_spike_train : with overwrite=True, keep the saved spike-train
        features (the slow ACG fits) and recompute everything else; see
        collect_waveform_data
    overwrite_clusters : refit the cell-type clusters even if neither
        WF_CLUSTER_SETTINGS nor the features changed (clustering already
        reruns by itself when either does). Clustering is deterministic, so
        overwrite alone doesn't force it: refitting unchanged inputs gives the
        same labels.
    '''
    data_dict, bird_ids = get_or_create_data_dict(ROOT_DIR, DATA_FILE, new_bird_ids, exclude_bird_ids)

    print("\n=== shank assignment / excluded shanks ===")
    data_dict = get_probe_coords_lhy.flag_excluded_cells(
        data_dict, SESSION_INFO_FILE, ROOT_DIR,
        drop_excluded=drop_excluded_shanks, overwrite=overwrite)
    np.save(DATA_FILE, data_dict)

    print("\n=== waveform properties ===")
    data_dict = collect_waveform_data(data_dict, bird_ids, ROOT_DIR, overwrite=overwrite,
                                      reuse_spike_train=True)
    np.save(DATA_FILE, data_dict)

    print("\n=== cell-type clustering ===")
    data_dict = waveform_analysis.cluster_waveform_features(data_dict, overwrite=overwrite, **WF_CLUSTER_SETTINGS)
    np.save(DATA_FILE, data_dict)

    print("\n=== anatomy / channel positions ===")
    data_dict = get_probe_coords_lhy.get_raw_anatomy_info(SESSION_INFO_FILE, data_dict)
    data_dict = get_probe_coords_lhy.convert_anatomy_info(data_dict)
    data_dict = lhy_boundaries.fill_anatomy_from_annotations(data_dict, bird_ids, ROOT_DIR)
    data_dict = get_probe_coords_lhy.save_cell_positions(data_dict, ROOT_DIR)
    np.save(DATA_FILE, data_dict)

    print("\n=== behavior-aligned spikes (per-session files) ===")
    align_behavior_spikes(data_dict, bird_ids, ROOT_DIR, overwrite=overwrite)

    if get_stim_data:
        print("\n=== stim / antidromic response data ===")
        data_dict = collect_stim_response_data(data_dict, bird_ids, ROOT_DIR, overwrite=overwrite)
        np.save(DATA_FILE, data_dict)

    if run_pop_vectors:
        print("\n=== population vectors ===")
        data_dict = collect_population_vectors(data_dict, bird_ids, ROOT_DIR, ARENA_DIR, ARENA_ITEMS_FILE,
                                                overwrite=overwrite)
        np.save(DATA_FILE, data_dict)

        print("\n=== shuffled cache activity / cache modulation ===")
        data_dict = collect_cache_shuffle_activity(data_dict, bird_ids, ROOT_DIR, overwrite=overwrite)
        np.save(DATA_FILE, data_dict)

    if get_lhy_bounds:
        data_dict = lhy_boundaries.collect_lhy_positions(data_dict, bird_ids, ROOT_DIR, 
                                                            tol_um=lhy_tol_um, overwrite=overwrite)
        np.save(DATA_FILE, data_dict)

    print(f"\nDone. Saved to {DATA_FILE}")
    return data_dict


if __name__ == "__main__":
    # Example: add a couple of new birds to an existing (or new) struct
    build_or_update_session_data(new_bird_ids=None,
                                    exclude_bird_ids=['PRL142'], 
                                    overwrite=False)

#     # Example: just pick up new sessions for birds already in the dict
#     build_or_update_session_data(new_bird_ids=None)

#     # Example: re-cluster only, e.g. after editing WF_CLUSTER_SETTINGS
#     recluster()

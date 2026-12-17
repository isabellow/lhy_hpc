#!/usr/bin/env python
"""
run_spike_video_gui.py
======================

Set the parameters below and run:

    python run_spike_video_gui.py

Keys
----
    space           play / pause
    left / right    step one frame back / forward   (+shift = 10 frames)
    up / down       shrink / grow the heatmap time window
    c               jump to next cache                (+shift = previous one,
    r / b           ... cached / baited retrieval      for all of these)
    k / x           ... occupied / empty check
    e / f           ... eating bout / feeder visit
    a               ... check-assembly reactivation event (any assembly)
    + / -           zoom the video in / out
    h               grab the video (move the mouse to drag it); h again to drop
    z               back to full frame
    d               switch between the spike raster and the rate heatmap
    n               toggle across-cell normalization (heatmap only)
    click a row     select that cell (ID in the status bar); click again to clear
    [ / ]           slower / faster playback
    q or esc        quit
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from spike_video_gui import launch, sort_cells_by_peak_time, add_repo_to_path  # noqa: F401

import sys
sys.path.append("..//utils/")
sys.path.append("..//stim/")
sys.path.append("..//neural/")
import cell_filters


# --------------------------------------------------------------------------- #
#  PARAMETERS                                                                  #
# --------------------------------------------------------------------------- #

bird = 'ROS153'
session_id = '261214'
root_dir = 'Z:/Isabel/data/lhy_implants/'
session_dir = f'{root_dir}{bird}/{bird}_{session_id}/'

# path to the behavior videos
vid_dir = f'{session_dir}'

# path to the behavior data and aligned_spikes.npy
data_dir = f'{session_dir}behavior_data/'

# what sorting to use: 'rastermap', 'pc1' (loading on the first principal component
# of the displayed cells' activity, computed after CELL SELECTION below), or None
sort_to_use = 'rastermap'
pc1_bin_frames = 10           # 'pc1': spikes summed over this many frames before PCA (10 = 200 ms)

# which camera to show -- expects <vid_dir>/<cam_id>.avi
cam_id = 'blue_cam'

# 'raster' draws every spike as a tick the height of its cell's row, jittered
# within its video frame; 'heatmap' draws normalized firing rate.  Switch live
# with 'd'.  The normalization parameters below only apply to the heatmap, and
# are only computed if you ask for it.
display_mode = 'raster'

# rescale every cell to its own robust range (True) so low-SD cells are not
# washed out, or leave the population-vector normalization on one shared scale
# (False).  Heatmap only; toggle live with 'n'.
norm_across_cells = True

# frames of firing rate to show on each side of the current frame
# (at 50 Hz, 250 frames = 5 s each side, 10 s total)
spike_t_window = 250

# SD of the Gaussian display smoothing, in video frames; None = no smoothing
# (at 50 Hz, 5 frames = 100 ms SD).  Applied after normalization, so it does
# not change the units.  Heatmap only -- the raster shows every spike.
smoothing = None

# phy cluster IDs to plot; None = all rows of aligned_spikes.npy
cell_ids = None
# cell_ids = [53, 82, 150, 164, 193, 311, 44, 210] # TRQ 260813
# cell_ids = [149, 134, 116, 204, 179, 34, 210] # TRQ 260813 assemblies
# cell_ids = [9, 24, 20, 11, 49, 32, 38, 50, 42, 60, 46, 79] # ROS 9/25
cell_ids = [62, 36, 53, 44, 50, 19, 27, 25, 13, 57, 21, 8] # ROS153 12/14

# indices that sort the rows of aligned_spikes.npy into the desired order;
# None = keep the order they are stored in
cell_sort = None
if sort_to_use == 'rastermap':
    sort_path = f'{data_dir}aligned_spikes_embedding.npy'
    _rm = np.load(sort_path, allow_pickle=True).item()
    cell_sort = np.asarray(_rm['isort']).ravel()

# cell_sort = np.load(f'{data_dir}depth_sort.npy')

# group rows into blocks before sorting; within each block cells keep the
# sort_to_use order (rastermap or pc1). Unclassified cells (negative codes)
# go to the bottom.
# 'wf_cluster' : waveform clusters from build_data_dict (step 2b), narrowest first
# 'assembly'   : the check assembly each cell belongs to most strongly, from
#                <data_dir><assembly_file> (see below);
#                cells outside the analysis selection, or with no weight above
#                assembly_min_weight x that assembly's largest |weight|, go to -1
# None         : no grouping, no side bar: rows follow sort_to_use alone
group_by = 'wf_cluster'
# which assembly file to read, for group_by = 'assembly' and the assembly rows:
#   'assembly_reactivation.npy' : check assemblies (check_assembly_reactivation.py), events in free time
#   'session_assemblies.npy'    : whole-session assemblies (session_assemblies.py), events everywhere
#   'check_visit_assemblies.npy': assemblies from checks and visits (check_visit_reactivation.py),
#                                 events everywhere
assembly_file = 'check_visit_assemblies.npy'
assembly_min_weight = 0.3
cell_type = None
cell_type_colors = None          # side-bar palette; tab10 for assemblies, as in the assembly figures
if group_by == 'wf_cluster':
    _dd = np.load(f'{root_dir}good_session_data.npy', allow_pickle=True).item()
    cell_type = _dd[bird][session_id]['wf_cluster']
elif group_by not in ('assembly', None):
    raise ValueError(f"group_by must be 'wf_cluster', 'assembly' or None, got {group_by!r}")
elif group_by == 'assembly':
    _asm = np.load(f'{data_dir}{assembly_file}', allow_pickle=True).item()
    _W = _asm['weights']                                    # (n_selected, k), unit-norm columns
    _ids_all = np.load(f'{data_dir}aligned_spikes_ids.npy')
    _best = np.argmax(np.abs(_W), axis=1)
    _strong = np.abs(_W[np.arange(_W.shape[0]), _best]) >= assembly_min_weight * np.abs(_W).max(axis=0)[_best]
    _code = np.where(_strong, _best, -1)
    _code_of = dict(zip(_asm['cluster_ids'].tolist(), _code.tolist()))
    cell_type = np.array([_code_of.get(int(i), -1) for i in _ids_all])
    cell_type_colors = [plt.get_cmap('tab10')(k)[:3] for k in range(10)]
    print(f'grouping by assembly: ' + ', '.join(f'{k}: {np.sum(cell_type == k)} cells' for k in range(_W.shape[1]))
          + f', unassigned: {np.sum(cell_type == -1)}')


# --------------------------------------------------------------------------- #
#  OPTIONAL EXTRAS  (fine to leave alone)                                      #
# --------------------------------------------------------------------------- #

# lhy_hpc checkout, so format_behavior_data / helpers can be imported.
# None = infer it from where spike_video_gui.py lives (works if this script
# sits in the repo, e.g. in behavior/).
repo_root = None

# kilosort folder holding cluster_group.tsv, for the phy cluster IDs.
# None = look for <data_dir>/../*/*kilosort*/cluster_group.tsv
ks_dir = None
# ks_dir = f'{session_dir}{bird}_{ephys_id}/kilosort4/'

# must match the only_good used to build aligned_spikes.npy
only_good = True

fps = 50

# population-vector normalization, as in collect_population_vectors:
#   norm_fr = (inst_fr - moving_avg(inst_fr, baseline_window)) / (SD + std_reg)
# set pop_norm=False to show plain Hz instead
pop_norm = True
std_reg = 0.6                 # 0.6 in build_data_dict, 1e-2 in pop_normalize
baseline_window = 30          # running baseline, see baseline_units
baseline_units = 'minutes'    # 'minutes' or 'frames'
# when helpers is importable, call helpers.moving_avg(row, window=baseline_window)
# verbatim so the display matches your population vectors exactly.  Set False to
# use the local uniform_filter1d baseline with the units above.
use_repo_moving_avg = True

# False = raw event bounds (get_cache_ints / get_checks_raw / ...)
# True  = the SC/EM 2024 analysis windows (get_*_refined, +/-250 ms and
#         truncated against neighbouring interactions)
refined_events = False

# check / retrieval labels, from format_behavior_data.get_expectation_status.
# Defaults match plot_baited_cached_activity.py.
#   check (occupied / empty)      : was there a seed in the site?
#   retrieve (baited)             : a bait at a site the bird had never opened
#   retrieve (cached)             : its own cache, or a bait it already found
max_check_dur = 1.5           # s; longer site interactions are not checks
                              # (raw events only -- refined hard-codes 1.5)
# a bait the bird has already found but left: 'cached' pools it with the
# bird's own caches, 'drop' draws it as 'unscored' instead
discovered_bait = 'cached'
# which pool a retrieval draws from when a site holds both kinds
removal_rule = 'cached_first'
# count the seeds we placed at the start of the session (initSeedCounts);
# False = within-session caching only, so nothing can come back baited
use_init_counts = True

playback_speed = 1.0
video_downsample = 1          # 2 halves a 1896x640 frame if playback stutters

# override the event loader entirely, e.g. to add feeder open/closed splits:
#   import format_behavior_data as fbd
#   seed_struct, count_data = fbd.load_behavior_data(data_dir)
#   events = {'cache': fbd.get_cache_ints(count_data, seed_struct), ...}
# keys must be EVENT_SPEC names: feeder, eat, cache, retrieve_cached,
# retrieve_baited, check_empty, check_occupied, retrieve_unscored,
# check_unscored -- anything else is ignored with a warning
events = None

# phy cluster ID per row of aligned_spikes.npy, from the sidecar written by
# build_data_dict step 4 (already masked to keep_cells); None = read the tsv
cluster_ids = np.load(f'{data_dir}aligned_spikes_ids.npy')


# --------------------------------------------------------------------------- #
#  CELL SELECTION  (same as the assembly / remote-activation analyses)        #
# --------------------------------------------------------------------------- #
# cell selection: putative somatic LHy cells (cell_filters.select_cells, shared with
# pca_dimensionality and cluster_event_vectors), then the firing-rate filter
LHY_ONLY = False                   # keep only cells in or near LHy ('in_lhy')
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 7]  # waveform clusters to keep; None keeps all
MIN_WIDTH_MS = 0
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')  # as pop_vector_expectation

# True: the raster shows only these cells (the analysis selection), in the
# cell_sort order; False: the raster shows cell_ids / all rows as set above
show_only_selected_cells = True

_dd = np.load(f'{root_dir}good_session_data.npy', allow_pickle=True).item()
_n_cells = np.load(f'{data_dir}aligned_spikes.npy', mmap_mode='r').shape[0]
_keep, _reason = cell_filters.select_cells(
    _dd[bird][session_id], _n_cells, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
    min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
if _keep is None:
    raise ValueError(f'cell selection failed: {_reason}')
_fr_keep, _ = cell_filters.filter_cells(_dd, bird, session_id, _n_cells,
                                        verbose=False, **CELL_FILTERS)
selected_cells = _keep & _fr_keep                     # mask over rows of aligned_spikes.npy
print(f'cell selection: {selected_cells.sum()}/{_n_cells} cells')

if show_only_selected_cells:
    _selected_ids = cluster_ids[selected_cells].tolist()
    cell_ids = (_selected_ids if cell_ids is None
                else [c for c in cell_ids if c in _selected_ids])


# --------------------------------------------------------------------------- #
#  PC1 SORT                                                                    #
# --------------------------------------------------------------------------- #
# Cells ordered by their loading on PC1 of z-scored, binned activity over the
# whole session, computed on the displayed cells only (so PC1 describes the
# population you are looking at). Sign is fixed so the largest loading is
# positive: cells at the top move most with PC1, cells at the bottom against it.
if sort_to_use == 'pc1':
    from sklearn.decomposition import PCA
    _sp = np.load(f'{data_dir}aligned_spikes.npy')
    _rows = np.flatnonzero(selected_cells) if show_only_selected_cells else np.arange(_sp.shape[0])
    _nb = _sp.shape[1] // pc1_bin_frames
    _x = _sp[_rows, :_nb * pc1_bin_frames].reshape(len(_rows), _nb, pc1_bin_frames).sum(axis=2)
    _sd = _x.std(axis=1, keepdims=True)
    _sd[_sd == 0] = 1
    _x = (_x - _x.mean(axis=1, keepdims=True)) / _sd
    _pca = PCA(n_components=1).fit(_x.T)                     # samples = time bins
    _load = _pca.components_[0]
    if _load[np.argmax(np.abs(_load))] < 0:
        _load = -_load
    cell_sort = np.concatenate([_rows[np.argsort(-_load)],    # displayed cells by loading
                                np.setdiff1d(np.arange(_sp.shape[0]), _rows)])
    print(f'sorted by PC1 loading ({100 * _pca.explained_variance_ratio_[0]:.1f}% of variance, '
          f'{pc1_bin_frames * 1000 // fps} ms bins)')


# --------------------------------------------------------------------------- #
#  CHECK-ASSEMBLY REACTIVATION  (check_assembly_reactivation.py)              #
# --------------------------------------------------------------------------- #
# Reads <data_dir><assembly_file> (set above, next to group_by): assembly
# events are drawn in an 'assemblies' row under the behavior row (one sub-row
# per assembly, tab10 colors as in the assembly figures), and R(t) in a row
# under that: each assembly's R(t) in its color with its event threshold
# dashed in the same color; frames not eligible for events are shaded.
show_assemblies = True
assembly_mark_window = (-0.04, 0.04)   # s around each peak, used only for files without event extents

assembly_R = assembly_thresh = assembly_free = assembly_events = None
assembly_colors = [plt.get_cmap('tab10')(k)[:3] for k in range(10)]
_asm_file = f'{data_dir}{assembly_file}'
if show_assemblies and os.path.isfile(_asm_file):
    _asm = np.load(_asm_file, allow_pickle=True).item()
    if 'event_starts' in _asm:         # marks span the actual above-threshold run
        assembly_events = list(zip(_asm['event_starts'], _asm['event_ends']))
    else:                              # older file: fixed window around each peak
        _w0, _w1 = int(round(assembly_mark_window[0] * fps)), int(round(assembly_mark_window[1] * fps))
        assembly_events = [(np.asarray(p) + _w0, np.asarray(p) + _w1) for p in _asm['peaks']]
    assembly_R, assembly_thresh, assembly_free = _asm['R'], _asm['thresh'], _asm['free_mask']
    _cats = _asm.get('categories')     # check_visit_reactivation.py: which events each assembly is tied to
    print(f'assemblies ({assembly_file}): {_asm["weights"].shape[1]}'
          + (f' ({", ".join(f"{i}: {c}" for i, c in enumerate(_cats))})' if _cats is not None else '')
          + f', {sum(len(p) for p in _asm["peaks"])} events (window {_asm["window"]} s)')
elif show_assemblies:
    print(f'no assembly file for this session ({_asm_file}); run check_assembly_reactivation.py '
          f'or session_assemblies.py')


# --------------------------------------------------------------------------- #

if __name__ == '__main__':
    launch(vid_dir=vid_dir,
           data_dir=data_dir,
           cam_id=cam_id,
           norm_across_cells=norm_across_cells,
           spike_t_window=spike_t_window,
           smoothing=smoothing,
           cell_ids=cell_ids,
           cell_sort=cell_sort,
           cell_type=cell_type,
           repo_root=repo_root,
           ks_dir=ks_dir,
           only_good=only_good,
           fps=fps,
           pop_norm=pop_norm,
           std_reg=std_reg,
           baseline_window=baseline_window,
           baseline_units=baseline_units,
           use_repo_moving_avg=use_repo_moving_avg,
           refined_events=refined_events,
           max_check_dur=max_check_dur,
           use_init_counts=use_init_counts,
           removal_rule=removal_rule,
           discovered_bait=discovered_bait,
           display_mode=display_mode,
           playback_speed=playback_speed,
           video_downsample=video_downsample,
           events=events,
           cluster_ids=cluster_ids,
           cell_type_colors=cell_type_colors,
           assembly_R=assembly_R,
           assembly_thresh=assembly_thresh,
           assembly_free=assembly_free,
           assembly_events=assembly_events,
           assembly_colors=assembly_colors)

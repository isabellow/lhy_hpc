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
    m               ... detected MUA event
    a               ... check-assembly reactivation event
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
from spike_video_gui import launch, sort_cells_by_peak_time, add_repo_to_path  # noqa: F401

import sys
sys.path.append("..//utils/")
sys.path.append("..//stim/")
sys.path.append("..//neural/")
import cell_filters
import remote_activation_mua as ram      # MUA detection, shared with the analyses


# --------------------------------------------------------------------------- #
#  PARAMETERS                                                                  #
# --------------------------------------------------------------------------- #

bird = 'ROS107'
session_id = '260925'
root_dir = 'Z:/Isabel/data/lhy_implants/'
session_dir = f'{root_dir}{bird}/{bird}_{session_id}/'

# path to the behavior videos
vid_dir = f'{session_dir}'

# path to the behavior data and aligned_spikes.npy
data_dir = f'{session_dir}behavior_data/'

# what sorting to use
sort_to_use = 'rastermap' # or try 'waveform', 'depth'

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
# cell_ids = [9, 24, 20, 49, 38, 50, 42, 60, 46, 79, 52, 236, 70, 248, 101, 19, 58, 111, 95, 134, 23, 36, 83] # ROS 9/25

# indices that sort the rows of aligned_spikes.npy into the desired order;
# None = keep the order they are stored in
cell_sort = None
if sort_to_use == 'rastermap':
    sort_path = f'{data_dir}aligned_spikes_embedding.npy'
    _rm = np.load(sort_path, allow_pickle=True).item()
    cell_sort = np.asarray(_rm['isort']).ravel()

# cell_sort = np.load(f'{data_dir}depth_sort.npy')

# group rows by waveform cell type first ('wf_cluster' from build_data_dict
# step 2b), keeping the cell_sort order within each type.  Types run 0, 1, ...
# (narrowest first), with unclassified cells (negative codes) at the bottom.
# 'wf_cluster' : waveform clusters from build_data_dict
# 'assembly'   : the check assembly each cell belongs to most strongly, from
#                <data_dir>assembly_reactivation.npy (check_assembly_reactivation.py);
#                cells outside the analysis selection, or with no weight above
#                assembly_min_weight x that assembly's largest |weight|, go to -1
# None         : no grouping
group_by = 'assembly'
assembly_min_weight = 0.3
cell_type = None
cell_type_colors = None          # side-bar palette; tab10 for assemblies, as in the assembly figures
if group_by == 'wf_cluster':
    _dd = np.load(f'{root_dir}good_session_data.npy', allow_pickle=True).item()
    cell_type = _dd[bird][session_id]['wf_cluster']
elif group_by == 'assembly':
    _asm = np.load(f'{data_dir}assembly_reactivation.npy', allow_pickle=True).item()
    _W = _asm['weights']                                    # (n_selected, k), unit-norm columns
    _ids_all = np.load(f'{data_dir}aligned_spikes_ids.npy')
    _best = np.argmax(np.abs(_W), axis=1)
    _strong = np.abs(_W[np.arange(_W.shape[0]), _best]) >= assembly_min_weight * np.abs(_W).max(axis=0)[_best]
    _code = np.where(_strong, _best, -1)
    _code_of = dict(zip(_asm['cluster_ids'].tolist(), _code.tolist()))
    cell_type = np.array([_code_of.get(int(i), -1) for i in _ids_all])
    import matplotlib.pyplot as plt
    cell_type_colors = [plt.get_cmap('tab10')(k % 10) for k in range(10)]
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
#  CELL SELECTION  (same as the remote-activation analyses)                   #
# --------------------------------------------------------------------------- #
# cell selection: putative somatic LHy cells (cell_filters.select_cells, shared with
# pca_dimensionality and cluster_event_vectors), then the firing-rate filter
LHY_ONLY = True                   # keep only cells in or near LHy ('in_lhy')
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 6]  # waveform clusters to keep; None keeps all
MIN_WIDTH_MS = 0
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')  # as pop_vector_expectation

# True: the raster shows only these cells (the ones MUA detection sums over),
# in the cell_sort order; False: the raster shows cell_ids / all rows as set
# above, while MUA detection still uses the selection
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
#  MUA EVENTS  (remote activation)                                             #
# --------------------------------------------------------------------------- #
# Detected here with remote_activation_mua.detect_mua_events so the marks are
# exactly the events the analyses use. Tune these, then copy the values back
# into remote_activation_mua / remote_activation_next_action / cluster_event_vectors.
show_mua = True

# detection: population trace over the MUA cells (mua_method), smoothed, z-scored against free
# frames (outside every interval in mua_busy_with, padded); events exceed
# mua_thresh_sd and run between the returns to mua_edge_sd
mua_method = 'mean_z'         # 'sum': summed spike counts (dominated by high-rate cells)
                              # 'mean_z': each cell z-scored, then averaged (equal votes)
                              # 'coactive': number of cells with a spike per frame
mua_thresh_sd = 1.5
mua_edge_sd = 0.0
mua_smooth_s = 0.02           # gaussian SD, s (< 1 frame at 50 Hz: nearly no-op)
mua_min_dur_s = 0.0
mua_min_gap_s = 0.04
mua_free_rule = 'peak'       # 'event': whole excursion above mua_edge_sd must be free (original)
                              # 'peak': only peak +/- mua_free_half_frames must be free
mua_free_half_frames = 2
mua_interaction_pad_s = 0.1   # excluded on both sides of every busy interval
mua_busy_with = ('site', 'feeder', 'eating', 'visit')
mua_visit_window = (-0.5, 0.12)   # s around perch arrival, for the 'visit' intervals
mua_max_check_dur = 1.5

# mark drawn in the ethogram: centered on the MUA peak, s
mua_window = (-0.04, 0.04)

# which cells the summed trace uses: 'selected' = the CELL SELECTION above
# (as in the analysis scripts); 'all' = every row of aligned_spikes.npy
mua_cells = 'selected'

mua_events = None
mua_trace = None          # z-scored population activity, drawn under the ethogram
mua_free = None           # frames eligible for detection; busy frames are shaded
if show_mua:
    _spikes = np.load(f'{data_dir}aligned_spikes.npy')
    _n_cells, _n_frames = _spikes.shape
    if mua_cells == 'selected':
        _spikes = _spikes[selected_cells]
    _ev = ram.load_session_events(data_dir, _n_frames, dt=1 / fps,
                                  max_check_dur=mua_max_check_dur,
                                  visit_window=mua_visit_window,
                                  busy_with=mua_busy_with)
    _pad = int(round(mua_interaction_pad_s * fps))
    _free = ~ram.intervals_to_mask(*_ev['busy'], _n_frames, pad_frames=_pad)
    _start, _end, _peak, _z = ram.detect_mua_events(
        _spikes, _free, 1 / fps, smooth_s=mua_smooth_s, thresh_sd=mua_thresh_sd,
        edge_sd=mua_edge_sd, min_dur_s=mua_min_dur_s, min_gap_s=mua_min_gap_s,
        method=mua_method, free_rule=mua_free_rule, free_half_frames=mua_free_half_frames)
    _w0, _w1 = int(round(mua_window[0] * fps)), int(round(mua_window[1] * fps))
    mua_events = (_peak + _w0, _peak + _w1)
    mua_trace = _z
    mua_free = _free
    print(f'MUA: {_peak.size} events from {_spikes.shape[0]} cells '
          f'({100 * _free.mean():.0f}% of frames free, {mua_method}, threshold {mua_thresh_sd} SD)')


# --------------------------------------------------------------------------- #
#  CHECK-ASSEMBLY REACTIVATION  (check_assembly_reactivation.py)              #
# --------------------------------------------------------------------------- #
# Reads <data_dir>assembly_reactivation.npy if that script has been run for
# this session: assembly events are drawn thin and pink under the MUA marks,
# and the strongest assembly's R(t), z-scored over free frames, is drawn in
# pink with the MUA trace so the two can be compared.
show_assemblies = True
assembly_mark_window = (-0.04, 0.04)   # s around each assembly peak

assembly_events = None
assembly_trace = None
_asm_file = f'{data_dir}assembly_reactivation.npy'
if show_assemblies and os.path.isfile(_asm_file):
    _asm = np.load(_asm_file, allow_pickle=True).item()
    _peaks = np.unique(np.concatenate(_asm['peaks'])) if len(_asm['peaks']) else np.zeros(0, int)
    _w0, _w1 = int(round(assembly_mark_window[0] * fps)), int(round(assembly_mark_window[1] * fps))
    assembly_events = (_peaks + _w0, _peaks + _w1)
    _R = _asm['R'].max(axis=0)                       # strongest assembly at each frame
    _fr = _asm['free_mask']
    assembly_trace = (_R - _R[_fr].mean()) / _R[_fr].std()
    print(f'assemblies: {_asm["weights"].shape[1]} check assemblies, {_peaks.size} events '
          f'(window {_asm["window"]} s)')
elif show_assemblies:
    print(f'no assembly file for this session ({_asm_file}); run check_assembly_reactivation.py')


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
           mua_events=mua_events,
           mua_trace=mua_trace,
           mua_thresh=mua_thresh_sd if show_mua else None,
           mua_free=mua_free,
           assembly_events=assembly_events,
           assembly_trace=assembly_trace,
           cell_type_colors=cell_type_colors)

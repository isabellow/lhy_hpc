import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append("..//utils/")
sys.path.append("..//stim/")
sys.path.append("..//neural/")
import plot_summary_empty_checks as ec
from format_waveform_data import pop_normalize, cluster_ids_for_session
from cell_filters import filter_cells, apply_cell_filter
from format_behavior_data import load_behavior_data, get_visits_raw
from spike_amplitudes import load_spike_amplitudes, select_trials_by_drift

'''
Population heatmaps of empty checks (left) and visits (right), both aligned
to onset (plot_align).  The top row is sorted on empty checks, the bottom row
on visits; within a row both panels share one cell order, so each cell sits
on the same line in both conditions.

Visits are perch landings with no site interaction or eating
(format_behavior_data.get_visits_raw).  Empty checks are as in
plot_summary_empty_checks.py.

The sorting settings below override those in plot_summary_empty_checks.py.
Every other shared setting (dataset, cell filters, isolation rule, drift cut,
windows, normalization, plotting) is read from there, so these figures match
the empty-check ones; change those settings in that file.
'''

''' Settings specific to this script '''
exclude_feeders = True     # get_visits_raw: drop visits to feeder perches
plot_align = 'onset'       # 'onset' | 'offset': alignment of every panel
cache_file = f"{ec.root_dir}empty_check_visit_summary_cache.npy"
fig_subdir = 'empty_check_visit_summary/'
CACHE_VERSION = 2

CONDS = ('check', 'visit')         # columns, left to right
SORT_CONDS = ('check', 'visit')    # rows, top to bottom: condition each is sorted on
COND_NAMES = {'check': 'empty check', 'visit': 'visit'}

''' Sorting the y axis (copied from plot_summary_empty_checks.py) '''
# 'depth'      blocks of (bird, shank), each sorted by DV (get_probe_coords_lhy)
# 'rastermap'  blocks of (bird, session), each in the order saved by the
#              rastermap GUI (<data_dir>/<rastermap_file>, key 'isort')
# 'peak'       time of each cell's peak response, or the phase of its Hilbert
#              transform (see peak_sort['method'])
# 'labels'     user labels (cell_labels), then label_secondary_sort within label
# 'response'   mean activity in response_sort['window'], largest on top
# 'none'       pooling order
# 'peak' and 'response' are computed on each row's sort condition
sort_by = 'labels'

# depth
shank_order = 'ap'                 # 'ap' = by mean shank AP across birds | 'bird'
ap_order = 'posterior_first'       # 'posterior_first' | 'anterior_first'
depth_order = 'dorsal_first'       # 'ventral_first' | 'dorsal_first'

# rastermap: isort indexes the rows of aligned_spikes.npy, before the cell filter
rastermap_file = 'aligned_spikes_embedding.npy'

# peak sort
peak_sort = dict(
    # 'peak'           time of each cell's peak (metric below)
    # 'hilbert_phase'  instantaneous phase of the Hilbert transform of each
    #                  cell's average response, read at phase_time -- the sort
    #                  in Payne & Aronov 2025 (Nature 643:1037), Fig. 4b
    method='peak',
    align=None,               # None = plot_align
    window=None,              # (t0, t1) s used for the peak search / Hilbert
                              # transform; None = whole PSTH
    metric='max',             # 'peak' only: 'max' peak | 'min' trough |
                              # 'absdev' largest deviation from the cell's mean
    # 'hilbert_phase' only:
    phase_time='pop_peak',    # s relative to the sort alignment at which the
                              # phase is read, or 'pop_peak' = the time of the
                              # peak of the population-average response
    phase_detrend='mean',     # 'mean' | 'linear' | None: removed before the transform
    phase_cut_deg=-180,       # where the circular order is cut: the cell with
                              # phase just above this goes on top
    phase_reverse=True,       # True: descending phase, so cells that peak
                              # earlier sit on top, as in the peak sort
    split='alternate',        # cross-validated: 'alternate' (odd/even events in
                              # time) | 'random'; or 'all' = sort on and plot all
                              # events (NOT cross-validated; visualization only)
    seed=0,                   # 'random' only
    swap_halves=False,        # False: half 0 sorts, half 1 is plotted
    extra_sigma_frames=0,     # extra smoothing of the sorting half before the argmax
)

# user-defined cluster labels: 'wf_cluster' (GMM labels from the data dict),
# a csv path (bird, session, cluster_id, label), or a flat array in cell order
cell_labels = 'wf_cluster'
label_order = None
label_secondary_sort = 'peak'      # 'depth' | 'rastermap' | 'peak' | 'response' | None

# 'response' sort: mean activity in window (s), relative to align
response_sort = dict(align=None, window=(0.0, 0.3))   # align None = plot_align

# peak / response / none only: keep each bird's (or session's) cells together
block_by = None                    # None | 'bird' | 'session'

# the sorting functions live in plot_summary_empty_checks and read its module
# settings, so hand ours over (and redo the values it derives from them)
for _name in ('sort_by', 'shank_order', 'ap_order', 'depth_order', 'rastermap_file',
              'peak_sort', 'cell_labels', 'label_order', 'label_secondary_sort',
              'response_sort', 'block_by'):
    setattr(ec, _name, globals()[_name])
if plot_align not in ec.ALIGNS:
    raise ValueError(f"plot_align {plot_align!r} is not in panels of plot_summary_empty_checks.py")
if peak_sort['split'] not in ('alternate', 'random', 'all'):
    raise ValueError("peak_sort['split'] must be 'alternate', 'random' or 'all'")
ec.PEAK_CV = peak_sort['split'] != 'all'
ec.SORT_ALIGN = peak_sort['align'] or plot_align
ec.RESPONSE_ALIGN = response_sort['align'] or plot_align
CV_SORT = ec.uses_method('peak') and ec.PEAK_CV    # plot held-out halves
H_SORT = 1 if peak_sort['swap_halves'] else 0      # half that sets the order


''' Step 1: per-session computation (cached) '''
def get_events(count_data, seed_struct):
    '''Onsets / offsets of empty checks and of visits.'''
    check_on, check_off, _ = ec.get_empty_checks(count_data, seed_struct)
    visit_on, visit_off, _ = get_visits_raw(count_data, exclude_feeders=exclude_feeders)
    return {'check': (check_on, check_off), 'visit': (visit_on, visit_off)}


def usable_events(count_data, on, off, n_frames):
    '''In bounds and, if ec.exclude_overlaps, isolated (same rule for both rows).'''
    w0, w1 = ec.trial_windows(on, off)
    use = (w0 >= 0) & (w1 <= n_frames)
    if ec.exclude_overlaps:
        for overlapping in ec.overlap_flags(count_data, on, off).values():
            use &= ~overlapping
    return use


def drift_keep(spike_fr, on, amp_data):
    '''(n_cells, n_events) mask of events each cell keeps after the drift cut.'''
    keep = np.ones((spike_fr.shape[0], on.shape[0]), dtype=bool)
    if (on.shape[0] and ec.subsample_drift and
            (ec.subsample_metric != 'amplitude' or amp_data is not None)):
        keep = np.asarray(select_trials_by_drift(
            spike_fr, on, ec.dt, ec.subsample_metric, ec.subsample_thresh,
            ec.thresh_t_window, amp_data=amp_data, min_spikes=ec.amp_min_spikes), dtype=bool)
    return keep


def compute_session(data_dict, bird, session_id):
    '''Averages (all events and split halves) for both conditions, or None if no cells.'''
    session_dir = f"{ec.root_dir}{bird}/{bird}_{session_id}/"
    data_dir = f"{session_dir}behavior_data/"
    session_data = data_dict[bird][session_id]

    ''' Neural data + cell filters (as in plot_summary_empty_checks) '''
    spike_fr = np.load(f"{data_dir}aligned_spikes.npy")  # cells x video frames
    n_cells_raw, n_frames = spike_fr.shape
    avg_firing_rate = 10 ** session_data['waveform_props'][2]
    if ec.DS['cluster_ids'] == 'ids_file':
        all_ids = np.load(f"{data_dir}aligned_spikes_ids.npy")
    else:
        all_ids = cluster_ids_for_session(data_dict, bird, session_id, ec.root_dir)

    keep_cells, report = filter_cells(data_dict, bird, session_id, n_cells_raw,
                                      **ec.CELL_FILTERS)
    if (ec.CELL_FILTERS['use_stim_filter'] and ec.require_stim_filter
            and 'stim' not in report['applied']):
        print('  stim filter could not be applied, skipping session')
        return None
    filtered = apply_cell_filter(keep_cells, spike_fr=spike_fr,
                                 avg_firing_rate=avg_firing_rate, cluster_id=all_ids)
    spike_fr, cell_ids = filtered['spike_fr'], filtered['cluster_id']
    if spike_fr.shape[0] == 0:
        print('  no cells survived the filters, skipping')
        return None
    trace = (pop_normalize(spike_fr, dt=ec.dt, **ec.pop_norm_kw)
             if ec.norm_method == 'pop_normalize' else spike_fr)

    amp_data = None
    if ec.subsample_drift and ec.subsample_metric == 'amplitude':
        ks_dir = f"{bird}_{session_data['ephys_id']}/{session_data['ks_folder']}/"
        try:
            amp_data = load_spike_amplitudes(session_dir, data_dir, ks_dir,
                                             cell_ids, n_frames, fps=ec.fps)
        except FileNotFoundError as err:
            print(f'  no KS amplitudes ({err.filename}); no drift cut this session')

    ''' Event averages per condition, plus split halves for a cross-validated sort '''
    seed_struct, count_data = load_behavior_data(data_dir)
    out = dict(bird=bird, session=str(session_id), cluster_id=cell_ids.astype(int),
               row_idx=np.flatnonzero(keep_cells), n_cells_raw=n_cells_raw,
               avg_fr=np.asarray(filtered['avg_firing_rate'], dtype=float), cond={})
    for cond, (on, off) in get_events(count_data, seed_struct).items():
        use = usable_events(count_data, on, off, n_frames)
        on, off = on[use], off[use]
        keep = drift_keep(spike_fr, on, amp_data)
        psth, n_used = ec.average_events(trace, on, off, keep)
        d = dict(psth=psth, n_used=n_used, n_events=int(on.shape[0]),
                 n_total=int(use.shape[0]), durations=(off - on) * ec.dt, split=None)
        if ec.PEAK_CV:
            d['split'] = []
            for h in ec.split_events(on, seed_key=f'{bird}_{session_id}'):
                p, nu = ec.average_events(trace, on[h], off[h], keep[:, h])
                d['split'].append(dict(psth=p, n_used=nu, n_events=int(h.shape[0])))
        out['cond'][cond] = d
        print(f'  {cond}: {on.shape[0]} of {use.shape[0]} used, '
              f'{int(np.sum(n_used >= ec.min_events))} cells drawn')
    return out


def load_or_compute_sessions(data_dict, recompute=False):
    params = dict(version=CACHE_VERSION, shared=ec.compute_params(),
                  exclude_feeders=exclude_feeders)
    if not recompute and os.path.isfile(cache_file):
        cached = np.load(cache_file, allow_pickle=True).item()
        if cached.get('params') == params:
            print(f'loaded {len(cached["sessions"])} sessions from {cache_file}')
            return cached['sessions']
        print('cache was built with different settings, recomputing')

    birds = ec.birds_to_plot if ec.birds_to_plot is not None else list(data_dict.keys())
    sessions = []
    for bird in birds:
        if bird in ec.exclude_birds:
            continue
        for session_id in data_dict[bird]['all_sessions']:
            if str(session_id) in [str(s) for s in ec.exclude_sessions.get(bird, [])]:
                continue
            pre = data_dict[bird][session_id]['preprocessed_data']
            if not (('behavior' in pre) & ('ephys' in pre)):
                continue
            print(f'{bird}_{session_id}')
            res = compute_session(data_dict, bird, session_id)
            if res is not None:
                sessions.append(res)
    np.save(cache_file, dict(params=params, sessions=sessions), allow_pickle=True)
    return sessions


''' Step 2: pooling '''
def plotted(s, cond, sort_cond):
    '''
    What the row sorted on sort_cond shows for cond in session s: the
    held-out half of the sort condition under a cross-validated peak sort,
    otherwise every event.
    '''
    d = s['cond'][cond]
    return d['split'][1 - H_SORT] if (CV_SORT and cond == sort_cond) else d


def column_data(sessions, sort_cond):
    '''Pooled plotted averages, usable-event counts and sorting averages for one row.'''
    stack = lambda get: np.concatenate([get(s) for s in sessions], axis=0)
    psth = {c: {a: stack(lambda s: plotted(s, c, sort_cond)['psth'][a]) for a in ec.ALIGNS}
            for c in CONDS}
    n_used = {c: stack(lambda s: plotted(s, c, sort_cond)['n_used']) for c in CONDS}
    psth_sort = ({a: stack(lambda s: s['cond'][sort_cond]['split'][H_SORT]['psth'][a])
                  for a in ec.ALIGNS} if CV_SORT else psth[sort_cond])
    return dict(psth=psth, n_used=n_used, psth_sort=psth_sort)


def pool_cells(sessions, data_dict):
    '''One row per cell (positions, rastermap order, labels), as in the empty-check summary.'''
    cells, _, _ = ec.pool_sessions([dict(s, **s['cond'][CONDS[0]]) for s in sessions],
                                   data_dict)
    return ec.assign_labels(cells.drop(columns=['n_ev', 'n_used']))


''' Step 3: plotting '''
def sort_word(sort_cond):
    '''Short name of a row's sort, for its y label.'''
    within = label_secondary_sort if sort_by == 'labels' else sort_by
    peak = 'phase' if peak_sort['method'] == 'hilbert_phase' else 'peak'
    word = {'peak': f'{COND_NAMES[sort_cond]} {peak}',
            'response': f'{COND_NAMES[sort_cond]} response'}.get(within, within)
    if sort_by != 'labels':
        return word
    group = 'cluster' if ec._wf_labels() else 'label'
    return f'{group}, then {word}' if word else group


def plot_summary(orders, median_dur, title, save_path):
    '''orders: one dict(rows, blocks, psth) per row of the figure (SORT_CONDS).'''
    cm = plt.get_cmap(ec.cmap_raw if ec.norm_method is None else ec.cmap_norm).copy()
    cm.set_bad(ec.nan_color)
    line_color = 'w' if ec.norm_method is None else 'k'
    # one colour scale over every panel
    vals = np.vstack([o['psth'][c][plot_align][o['rows']] for o in orders for c in CONDS])
    vmin, vmax = ec._clim({plot_align: vals}, np.arange(vals.shape[0]))
    t = ec.T_PTS[plot_align]
    x0, x1 = t[0], t[-1] + ec.dt
    ticks = np.arange(np.ceil(x0 / ec.xtick_step), np.floor(x1 / ec.xtick_step) + 1) * ec.xtick_step

    f, ax = plt.subplots(2, 2, figsize=(ec.panel_size[0] * 2, ec.panel_size[1] * 2),
                         sharex=True, gridspec_kw=dict(wspace=0.12, hspace=0.12))
    for r, (sort_cond, o) in enumerate(zip(SORT_CONDS, orders)):
        n = o['rows'].shape[0]
        for col, cond in enumerate(CONDS):
            a = ax[r, col]
            im = a.imshow(o['psth'][cond][plot_align][o['rows']], aspect='auto', cmap=cm,
                          vmin=vmin, vmax=vmax, interpolation='none',
                          extent=(x0, x1, n - 0.5, -0.5))
            a.axvline(0, color=line_color, ls='--', lw=0.8)
            if ec.show_median_duration and np.isfinite(median_dur[cond]):
                med = median_dur[cond] if plot_align == 'onset' else -median_dur[cond]
                if x0 < med < x1:
                    a.axvline(med, color=line_color, ls=':', lw=0.8)
            ec._draw_blocks(a, o['blocks'], draw_labels=(col == 0))
            a.set_xlim(x0, x1)
            a.set_xticks(ticks)
            a.set_xticklabels([f'{v:g}' for v in ticks])
            a.tick_params(labelsize=ec.tick_label)
            if col > 0:
                a.set_yticks([])
        ax[r, 0].set_ylabel(f'cells (sorted by {sort_word(sort_cond)})', fontsize=ec.axis_label)
    for col, cond in enumerate(CONDS):
        ax[0, col].set_title(f'{COND_NAMES[cond]}s', fontsize=ec.axis_label)
        ax[-1, col].set_xlabel(f'time from {plot_align} (s)', fontsize=ec.axis_label)

    top, bot = ax[0, -1].get_position(), ax[-1, -1].get_position()
    cax = f.add_axes([top.x1 + 0.02, bot.y0 + (top.y1 - bot.y0) * 0.35,
                      0.015, (top.y1 - bot.y0) * 0.3])
    cb = f.colorbar(im, cax=cax)
    cticks = [vmin, vmax] if ec.norm_method is None else [vmin, 0, vmax]
    cb.set_ticks(cticks)
    cb.set_ticklabels([f'{v:.3g}' for v in cticks])
    cb.ax.tick_params(labelsize=ec.tick_label)
    cb.set_label('rate (Hz)' if ec.norm_method is None else 'activity (SD)',
                 fontsize=ec.tick_label)

    if ec.show_suptitle:
        f.suptitle(title, fontsize=ec.title_size, y=0.94)
    if ec.show_cluster_bars and sort_by == 'labels' and ec._wf_labels():
        for r, o in enumerate(orders):
            outer = o['blocks']['outer']
            if outer is not None and o['rows'].shape[0]:
                ec.draw_cluster_bars(ax[r, 0], [(outer[a], a, b)
                                                for a, b in ec._runs(list(outer))])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    f.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.close(f)


def sort_text(sort_cond):
    '''Legend text for one row's sort.  Call right after that row is sorted.'''
    # ec's text is written for checks; name this row's sort condition instead
    method = lambda m: ec._method_text(m).replace('after check ', f'after {COND_NAMES[sort_cond]} ')
    if sort_by != 'labels':
        txt = method(sort_by)
    else:
        txt = ('grouped by GMM waveform cluster' if ec._wf_labels() else 'grouped by user label')
        txt += f', then {method(label_secondary_sort)}' if label_secondary_sort else ''
    return f'{txt}; computed on {COND_NAMES[sort_cond]}s'


def write_legend_file(path, title, cells, sessions, orders):
    L = [title, '']
    L.append('Each row is one cell and each column a time bin '
             f'({ec.dt * 1000:.0f} ms) relative to event {plot_align}; dashed line at 0. '
             'Top: empty checks (site interactions with no seed change lasting '
             f'<= {ec.max_check_dur} s, at a site the seed ledger scores as empty). '
             'Bottom: visits (perch landings with no site interaction or eating'
             + (', feeder perches excluded' if exclude_feeders else '') + '). '
             'Top row sorted on empty checks, bottom row on visits; within a '
             'row both panels share one cell order. One colour scale throughout '
             f"({'SD from baseline, pop_normalize' if ec.norm_method else 'Hz'}).")
    if ec.exclude_overlaps:
        L.append('Isolated events only: events whose analysis window overlapped '
                 + ' or '.join(ec._OVERLAP_NAMES[k] + 's' for k in ec.overlap_with)
                 + ' were excluded.')
    for sort_cond, o in zip(SORT_CONDS, orders):
        L.append(f'Sorting, {COND_NAMES[sort_cond]} row: {o["sort_txt"]}.')
    if CV_SORT:
        L.append("Cross-validated: in each row the sort condition's events were split in "
                 'half; one half set the order and that panel shows only the other half. '
                 'The other panel in the row uses all its events.')
    L.append(f'A cell is drawn only with >= {ec.min_events} usable events in '
             + ('both conditions.' if ec.missing == 'exclude'
                else 'either condition (grey = too few).')
             + f' Cells: {ec._filter_text()}.')
    L.append('')
    for sort_cond, o in zip(SORT_CONDS, orders):
        rows = o['rows']
        s_used = np.unique(cells['sess_idx'].to_numpy()[rows])
        L.append(f'{COND_NAMES[sort_cond]} row: {rows.shape[0]} cells, '
                 f'{ec._n(len(s_used), "session")}, '
                 f'{ec._n(cells.loc[rows, "bird"].nunique(), "bird")}.')
        for c in CONDS:
            n_plot = sum(plotted(sessions[s], c, sort_cond)['n_events'] for s in s_used)
            n_total = sum(sessions[s]['cond'][c]['n_total'] for s in s_used)
            L.append(f'  {COND_NAMES[c]}s: {n_plot} plotted of {n_total}.')
    with open(path, 'w') as fh:
        fh.write('\n'.join(L) + '\n')


''' Figure groups '''
def iter_figures(cells, sessions):
    birds = cells['bird'].to_numpy(object)
    sess_idx = cells['sess_idx'].to_numpy()
    for level in ec.plot_levels:
        if level == 'session':
            for s_idx, s in enumerate(sessions):
                if min(s['cond'][c]['n_events'] for c in CONDS) < ec.min_events:
                    print(f'skipping {s["bird"]}_{s["session"]} figure: too few events')
                    continue
                yield (sess_idx == s_idx, f'{ec.DS["label"]} {s["bird"]} {s["session"]}',
                       f'{ec.save_figs_dir}{s["bird"]}/{fig_subdir}', f'{s["session"]}_')
        elif level == 'bird':
            for bird in np.unique(birds):
                yield (birds == bird, f'{ec.DS["label"]} {bird}',
                       f'{ec.save_figs_dir}{bird}/{fig_subdir}', f'{bird}_')
        elif level == 'all':
            yield (np.ones(cells.shape[0], dtype=bool), f'{ec.DS["label"]} all birds',
                   f'{ec.save_figs_dir}{fig_subdir}', 'all_')
        else:
            raise ValueError(f'unknown plot level {level}')


def main(recompute=False):
    data_dict = np.load(ec.data_file, allow_pickle=True).item()
    sessions = load_or_compute_sessions(data_dict, recompute=recompute)
    if not sessions:
        print('no sessions with cells')
        return
    cells = pool_cells(sessions, data_dict)
    data = {sc: column_data(sessions, sc) for sc in SORT_CONDS}

    for member, title, folder, prefix in iter_figures(cells, sessions):
        orders = []
        for sort_cond in SORT_CONDS:
            d = data[sort_cond]
            has = np.stack([d['n_used'][c] >= ec.min_events for c in CONDS])
            shown = member & (has.all(axis=0) if ec.missing == 'exclude' else has.any(axis=0))
            if not np.any(shown):
                break
            ec._RUNTIME.clear()        # e.g. the Hilbert reference time, per sort condition
            ctx = dict(cells=cells, psth=d['psth'][sort_cond], psth_sort=d['psth_sort'])
            rows, blocks = ec.order_cells(np.flatnonzero(shown), ctx)
            orders.append(dict(rows=rows, blocks=blocks, psth=d['psth'],
                             sort_txt=sort_text(sort_cond)))
        if len(orders) < len(SORT_CONDS):
            print(f'{title}: no cells with >= {ec.min_events} usable events')
            continue

        s_used = np.unique(cells['sess_idx'].to_numpy()[np.concatenate([o['rows'] for o in orders])])
        durs = {c: np.concatenate([sessions[s]['cond'][c]['durations'] for s in s_used])
                for c in CONDS}
        median_dur = {c: np.median(v) if v.size else np.nan for c, v in durs.items()}

        fname = (f'{prefix}empty_checks_visits_{plot_align}_sort-{ec._sort_tag()}_'
                 f'norm-{ec.norm_method or "raw"}')
        plot_summary(orders, median_dur, title, folder + fname + '.png')
        if ec.write_legend:
            write_legend_file(folder + fname + '_legend.txt', title, cells, sessions, orders)


if __name__ == '__main__':
    main(recompute=False)

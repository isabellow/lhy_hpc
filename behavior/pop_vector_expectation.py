import warnings
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

'''
Time-resolved population vector correlations between two event conditions,
a fine-time-bin version of the Chettih, Mackevicius et al. 2024 pair analysis.

All times are relative to event ONSET (count_data newSite, beak touches the
site flap). The value plotted at time t uses the population vector averaged
over the trailing window [t - bin_width, t), so t = 0 uses only activity from
before onset.

Per session:
  1. SELECT events: an equal number of A and B events, matched 1:1 in time
     (each A event paired with a B event within time_match_window,
     as time_match='paired' in aggregate_check_psth). Unmatched events are dropped.
  2. TRUNCATE (truncate_overlaps): as in the _refined event windows, each
     event keeps only the span between the end of the last OTHER site
     interaction (or eating bout, see overlap_with) before its onset and the
     start of the next one after it, shrunk by overlap_pad on each side.
     A time bin is unusable for that event if its window leaves the span.
     Intervals are inclusive of their end frame and the event's own
     interaction is ignored, as overlap_flags in plot_summary_empty_checks.
  3. VECTORS: one population vector per event per time bin (single events,
     never averaged across events).
     subtract_mean=True subtracts the mean vector over all usable selected
     events in that bin, removing the shared sequence; False uses the raw
     vectors, as in pop_vector_correlations_raw.
  4. PAIRS: correlate every pair of selected events in each bin. A pair counts
     in a bin only if both events are usable in that bin, and it passes
     max_pair_dt / different_sites_only / same_feeder_block. These rules apply
     to within-A, within-B and A-B pairs alike.
  5. index = mean(within-A, within-B) - mean(A-B), per bin.

Errors: bootstrap over sessions. Null: shuffle A/B labels within each session.
Usable bins, pairs and correlations do not depend on the labels, so the
shuffle only re-indexes the correlation matrices.
'''

''' Analysis params '''
fps = 50 # Hz
dt = 1/fps
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=0.1, cell_type='all')
pop_norm_kw = dict(std_reg=0.6, baseline_window=30) # 30 min running baseline
max_check_dur = 1.5 # seconds

# condition A vs B, each (event_key for get_event_times, expectation status code)
# status codes as in format_behavior_data: SITE_EMPTY 0, SITE_BAITED 1, SITE_CACHED 2
COMPARISONS = {
    'check_cached_vs_empty':           (('check', 2), ('check', 0)),
    'retrieve_cached_vs_baited':       (('retrieval', 2), ('retrieval', 1)),
    'retrieve_baited_vs_check_empty':  (('retrieval', 1), ('check', 0)),   # same expectation (empty)
    'retrieve_cached_vs_check_cached': (('retrieval', 2), ('check', 2)),   # same expectation (seed)
}
COND_NAMES = {'check_cached_vs_empty': ['cached check', 'empty check'],
              'retrieve_cached_vs_baited': ['cached retrieval', 'baited retrieval'],
              'retrieve_baited_vs_check_empty': ['baited retrieval', 'empty check'],
              'retrieve_cached_vs_check_cached': ['cached retrieval', 'cached check']}
# colors (A, B) per comparison; the A-B curve is dark grey and the shuffle light grey
CHECK_CACHED, CHECK_EMPTY = 'xkcd:deep green', 'xkcd:apple green'
RET_CACHED, RET_BAITED = 'xkcd:purple', 'xkcd:lavender'
COND_COLORS = {'check_cached_vs_empty': [CHECK_CACHED, CHECK_EMPTY],
               'retrieve_cached_vs_baited': [RET_CACHED, RET_BAITED],
               'retrieve_baited_vs_check_empty': [RET_BAITED, CHECK_EMPTY],
               'retrieve_cached_vs_check_cached': [RET_CACHED, CHECK_CACHED]}
comparison = 'check_cached_vs_empty'

# population vectors
subtract_mean = False           # True: subtract the mean vector over usable events in each bin
distance_metric = 'correlation' # 'correlation' (centered across cells) | 'cosine' (uncentered)

# time bins: trailing windows of bin_width ending at each time point
bin_width = 0.1             # seconds
t_first, t_last = -0.9, 1.0 # seconds from onset; window ends

# overlap with other events (step 2)
truncate_overlaps = True
overlap_with = ('site',)    # any of 'site', 'eating' (as in plot_summary_empty_checks)
overlap_pad = 0.2           # s; also cut this long after a previous interaction ends and
                            # before the next one starts, since the activity it drives
                            # outlasts the interaction itself

# event selection (step 1) and pair eligibility (step 4)
time_match_window = 120     # s; max onset gap between the A and B event of a matched pair
max_pair_dt = None           # s; only correlate events this close in time (None = no limit)
different_sites_only = False # drop every pair of events at the same site (within and between)
same_feeder_block = True    # only correlate events in the same feeder-open/closed block
min_events = 3              # matched pairs per session
min_pairs = 3               # eligible pairs of each type, per session and time bin (else nan)

n_boot = 1000
n_shuffle = 500
rng = np.random.default_rng(354512)

''' Fig params '''
title_size = 12
axis_label = 12
tick_label = 9

''' Time axis '''
w_fr = int(round(bin_width / dt))
end_fr = np.arange(int(round(t_first / dt)), int(round(t_last / dt)) + 1)
time_points = end_fr * dt


def pair_by_time(a_on, b_on, window_s):
    '''1:1 A-B pairs within window_s (same rule as time_match='paired').'''
    dist = np.abs(a_on[:, None] - b_on[None, :]) * dt
    cost = np.where(dist <= window_s, dist, dist.size * window_s + 1)
    a_idx, b_idx = linear_sum_assignment(cost)
    ok = dist[a_idx, b_idx] <= window_s
    return a_idx[ok], b_idx[ok]


def usable_bins(on, off, other_on, other_off):
    '''
    (n_t, n_events) True where the event's trailing window [t - bin_width, t)
    lies at least overlap_pad after the end of the last other interaction that
    started before the onset, and at least overlap_pad before the start of the
    next other interaction after the onset.
    Like the _refined event windows, everything beyond an intervening
    interaction is cut, not only the frames it covers. Other intervals are
    inclusive of their end frame; the event's own interaction (same onset and
    offset) is ignored.
    '''
    w_start = on[:, None] + end_fr[None, :] - w_fr # (n_events, n_t)
    w_end = on[:, None] + end_fr[None, :]          # exclusive
    pad_fr = int(round(overlap_pad / dt))
    usable = np.ones(w_start.shape, dtype=bool)
    for i in range(on.shape[0]):
        other = ~((other_on == on[i]) & (other_off == off[i]))
        before = other & (other_on < on[i])
        after = other & (other_on >= on[i])
        lo = np.max(other_off[before]) + 1 + pad_fr if np.any(before) else -np.inf # first clean frame
        hi = np.min(other_on[after]) - pad_fr if np.any(after) else np.inf         # first contaminated frame
        usable[i] = (w_start[i] >= lo) & (w_end[i] <= hi)
    return usable.T


def trailing_vectors(norm_fr, onsets):
    '''Mean activity in [t - bin_width, t) for every event and time point: (n_t, n_events, n_cells)'''
    cs = np.concatenate([np.zeros((norm_fr.shape[0], 1)), np.cumsum(norm_fr, axis=1)], axis=1)
    e = onsets[:, None] + end_fr[None, :]
    return np.transpose((cs[:, e] - cs[:, e - w_fr]) / w_fr, (2, 1, 0))


def corr_matrices(X, usable):
    '''Similarity between all events, per time point: (n_t, n_events, n_events).
    Same as 1 - pdist(X[t], distance_metric) in every bin, vectorized.
    Entries involving an unusable event-bin are not meaningful; mask them with usable.'''
    if subtract_mean:
        u = usable[:, :, None]
        X = X - np.sum(X * u, axis=1, keepdims=True) / np.maximum(np.sum(u, axis=1, keepdims=True), 1)
    if distance_metric == 'correlation':
        X = X - X.mean(axis=2, keepdims=True) # center across cells, as for Pearson
    with np.errstate(invalid='ignore', divide='ignore'):
        Z = X / np.sqrt(np.sum(X**2, axis=2, keepdims=True))
    return Z @ np.transpose(Z, (0, 2, 1))


def pair_stats(C, is_a, pair_ok):
    '''
    Mean within-A, within-B and A-B similarity per time point (nan where a bin
    has fewer than min_pairs pairs of that type), and pair counts per bin.
    pair_ok : (n_t, n_events, n_events) pairs allowed in each bin
    '''
    n = is_a.shape[0]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    types = [upper & is_a[:, None] & is_a[None, :],
             upper & ~is_a[:, None] & ~is_a[None, :],
             is_a[:, None] & ~is_a[None, :]]
    Cz = np.where(pair_ok, C, 0)
    means, counts = [], []
    for m in types:
        M = pair_ok & m[None]
        n = M.sum(axis=(1, 2))
        with np.errstate(invalid='ignore', divide='ignore'):
            means.append(np.where(n >= min_pairs, (Cz * M).sum(axis=(1, 2)) / n, np.nan))
        counts.append(n)
    return means, counts


def analyze_session(norm_fr, ev_a, ev_b, other_ints=None, feeder_periods=None, verbose=True):
    '''
    norm_fr : (n_cells, n_frames) pop_normalized activity
    ev_a, ev_b : (onsets, offsets, site_idx) of each condition's events
    other_ints : (onsets, offsets) of every interaction that counts as an
        overlap (site interactions, optionally eating bouts), or None
    feeder_periods : (open_times, close_times) from get_feeder_periods, or None
    Returns a dict of per-time-point results, or None if the session is too thin.
    '''
    n_frames = norm_fr.shape[1]
    def in_bounds(ev):
        on = np.asarray(ev[0]).astype(int)
        keep = (on + end_fr[0] - w_fr >= 0) & (on + end_fr[-1] <= n_frames)
        return [np.asarray(x).astype(int)[keep] for x in ev]
    (on_a, off_a, site_a), (on_b, off_b, site_b) = in_bounds(ev_a), in_bounds(ev_b)
    if (on_a.shape[0] == 0) | (on_b.shape[0] == 0):
        if verbose: print('  no events in one condition, skipping')
        return None

    # 1. select time-matched events
    ia, ib = pair_by_time(on_a, on_b, time_match_window)
    if verbose: print(f'  {on_a.shape[0]} A, {on_b.shape[0]} B -> {ia.shape[0]} time-matched pairs')
    if ia.shape[0] < min_events:
        if verbose: print('  too few events, skipping')
        return None
    on = np.concatenate([on_a[ia], on_b[ib]])
    off = np.concatenate([off_a[ia], off_b[ib]])
    site = np.concatenate([site_a[ia], site_b[ib]])
    is_a = np.arange(on.shape[0]) < ia.shape[0]

    # 2. time bins overlapping another interaction, per event
    if truncate_overlaps and other_ints is not None:
        usable = usable_bins(on, off, *[np.asarray(x).astype(int) for x in other_ints])
    else:
        usable = np.ones((time_points.shape[0], on.shape[0]), dtype=bool)
    if verbose:
        trunc = ~np.all(usable, axis=0)
        print(f'  {np.sum(trunc)}/{on.shape[0]} events truncated; '
              f'{100*np.mean(usable[end_fr == 0]):.0f}% usable at onset')

    # 4. which pairs of events may be correlated (same rules for every pair type)
    pair_ok = ~np.eye(on.shape[0], dtype=bool)
    if max_pair_dt is not None:
        pair_ok &= np.abs(on[:, None] - on[None, :]) * dt <= max_pair_dt
    if different_sites_only:
        pair_ok &= site[:, None] != site[None, :]
    if feeder_periods is not None:
        from format_behavior_data import classify_feeder_ints
        block = classify_feeder_ints(on, off, *feeder_periods, frame_rate=fps)
        pair_ok &= (block[:, None] == block[None, :]) & (block[:, None] != 0.5)

    # 3 + 5. vectors, similarities, real and label-shuffled
    C = corr_matrices(trailing_vectors(norm_fr, on), usable)
    pair_ok = pair_ok[None] & usable[:, :, None] & usable[:, None, :] & np.isfinite(C)
    (w_a, w_b, btw), n_pairs = pair_stats(C, is_a, pair_ok)
    index = (w_a + w_b) / 2 - btw
    if verbose: print(f'  pairs at onset: {[int(n[end_fr == 0][0]) for n in n_pairs]} (within-A, within-B, A-B)')
    if np.all(np.isnan(index)):
        if verbose: print('  too few eligible pairs in every bin, skipping')
        return None
    null = np.zeros((n_shuffle, time_points.shape[0]))
    for k in range(n_shuffle):
        (s_a, s_b, s_ab), _ = pair_stats(C, rng.permutation(is_a), pair_ok)
        null[k] = (s_a + s_b) / 2 - s_ab
    return dict(within_a=w_a, within_b=w_b, between=btw, index=index, null=null,
                n_usable_a=usable[:, is_a].sum(axis=1), n_usable_b=usable[:, ~is_a].sum(axis=1),
                n_events=int(on.shape[0]), n_cells=int(norm_fr.shape[0]))


def plot_results(sessions, cond_names, cond_colors, save_path=None):
    '''sessions : list of analyze_session outputs. Mean +/- session-bootstrap SEM.
    cond_colors : (A color, B color), e.g. COND_COLORS[comparison]'''
    warnings.filterwarnings('ignore', message='Mean of empty slice')     # bins with too few pairs
    warnings.filterwarnings('ignore', message='Degrees of freedom <= 0')
    warnings.filterwarnings('ignore', message='All-NaN slice')
    keys = ['within_a', 'within_b', 'between', 'index', 'null', 'n_usable_a', 'n_usable_b']
    res = {k: np.asarray([s[k] for s in sessions]) for k in keys}
    n_sessions = len(sessions)
    draws = rng.integers(0, n_sessions, size=(n_boot, n_sessions))
    def boot_sem(x):
        with np.errstate(invalid='ignore'):
            return np.nanstd(np.nanmean(x[draws], axis=1), axis=0, ddof=1)
    with np.errstate(invalid='ignore'):
        null_lo, null_hi = np.nanpercentile(np.nanmean(res['null'], axis=0), [2.5, 97.5], axis=0)
    colors = list(cond_colors) + ['xkcd:dark grey']
    # legends outside the axes, top-aligned to the right of each panel
    legend_kw = dict(frameon=False, fontsize=tick_label, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

    f, axs = plt.subplots(3, 1, figsize=(4, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 1]))
    ax = axs[0]
    for key, color, label in zip(['within_a', 'within_b', 'between'], colors,
                                 [f'{cond_names[0]} vs. same', f'{cond_names[1]} vs. same',
                                  f'{cond_names[0]} vs. {cond_names[1]}']):
        avg, sem = np.nanmean(res[key], axis=0), boot_sem(res[key])
        ax.plot(time_points, avg, color=color, lw=1, label=label)
        ax.fill_between(time_points, avg - sem, avg + sem, color=color, lw=0, alpha=0.4)
    ax.set_ylabel('correlation' if distance_metric == 'correlation' else 'cosine similarity', size=axis_label)
    ax.legend(**legend_kw)
    ax.set_title(f"{n_sessions} sessions, {sum(s['n_cells'] for s in sessions)} cells, "
                 f"{sum(s['n_events'] for s in sessions)} events\n"
                 f"{'mean-subtracted' if subtract_mean else 'raw'} vectors"
                 f"{f', overlaps truncated (pad {overlap_pad:g} s)' if truncate_overlaps else ''}",
                 fontsize=title_size)

    ax = axs[1]
    avg, sem = np.nanmean(res['index'], axis=0), boot_sem(res['index'])
    ax.fill_between(time_points, null_lo, null_hi, color='xkcd:light grey', lw=0, label='label shuffle (95%)')
    ax.plot(time_points, avg, color='k', lw=1)
    ax.fill_between(time_points, avg - sem, avg + sem, color='k', lw=0, alpha=0.3)
    ax.axhline(0, color='xkcd:gray', lw=0.5)
    ax.set_ylabel('within - between', size=axis_label)
    ax.legend(**legend_kw)

    # how many events contribute to each time bin, after truncation
    ax = axs[2]
    for key, color, ls, name in zip(['n_usable_a', 'n_usable_b'], colors[:2], ['-', '--'], cond_names):
        ax.plot(time_points, res[key].sum(axis=0), color=color, lw=1, linestyle=ls, label=name)
    ax.set_ylim(bottom=0)
    ax.legend(**legend_kw)
    ax.set_ylabel('events used', size=axis_label)
    ax.set_xlabel(f'time from event onset (s)\n(end of {bin_width*1000:g} ms window)', size=axis_label)

    for a in axs:
        a.axvline(0, color='xkcd:gray', linestyle='dashed', lw=0.5) # event onset
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
        a.tick_params(labelsize=tick_label)
    axs[-1].set_xlim(time_points[0], time_points[-1])
    axs[-1].xaxis.set_major_locator(MultipleLocator(0.5))
    f.align_ylabels(axs)
    if save_path is not None:
        f.savefig(save_path, dpi=600, bbox_inches='tight')
    return f


def main():
    import sys
    sys.path.append("..//utils/")
    sys.path.append("..//stim/")
    sys.path.append("..//neural/")
    from format_waveform_data import pop_normalize
    from cell_filters import filter_cells, apply_cell_filter
    from format_behavior_data import (load_behavior_data, get_event_times, get_feeder_periods,
                                      get_eating_bouts)

    root_dir = "Z:/Isabel/data/lhy_implants/"
    save_figs_dir = f"../figures/basic_neural_analysis/"
    data_file = f"{root_dir}good_session_data.npy"
    session_info_file = f"{root_dir}good_sessions.xlsx"
    data_dict = np.load(data_file, allow_pickle=True).item()
    exclude_birds = ['LMN86']

    (key_a, status_a), (key_b, status_b) = COMPARISONS[comparison]
    sessions = []
    for bird in data_dict.keys():
        if bird in exclude_birds:
            continue
        for session_id in data_dict[bird]['all_sessions']:
            preprocessed_data = data_dict[bird][session_id]['preprocessed_data']
            if not (('behavior' in preprocessed_data) & ('ephys' in preprocessed_data)):
                continue
            print(f'{comparison}: {bird}_{session_id}')
            data_dir = f"{root_dir}{bird}/{bird}_{session_id}/behavior_data/"

            # neural data
            spike_fr = np.load(f"{data_dir}aligned_spikes.npy")
            keep_cells, _ = filter_cells(data_dict, bird, session_id, spike_fr.shape[0], **CELL_FILTERS)
            spike_fr = apply_cell_filter(keep_cells, spike_fr=spike_fr)['spike_fr']
            if spike_fr.shape[0] < 2:
                print('  too few cells, skipping')
                continue
            norm_fr = pop_normalize(spike_fr, dt=dt, **pop_norm_kw)

            # events of each condition
            seed_struct, count_data = load_behavior_data(data_dir)
            ev = {k: get_event_times(count_data, seed_struct, k, max_check_dur=max_check_dur, dt=dt)
                  for k in {key_a, key_b}}
            pick = lambda k, s: [x[ev[k][3] == s] for x in ev[k][:3]] # onsets, offsets, sites

            # every interaction that counts as an overlap
            other_on, other_off = [], []
            if 'site' in overlap_with:
                other_on.append(np.asarray(count_data['newSite']))
                other_off.append(np.asarray(count_data['endSite']))
            if 'eating' in overlap_with:
                e_on, e_off = get_eating_bouts(count_data)
                other_on.append(e_on)
                other_off.append(e_off)
            other_ints = (np.concatenate(other_on), np.concatenate(other_off)) if other_on else None

            feeder_periods = None
            if same_feeder_block:
                try:
                    feeder_periods = get_feeder_periods(session_info_file, bird, session_id)
                except Exception as err:
                    print(f'  no feeder periods ({err!r}); not matching feeder block')

            out = analyze_session(norm_fr, pick(key_a, status_a), pick(key_b, status_b),
                                  other_ints=other_ints, feeder_periods=feeder_periods)
            if out is not None:
                sessions.append(out)

    tag = f"{comparison}_{'meansub' if subtract_mean else 'raw'}{'_trunc' if truncate_overlaps else ''}"
    plot_results(sessions, COND_NAMES[comparison], COND_COLORS[comparison],
                 save_path=f'{save_figs_dir}pop_vector_expectation_{tag}.png')
    plt.show()


if __name__ == '__main__':
    main()

import warnings
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import distance
import matplotlib.pyplot as plt

'''
Population vector correlations between two event conditions, one vector per
event, as in pop_vector_correlations_raw / Chettih, Mackevicius et al. 2024
(Fig. 5B, D, F), with session bootstrapping.

Each event's population vector is its pop_normalized activity averaged over
`window` (seconds relative to event ONSET, count_data newSite). Try windows
before onset (expectation) and after ~100 ms (outcome / prediction error).

Per session:
  1. events of each condition (get_event_times + expectation status)
  2. TRUNCATE (truncate_overlaps): as in the _refined event windows, each event
     keeps only the span between the end of the last OTHER site interaction
     (or eating bout, see overlap_with) before its onset and the start of the
     next one after it, shrunk by overlap_pad on each side. The vector is the
     mean over the part of `window` inside that span; events keeping less
     than min_usable_frac of the window are dropped.
  3. SELECT: an equal number of A and B events, matched 1:1 in time within
     time_match_window (as time_match='paired' in aggregate_check_psth);
     None = keep all events.
  4. subtract_mean=True subtracts the mean vector over the selected events
     (balanced when matched); False uses the raw vectors.
  5. correlate every pair of selected events (within-A, within-B, A-B), and
     record their physical distance and time separation. With matching, each
     A event and its matched B partner are not compared (exclude_matched_partners):
     partners are always close in time, which would inflate A-B correlations.

Across sessions, pairs are pooled within each distance / time bin, as in
pop_vector_correlations_raw. SEMs come from resampling sessions
(dist_binned_mean_sem_boot); within - between is bootstrapped with the same
session draws for all three pair types. Null: within each session, swap the
A/B labels within randomly chosen matched pairs (or permute all labels if
there is no matching), so shuffled data keep the matched design.
'''

''' Analysis params '''
fps = 50 # Hz
dt = 1/fps
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=0.1, cell_type='all')
pop_norm_kw = dict(std_reg=1e-2, baseline_window=30) # 30 min running baseline
max_check_dur = 1.5 # seconds

# population vector window, seconds relative to onset: [start, end)
window = (0.1, 0.4)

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
subtract_mean = False           # True: subtract the mean vector over the selected events
distance_metric = 'correlation' # 'correlation' (centered across cells) | 'cosine' (uncentered)

# overlap with other events
truncate_overlaps = True
overlap_with = ('site',)    # any of 'site', 'eating' (as in plot_summary_empty_checks)
overlap_pad = 0.5           # s; also cut this long after a previous interaction ends and
                            # before the next one starts
min_usable_frac = 0.5       # drop events keeping less than this fraction of the window

# event selection and pair eligibility
time_match_window = 120     # s; 1:1 A-B matching within this gap (None = no matching)
exclude_matched_partners = False # don't correlate an event with its own matched partner
same_feeder_block = True    # only correlate events in the same feeder-open/closed block
distance_max_dt = None      # min; distance panel only uses pairs this close in time (None = all)
time_different_sites = False # time panel drops same-site pairs (they are bin 0 of the distance panel)
min_events = 3              # selected events per condition, per session
min_pairs = 3               # pairs of each type (any bin) per session

# bins, as in pop_vector_correlations_raw (distances in normalized arena units)
convert_norm_to_cm = 13 * 2.54
perch_dist_bins = np.asarray([0, 0.01, 0.25, 0.45, 0.62, 0.76, 0.92, 1.12, 1.29, np.inf])
perch_dist_centers = (perch_dist_bins[:-1] + perch_dist_bins[1:]) / 2
perch_dist_centers[-1] = 1.5
perch_dist_centers_cm = perch_dist_centers * convert_norm_to_cm
time_bins = np.asarray([0, 1, 2.5, 5, 10, 15, 20, 30, 45]) # min between onsets
time_centers = (time_bins[:-1] + time_bins[1:]) / 2

n_boot = 1000
n_shuffle = 500
min_sessions = 3            # bins with fewer contributing sessions get SEM = nan
seed = 354512
rng = np.random.default_rng(seed)

''' Fig params '''
title_size = 12
axis_label = 12
tick_label = 9

w_start_fr, w_end_fr = int(round(window[0] / dt)), int(round(window[1] / dt))


def get_perch_loc(arena_dir, arena_items_file):
    '''XY centroid of each cache site (0-indexed), as in collect_population_vectors.'''
    from scipy.io import loadmat
    arena_data = loadmat(f'{arena_dir}{arena_items_file}', squeeze_me=True)
    n_sites = arena_data["perch_w_site"].shape[0]
    perch_loc = np.zeros((n_sites, 2))
    for site in range(n_sites):
        perch_loc[site] = arena_data["perch_w_site"][site]['Centroid']
    return perch_loc


def pair_by_time(a_on, b_on, window_s):
    '''1:1 A-B pairs within window_s (same rule as time_match='paired').'''
    dist = np.abs(a_on[:, None] - b_on[None, :]) * dt
    cost = np.where(dist <= window_s, dist, dist.size * window_s + 1)
    a_idx, b_idx = linear_sum_assignment(cost)
    ok = dist[a_idx, b_idx] <= window_s
    return a_idx[ok], b_idx[ok]


def usable_span(on, off, other_on, other_off, n_frames):
    '''
    [lo, hi) frames each event may use: at least overlap_pad after the end of
    the last other interaction that started before its onset, and at least
    overlap_pad before the next one after it. Other intervals are inclusive of
    their end frame; the event's own interaction (same onset and offset) is ignored.
    '''
    pad_fr = int(round(overlap_pad / dt))
    lo, hi = np.zeros(on.shape[0], dtype=int), np.full(on.shape[0], n_frames)
    if other_on is None:
        return lo, hi
    for i in range(on.shape[0]):
        other = ~((other_on == on[i]) & (other_off == off[i]))
        before = other & (other_on < on[i])
        after = other & (other_on >= on[i])
        if np.any(before):
            lo[i] = max(lo[i], np.max(other_off[before]) + 1 + pad_fr)
        if np.any(after):
            hi[i] = min(hi[i], np.min(other_on[after]) - pad_fr)
    return lo, hi


def event_vectors(norm_fr, on, lo, hi):
    '''Mean activity over the usable part of the window: (n_events, n_cells), and the usable fraction.'''
    cs = np.concatenate([np.zeros((norm_fr.shape[0], 1)), np.cumsum(norm_fr, axis=1)], axis=1)
    s = np.maximum(on + w_start_fr, lo)
    e = np.minimum(on + w_end_fr, hi)
    n = e - s
    frac = np.clip(n, 0, None) / (w_end_fr - w_start_fr)
    X = np.full((on.shape[0], norm_fr.shape[0]), np.nan)
    ok = n > 0
    X[ok] = ((cs[:, e[ok]] - cs[:, s[ok]]) / n[ok]).T
    return X, frac


def pair_types(is_a, i, j):
    '''0 = within-A, 1 = within-B, 2 = A-B, for pairs (i, j).'''
    return np.where(is_a[i] & is_a[j], 0, np.where(~is_a[i] & ~is_a[j], 1, 2))


def session_pairs(norm_fr, ev_a, ev_b, perch_loc, other_ints=None, feeder_periods=None, verbose=True):
    '''
    norm_fr : (n_cells, n_frames) pop_normalized activity
    ev_a, ev_b : (onsets, offsets, 0-indexed sites) of each condition's events
    other_ints : (onsets, offsets) of every interaction that counts as an overlap, or None
    feeder_periods : (open_times, close_times) from get_feeder_periods, or None
    Returns one entry per pair of selected events (i < j), or None if the session is too thin.
    '''
    n_frames = norm_fr.shape[1]
    other = [np.asarray(x).astype(int) for x in other_ints] if (truncate_overlaps and other_ints is not None) else [None, None]

    # 1-2. usable events of each condition and their vectors
    kept = []
    for ev in (ev_a, ev_b):
        on, off, site = [np.asarray(x).astype(int) for x in ev]
        lo, hi = usable_span(on, off, *other, n_frames)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, n_frames)
        X, frac = event_vectors(norm_fr, on, lo, hi)
        keep = frac >= min_usable_frac
        kept.append((on[keep], off[keep], site[keep], X[keep]))
    (on_a, off_a, site_a, X_a), (on_b, off_b, site_b, X_b) = kept
    if verbose:
        print(f'  usable: {on_a.shape[0]}/{len(ev_a[0])} A, {on_b.shape[0]}/{len(ev_b[0])} B')

    # 3. time matching
    if time_match_window is not None:
        if (on_a.shape[0] == 0) | (on_b.shape[0] == 0):
            ia, ib = np.zeros(0, int), np.zeros(0, int)
        else:
            ia, ib = pair_by_time(on_a, on_b, time_match_window)
    else:
        ia, ib = np.arange(on_a.shape[0]), np.arange(on_b.shape[0])
    if verbose: print(f'  selected: {ia.shape[0]} A, {ib.shape[0]} B')
    if min(ia.shape[0], ib.shape[0]) < min_events:
        if verbose: print('  too few events, skipping')
        return None
    on = np.concatenate([on_a[ia], on_b[ib]])
    off = np.concatenate([off_a[ia], off_b[ib]])
    site = np.concatenate([site_a[ia], site_b[ib]])
    X = np.concatenate([X_a[ia], X_b[ib]])
    is_a = np.arange(on.shape[0]) < ia.shape[0]

    # 4-5. vectors and every pair of events
    if subtract_mean:
        X = X - X.mean(axis=0, keepdims=True)
    i, j = np.triu_indices(on.shape[0], k=1)
    corr = (1 - distance.pdist(X, distance_metric))
    dist = np.linalg.norm(perch_loc[site[i]] - perch_loc[site[j]], axis=1) # normalized arena units
    dt_min = np.abs(on[i] - on[j]) * dt / 60
    ok = np.isfinite(corr)
    n_matched = ia.shape[0] if time_match_window is not None else None # A k is matched to B k + n_matched
    if (n_matched is not None) and exclude_matched_partners:
        ok &= ~((j - i == n_matched) & (i < n_matched))
    if feeder_periods is not None:
        from format_behavior_data import classify_feeder_ints
        block = classify_feeder_ints(on, off, *feeder_periods, frame_rate=fps)
        ok &= (block[i] == block[j]) & (block[i] != 0.5)
    ok_dist = ok & ((dt_min <= distance_max_dt) if distance_max_dt is not None else True)
    ok_time = ok & ((site[i] != site[j]) if time_different_sites else True)

    n_per_type = np.bincount(pair_types(is_a, i, j)[ok], minlength=3)
    if verbose: print(f'  pairs: {n_per_type[0]} within-A, {n_per_type[1]} within-B, {n_per_type[2]} A-B')
    if n_per_type.min() < min_pairs:
        if verbose: print('  too few pairs, skipping')
        return None
    return dict(corr=corr, dist=dist, dt_min=dt_min, i=i, j=j, is_a=is_a, n_matched=n_matched,
                ok_dist=ok_dist, ok_time=ok_time,
                n_events=int(on.shape[0]), n_cells=int(norm_fr.shape[0]))


def binned_sums(sessions, x_key, ok_key, edges, labels):
    '''Per-session sum and count of correlations in each bin, per pair type: (n_sessions, 3, n_bins) each.'''
    n_bins = edges.shape[0] - 1
    sums, counts = np.zeros((len(sessions), 3, n_bins)), np.zeros((len(sessions), 3, n_bins))
    for s, (p, is_a) in enumerate(zip(sessions, labels)):
        b = np.digitize(p[x_key], edges) - 1
        ok = p[ok_key] & (b >= 0) & (b < n_bins)
        flat = pair_types(is_a, p['i'], p['j'])[ok] * n_bins + b[ok]
        sums[s] = np.bincount(flat, weights=p['corr'][ok], minlength=3 * n_bins).reshape(3, n_bins)
        counts[s] = np.bincount(flat, minlength=3 * n_bins).reshape(3, n_bins)
    return sums, counts


def shuffle_labels(p):
    '''Swap A/B within random matched pairs; permute all labels if unmatched.'''
    m = p['n_matched']
    if m is None:
        return rng.permutation(p['is_a'])
    flip = rng.random(m) < 0.5
    return np.concatenate([~flip, flip])


def pooled_index(sums, counts):
    '''within - between from pooled sums: (..., n_bins)'''
    with np.errstate(invalid='ignore', divide='ignore'):
        m = sums.sum(axis=-3) / counts.sum(axis=-3)
    return (m[..., 0, :] + m[..., 1, :]) / 2 - m[..., 2, :]


def summarize(sessions, x_key, ok_key, edges):
    '''Means, session-bootstrap SEMs, within - between and its shuffle null, per bin.'''
    from format_behavior_data import dist_binned_mean_sem_boot
    out = {}
    session_ids = np.arange(len(sessions))
    for t, name in enumerate(['within_a', 'within_b', 'between']):
        c, x, sid = [], [], []
        for s, p in enumerate(sessions):
            m = p[ok_key] & (pair_types(p['is_a'], p['i'], p['j']) == t)
            c.append(p['corr'][m]); x.append(p[x_key][m]); sid.append(np.full(m.sum(), s))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning) # undersupported bins come back as nan
            out[name] = dist_binned_mean_sem_boot(np.concatenate(c), np.concatenate(x), np.concatenate(sid),
                                                  edges, n_boot=n_boot, seed=seed, min_sessions=min_sessions)

    # within - between, with the same session draws for every pair type
    sums, counts = binned_sums(sessions, x_key, ok_key, edges, [p['is_a'] for p in sessions])
    draws = np.random.default_rng(seed).integers(0, len(sessions), size=(n_boot, len(sessions)))
    boot = pooled_index(sums[draws], counts[draws])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sem = np.nanstd(boot, axis=0, ddof=1)
    n_sess = np.min((counts > 0).sum(axis=0), axis=0) # sessions contributing to all three types
    sem[n_sess < min_sessions] = np.nan
    out['index'] = (pooled_index(sums, counts), sem)

    # label-shuffle null
    null = np.zeros((n_shuffle, edges.shape[0] - 1))
    for k in range(n_shuffle):
        s_sums, s_counts = binned_sums(sessions, x_key, ok_key, edges,
                                       [shuffle_labels(p) for p in sessions])
        null[k] = pooled_index(s_sums, s_counts)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out['null'] = np.nanpercentile(null, [2.5, 97.5], axis=0)
    return out


def plot_results(sessions, cond_names, cond_colors, save_path=None):
    panels = [('dist', 'ok_dist', perch_dist_bins, perch_dist_centers_cm, 'distance (cm)'),
              ('dt_min', 'ok_time', time_bins, time_centers, 'time between events (min)')]
    colors = list(cond_colors) + ['xkcd:dark grey']
    labels = [f'{cond_names[0]} vs. same', f'{cond_names[1]} vs. same', f'{cond_names[0]} vs. {cond_names[1]}']
    legend_kw = dict(frameon=False, fontsize=tick_label, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

    f, axs = plt.subplots(2, 2, figsize=(7.5, 5.5), sharey='row', sharex='col')
    for col, (x_key, ok_key, edges, centers, xlabel) in enumerate(panels):
        res = summarize(sessions, x_key, ok_key, edges)
        ax = axs[0, col]
        for name, color, label in zip(['within_a', 'within_b', 'between'], colors, labels):
            avg, sem = res[name]
            ax.plot(centers, avg, color=color, lw=1, marker='o', ms=4, label=label)
            ax.vlines(centers, avg - sem, avg + sem, color=color, lw=1)
        ax = axs[1, col]
        ax.vlines(centers, *res['null'], color='xkcd:light grey', lw=5, label='label shuffle (95%)')
        avg, sem = res['index']
        ax.plot(centers, avg, color='k', lw=1, marker='o', ms=4)
        ax.vlines(centers, avg - sem, avg + sem, color='k', lw=1)
        ax.axhline(0, color='xkcd:gray', lw=0.5)
        ax.set_xlabel(xlabel, size=axis_label)

    axs[0, 0].set_ylabel('correlation' if distance_metric == 'correlation' else 'cosine similarity', size=axis_label)
    axs[1, 0].set_ylabel('within - between', size=axis_label)
    axs[0, 1].legend(**legend_kw)
    axs[1, 1].legend(**legend_kw)
    for a in axs.ravel():
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
        a.tick_params(labelsize=tick_label)
    f.suptitle(f"window {window[0]:g} to {window[1]:g} s from onset, "
               f"{'mean-subtracted' if subtract_mean else 'raw'} vectors"
               f"{f', overlaps truncated (pad {overlap_pad:g} s)' if truncate_overlaps else ''}\n"
               f"{len(sessions)} sessions, {sum(s['n_cells'] for s in sessions)} cells, "
               f"{sum(s['n_events'] for s in sessions)} events", fontsize=title_size)
    f.tight_layout()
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
    arena_dir = "C:/Users/Isabel/Documents/code/il_rig_control/arena_alignment/" # as in build_data_dict
    arena_items_file = "arena_items_2.mat"
    data_dict = np.load(data_file, allow_pickle=True).item()
    exclude_birds = ['LMN86']
    perch_loc = get_perch_loc(arena_dir, arena_items_file)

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

            out = session_pairs(norm_fr, pick(key_a, status_a), pick(key_b, status_b), perch_loc,
                                other_ints=other_ints, feeder_periods=feeder_periods)
            if out is not None:
                sessions.append(out)

    tag = (f"{comparison}_win{window[0]:g}to{window[1]:g}_{'meansub' if subtract_mean else 'raw'}"
           f"{'_trunc' if truncate_overlaps else ''}")
    plot_results(sessions, COND_NAMES[comparison], COND_COLORS[comparison],
                 save_path=f'{save_figs_dir}pop_vector_expectation_window_{tag}.png')
    plt.show()


if __name__ == '__main__':
    main()

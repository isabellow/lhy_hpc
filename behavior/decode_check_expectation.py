import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

from pop_decoder_utils import (list_sessions, load_session, interaction_intervals,
                               window_offsets, events_in_bounds, event_vectors, usable_bins,
                               match_events, analysis_periods, in_periods, make_classifier,
                               score_predictions, boot_sem, SITE_EMPTY, SITE_CACHED)

'''
Sliding-window decoder: can cached checks be distinguished from empty checks from the
based on the check-aligned population vector? If so, when?

For every time point t (relative to check onset, count_data newSite) the
population vector is the mean normalized activity in a bin_width window
attached to t (window_align: by default the window ENDS at t, so t = 0 uses
only pre-onset activity).  Per session:
  1. SELECT checks with status SITE_CACHED (A) or SITE_EMPTY (B); baited
     checks are dropped via discovered_bait.  Optionally match A and B 1:1
     in time (pair_by_time, as in pop_vector_expectation).
  2. TRUNCATE (truncate_overlaps): a time bin is unusable for an event whose
     window runs into another interaction, same rule as usable_bins there.
  3. CROSS-VALIDATE: stratified K folds over events (optionally grouping
     events by site so the decoder cannot pass off site identity as
     expectation).  A separate classifier is fit per training time bin i
     and scored on the held-out events at every test bin j, pooling the
     out-of-fold predictions over folds before scoring.
       score[i, i] : the sliding-window decoder
       score[i, j] : cross-temporal generalization
  4. NULL: shuffle A/B labels within session, refit (diagonal only).

Across sessions: mean +/- session bootstrap SEM; null band = 2.5-97.5
percentile of the session-averaged shuffle.
'''

''' Data params '''
root_dir = "Z:/Isabel/data/lhy_implants/"
save_figs_dir = "../figures/basic_neural_analysis/decoder/"
data_file = f"{root_dir}good_session_data.npy"
session_info_file = f"{root_dir}good_sessions.xlsx"   # feeder open/close times
BIRDS = None                   # None = all birds, or e.g. ['LMN90']
SESSIONS = None                # None = all sessions, or e.g. ['250312']
exclude_birds = []

''' Analysis params '''
fps = 50
dt = 1 / fps
# which parts of the session: 'all' | 'feeder_closed' | 'feeder_open' | [(start_min, end_min), ...]
# 'feeder_closed' = after each feeder-open period, when cached and empty checks are both numerous
analysis_periods_mode = 'feeder_closed'
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=0.1, cell_type='all')
pop_norm_kw = dict(std_reg=1e-2, baseline_window=30)
max_check_dur = 1.5            # s
discovered_bait = 'drop'       # 'drop' excludes checks of baits the bird already found

# time bins
bin_width = 0.1                # s
t_first, t_last = -0.5, 0.5    # s from onset
t_step = 0.02                  # s between time points (dt = every frame)
window_align = 'end'           # 'end' | 'start' | 'center' (see window_offsets)

# overlap with other interactions
truncate_overlaps = True
overlap_with = ('site',)       # any of 'site', 'eating', 'feeder'
overlap_pad = 0.2              # s

# event selection.  Empty checks typically outnumber cached checks ~20:1 and
# cached checks pile up late in the session, so by default each cached check
# is matched to match_ratio empty checks within time_match_window of it.  The
# classifier re-weights classes to balance and AUC is imbalance-insensitive, so
# time_match_window=None (use everything) is also valid, but then the decoder
# can learn session time rather than expectation.
time_match_window = 60*30        # s; None = use every cached and empty check
match_ratio = 3                # empty checks per cached check (ignored if None above)
min_per_class = 4              # events of the rarer class per session (after matching)

# decoder
classifier = 'logistic'        # 'logistic' | 'lda'
C = 1.0                        # inverse L2 strength for logistic
score_type = 'auc'             # 'auc' | 'balanced_accuracy'
n_folds = 5                    # reduced automatically to the size of the rarer class
group_by_site = False          # hold out whole sites (StratifiedGroupKFold); needs
                               # several sites per class
cross_temporal = True          # fill the off-diagonal (train t_i, test t_j)
n_shuffle = 100                # label shuffles per session (diagonal only)
n_boot = 1000
rng = np.random.default_rng(354512)

''' Fig params '''
title_size = 12
axis_label = 12
tick_label = 9
COLOR_A, COLOR_B = 'xkcd:deep green', 'xkcd:apple green'

''' Time axis '''
time_points = np.arange(t_first, t_last + 1e-9, t_step)
start_off, end_off = window_offsets(time_points, bin_width, dt, align=window_align)
n_t = time_points.shape[0]
chance = 0.5


def make_folds(y, groups):
    k = int(min(n_folds, np.min(np.bincount(y))))
    if group_by_site:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True,
                                        random_state=int(rng.integers(1e9)))
        return list(splitter.split(np.zeros_like(y), y, groups))
    splitter = StratifiedKFold(n_splits=k, shuffle=True,
                               random_state=int(rng.integers(1e9)))
    return list(splitter.split(np.zeros_like(y), y))


def decode_matrix(X, y, usable, folds, test_times):
    '''
    Out-of-fold class probabilities, pooled over folds, then scored.
    X : (n_t, n_events, n_cells);  usable : (n_t, n_events)
    test_times : for each training bin, the test bins to evaluate (list of arrays)
    Returns score (n_t, n_t), nan where not evaluated or a class is missing.
    '''
    pred = np.full((n_t, n_t, y.shape[0]), np.nan)
    for tr, te in folds:
        for i in range(n_t):
            tr_i = tr[usable[i, tr]]
            if (np.sum(y[tr_i] == 1) < 2) | (np.sum(y[tr_i] == 0) < 2):
                continue
            clf = make_classifier(classifier, C).fit(X[i, tr_i], y[tr_i])
            for j in test_times[i]:
                te_j = te[usable[j, te]]
                if te_j.shape[0] == 0:
                    continue
                pred[i, j, te_j] = clf.predict_proba(X[j, te_j])[:, 1]
    score = np.full((n_t, n_t), np.nan)
    for i in range(n_t):
        for j in test_times[i]:
            score[i, j] = score_predictions(y, pred[i, j], score_type)
    return score


def analyze_session(sess, verbose=True):
    on, off = sess['check_on'], sess['check_off']
    site, status = sess['check_site'], sess['check_status']
    norm_fr = sess['norm_fr']

    # 1. events of each class, inside the recording and the analysis periods, optionally time-matched
    periods = analysis_periods(sess, analysis_periods_mode, session_info_file, fps, verbose)
    ok = events_in_bounds(on, start_off, end_off, sess['n_frames']) & in_periods(on, periods)
    a = np.where(ok & (status == SITE_CACHED))[0]
    b = np.where(ok & (status == SITE_EMPTY))[0]
    n_a_raw, n_b_raw = a.shape[0], b.shape[0]
    ia, ib = match_events(on[a], on[b], time_match_window, match_ratio)
    a, b = a[ia], b[ib]
    if verbose:
        print(f'  {n_a_raw} cached, {n_b_raw} empty checks -> {a.shape[0]} / {b.shape[0]} used'
              f'{f" (matched 1:{match_ratio} within {time_match_window} s)" if time_match_window else ""}')
    if (a.shape[0] < min_per_class) | (b.shape[0] < min_per_class):
        if verbose: print('  too few events, skipping')
        return None
    sel = np.concatenate([a, b])
    y = (np.arange(sel.shape[0]) < a.shape[0]).astype(int)   # 1 = cached, 0 = empty

    # 2. usable bins
    if truncate_overlaps:
        other_on, other_off = interaction_intervals(sess['count_data'], overlap_with)
        usable = usable_bins(on[sel], off[sel], other_on, other_off,
                             start_off, end_off, int(round(overlap_pad / dt)))
    else:
        usable = np.ones((n_t, sel.shape[0]), dtype=bool)

    # 3. decode
    X = event_vectors(norm_fr, on[sel], start_off, end_off)
    folds = make_folds(y, site[sel])
    test_times = [np.arange(n_t) if cross_temporal else np.asarray([i]) for i in range(n_t)]
    score = decode_matrix(X, y, usable, folds, test_times)
    diag_times = [np.asarray([i]) for i in range(n_t)]

    # 4. label-shuffle null, diagonal only (folds fixed)
    null = np.zeros((n_shuffle, n_t))
    for k in range(n_shuffle):
        null[k] = np.diag(decode_matrix(X, rng.permutation(y), usable, folds, diag_times))

    if verbose:
        i0 = np.argmin(np.abs(time_points))
        print(f'  {score_type} at onset bin: {np.diag(score)[i0]:.2f} '
              f'(null 95%: {np.nanpercentile(null[:, i0], 97.5):.2f})')
    return dict(score=score, diag=np.diag(score).copy(), null=null,
                n_usable_a=usable[:, y == 1].sum(axis=1), n_usable_b=usable[:, y == 0].sum(axis=1),
                n_events=int(sel.shape[0]), n_cells=int(norm_fr.shape[0]),
                bird=sess['bird'], session_id=sess['session_id'])


def plot_results(sessions, save_tag=None):
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    warnings.filterwarnings('ignore', message='All-NaN slice')
    res = {k: np.asarray([s[k] for s in sessions]) for k in ['diag', 'null', 'n_usable_a', 'n_usable_b', 'score']}
    n_sessions = len(sessions)
    with np.errstate(invalid='ignore'):
        null_lo, null_hi = np.nanpercentile(np.nanmean(res['null'], axis=0), [2.5, 97.5], axis=0)
    legend_kw = dict(frameon=False, fontsize=tick_label, loc='upper left',
                     bbox_to_anchor=(1.02, 1), borderaxespad=0)
    ylab = 'decoder AUC' if score_type == 'auc' else 'balanced accuracy'
    title = (f"{n_sessions} sessions, {sum(s['n_cells'] for s in sessions)} cells, "
             f"{sum(s['n_events'] for s in sessions)} checks\n"
             f"cached vs. empty, {bin_width*1000:g} ms window ({window_align})"
             f"{'' if analysis_periods_mode == 'all' else f', {analysis_periods_mode}' if isinstance(analysis_periods_mode, str) else ', custom periods'}"
             f"{f', overlaps truncated (pad {overlap_pad:g} s)' if truncate_overlaps else ''}")

    # --- sliding window decoder ---
    f, axs = plt.subplots(2, 1, figsize=(4, 5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax = axs[0]
    avg, sem = np.nanmean(res['diag'], axis=0), boot_sem(res['diag'], rng, n_boot)
    ax.fill_between(time_points, null_lo, null_hi, color='xkcd:light grey', lw=0, label='label shuffle (95%)')
    ax.plot(time_points, avg, color='k', lw=1, label='decoder')
    if n_sessions > 1:
        ax.fill_between(time_points, avg - sem, avg + sem, color='k', lw=0, alpha=0.3)
    ax.axhline(chance, color='xkcd:gray', lw=0.5)
    ax.set_ylabel(ylab, size=axis_label)
    ax.set_title(title, fontsize=title_size)
    ax.legend(**legend_kw)

    ax = axs[1]
    for key, color, ls, name in zip(['n_usable_a', 'n_usable_b'], [COLOR_A, COLOR_B],
                                    ['-', '--'], ['cached check', 'empty check']):
        ax.plot(time_points, res[key].sum(axis=0), color=color, lw=1, linestyle=ls, label=name)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('events used', size=axis_label)
    ax.set_xlabel(f'time from check onset (s)\n({window_align} of {bin_width*1000:g} ms window)',
                  size=axis_label)
    ax.legend(**legend_kw)
    for a in axs:
        a.axvline(0, color='xkcd:gray', linestyle='dashed', lw=0.5)
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
        a.tick_params(labelsize=tick_label)
    axs[-1].set_xlim(time_points[0], time_points[-1])
    axs[-1].xaxis.set_major_locator(MultipleLocator(0.5))
    f.align_ylabels(axs)
    if save_tag is not None:
        f.savefig(f'{save_figs_dir}decode_check_expectation_{save_tag}.png', dpi=600, bbox_inches='tight')

    # --- cross-temporal generalization ---
    if cross_temporal:
        mat = np.nanmean(res['score'], axis=0)
        lim = np.nanmax(np.abs(mat - chance))
        f2, ax = plt.subplots(figsize=(4.2, 3.6))
        ext = [time_points[0], time_points[-1], time_points[0], time_points[-1]]
        im = ax.imshow(mat, origin='lower', extent=ext, cmap='RdBu_r',
                       vmin=chance - lim, vmax=chance + lim, aspect='equal')
        ax.plot(ext[:2], ext[:2], color='k', lw=0.5, linestyle='dotted')
        ax.axvline(0, color='k', lw=0.5, linestyle='dashed')
        ax.axhline(0, color='k', lw=0.5, linestyle='dashed')
        ax.set_xlabel('test time (s)', size=axis_label)
        ax.set_ylabel('train time (s)', size=axis_label)
        ax.set_title('cross-temporal generalization', fontsize=title_size)
        ax.tick_params(labelsize=tick_label)
        cb = f2.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label(ylab, size=tick_label)
        cb.ax.tick_params(labelsize=tick_label)
        if save_tag is not None:
            f2.savefig(f'{save_figs_dir}decode_check_expectation_{save_tag}_xtemporal.png',
                       dpi=600, bbox_inches='tight')
    return f


def main():
    data_dict = np.load(data_file, allow_pickle=True).item()
    results = []
    for bird, session_id in list_sessions(data_dict, BIRDS, SESSIONS, exclude_birds):
        print(f'decode cached vs. empty: {bird}_{session_id}')
        sess = load_session(root_dir, data_dict, bird, session_id, CELL_FILTERS, pop_norm_kw,
                            dt=dt, max_check_dur=max_check_dur, discovered_bait=discovered_bait)
        if sess is None:
            continue
        out = analyze_session(sess)
        if out is not None:
            results.append(out)
    if not results:
        print('no sessions with enough events')
        return

    tag = (f"{classifier}_{int(bin_width*1000)}ms_{window_align}{'_trunc' if truncate_overlaps else ''}"
           f"{'' if analysis_periods_mode == 'all' else '_' + (analysis_periods_mode if isinstance(analysis_periods_mode, str) else 'custom')}")
    if BIRDS is not None:
        tag = '_'.join(BIRDS) + '_' + tag
    np.save(f'{save_figs_dir}decode_check_expectation_{tag}.npy',
            dict(results=results, time_points=time_points), allow_pickle=True)
    plot_results(results, save_tag=tag)
    plt.show()


if __name__ == '__main__':
    main()

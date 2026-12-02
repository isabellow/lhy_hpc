import os
import warnings
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

from pop_decoder_utils import (list_sessions, load_session, interaction_intervals, busy_mask,
                               window_vectors, match_events, analysis_periods, in_periods,
                               make_classifier, score_predictions, SITE_EMPTY, SITE_CACHED,
                               SITE_STATUS_NAMES)

'''
Remote reactivation of the check population vector.

Check vectors are the mean normalized activity in a check_window around
check onset (count_data newSite).  Baseline vectors are windows of the same
length from QUIET time: frames at least quiet_pad from any interaction in
quiet_from (site interactions, eating, feeder).

Only analysis_periods_mode parts of the session are used (e.g. the periods
after each feeder-open period).  Each period is cut into blocks of at most
block_dur minutes so that the decoder is trained and tested on activity from
the same stretch of the session (block_mode='period' keeps each period whole).  Within
a block, time is split into fold_chunk_dur chunks assigned round-robin to
n_folds folds; checks are assigned to the fold of their onset.  For fold k:
  train : checks in other folds (positives) + n_neg_per_pos random quiet
          windows from other folds (negatives)
  test  : every quiet window (step test_step) in fold k, and the checks in
          fold k
so every quiet window gets exactly one out-of-fold P(check), and the held-out
checks vs. quiet windows give a cross-validated AUC per block.

Two confounds are handled explicitly:
  * population rate.  A broad rate increase during checks makes the weight
    vector roughly uniform, so any population burst scores as a check.
    rate_control='demean' subtracts each window's across-cell mean before
    decoding; the printout also reports the cosine between the weights and
    the uniform direction and the rank correlation of P(check) with the
    population rate over quiet windows.
  * reactivations in the negative class.  Every quiet window, reactivations
    included, is a training negative, so a session rich in spontaneous
    sequences trains the decoder to discount them.  neg_clean_thresh drops
    training negatives scored above it and refits once.

Null (null_mode):
  'cell_shuffle'      the REAL decoder is applied to quiet windows whose cell
                      identities are permuted within each window.  This keeps
                      every window's population rate and the decoder's own
                      calibration, and destroys only which cells are active,
                      so the excess of real over shuffled detections is
                      pattern-specific reactivation, controlled for rate.
  'surrogate_checks'  the whole fit is repeated with the checks replaced by
                      random quiet windows.  Beware: with many cells and few
                      checks these decoders overfit and emit saturated
                      probabilities on quiet time, inflating the null in
                      proportion to n_cells / n_samples, so a real result can
                      sit below this band for that reason alone.
Reactivations are runs of quiet windows with P(check) above a threshold
(runs closer than one window length are merged).  detect_thresh is a number
or 'null', which uses the null_percentile of the null P(check) per block.

Optional read-out (run_expectation_readout): a cached-vs-empty classifier
trained on all check vectors of the session (same window) is applied to each
detected reactivation, and P(cached) is compared between reactivations
followed within lookahead seconds by a cached check and those followed by
an empty check (permutation test on the labels).  The previous check is
used as a control comparison.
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
analysis_periods_mode = 'feeder_closed'
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=0.1, cell_type='all')
pop_norm_kw = dict(std_reg=1e-2, baseline_window=30)
max_check_dur = 1.5            # s
discovered_bait = 'drop'

# check vector
check_window = (-0.04, 0.26)   # s from onset, [start, end)
check_statuses = (SITE_CACHED, SITE_EMPTY)   # which checks define the check signal

# quiet (baseline / test) time
quiet_from = ('site', 'eating', 'feeder')    # interactions that make a frame non-quiet
quiet_pad = 0.24                # s; also exclude this long before and after each interaction
test_step = 0.1                # s between tested quiet windows

# blocks and folds
block_mode = 'fixed'           # 'fixed': split each analysis period into ~block_dur blocks
                               # 'period': one block per analysis period, whatever its length
block_dur = 10                 # min
fold_chunk_dur = 30            # s; chunks assigned round-robin to folds
n_folds = 5
min_checks_per_block = 4

# decoder
classifier = 'logistic'        # 'logistic' | 'lda'
C = 0.1                        # with n_cells ~ n_training_samples keep this small (or use 'lda')
n_neg_per_pos = 5              # training quiet windows per training check
rate_control = 'none'        # 'none' | 'demean' (subtract each window's mean across cells)
                               # | 'demean_norm' (also divide by the window's norm: what the
                               #   'correlation' metric in pop_vector_correlations*.py sees)
neg_clean_thresh = None        # drop training negatives with P(check) above this and refit once;
                               # None = off.  A self-training step that inflates P for real and null
                               # alike, so use it as a sensitivity check rather than a default.
null_mode = 'cell_shuffle'     # 'cell_shuffle' | 'surrogate_checks' (see docstring)
detect_thresh = 0.9            # a number in (0, 1), or 'null' = null_percentile of the null P(check) per block.
                               # A percentile threshold makes the null exceed it on a fixed fraction of
                               # windows by construction; with cell_shuffle a fixed threshold in the
                               # decoder's confident range is the more direct test.
null_percentile = 99.5
n_shuffle = 20                 # shuffles per block
rng = np.random.default_rng(354512)

# expectation read-out at reactivations
run_expectation_readout = False
readout_match_window = 120     # s; match empty to cached checks in time as in
readout_match_ratio = 3        # decode_check_expectation (None = use every check)
lookahead = 60                 # s; the next check must start within this long after a reactivation
n_perm = 1000

''' Fig params '''
density_bin = 1.0              # min; bin for the check / quiet-time density traces
title_size = 12
axis_label = 11
tick_label = 9
STATUS_COLORS = {SITE_CACHED: 'xkcd:deep green', SITE_EMPTY: 'xkcd:apple green'}

''' Frame conversions '''
w_fr = int(round((check_window[1] - check_window[0]) / dt))
win_off = int(round(check_window[0] / dt))     # check vector = [on + win_off, on + win_off + w_fr)
pad_fr = int(round(quiet_pad / dt))
step_fr = int(round(test_step / dt))
block_fr = int(round(block_dur * 60 * fps))
chunk_fr = int(round(fold_chunk_dur * fps))


def make_blocks(periods):
    '''(n_blocks, 2) frame bounds: each analysis period split into equal blocks of about block_dur.'''
    if block_mode == 'period':
        return periods
    out = []
    for b0, b1 in periods:
        n = max(1, int(round((b1 - b0) / block_fr)))
        edges = np.linspace(b0, b1, n + 1).astype(int)
        out.extend(zip(edges[:-1], edges[1:]))
    return np.asarray(out, dtype=int)


def fold_of(frames):
    return (np.asarray(frames).astype(int) // chunk_fr) % n_folds


def merge_runs(starts):
    '''Index of the first window of each run of detected windows (gap > one window = new run).'''
    if starts.shape[0] == 0:
        return np.asarray([], dtype=int)
    starts = np.sort(starts)
    new_run = np.concatenate([[True], np.diff(starts) > w_fr])
    return np.where(new_run)[0]


def prep(X):
    '''Apply rate_control to a (n_windows, n_cells) array.'''
    if rate_control == 'none':
        return X
    Xd = X - X.mean(axis=1, keepdims=True)
    if rate_control == 'demean':
        return Xd
    if rate_control == 'demean_norm':
        return Xd / (np.linalg.norm(Xd, axis=1, keepdims=True) + 1e-12)
    raise ValueError("rate_control must be 'none', 'demean' or 'demean_norm'")


def fit_one(Xpos, Xneg):
    '''Fit check vs. quiet, optionally dropping negatives the first fit scores as check-like.'''
    X = np.vstack([Xpos, Xneg])
    y = np.concatenate([np.ones(Xpos.shape[0]), np.zeros(Xneg.shape[0])]).astype(int)
    clf = make_classifier(classifier, C).fit(X, y)
    if neg_clean_thresh is not None:
        keep_neg = clf.predict_proba(Xneg)[:, 1] <= neg_clean_thresh
        if np.sum(keep_neg) >= 2:
            X = np.vstack([Xpos, Xneg[keep_neg]])
            y = np.concatenate([np.ones(Xpos.shape[0]), np.zeros(int(np.sum(keep_neg)))]).astype(int)
            clf = make_classifier(classifier, C).fit(X, y)
    return clf


def decode_block(Xc, c_fold, Xq, q_fold):
    '''
    One cross-validated run.  Xc : check vectors in the block (n_c, n_cells);
    Xq : quiet windows in the block (n_q, n_cells); *_fold their folds.
    Returns out-of-fold P(check) for every quiet window and every check (nan
    where a fold could not be trained) and the fitted models as a list of
    (clf, test quiet indices) so the same decoders can score shuffled data.
    '''
    p_q = np.full(Xq.shape[0], np.nan)
    p_c = np.full(Xc.shape[0], np.nan)
    models = []
    for k in range(n_folds):
        tr_c = np.where(c_fold != k)[0]
        tr_q = np.where(q_fold != k)[0]
        te_c = np.where(c_fold == k)[0]
        te_q = np.where(q_fold == k)[0]
        n_neg = min(n_neg_per_pos * tr_c.shape[0], tr_q.shape[0])
        if (tr_c.shape[0] < 2) | (n_neg < 2):
            continue
        neg = rng.choice(tr_q, size=n_neg, replace=False)
        clf = fit_one(Xc[tr_c], Xq[neg])
        if te_q.shape[0]:
            p_q[te_q] = clf.predict_proba(Xq[te_q])[:, 1]
        if te_c.shape[0]:
            p_c[te_c] = clf.predict_proba(Xc[te_c])[:, 1]
        models.append((clf, te_q))
    return p_q, p_c, models


def cell_shuffle_null(models, Xq):
    '''P(check) from the fitted decoders on quiet windows with cell identities permuted within each window.'''
    p = np.full(Xq.shape[0], np.nan)
    for clf, te_q in models:
        if te_q.shape[0] == 0:
            continue
        Xs = Xq[te_q]
        Xs = np.take_along_axis(Xs, np.argsort(rng.random(Xs.shape), axis=1), axis=1)
        p[te_q] = clf.predict_proba(Xs)[:, 1]
    return p


def weight_uniformity(models):
    '''Mean |cosine| between each fold's weight vector and the all-ones direction (1 = pure rate readout).'''
    cos = []
    for clf, _ in models:
        w = getattr(clf, 'coef_', None)
        if w is not None:
            w = w.ravel()
            cos.append(abs(np.sum(w)) / (np.linalg.norm(w) * np.sqrt(w.shape[0]) + 1e-12))
    return np.mean(cos) if cos else np.nan


def analyze_session(sess, verbose=True):
    norm_fr, n_frames = sess['norm_fr'], sess['n_frames']
    on, status = sess['check_on'], sess['check_status']

    # quiet windows over the whole session
    busy = busy_mask(n_frames, *interaction_intervals(sess['count_data'], quiet_from), pad_fr)
    busy_cs = np.concatenate([[0], np.cumsum(busy)])
    q_start = np.arange(0, n_frames - w_fr + 1, step_fr)
    q_start = q_start[(busy_cs[q_start + w_fr] - busy_cs[q_start]) == 0]
    Xq_raw = window_vectors(norm_fr, q_start, w_fr)
    pop_rate_q = Xq_raw.mean(axis=1)                  # population mean (z-scored) per quiet window
    Xq_all = prep(Xq_raw)
    q_fold_all = fold_of(q_start)

    # check vectors
    keep = np.isin(status, check_statuses) & (on + win_off >= 0) & (on + win_off + w_fr <= n_frames)
    c_on, c_status = on[keep], status[keep]
    Xc_raw = window_vectors(norm_fr, c_on + win_off, w_fr)
    Xc_all = prep(Xc_raw)
    c_fold_all = fold_of(c_on)
    if verbose:
        print(f'  {c_on.shape[0]} checks, {q_start.shape[0]} quiet windows '
              f'({np.sum(~busy)/fps/60:.1f} quiet min of {n_frames/fps/60:.1f})')

    periods = analysis_periods(sess, analysis_periods_mode, session_info_file, fps, verbose)
    block_bounds = make_blocks(periods)
    n_blocks = block_bounds.shape[0]
    blocks = dict(auc=np.full(n_blocks, np.nan), n_checks=np.zeros(n_blocks, int),
                  thresh=np.full(n_blocks, np.nan), w_uniform=np.full(n_blocks, np.nan),
                  rate_corr=np.full(n_blocks, np.nan),
                  quiet_min=np.zeros(n_blocks), n_react=np.full(n_blocks, np.nan),
                  n_react_null=np.full((n_shuffle, n_blocks), np.nan),
                  frac_above=np.full(n_blocks, np.nan), frac_above_null=np.full((n_shuffle, n_blocks), np.nan))
    p_quiet = np.full(q_start.shape[0], np.nan)
    react_idx = []   # indices into q_start of the first window of each detected run
    null_p = []      # surrogate decoders' P(check) on quiet windows, pooled over blocks

    for b in range(n_blocks):
        b0, b1 = block_bounds[b]
        cb = np.where((c_on >= b0) & (c_on < b1))[0]
        qb = np.where((q_start >= b0) & (q_start < b1))[0]
        blocks['n_checks'][b] = cb.shape[0]
        blocks['quiet_min'][b] = np.sum(~busy[b0:b1]) / fps / 60
        if (cb.shape[0] < min_checks_per_block) | (qb.shape[0] < 2 * n_neg_per_pos * cb.shape[0]):
            if verbose: print(f'  block {b}: {cb.shape[0]} checks, {qb.shape[0]} quiet windows -> skipped')
            continue

        p_q, p_c, models = decode_block(Xc_all[cb], c_fold_all[cb], Xq_all[qb], q_fold_all[qb])
        p_quiet[qb] = p_q
        blocks['auc'][b] = score_predictions(np.concatenate([np.ones(cb.shape[0]), np.zeros(qb.shape[0])]),
                                             np.concatenate([p_c, p_q]), 'auc')
        # how rate-like is the check readout?  Measured on the un-demeaned vectors, since
        # demeaning forces the fitted weights orthogonal to the uniform direction.
        if rate_control == 'none':
            blocks['w_uniform'][b] = weight_uniformity(models)
        else:
            neg = rng.choice(qb, size=min(n_neg_per_pos * cb.shape[0], qb.shape[0]), replace=False)
            blocks['w_uniform'][b] = weight_uniformity([(fit_one(Xc_raw[cb], Xq_raw[neg]), None)])
        ok_q = np.isfinite(p_q)
        if np.sum(ok_q) > 10:
            blocks['rate_corr'][b] = stats.spearmanr(p_q[ok_q], pop_rate_q[qb][ok_q])[0]

        # null P(check) on quiet windows
        null_runs = []   # (indices into qb, P) per shuffle
        for _ in range(n_shuffle):
            if null_mode == 'cell_shuffle':
                null_runs.append((np.arange(qb.shape[0]), cell_shuffle_null(models, Xq_all[qb])))
            elif null_mode == 'surrogate_checks':
                fake = rng.choice(qb.shape[0], size=cb.shape[0], replace=False)
                rest = np.setdiff1d(np.arange(qb.shape[0]), fake)
                p_fake_q, _, _ = decode_block(Xq_all[qb][fake], q_fold_all[qb][fake],
                                              Xq_all[qb][rest], q_fold_all[qb][rest])
                null_runs.append((rest, p_fake_q))
            else:
                raise ValueError("null_mode must be 'cell_shuffle' or 'surrogate_checks'")

        # detection threshold: fixed, or from the null P(check)
        if detect_thresh == 'null':
            thresh = np.nanpercentile(np.concatenate([p for _, p in null_runs]), null_percentile)
        else:
            thresh = float(detect_thresh)
        blocks['thresh'][b] = thresh
        null_p.append(np.concatenate([p for _, p in null_runs]))

        above = np.where(p_q > thresh)[0]
        runs = merge_runs(q_start[qb][above])
        react_idx.extend(qb[above][np.argsort(q_start[qb][above])][runs])
        blocks['n_react'][b] = runs.shape[0]
        blocks['frac_above'][b] = np.nanmean(p_q > thresh)
        for i, (rest, p_null) in enumerate(null_runs):
            above_null = np.where(p_null > thresh)[0]
            blocks['n_react_null'][i, b] = merge_runs(q_start[qb][rest][above_null]).shape[0]
            blocks['frac_above_null'][i, b] = np.nanmean(p_null > thresh)
        if verbose:
            print(f'  block {b}: {cb.shape[0]} checks, AUC {blocks["auc"][b]:.2f}, '
                  f'{int(blocks["n_react"][b])} reactivations above {blocks["thresh"][b]:.2f} '
                  f'(null {np.nanmean(blocks["n_react_null"][:, b]):.1f}) '
                  f'in {blocks["quiet_min"][b]:.1f} quiet min; '
                  f'weights vs. uniform |cos| {blocks["w_uniform"][b]:.2f}, '
                  f'P(check) vs. pop rate rho {blocks["rate_corr"][b]:.2f}')

    react_idx = np.asarray(react_idx, dtype=int)
    out = dict(bird=sess['bird'], session_id=sess['session_id'], n_cells=int(norm_fr.shape[0]),
               n_frames=n_frames, block_bounds=block_bounds, periods=periods, blocks=blocks,
               q_start=q_start, p_quiet=p_quiet, react_idx=react_idx,
               null_p=np.concatenate(null_p) if null_p else np.asarray([]), quiet=~busy,
               pop_rate_q=pop_rate_q,
               check_on=c_on, check_status=c_status, readout=None)
    if run_expectation_readout:
        out['readout'] = expectation_readout(Xc_all, c_on, c_status, Xq_all, q_start, react_idx, verbose)
    return out


def expectation_readout(Xc, c_on, c_status, Xq, q_start, react_idx, verbose=True):
    '''P(cached) at each reactivation vs. the status of the next (and previous) check.'''
    a = np.where(c_status == SITE_CACHED)[0]
    b = np.where(c_status == SITE_EMPTY)[0]
    ia, ib = match_events(c_on[a], c_on[b], readout_match_window, readout_match_ratio)
    train = np.concatenate([a[ia], b[ib]])
    y = (c_status[train] == SITE_CACHED).astype(int)
    if (np.sum(y == 1) < 3) | (np.sum(y == 0) < 3) | (react_idx.shape[0] == 0):
        if verbose: print('  read-out skipped (too few cached/empty checks or no reactivations)')
        return None
    X = Xc[train]
    is_ab = np.isin(c_status, [SITE_CACHED, SITE_EMPTY])   # next/previous check: any cached or empty check

    # reference: how well does this window tell cached from empty checks at all?
    cv = StratifiedKFold(n_splits=min(n_folds, int(np.min(np.bincount(y)))), shuffle=True,
                         random_state=int(rng.integers(1e9)))
    p_cv = np.full(y.shape[0], np.nan)
    for tr, te in cv.split(X, y):
        p_cv[te] = make_classifier(classifier, C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    auc_checks = score_predictions(y, p_cv, 'auc')

    # P(cached) at reactivations, from a classifier trained on every cached/empty check
    clf = make_classifier(classifier, C).fit(X, y)
    p_cached = clf.predict_proba(Xq[react_idx])[:, 1]
    r_start = q_start[react_idx]

    # status of the next and previous cached/empty check
    on_ab, st_ab = c_on[is_ab], c_status[is_ab]
    order = np.argsort(on_ab)
    on_ab, st_ab = on_ab[order], st_ab[order]
    nxt = np.searchsorted(on_ab, r_start + w_fr, side='left')
    prv = np.searchsorted(on_ab, r_start, side='left') - 1
    next_status = np.full(r_start.shape[0], -1)
    ok = nxt < on_ab.shape[0]
    ok[ok] &= (on_ab[nxt[ok]] - (r_start[ok] + w_fr)) * dt <= lookahead
    next_status[ok] = st_ab[nxt[ok]]
    prev_status = np.full(r_start.shape[0], -1)
    ok_p = prv >= 0
    ok_p[ok_p] &= (r_start[ok_p] - on_ab[prv[ok_p]]) * dt <= lookahead
    prev_status[ok_p] = st_ab[prv[ok_p]]

    def diff_and_p(labels):
        use = np.isin(labels, [SITE_CACHED, SITE_EMPTY])
        lab, p = labels[use], p_cached[use]
        if (np.sum(lab == SITE_CACHED) < 2) | (np.sum(lab == SITE_EMPTY) < 2):
            return np.nan, np.nan, use
        d = np.mean(p[lab == SITE_CACHED]) - np.mean(p[lab == SITE_EMPTY])
        null = np.asarray([np.mean(p[s == SITE_CACHED]) - np.mean(p[s == SITE_EMPTY])
                           for s in (rng.permutation(lab) for _ in range(n_perm))])
        return d, np.mean(np.abs(null) >= np.abs(d)), use

    d_next, pval_next, _ = diff_and_p(next_status)
    d_prev, pval_prev, _ = diff_and_p(prev_status)
    if verbose:
        print(f'  read-out: cached vs. empty AUC on checks {auc_checks:.2f}; '
              f'{react_idx.shape[0]} reactivations; P(cached) before cached - before empty '
              f'= {d_next:.3f} (p = {pval_next:.3f}); after cached - after empty = {d_prev:.3f} (p = {pval_prev:.3f})')
    return dict(auc_checks=auc_checks, p_cached=p_cached, r_start=r_start,
                next_status=next_status, prev_status=prev_status,
                d_next=d_next, pval_next=pval_next, d_prev=d_prev, pval_prev=pval_prev)


def plot_session(out, save_tag=None):
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    bl, bounds = out['blocks'], out['block_bounds']
    centers_min = bounds.mean(axis=1) / fps / 60
    t_min = lambda fr: np.asarray(fr) / fps / 60
    T = t_min(out['n_frames'])
    name = f"{out['bird']}_{out['session_id']}"
    ok = np.isfinite(out['p_quiet'])
    p_ok, q_ok = out['p_quiet'][ok], out['q_start'][ok]

    f = plt.figure(figsize=(8.5, 8))
    gs = f.add_gridspec(4, 2, height_ratios=[1, 1, 0.8, 1.8], width_ratios=[6, 1],
                        hspace=0.15, wspace=0.05)
    axs = [f.add_subplot(gs[i, 0]) for i in range(4)]
    for a in axs[1:]:
        a.sharex(axs[0])
    ax_hist = f.add_subplot(gs[3, 1], sharey=axs[3])

    # --- held-out AUC per block ---
    ax = axs[0]
    ax.plot(centers_min, bl['auc'], 'o-', color='k', ms=3, lw=1)
    ax.axhline(0.5, color='xkcd:gray', lw=0.5)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel('check vs. quiet\nAUC (held out)', size=axis_label)
    ax.set_title(f"{name}: {out['n_cells']} cells, {out['check_on'].shape[0]} checks\n"
                 f"{check_window[0]*1000:g} to {check_window[1]*1000:g} ms around onset, "
                 f"{analysis_periods_mode if isinstance(analysis_periods_mode, str) else 'custom periods'}, "
                 f"{f'{block_dur} min blocks' if block_mode == 'fixed' else 'one block per period'}, "
                 f"{rate_control}, null {null_mode}, thresh "
                 f"{f'{null_percentile:g}%' if detect_thresh == 'null' else detect_thresh}", fontsize=title_size)

    # --- reactivation rate per block vs. surrogate ---
    ax = axs[1]
    with np.errstate(invalid='ignore'):
        rate = bl['n_react'] / bl['quiet_min']
        null_rate = bl['n_react_null'] / bl['quiet_min'][None]
        lo, hi = np.nanpercentile(null_rate, [2.5, 97.5], axis=0)
    ax.fill_between(centers_min, lo, hi, color='xkcd:light grey', lw=0,
                    label=f"{null_mode.replace('_', ' ')} null (95%)")
    ax.plot(centers_min, rate, 'o-', color='k', ms=3, lw=1, label='reactivations')
    ax.set_ylim(bottom=0)
    ax.set_ylabel('reactivations\nper quiet min', size=axis_label)
    ax.legend(frameon=False, fontsize=tick_label, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

    # --- densities: checks per min (by status), quiet time fraction, reactivations per min ---
    ax = axs[2]
    edges = np.arange(0, T + density_bin, density_bin)
    cen = (edges[:-1] + edges[1:]) / 2
    for st, color in STATUS_COLORS.items():
        n, _ = np.histogram(t_min(out['check_on'][out['check_status'] == st]), edges)
        ax.step(cen, n / density_bin, where='mid', color=color, lw=1, label=f'{SITE_STATUS_NAMES[st]} checks / min')
    n, _ = np.histogram(t_min(out['q_start'][out['react_idx']]), edges)
    ax.step(cen, n / density_bin, where='mid', color='k', lw=1, label='reactivations / min')
    ax.set_ylim(bottom=0)
    ax.set_ylabel('events / min', size=axis_label)
    ax2 = ax.twinx()
    quiet_frac, _ = np.histogram(t_min(np.where(out['quiet'])[0]), edges)
    ax2.step(cen, quiet_frac / (density_bin * 60 * fps), where='mid', color='xkcd:grey', lw=1, linestyle='dashed')
    ax2.set_ylim(0, 1)
    ax2.set_ylabel('quiet fraction', size=tick_label, color='xkcd:grey')
    ax2.tick_params(labelsize=tick_label, colors='xkcd:grey')
    ax2.spines['top'].set_visible(False)
    ax.legend(frameon=False, fontsize=tick_label, loc='upper left', bbox_to_anchor=(1.09, 1), borderaxespad=0)

    # --- P(check) on quiet windows, with threshold and detections ---
    ax = axs[3]
    ax.scatter(t_min(q_ok), p_ok, s=0.5, color='xkcd:grey', rasterized=True)
    for b in range(bounds.shape[0]):
        if np.isfinite(bl['thresh'][b]):
            ax.hlines(bl['thresh'][b], t_min(bounds[b, 0]), t_min(bounds[b, 1]),
                      color='k', lw=0.5, linestyle='dotted')
    ax.vlines(t_min(out['q_start'][out['react_idx']]), 1.03, 1.1, color='k', lw=0.6)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel('P(check)\non quiet windows', size=axis_label)
    ax.set_xlabel('session time (min)', size=axis_label)

    # survival curves: fraction of windows with P(check) >= y, real vs. null.  Plotted
    # instead of a histogram because P saturates near 0 and 1, which piles mass into
    # the end bins; the tail fraction at each level is what the threshold acts on.
    null_ok = out['null_p'][np.isfinite(out['null_p'])]
    for vals, color, lab in [(null_ok, 'xkcd:grey', f"{null_mode.replace('_', ' ')} null"),
                             (p_ok, 'k', 'quiet windows')]:
        if vals.shape[0] == 0:
            continue
        v = np.sort(vals)
        surv = 1 - np.arange(v.shape[0]) / v.shape[0]
        ax_hist.plot(surv, v, color=color, lw=1, label=lab)
    ax_hist.set_xscale('log')
    ax_hist.set_xlim(max(1 / max(p_ok.shape[0], 1), 1e-5), 1.05)
    ax_hist.set_xlabel('fraction of windows\n>= P(check)', size=tick_label)
    ax_hist.tick_params(labelsize=tick_label, labelleft=False)
    ax_hist.legend(frameon=False, fontsize=tick_label - 1, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
    for sp in ['right', 'top']:
        ax_hist.spines[sp].set_visible(False)

    # block boundaries, and shade time outside the analysis periods
    gaps = np.column_stack([np.append(0, out['periods'][:, 1]), np.append(out['periods'][:, 0], out['n_frames'])])
    for a in axs:
        for e in np.unique(bounds):
            a.axvline(t_min(e), color='xkcd:light grey', lw=0.5)
        for g0, g1 in gaps:
            if g1 > g0:
                a.axvspan(t_min(g0), t_min(g1), color='xkcd:light grey', alpha=0.3, lw=0)
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
        a.tick_params(labelsize=tick_label)
    for a in axs[:-1]:
        a.tick_params(labelbottom=False)
    axs[-1].set_xlim(0, T)
    f.align_ylabels(axs)
    if save_tag is not None:
        f.savefig(f'{save_figs_dir}decode_check_reactivation_{name}_{save_tag}.png', dpi=600, bbox_inches='tight')

    plt.close(f)

    ro = out['readout']
    if ro is not None:
        f2, axs2 = plt.subplots(1, 2, figsize=(5, 3), sharey=True)
        for ax, key, lab, d, pv in [(axs2[0], 'next_status', 'next check', ro['d_next'], ro['pval_next']),
                                    (axs2[1], 'prev_status', 'previous check', ro['d_prev'], ro['pval_prev'])]:
            for i, st in enumerate([SITE_CACHED, SITE_EMPTY]):
                p = ro['p_cached'][ro[key] == st]
                ax.scatter(i + rng.uniform(-0.15, 0.15, p.shape[0]), p, s=6, color=STATUS_COLORS[st], alpha=0.6)
                if p.shape[0]:
                    ax.hlines(np.mean(p), i - 0.25, i + 0.25, color='k', lw=1.5)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['cached', 'empty'], fontsize=tick_label)
            ax.set_xlabel(lab, size=axis_label)
            ax.set_title(f'diff {d:.2f}, p = {pv:.3f}', fontsize=tick_label)
            ax.axhline(0.5, color='xkcd:gray', lw=0.5)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.tick_params(labelsize=tick_label)
        axs2[0].set_ylabel('P(cached) at reactivation', size=axis_label)
        f2.suptitle(f"{name}: cached vs. empty AUC on checks {ro['auc_checks']:.2f}", fontsize=title_size)
        f2.tight_layout()
        if save_tag is not None:
            f2.savefig(f'{save_figs_dir}decode_check_reactivation_{name}_{save_tag}_readout.png',
                       dpi=600, bbox_inches='tight')
        plt.close(f2)


def main():
    os.makedirs(save_figs_dir, exist_ok=True)
    data_dict = np.load(data_file, allow_pickle=True).item()
    tag = (f"{classifier}_{int(round((check_window[1]-check_window[0])*1000))}ms_"
           f"{analysis_periods_mode if isinstance(analysis_periods_mode, str) else 'custom'}_"
           f"{block_dur}min_{rate_control}_{null_mode}_"
           f"th{f'null{null_percentile:g}' if detect_thresh == 'null' else f'{detect_thresh:g}'}")
    results = []
    for bird, session_id in list_sessions(data_dict, BIRDS, SESSIONS, exclude_birds):
        print(f'check reactivation: {bird}_{session_id}')
        sess = load_session(root_dir, data_dict, bird, session_id, CELL_FILTERS, pop_norm_kw,
                            dt=dt, max_check_dur=max_check_dur, discovered_bait=discovered_bait)
        if sess is None:
            continue
        out = analyze_session(sess)
        results.append(out)
        plot_session(out, save_tag=tag)
    np.save(f'{save_figs_dir}decode_check_reactivation_{tag}.npy', results, allow_pickle=True)


if __name__ == '__main__':
    main()

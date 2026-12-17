"""
Do free-time reactivations of check activity look like cached or empty checks?

Per session:
  1. Data (NORMALIZE): 'pop_normalize', each cell's rate minus its 30-min
     running mean, divided by its SD + STD_REG, as the event vectors in
     build_data_dict (SD units, signed); 'zscore'; or 'rate', the rate
     divided by its running baseline and scaled to [0, 1]. Event windows are
     binned at BIN_FRAMES, aligned to each event.
  2. Events, defined as elsewhere in the analyses:
       checks  : get_event_times (cached / empty by expectation status,
                 discovered baits dropped), with the decoder's truncation:
                 bins closer than OVERLAP_PAD_S to another interaction
                 (OVERLAP_WITH) are unusable (pop_decoder_utils.usable_bins)
       visits  : get_visits_refined: perch arrivals with no eating or site
                 interaction during the stay, window centred on arrival and
                 truncated at the previous departure and this departure
     With FEEDER_CLOSED_ONLY, events and free time are restricted to the
     feeder-closed periods (pop_decoder_utils.analysis_periods).
  3. Assemblies (Low et al. 2021): a factorization (FACTORIZATION) of the
     cells x time matrix of the usable bins of empty checks, cached checks and
     visits. 'seminmf' (Ding, Li & Jordan 2010): signed weights over cells,
     nonnegative activations, so it works on signed (SD-unit) data and lets a
     cell be suppressed in an assembly; an L1 penalty on the weights
     (L1_ALPHA) makes assemblies sparse, closer to NMF parts. 'nmf': both
     nonnegative (NORMALIZE = 'rate' only). With
     BALANCE_TYPES each type contributes the same number of events. The number
     of assemblies is chosen by speckled cross-validation (or N_ASSEMBLIES).
  4. Each assembly's mean activation around each event type. An assembly is
     associated with a type if its peak there is at least ASSOC_FRAC of its
     largest peak (above the null floor); from that, a category: 'empty',
     'cached', 'visit', 'checks' (both check types), 'all', or a mix.
  5. Reactivation events: free-time runs where activation exceeds both the
     PEAK_PCT percentile of a null (cells circularly shifted within free
     time) and PEAK_FRAC of the way from the null floor to the assembly's
     peak during events. Rate, strength and excess over chance.
  6. Decoder: cached vs empty checks, one per time bin of the check window,
     time-matched and cross-validated as in decode_check_expectation. Each
     reactivation is read out by one of these decoders (DECODER_BIN): the bin
     of the check it resembles most ('matched'), or the bin where its
     assembly peaks during checks ('home'). Its P(cached) is compared with
     the same decoder applied to free bins where no assembly is active:
     delta = P(cached) - null mean for that decoder (> 0: more like a cached
     check). Reactivations read out at bins with no cached/empty information
     (cross-validated AUC < AUC_MIN) are the internal control.

Saves <data_dir>GUI_FILE for run_spike_video_gui.py (events labeled
everywhere; the analysis uses the ones in free time).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Lasso
from sklearn.utils.extmath import randomized_svd
from sklearn.exceptions import ConvergenceWarning
import warnings

# this script lives in neural/; helpers in utils/ and behavior/
import sys
sys.path.append("..//utils/")
sys.path.append("..//behavior/")

import helpers
import remote_activation_mua as ram
import check_assembly_reactivation as car      # find_peaks
import session_assemblies as sa                # bin_frames, fit_masked, test_r2, choose_k, fit_assemblies, shift_cells
from event_psth import window_frames
from scipy.ndimage import gaussian_filter1d
from pop_decoder_utils import (make_classifier, score_predictions, match_events, event_vectors,
                               usable_bins, interaction_intervals, events_in_bounds,
                               analysis_periods, in_periods)    # in behavior/
import cell_filters

# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SAVE_DIR = "../figures/remote_activation/check_visit_reactivation/"
GUI_FILE = 'check_visit_assemblies.npy'

SESSION_INFO_FILE = f"{ROOT_DIR}good_sessions.xlsx"   # feeder open / close times

FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5
DISCOVERED_BAIT = 'drop'          # checks of a bait the bird already found are left out
FEEDER_CLOSED_ONLY = False         # restrict events and free time to the feeder-closed periods
OVERLAP_WITH = ('site', 'feeder', 'eating')          # check bins near these interactions are unusable (as in the decoder)
OVERLAP_PAD_S = 0.1
VISIT_WINDOW = (-0.5, 0.1)        # visits in the busy mask (free time), as in the other scripts
INTERACTION_PAD_S = 0.1
BUSY_WITH = ('site', 'feeder', 'eating', 'visit')

LHY_ONLY = True
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 7]
MIN_WIDTH_MS = 0
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')
MIN_CELLS = 10

# data
NORMALIZE = 'pop_normalize'       # 'pop_normalize': (rate - 30-min running mean) / (SD + STD_REG), as the
                                  #                  event vectors in build_data_dict (SD units, signed)
                                  # 'zscore'       : (rate - mean) / (SD + STD_REG)
                                  # 'rate'         : rate / (running mean + RATE_REG), scaled to [0, 1]
STD_REG = 0.6                     # 'pop_normalize' / 'zscore': Hz added to each cell's SD
BASELINE_MIN = 30                 # 'rate': running-baseline window (minutes)
RATE_REG = 0.6                    # 'rate': Hz added to the baseline
BIN_FRAMES = 5                    # 100 ms bins

# assemblies
FACTORIZATION = 'seminmf'         # 'seminmf': signed weights, nonnegative activations, L1 on the weights
                                  # 'nmf'    : nonnegative weights and activations (NORMALIZE = 'rate' only)
L1_ALPHA = 0.02                   # 'seminmf': sparsity penalty on the weights (sklearn Lasso alpha, with
                                  # activations scaled to unit RMS); larger = sparser; 0 = plain semi-NMF
SEMINMF_ITER = 200                # 'seminmf': alternating updates for a full fit
EVENT_WINDOW = (-0.5, 0.5)        # s around check onset / perch arrival
BALANCE_TYPES = True              # each event type weighs equally in the NMF: every type is resampled to
                                  # the same number of events (the largest count, capped at
                                  # MAX_EVENTS_PER_TYPE), with replacement for types that have fewer
MAX_EVENTS_PER_TYPE = 200
MIN_EVENTS = 10                   # empty checks and visits; sessions with fewer are skipped
MIN_CACHED = 10                   # cached checks needed to include them in the NMF and to decode
                                  # cached vs empty; sessions with fewer still get assemblies from
                                  # empty checks and visits, and their reactivation rates and categories
N_ASSEMBLIES = None               # None: speckled cross-validation of the factorization; int: fixed
K_MAX = 8
N_REPS = 3
HOLDOUT_FRAC = 0.1
ASSOC_FRAC = 0.7                  # assembly is associated with an event type if its peak there is
                                  # at least this fraction of its largest peak (above the null floor)

ACTIVATION_ERR = 'sd'             # error bars on mean activation around events: 'sd' (spread across
                                  # events) or 'sem'

# reactivation events
N_NULL = 20
PEAK_PCT = 99                     # above this percentile of the free-time null ...
PEAK_FRAC = 0.20                  # ... and this fraction of the way from the null floor to the event peak
PEAK_MIN_GAP_S = 0.1              # merge events closer than this

# decoder (cached vs empty checks)
CLASSIFIER, C = 'logistic', 1.0
N_FOLDS = 5
TIME_MATCH_S = 60 * 5             # each cached check matched to empty checks within this window
MATCH_RATIO = 3                   # empty checks per cached check
DECODER_BIN = 'matched'           # which check-window decoder reads out a free-time vector:
                                  # 'matched' : the bin whose mean check vector (cached and empty weighted
                                  #             equally) it correlates with best, per reactivation
                                  # 'home'    : the bin where the assembly's mean activation over checks peaks
AUC_MIN = 0.6                     # decoder bins with cross-validated AUC below this carry no cached/empty
                                  # information: reactivations read out there are the internal control
N_NULL_DECODE = 500               # free bins with no active assembly, decoded as the null

RNG = np.random.default_rng(0)
TYPES = ['empty check', 'cached check', 'visit']
TYPE_COLORS = {'empty check': 'xkcd:apple green', 'cached check': 'xkcd:deep green', 'visit': 'xkcd:dark gray'}

# broad classes for the summary: which events an assembly is tied to
BROAD = {'empty': 'check-specific', 'cached': 'check-specific', 'checks': 'check-specific',
         'visit': 'visit-specific', 'all': 'checks and visits', 'empty+visit': 'checks and visits',
         'cached+visit': 'checks and visits'}
BROAD_COLORS = {'check-specific': 'xkcd:green', 'visit-specific': 'xkcd:gray',
                'checks and visits': 'xkcd:saffron'}

CATEGORY_COLORS = {'empty': 'xkcd:apple green', 'cached': 'xkcd:deep green', 'checks': 'xkcd:green',
                   'visit': 'xkcd:gray', 'all': 'xkcd:dark gray', 'empty+visit': 'xkcd:light mustard',
                   'cached+visit': 'xkcd:saffron'}
LEGEND_BELOW = ram.LEGEND_BELOW
LEGEND_KW = ram.LEGEND_KW


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def rate_matrices(spike_fr):
    '''
    Frame-level (cells, n_frames) and binned (cells, n_bins) rates, each cell
    divided by its running baseline and scaled to its binned 99th percentile.
    '''
    rate = spike_fr / DT
    baseline = np.stack([helpers.moving_avg(r, fs=FPS, window=BASELINE_MIN) for r in rate])
    F = rate / (baseline + RATE_REG)
    Xs = sa.bin_frames(F)
    scale = np.percentile(Xs, 99, axis=1, keepdims=True)
    scale[scale == 0] = 1
    return F / scale, np.clip(Xs / scale, 0, 1)


def norm_matrices(spike_fr):
    """ frame-level (cells, n_frames) and binned (cells, n_bins) activity, normalized as NORMALIZE """
    if NORMALIZE == 'rate':
        return rate_matrices(spike_fr)
    F = ram.normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG, sd_bin_frames=None, dt=DT)
    return F, sa.bin_frames(F)


def to_frames(A, n_frames):
    """ (k, n_bins) -> (k, n_frames) float32, each bin repeated BIN_FRAMES times """
    F = np.repeat(A, BIN_FRAMES, axis=1)
    return np.pad(F, ((0, 0), (0, n_frames - F.shape[1])), mode='edge').astype(np.float32)


def window_bins(width_frames):
    """ frame offsets [start, end) of consecutive width_frames bins spanning EVENT_WINDOW """
    w0, w1 = window_frames(*EVENT_WINDOW, DT)[:2]
    start = w0 + width_frames * np.arange((w1 - w0) // width_frames)
    return start, start + width_frames


def session_events(count_data, seed_struct, n_frames, periods, start, end):
    """
    Onsets and usable bins (n_bins, n_events) of empty checks, cached checks
    and visits for the bins [onset + start, onset + end). Events with no
    usable bin are dropped.
    """
    on, off, _, status = ram.fbd.get_event_times(count_data, seed_struct, 'check', max_check_dur=MAX_CHECK_DUR,
                                                 dt=DT, discovered_bait=DISCOVERED_BAIT)
    other_on, other_off = interaction_intervals(count_data, OVERLAP_WITH)
    pad = int(round(OVERLAP_PAD_S / DT))
    out = {}
    for typ, code in [('empty check', ram.fbd.SITE_EMPTY), ('cached check', ram.fbd.SITE_CACHED)]:
        i = np.flatnonzero((status == code) & events_in_bounds(on, start, end, n_frames) & in_periods(on, periods))
        out[typ] = (on[i], usable_bins(on[i], off[i], other_on, other_off, start, end, pad))

    # visits: perch arrivals with nothing else at the perch, window truncated to the stay
    v0, v1, _ = ram.fbd.get_visits_refined(count_data, n_frames, dt=DT, exclude_feeders=True, window=EVENT_WINDOW)
    perch_on = np.sort(np.asarray(count_data['newPerch']).astype(int))
    arrival = perch_on[np.searchsorted(perch_on, v0)]          # the one arrival inside each window
    i = np.flatnonzero(events_in_bounds(arrival, start, end, n_frames) & in_periods(arrival, periods))
    usable = (arrival[i][None] + start[:, None] >= v0[i][None]) & (arrival[i][None] + end[:, None] <= v1[i][None])
    out['visit'] = (arrival[i], usable)

    return {t: (o[u.any(axis=0)], u[:, u.any(axis=0)]) for t, (o, u) in out.items()}


def nan_unusable(x, usable):
    """ x (..., n_bins, n_events) with unusable bins set to nan """
    x = np.array(x, dtype=float)
    x[..., ~usable] = np.nan
    return x


# ---------------------------------------------------------------------------
# Assemblies
# ---------------------------------------------------------------------------
def seminmf_activation(X, Wf, G=None, n_iter=200):
    """
    Nonnegative activations G (n, k) of the columns of X (cells, n) on fixed
    signed weights Wf (cells, k), minimizing ||X - Wf G'||: multiplicative
    updates of Ding, Li & Jordan 2010 (semi-NMF).
    """
    pos, neg = (lambda M: (np.abs(M) + M) / 2), (lambda M: (np.abs(M) - M) / 2)
    XtW, WtW = X.T @ Wf, Wf.T @ Wf
    G = np.full((X.shape[1], Wf.shape[1]), 0.1) if G is None else G.copy()
    for _ in range(n_iter):
        G *= np.sqrt((pos(XtW) + G @ neg(WtW)) / (neg(XtW) + G @ pos(WtW) + 1e-12))
    return G


def fit_seminmf(X, k, init=None, n_iter=SEMINMF_ITER):
    """
    Sparse semi-NMF: X (cells, T) ~ Wf @ G', G >= 0, L1 on Wf. Alternates a
    lasso fit of the weights (sklearn Lasso, activations scaled to unit RMS so
    L1_ALPHA has a fixed meaning) with a multiplicative update of the
    activations. init: (Wf, G) to warm-start. Returns (Wf, G).
    """
    if init is None:
        U, S, Vt = randomized_svd(X, k, random_state=0)
        Wf, G = U * S, np.abs(Vt.T) + 1e-3
    else:
        Wf, G = init
    lasso = Lasso(alpha=L1_ALPHA, fit_intercept=False, max_iter=2000) if L1_ALPHA > 0 else None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for _ in range(n_iter):
            G = G / np.maximum(np.sqrt((G ** 2).mean(axis=0, keepdims=True)), 1e-12)
            Wf = (lasso.fit(G, X.T).coef_ if lasso is not None
                  else np.linalg.lstsq(G, X.T, rcond=None)[0].T)          # (cells, k)
            G = seminmf_activation(X, Wf, G, n_iter=1)
    return Wf, G


def seminmf_masked(X, train, k):
    """ sparse semi-NMF fit to the train entries only (hard-impute EM); returns the reconstruction """
    X_fill = np.where(train, X, X[train].mean())
    state = None
    for _ in range(sa.N_IMPUTE):
        state = fit_seminmf(X_fill, k, init=state, n_iter=SEMINMF_ITER if state is None else sa.N_INNER)
        X_hat = state[0] @ state[1].T
        X_fill = np.where(train, X, X_hat)
    return X_hat


def fit_assemblies(X, k):
    """
    Weights (cells, k) and an activation function (cells, n) -> (k, n), >= 0.
    Components the L1 penalty zeroed out entirely are dropped.
    """
    if FACTORIZATION == 'nmf':
        if NORMALIZE != 'rate':
            raise ValueError("FACTORIZATION = 'nmf' needs nonnegative data: NORMALIZE = 'rate'")
        load, transform = sa.fit_assemblies(X, k, 'nmf')
        return load.T, transform
    Wf, _ = fit_seminmf(X, k)
    Wf = Wf[:, np.abs(Wf).sum(axis=0) > 0]
    return Wf, lambda Y: seminmf_activation(Y, Wf).T


def n_assemblies(X, rng=RNG):
    """ rank by speckled cross-validation (or N_ASSEMBLIES); returns (k, test R^2 or None) """
    if N_ASSEMBLIES is not None:
        return N_ASSEMBLIES, None
    r2 = np.full((N_REPS, K_MAX), np.nan)
    for rep in range(N_REPS):
        held = rng.random(X.shape) < HOLDOUT_FRAC
        for k in range(1, K_MAX + 1):
            X_hat = (sa.fit_masked(X, ~held, k, 'nmf', seed=rep) if FACTORIZATION == 'nmf'
                     else seminmf_masked(X, ~held, k))
            r2[rep, k - 1] = sa.test_r2(X, X_hat, held)
    return sa.choose_k(r2), r2


def category(assoc):
    ''' assoc: bool over TYPES (empty, cached, visit) -> category name '''
    e, c, v = assoc
    if e and c and v:
        return 'all'
    if e and c:
        return 'checks'
    return '+'.join(n for n, a in zip(['empty', 'cached', 'visit'], assoc) if a)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------
def fit_decoders(E, usable, onsets, rng=RNG):
    """
    One cached-vs-empty decoder per time bin, on time-matched checks, using
    each check's usable bins only (as in decode_check_expectation).
    E, usable : dicts over the two check types of (n_bins, n_events, cells) / (n_bins, n_events).
    Returns (decoders, cross-validated AUC per bin); a bin with too few
    events of either class gets decoder None and AUC nan.
    """
    ia, ib = match_events(onsets['cached check'], onsets['empty check'], TIME_MATCH_S, MATCH_RATIO)
    X = np.concatenate([E['cached check'][:, ia], E['empty check'][:, ib]], axis=1)       # (n_bins, n_ev, cells)
    U = np.concatenate([usable['cached check'][:, ia], usable['empty check'][:, ib]], axis=1)
    y = np.r_[np.ones(len(ia), int), np.zeros(len(ib), int)]
    folds = list(StratifiedKFold(min(N_FOLDS, int(np.bincount(y).min())), shuffle=True,
                                 random_state=int(rng.integers(1e9))).split(np.zeros_like(y), y))
    decoders, auc = [], np.full(X.shape[0], np.nan)
    for t in range(X.shape[0]):
        pred = np.full(y.shape, np.nan)
        for tr, te in folds:
            tr, te = tr[U[t, tr]], te[U[t, te]]
            if min(np.sum(y[tr] == 1), np.sum(y[tr] == 0)) < 2 or te.size == 0:
                continue
            pred[te] = make_classifier(CLASSIFIER, C).fit(X[t, tr], y[tr]).predict_proba(X[t, te])[:, 1]
        auc[t] = score_predictions(y, pred, 'auc')
        ok = U[t]
        enough = min(np.sum(y[ok] == 1), np.sum(y[ok] == 0)) >= 2
        decoders.append(make_classifier(CLASSIFIER, C).fit(X[t, ok], y[ok]) if enough else None)
    return decoders, auc


# ---------------------------------------------------------------------------
# Per session
# ---------------------------------------------------------------------------
def analyze_session(data_dict, bird, session_id):
    data_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/"
    spike_fr = np.load(f'{data_dir}aligned_spikes.npy')
    cluster_ids = np.load(f'{data_dir}aligned_spikes_ids.npy')
    n_cells, n_frames = spike_fr.shape

    keep, reason = cell_filters.select_cells(
        data_dict[bird][session_id], n_cells, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
        min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
    if keep is None:
        print(f'  skipping {bird}_{session_id}: {reason}')
        return None
    fr_keep, _ = cell_filters.filter_cells(data_dict, bird, session_id, n_cells, **CELL_FILTERS)
    sel = keep & fr_keep
    spike_fr, cluster_ids = spike_fr[sel], cluster_ids[sel]
    n_cells = spike_fr.shape[0]
    if n_cells < MIN_CELLS:
        print(f'  skipping {bird}_{session_id}: {n_cells} cells (< MIN_CELLS)')
        return None

    # analysis periods (feeder closed, or the whole session)
    sess_info = dict(n_frames=n_frames, bird=bird, session_id=session_id)
    periods = analysis_periods(sess_info, 'feeder_closed' if FEEDER_CLOSED_ONLY else 'all',
                               SESSION_INFO_FILE, FPS, verbose=True)
    in_period = in_periods(np.arange(n_frames), periods)

    # events: checks by type and clean visits, with their usable bins
    seed_struct, count_data = ram.fbd.load_behavior_data(data_dir)
    b_start, b_end = window_bins(BIN_FRAMES)
    ev = session_events(count_data, seed_struct, n_frames, periods, b_start, b_end)
    onsets = {t: ev[t][0] for t in TYPES}
    usable = {t: ev[t][1] for t in TYPES}
    counts = {t: len(o) for t, o in onsets.items()}
    if min(counts['empty check'], counts['visit']) < MIN_EVENTS:
        print(f'  skipping {bird}_{session_id}: events {counts} (< MIN_EVENTS empty checks or visits)')
        return None
    decode = counts['cached check'] >= MIN_CACHED          # cached checks in the NMF, and decoding
    fit_types = TYPES if decode else ['empty check', 'visit']
    if not decode:
        print(f'  {bird}_{session_id}: {counts["cached check"]} cached checks (< MIN_CACHED): '
              f'assemblies from empty checks and visits, no decoding')

    # free time: outside every BUSY_WITH interaction (padded), within the analysis periods
    events = ram.load_session_events(data_dir, n_frames, dt=DT, max_check_dur=MAX_CHECK_DUR,
                                     visit_window=VISIT_WINDOW, busy_with=BUSY_WITH)
    pad = int(round(INTERACTION_PAD_S / DT))
    free_mask = ~ram.intervals_to_mask(*events['busy'], n_frames, pad_frames=pad) & in_period

    F, Xs = norm_matrices(spike_fr)
    clip = (lambda x: np.clip(x, 0, 1)) if NORMALIZE == 'rate' else (lambda x: x)
    E = {t: clip(event_vectors(F, onsets[t], b_start, b_end)) for t in TYPES}   # (n_bins, n_ev, cells)
    n_bins = len(b_start)

    # 1. NMF on the usable bins of each event type
    n_use = min(max(counts[t] for t in fit_types), MAX_EVENTS_PER_TYPE)
    use = {t: (np.sort(RNG.choice(counts[t], n_use, replace=counts[t] < n_use)) if BALANCE_TYPES
               else np.arange(counts[t])) for t in fit_types}
    X_ev = np.concatenate([E[t][:, use[t]][usable[t][:, use[t]]] for t in fit_types]).T   # (cells, usable bins)
    k, r2 = n_assemblies(X_ev)
    W, transform = fit_assemblies(X_ev, k)
    k = W.shape[1]
    if k == 0:
        print(f'  skipping {bird}_{session_id}: no assemblies (all weights zero; lower L1_ALPHA)')
        return None
    W = W / np.linalg.norm(W, axis=0, keepdims=True)                              # (cells, k)

    def curves(t):          # activation over usable bins of events of type t: mean, SD, SEM (k, n_bins)
        if counts[t] == 0:
            return (np.full((k, n_bins), np.nan),) * 3
        act = nan_unusable(transform(E[t].reshape(-1, n_cells).T).reshape(k, n_bins, counts[t]), usable[t])
        n = np.maximum(np.isfinite(act).sum(axis=2), 1)
        sd = np.nanstd(act, axis=2)
        return np.nanmean(act, axis=2), sd, sd / np.sqrt(n)

    # 2. free-time activation, null, thresholds
    A = transform(Xs)                                                  # (k, n_bins_session)
    free_bins = sa.bin_frames(free_mask[None].astype(float))[0] == 1
    Xf = Xs[:, free_bins]
    null = np.stack([transform(sa.shift_cells(Xf, n_cells)) for _ in range(N_NULL)])   # (N_NULL, k, n_free)
    thresh_null = np.percentile(null, PEAK_PCT, axis=(0, 2))
    floor = np.median(null, axis=(0, 2))
    curve_all = {t: curves(t) for t in TYPES}
    curve = {t: c[0] for t, c in curve_all.items()}
    curve_err = {t: c[1] if ACTIVATION_ERR == 'sd' else c[2] for t, c in curve_all.items()}
    peak_t = np.stack([curve[t].max(axis=1) - floor if t in fit_types else np.full(k, -np.inf)
                       for t in TYPES])                                     # (3, k), above floor
    peak = peak_t.max(axis=0) + floor
    thresh = np.maximum(thresh_null, floor + PEAK_FRAC * (peak - floor))

    # 3. association with event types, category; order by peak time relative to check onset
    assoc = (peak_t >= ASSOC_FRAC * peak_t.max(axis=0)) & (peak_t > 0)
    check_curve = sum(curve[t] for t in fit_types if t != 'visit')
    order_a = np.argsort(np.argmax(check_curve, axis=1), kind='stable')
    W, A, thresh, thresh_null, floor, peak = (W[:, order_a], A[order_a], thresh[order_a],
                                              thresh_null[order_a], floor[order_a], peak[order_a])
    null, assoc = null[:, order_a], assoc[:, order_a]
    curve = {t: c[order_a] for t, c in curve.items()}
    curve_err = {t: c[order_a] for t, c in curve_err.items()}
    cats = [category(assoc[:, a]) for a in range(k)]

    # 4. reactivation events (labeled everywhere; analysis uses the free-time ones)
    gap = max(1, int(round(PEAK_MIN_GAP_S / (DT * BIN_FRAMES))))
    everywhere = np.ones(A.shape[1], bool)
    found = [car.find_peaks(A[a], everywhere, thresh[a], gap) for a in range(k)]
    free_peaks = [f[0][free_bins[f[0]]] for f in found]
    free_min = free_bins.sum() * DT * BIN_FRAMES / 60
    rate = np.array([len(p) / free_min for p in free_peaks])
    strength = [(A[a, p] - floor[a]) / (peak[a] - floor[a]) for a, p in enumerate(free_peaks)]   # per event
    chance = 1 - PEAK_PCT / 100
    excess = (A[:, free_bins] > thresh_null[:, None]).mean(axis=1) / chance

    # 5. decoder (only with enough cached checks)
    auc = home = null_delta = None
    react = []
    if decode:
        decoders, auc = fit_decoders(E, usable, onsets)
        dec_bins = np.flatnonzero([d is not None for d in decoders])
        home = np.array([dec_bins[np.argmax(c[dec_bins])] for c in curve['empty check'] + curve['cached check']])
        # mean check vector per bin, cached and empty weighted equally: (cells, n_bins)
        ref = np.mean([np.nanmean(nan_unusable(np.moveaxis(E[t], 2, 0), usable[t]), axis=2)
                       for t in ('cached check', 'empty check')], axis=0)[:, dec_bins]
        ref = (ref - ref.mean(axis=0)) / ref.std(axis=0)

        def matched_bin(V):
            ''' decoder bin whose mean check vector each column of V correlates with best '''
            Vz = (V - V.mean(axis=0)) / (V.std(axis=0) + 1e-12)
            return dec_bins[np.argmax(Vz.T @ ref, axis=1)]

        def read_out(V, bins):
            ''' P(cached) of each column of V from the decoder of its bin '''
            p = np.full(V.shape[1], np.nan)
            for b in np.unique(bins):
                p[bins == b] = decoders[b].predict_proba(V[:, bins == b].T)[:, 1]
            return p

        # null: free bins with no assembly above chance, away from every reactivation;
        # its mean P(cached) under each decoder is that decoder's reference
        quiet = free_bins & np.all(A < thresh_null[:, None], axis=0)
        for p in free_peaks:
            for d in range(-gap, gap + 1):
                quiet[np.clip(p + d, 0, quiet.size - 1)] = False
        quiet_bins = np.flatnonzero(quiet)
        V_null = Xs[:, RNG.choice(quiet_bins, min(N_NULL_DECODE, quiet_bins.size), replace=False)]
        null_mean = np.full(n_bins, np.nan)
        for b in dec_bins:
            null_mean[b] = decoders[b].predict_proba(V_null.T)[:, 1].mean()
        null_bins_matched = matched_bin(V_null)
        null_delta = read_out(V_null, null_bins_matched) - null_mean[null_bins_matched]   # spread of the null itself

        react = []
        for a, p in enumerate(free_peaks):
            V = Xs[:, p]
            bins = np.full(len(p), home[a]) if DECODER_BIN == 'home' else matched_bin(V)
            pc = read_out(V, bins)
            react.append(dict(bin=bins, p=pc, delta=pc - null_mean[bins], informative=auc[bins] >= AUC_MIN))

    # GUI file
    starts = [f[1] * BIN_FRAMES for f in found]
    ends = [f[2] * BIN_FRAMES for f in found]
    np.save(f'{data_dir}{GUI_FILE}',
            dict(cluster_ids=cluster_ids, weights=W, R=to_frames(A, n_frames),
                 thresh=thresh, peaks=[f[0] * BIN_FRAMES for f in found], event_starts=starts, event_ends=ends,
                 free_mask=free_mask, window=EVENT_WINDOW, categories=cats))

    # PSTH (frame level, usable frames only) for the figure: cells sorted on
    # alternate empty checks, empty checks plotted on the other half
    f_start, f_end = window_bins(1)
    norm = gaussian_filter1d(ram.normalize_rates(spike_fr, how='pop_normalize', std_reg=0.6,
                                                 sd_bin_frames=None, dt=DT), 2, axis=1)
    ev_f = session_events(count_data, seed_struct, n_frames, periods, f_start, f_end)

    def psth(t, idx):
        o, u = ev_f[t][0][idx], ev_f[t][1][:, idx]
        return np.nanmean(nan_unusable(np.moveaxis(event_vectors(norm, o, f_start, f_end), 2, 0), u), axis=2)

    n_e = len(ev_f['empty check'][0])
    order = np.argsort(np.argmax(psth('empty check', np.arange(0, n_e, 2)), axis=1))
    psth_by = {'empty check': psth('empty check', np.arange(1, n_e, 2)),
               'cached check': (psth('cached check', slice(None)) if len(ev_f['cached check'][0])
                             else np.full((n_cells, len(f_start)), np.nan)),
               'visit': psth('visit', slice(None))}

    d = [np.mean(r_['delta'][r_['informative']]) if r_['informative'].any() else np.nan for r_ in react]
    print(f'  {bird}_{session_id}: {n_cells} cells, events {counts}, {k} assemblies '
          f'({", ".join(cats)}); reactivations per free min: {", ".join(f"{r:.1f}" for r in rate)}'
          + (f'; P(cached) - null, informative reactivations: {", ".join(f"{x:+.2f}" for x in d)} '
             f'({DECODER_BIN} bins)' if decode else ''))

    return dict(bird=bird, session_id=session_id, n_cells=n_cells, k=k, r2=r2, W=W, order=order,
                psth=psth_by, psth_t=(f_start + 0.5) * DT, curve=curve, curve_err=curve_err,
                bin_t=EVENT_WINDOW[0] + (np.arange(n_bins) + 0.5) * BIN_FRAMES * DT,
                assoc=assoc, cats=cats, rate=rate, strength=strength, excess=excess,
                decode=decode, fit_types=fit_types, auc=auc, home=home, react=react, null_delta=null_delta,
                counts=counts, free_min=free_min)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_session(res, save_path):
    """
    Row 1: PSTH of visits, empty checks and cached checks (cells sorted by peak
    time on alternate empty checks, plotted on the others; shared color
    scale), and the assembly weights in the same cell order, assemblies
    ordered by peak time relative to check onset.
    Row 2: each assembly's activation around the event above it (mean and
    {ACTIVATION_ERR} across events, shared y), and, per assembly, reactivations
    per free minute and reactivation peak / max event peak (the PEAK_FRAC ratio).
    Row 3 (sessions with enough cached checks): P(cached) - null per assembly;
    decoder AUC over the check window; where reactivations were read out;
    distribution of P(cached) - null.
    """
    k, order, cmap = res['k'], res['order'], plt.get_cmap('tab10')
    colors = [cmap(a % 10) for a in range(k)]
    plot_types = ['visit', 'empty check', 'cached check']
    n_rows = 3 if res['decode'] else 2
    f = plt.figure(figsize=(18, 4.4 * n_rows))
    gs = f.add_gridspec(n_rows, 4, wspace=0.4, hspace=0.6, top=0.93)
    t, tb = res['psth_t'], res['bin_t']
    v = max(np.nanpercentile(np.abs(p), 99) for p in res['psth'].values() if np.isfinite(p).any())

    def color_ticks(ax):            # assembly tick labels in each assembly's color
        ax.set_xticks(range(k))
        ax.set_xticklabels([str(a) for a in range(k)])
        for lab, c in zip(ax.get_xticklabels(), colors):
            lab.set_color(c)

    # row 1: PSTHs and weights
    top = []
    for j, typ in enumerate(plot_types):
        a = f.add_subplot(gs[0, j], sharey=top[0] if top else None)
        a.imshow(res['psth'][typ][order], aspect='auto', cmap='bwr', vmin=-v, vmax=v,
                 extent=[t[0], t[-1], len(order), 0])
        a.axvline(0, color='k', ls='--', lw=1)
        note = '' if typ in res['fit_types'] else ', < MIN_CACHED'
        a.set_title(f"{typ} (n={res['counts'][typ]}{note})", fontsize=9, loc='left', color=TYPE_COLORS[typ])
        a.set_xlabel('time from onset (s)')
        if j == 0:
            a.set_ylabel('cell (sorted by peak on alternate\nempty checks)')
        top.append(a)
    a = f.add_subplot(gs[0, 3], sharey=top[0])
    wmax = np.abs(res['W']).max()
    im = a.imshow(res['W'][order], aspect='auto', cmap='RdBu_r', vmin=-wmax, vmax=wmax,
                  extent=[-0.5, k - 0.5, len(order), 0])
    color_ticks(a)
    a.set_xticklabels([f'{i}\n{c}' for i, c in enumerate(res['cats'])], fontsize=7)
    a.set_xlabel('assembly (by peak time in checks)')
    f.colorbar(im, ax=a, fraction=0.05, pad=0.04, label='weight')

    # row 2: activation around each event type, under its PSTH
    lo = min(np.nanmin(res['curve'][x] - res['curve_err'][x]) for x in plot_types if np.isfinite(res['curve'][x]).any())
    hi = max(np.nanmax(res['curve'][x] + res['curve_err'][x]) for x in plot_types if np.isfinite(res['curve'][x]).any())
    dx = 0.012 * (np.arange(k) - (k - 1) / 2)         # small offsets so error bars don't overlap
    for j, typ in enumerate(plot_types):
        a = f.add_subplot(gs[1, j], sharex=top[j])
        for i in range(k):
            a.errorbar(tb + dx[i], res['curve'][typ][i], res['curve_err'][typ][i], fmt='o-', ms=3, lw=1.2,
                       capsize=0, elinewidth=0.8, color=colors[i])
        a.axvline(0, color='k', ls='--', lw=1)
        a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        a.set_xlabel('time from onset (s)')
        if j == 0:
            a.set_ylabel(f'activation (mean +/- {ACTIVATION_ERR.upper()})')
        a.spines[['top', 'right']].set_visible(False)

    sub = gs[1, 3].subgridspec(2, 1, hspace=0.7)
    a = f.add_subplot(sub[0])
    a.bar(range(k), res['rate'], 0.6, color=colors)
    color_ticks(a); a.set_ylabel('reactivations\nper free minute', fontsize=8)
    a.spines[['top', 'right']].set_visible(False)
    a = f.add_subplot(sub[1])
    m = [np.mean(x) if len(x) else np.nan for x in res['strength']]
    sd = [np.std(x) if len(x) else np.nan for x in res['strength']]
    a.bar(range(k), m, 0.6, color=colors, yerr=sd, capsize=3)
    a.axhline(PEAK_FRAC, color='k', ls=':', lw=1)
    color_ticks(a); a.set_xlabel('assembly')
    a.set_ylabel('reactivation peak /\nmax event peak', fontsize=8)
    a.spines[['top', 'right']].set_visible(False)

    if res['decode']:
        # row 3, column 1: P(cached) - null per assembly
        a = f.add_subplot(gs[2, 0])
        for i in range(k):
            r_ = res['react'][i]
            for inf, x, mfc in [(True, i - 0.12, colors[i]), (False, i + 0.12, 'none')]:
                dlt = r_['delta'][r_['informative'] == inf]
                if dlt.size:
                    a.errorbar(x, dlt.mean(), dlt.std() / np.sqrt(dlt.size), fmt='o', color=colors[i], mfc=mfc)
        a.errorbar([], [], fmt='o', color='k', label=f'read out at AUC >= {AUC_MIN}')
        a.errorbar([], [], fmt='o', color='k', mfc='none', label='read out at AUC below (control)')
        a.axhline(0, color='k', lw=0.5)
        color_ticks(a); a.set_xlabel('assembly'); a.set_ylabel('P(cached) - null\n(mean +/- SEM)')
        a.legend(**LEGEND_BELOW); a.spines[['top', 'right']].set_visible(False)

        # column 2: decoder AUC over the check window (under the empty-check column)
        a = f.add_subplot(gs[2, 1], sharex=top[1])
        a.plot(tb, res['auc'], 'k.-', label='cached vs empty (cross-validated)')
        a.axhline(0.5, color='k', lw=0.5); a.axhline(AUC_MIN, color='k', ls=':', lw=1, label='AUC_MIN')
        a.axvline(0, color='k', ls='--', lw=1)
        a.set_xlabel('time from check onset (s)'); a.set_ylabel('decoder AUC')
        a.legend(**LEGEND_BELOW); a.spines[['top', 'right']].set_visible(False)

        # column 3: where each assembly's reactivations were read out
        a = f.add_subplot(gs[2, 2], sharex=top[2])
        for i in range(k):
            frac = np.bincount(res['react'][i]['bin'], minlength=len(tb)) / max(len(res['react'][i]['bin']), 1)
            a.step(tb, frac, where='mid', color=colors[i], lw=1.5)
        a.axvline(0, color='k', ls='--', lw=1)
        a.set_ylim(0, 1)
        a.set_xlabel('time from check onset (s)')
        a.set_ylabel(f'fraction of reactivations\nread out at bin ({DECODER_BIN})')
        a.spines[['top', 'right']].set_visible(False)

        # column 4: distribution of P(cached) - null
        a = f.add_subplot(gs[2, 3])
        d_inf = np.concatenate([r_['delta'][r_['informative']] for r_ in res['react']])
        d_ctl = np.concatenate([r_['delta'][~r_['informative']] for r_ in res['react']])
        bins = np.linspace(-1, 1, 41)          # P(cached) - null spans -1..1; nothing falls outside
        a.hist(res['null_delta'], bins=bins, density=True, color='xkcd:light gray', label='null (no assembly active)')
        if d_ctl.size:
            a.hist(d_ctl, bins=bins, density=True, histtype='step', lw=1.2, color='xkcd:gray', label='control reactivations')
        if d_inf.size:
            a.hist(d_inf, bins=bins, density=True, histtype='step', lw=1.5, color='k', label='informative reactivations')
        a.axvline(0, color='k', lw=0.5)
        a.set_xlabel('P(cached) - null  (> 0: cached-like)'); a.set_ylabel('density')
        a.legend(**LEGEND_BELOW); a.spines[['top', 'right']].set_visible(False)

    for a in top:
        a.spines[['top', 'right']].set_visible(False)
    fit = 'empty checks, cached checks and visits' if res['decode'] else 'empty checks and visits'
    f.suptitle(f"{res['bird']}_{res['session_id']}: {res['n_cells']} cells, {k} {FACTORIZATION} assemblies "
               f"({NORMALIZE}) from {fit}" + (', feeder closed' if FEEDER_CLOSED_ONLY else ''),
               fontsize=11, y=0.985)
    f.savefig(save_path, dpi=200, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    plt.close(f)


def plot_summary(results, save_path):
    '''
    (a) reactivations per free minute per session, stacked by whether the
    assembly is check-specific, visit-specific or shared (all sessions); (b) P(cached) reactivation - null per session, informative vs
    uninformative (control) assemblies; (c) per-assembly P(cached) difference,
    all sessions; (d) number of assemblies per category.
    '''
    sess = [f"{r['bird']}_{r['session_id']}" for r in results]
    y = np.arange(len(sess))
    dec = [r for r in results if r['decode']]            # sessions with enough cached checks to decode
    sess_d = [f"{r['bird']}_{r['session_id']}" for r in dec]
    y_d = np.arange(len(dec))
    f, ax = plt.subplots(2, 2, figsize=(12, max(7, 0.35 * len(sess) * 2 + 3)),
                         gridspec_kw={'wspace': 0.75, 'hspace': 0.45})

    left = np.zeros(len(sess))
    for cls, color in BROAD_COLORS.items():
        vals = np.array([sum(rt for rt, c in zip(r['rate'], r['cats']) if BROAD.get(c) == cls) for r in results])
        if vals.any():
            ax[0, 0].barh(y, vals, left=left, color=color, label=cls)
            left += vals
    ax[0, 0].set_yticks(y); ax[0, 0].set_yticklabels(sess, fontsize=7); ax[0, 0].invert_yaxis()
    ax[0, 0].set_xlabel('reactivations per free minute, by assembly type'); ax[0, 0].legend(**LEGEND_KW)

    def diff(r, informative):
        ''' mean P(cached) - null over the session's reactivations (each counts once) '''
        d = np.concatenate([r_['delta'][r_['informative'] == informative] for r_ in r['react']])
        return d.mean() if d.size else np.nan
    ax[0, 1].barh(y_d - 0.2, [diff(r, True) for r in dec], 0.4, color='k', label=f'read out at AUC >= {AUC_MIN}')
    ax[0, 1].barh(y_d + 0.2, [diff(r, False) for r in dec], 0.4, color='xkcd:light gray',
                  label='read out at AUC below (control)')
    ax[0, 1].axvline(0, color='k', lw=0.5)
    ax[0, 1].set_yticks(y_d); ax[0, 1].set_yticklabels(sess_d, fontsize=7); ax[0, 1].invert_yaxis()
    ax[0, 1].set_title(f'{len(dec)} sessions with >= {MIN_CACHED} cached checks', fontsize=9, loc='left')
    ax[0, 1].set_xlabel('P(cached) - null, mean over reactivations\n(> 0: more like cached checks)')
    ax[0, 1].legend(**LEGEND_KW)

    def per_assembly(informative):
        out = []
        for r in dec:
            for r_ in r['react']:
                d = r_['delta'][r_['informative'] == informative]
                if d.size:
                    out.append(d.mean())
        return out
    d_inf, d_ctl = per_assembly(True), per_assembly(False)
    lim = max(0.05, np.nanmax(np.abs(d_inf + d_ctl))) if d_inf + d_ctl else 0.5
    bins = np.linspace(-lim, lim, 21)
    ax[1, 0].hist(d_ctl, bins=bins, color='xkcd:light gray', label=f'control read-outs (n={len(d_ctl)})')
    ax[1, 0].hist(d_inf, bins=bins, histtype='step', lw=1.5, color='k', label=f'informative read-outs (n={len(d_inf)})')
    ax[1, 0].axvline(0, color='k', lw=0.5)
    ax[1, 0].set_xlabel('P(cached) - null, mean per assembly'); ax[1, 0].set_ylabel('assemblies')
    ax[1, 0].legend(**LEGEND_BELOW)

    cats = [c for c in CATEGORY_COLORS if any(c in r['cats'] for r in results)]
    ax[1, 1].bar(range(len(cats)), [sum(r['cats'].count(c) for r in results) for c in cats],
                 color=[CATEGORY_COLORS[c] for c in cats])
    ax[1, 1].set_xticks(range(len(cats))); ax[1, 1].set_xticklabels(cats, rotation=30, ha='right')
    ax[1, 1].set_ylabel('assemblies (all sessions)')
    for a in ax.ravel():
        a.spines[['top', 'right']].set_visible(False)
    f.suptitle(f'{len(results)} sessions, {FACTORIZATION} assemblies ({NORMALIZE}) from checks and visits, '
               f'window {EVENT_WINDOW} s'
               + (', feeder closed' if FEEDER_CLOSED_ONLY else ''),
               fontsize=10, y=1.0)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    plt.show()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)
    data_dict = np.load(DATA_FILE, allow_pickle=True).item()

    results = []
    for bird in data_dict:
        print(f'\n{bird}')
        for session_id in data_dict[bird]['all_sessions']:
            pre = data_dict[bird][session_id]['preprocessed_data']
            if not (('behavior' in pre) and ('ephys' in pre)):
                continue
            res = analyze_session(data_dict, bird, session_id)
            if res is None:
                continue
            results.append(res)
            plot_session(res, f'{SAVE_DIR}{bird}_{session_id}_check_visit_reactivation.png')

    if results:
        plot_summary(results, f'{SAVE_DIR}check_visit_reactivation_summary.png')
        np.save(f'{SAVE_DIR}check_visit_reactivation_results.npy',
                {f"{r['bird']}_{r['session_id']}": r for r in results})

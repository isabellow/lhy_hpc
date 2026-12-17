"""
Cell assemblies from the whole session, not just checks.

Following Low, Williams & Giocomo 2021 (Neuron, Fig 3C and STAR Methods):

  1. Data matrix X (channels x time bins) over the whole session, DATA =
       'rate'      : each cell's firing rate divided by its running baseline
                     (BASELINE_MIN running mean, + RATE_REG Hz) so slow drift
                     is removed, binned, scaled by its 99th percentile and
                     clipped to [0, 1] (one channel per cell)
       'rectified' : each cell's z-scored normalized rate split into an 'up'
                     and a 'down' channel, so suppression is representable
     Both are nonnegative, as NMF requires.
  2. Three models of increasing constraint, fit to the same X:
       PCA     - uncentered PCA (truncated SVD), no constraint
       NMF     - nonnegative loadings and time courses
       k-means - KMEANS_CLUSTER = 'cells': each cell belongs to exactly one
                 assembly; 'bins': each time bin is in exactly one network
                 state (the Low et al. constraint, applied to time bins)
     plus k-means on shuffled data: a random rotation across cells ('cells'),
     or independent circular shifts of each cell ('bins'), which keep each
     cell's statistics but destroy the discrete structure.
  3. Speckled cross-validation (Williams 2018,
     alexhwilliams.info/itsneuronalblog/2018/02/26/crossval/): hold out
     HOLDOUT_FRAC of the (cell, bin) entries, fit each model to the rest,
     score uncentered R^2 on the held-out entries, for ranks 1..K_MAX and
     N_REPS holdouts. Fitting with missing entries uses hard-impute EM.
  4. ASSEMBLY_METHOD is refit to all of X. With RUN_CV, the number of
     assemblies is chosen by cross-validation (smallest k within one SD of
     the best). Without it (fast), K_MAX components are fit and kept if their
     activation is above the null's PEAK_PCT percentile more than
     KEEP_ABOVE_FRAC of the time (chance: 1 - PEAK_PCT / 100).
  5. Events: runs where an assembly's activation exceeds both the PEAK_PCT
     percentile of a null (each cell circularly shifted over the session) and
     PEAK_MAX_FRAC of the way from the null floor to the assembly's own
     maximum. Labeled everywhere, free and busy time alike, and saved to
     <data_dir>GUI_FILE for run_spike_video_gui.py.
  6. Comparison with the check assemblies: |cosine similarity| between these
     weights and those in <data_dir>CHECK_ASSEMBLY_FILE, if present.
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ortho_group
from sklearn.decomposition import NMF
from sklearn.cluster import KMeans
from sklearn.utils.extmath import randomized_svd
from sklearn.exceptions import ConvergenceWarning

# this script lives in neural/; helpers in utils/ and behavior/
import sys
sys.path.append("..//utils/")
sys.path.append("..//behavior/")

import helpers
import remote_activation_mua as ram
import check_assembly_reactivation as car          # standardize, rectify, find_peaks
from event_psth import window_frames, event_psth
import cell_filters

# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SAVE_DIR = "../figures/remote_activation/session_assemblies/"

FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5
VISIT_WINDOW = (-0.5, 0.1)
INTERACTION_PAD_S = 0.1           # free time = outside every BUSY_WITH interval, padded
BUSY_WITH = ('site', 'feeder', 'eating', 'visit')
CHECK_TYPES = ('cached check', 'empty check')

NORMALIZE = 'pop_normalize'
STD_REG = 0.6
SD_BIN_FRAMES = None

LHY_ONLY = True
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 6]
MIN_WIDTH_MS = 0
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')
MIN_CELLS = 10

# data matrix
DATA = 'rate'                     # 'rate': one nonnegative channel per cell; 'rectified': up / down channels
BASELINE_MIN = 30                 # 'rate': running-baseline window (minutes), as in pop_normalize
RATE_REG = 0.6                    # 'rate': Hz added to the baseline, so near-silent cells don't blow up
BIN_FRAMES = 5                    # frames per time bin (5 = 100 ms)

# model comparison / cross-validation
RUN_CV = False                    # True: cross-validate ranks 1..K_MAX (slow) and choose k from it.
                                  # False: fit K_MAX components, keep those above the null more than
                                  # KEEP_ABOVE_FRAC of the time (no model comparison figure)
KEEP_ABOVE_FRAC = 0.015            # RUN_CV = False: keep a component if its activation exceeds the null's
                                  # PEAK_PCT percentile in more than this fraction of bins
K_MAX = 8                         # ranks 1..K_MAX (RUN_CV), or components fit (RUN_CV = False)
N_REPS = 5                        # random speckled holdouts per rank
HOLDOUT_FRAC = 0.1                # fraction of (cell, bin) entries held out
N_IMPUTE = 20                     # EM iterations when fitting with held-out entries
N_INNER = 10                      # NMF updates per EM iteration
COMPARE_K = 4                     # rank used for the across-session model comparison

# assemblies
ASSEMBLY_METHOD = 'nmf'           # 'nmf' or 'kmeans': choose after looking at the model comparison
KMEANS_CLUSTER = 'bins'           # 'bins': discrete network states (each time bin in one state);
                                  # 'cells': discrete assemblies (each cell in one assembly)
N_NULL = 20                       # circular-shift nulls for the event threshold
PEAK_PCT = 99                     # event = activation above this percentile of its null ...
PEAK_MAX_FRAC = 0.25              # ... and this fraction of the way from the null floor (median) to the
                                  # assembly's own maximum (PEAK_MAX_PCT percentile); None = null only.
                                  # Not used for k-means states, whose activation is 0 or 1
PEAK_MAX_PCT = 99.9               # robust 'maximum' of an assembly's activation over the session
PEAK_MIN_GAP_S = 0.1              # merge events closer than this
PSTH_WINDOW = (-0.5, 0.5)         # s around check onset, for the check PSTH and activation panels

GUI_FILE = 'session_assemblies.npy'               # written per session, read by run_spike_video_gui.py
CHECK_ASSEMBLY_FILE = 'assembly_reactivation.npy' # from check_assembly_reactivation.py, for comparison

RNG = np.random.default_rng(0)
MODEL_COLORS = {'PCA': 'k', 'NMF': 'xkcd:scarlet', 'k-means': 'xkcd:goldenrod',
                'k-means shuffle': 'xkcd:gray'}
LEGEND_BELOW = ram.LEGEND_BELOW


# ---------------------------------------------------------------------------
# Data matrix
# ---------------------------------------------------------------------------
def bin_frames(Y):
    """ (n, n_frames) -> (n, n_bins), averaged over BIN_FRAMES frames """
    n_bins = Y.shape[1] // BIN_FRAMES
    return Y[:, :n_bins * BIN_FRAMES].reshape(Y.shape[0], n_bins, BIN_FRAMES).mean(axis=2)


def session_matrix(spike_fr, norm_fr):
    """ nonnegative (channels, n_bins) matrix for the whole session (see DATA) """
    if DATA == 'rate':
        rate = spike_fr / DT
        baseline = np.stack([helpers.moving_avg(r, fs=FPS, window=BASELINE_MIN) for r in rate])
        Xb = bin_frames(rate / (baseline + RATE_REG))
        scale = np.percentile(Xb, 99, axis=1, keepdims=True)
        scale[scale == 0] = 1
        return np.clip(Xb / scale, 0, 1)
    if DATA == 'rectified':
        return car.rectify(bin_frames(car.standardize(norm_fr)))
    raise ValueError(f'unknown DATA {DATA!r}')


def cell_weights(loadings, n_cells):
    """ (k, channels) loadings -> (n_cells, k) unit-norm weights; up minus down for 'rectified' """
    W = loadings.T if DATA == 'rate' else (loadings[:, :n_cells] - loadings[:, n_cells:]).T
    return W / np.linalg.norm(W, axis=0, keepdims=True)


# ---------------------------------------------------------------------------
# Models: one fit to a complete matrix, and a fit with held-out entries
# ---------------------------------------------------------------------------
def fit_once(X, k, model, state=None, seed=0):
    '''
    Rank-k fit of the complete matrix X (channels x bins). Returns the
    reconstruction and a state that warm-starts the next call.
    '''
    if model == 'pca':                                   # uncentered PCA = truncated SVD
        U, S, Vt = randomized_svd(X, k, random_state=seed)
        return (U * S) @ Vt, None
    if model == 'nmf':                                   # X.T = time activation (bins x k) @ loadings (k x channels)
        if state is None:
            nmf = NMF(k, init='nndsvda', max_iter=N_INNER, random_state=seed)
            A = nmf.fit_transform(X.T)
        else:
            nmf = NMF(k, init='custom', max_iter=N_INNER)
            A = nmf.fit_transform(X.T, W=state[0], H=state[1])
        return (A @ nmf.components_).T, (A, nmf.components_)
    if model == 'kmeans':                                # 'cells': cluster rows; 'bins': cluster columns
        Y = X if KMEANS_CLUSTER == 'cells' else X.T
        km = (KMeans(k, n_init=10, random_state=seed) if state is None
              else KMeans(k, init=state, n_init=1))
        km.fit(Y)
        Y_hat = km.cluster_centers_[km.labels_]
        return (Y_hat if KMEANS_CLUSTER == 'cells' else Y_hat.T), km.cluster_centers_
    raise ValueError(f'unknown model {model!r}')


def fit_masked(X, train, k, model, seed=0):
    ''' fit using only entries where train is True (hard-impute EM); returns the reconstruction '''
    X_fill = np.where(train, X, X[train].mean())
    state = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for _ in range(N_IMPUTE):
            X_hat, state = fit_once(X_fill, k, model, state, seed)
            X_fill = np.where(train, X, X_hat)
    return X_hat


def test_r2(X, X_hat, held):
    ''' uncentered R^2 on the held-out entries '''
    return 1 - ((X - X_hat)[held] ** 2).sum() / (X[held] ** 2).sum()


def cross_validate(X, n_cells, rng=RNG):
    ''' test R^2, (N_REPS, K_MAX), for PCA, NMF, k-means and k-means on shuffled data '''
    n_ch, n_bins = X.shape
    r2 = {m: np.full((N_REPS, K_MAX), np.nan) for m in MODEL_COLORS}
    for rep in range(N_REPS):
        held_cell = rng.random((n_cells, n_bins)) < HOLDOUT_FRAC
        held = np.tile(held_cell, (n_ch // n_cells, 1))   # a cell's up and down channels together
        X_shuf = shuffled(X, n_cells, rng)
        for k in range(1, K_MAX + 1):
            for name, data, model in [('PCA', X, 'pca'), ('NMF', X, 'nmf'),
                                      ('k-means', X, 'kmeans'), ('k-means shuffle', X_shuf, 'kmeans')]:
                X_hat = fit_masked(data, ~held, k, model, seed=rep)
                r2[name][rep, k - 1] = test_r2(data, X_hat, held)
        print(f'      holdout {rep + 1}/{N_REPS} done')
    return r2


def shuffled(X, n_cells, rng=RNG):
    """ k-means control: rotate across cells ('cells') or shift each cell in time ('bins') """
    if KMEANS_CLUSTER == 'cells':
        return ortho_group.rvs(X.shape[0], random_state=int(rng.integers(1 << 31))) @ X
    return shift_cells(X, n_cells, rng)


def in_sample_r2(X, n_cells, rng=RNG):
    """
    R^2 of each model fit to ALL of X, ranks 1..K_MAX, as (1, K_MAX) per model.
    Fast (no holdout), so it can't choose k (it only grows with rank), but it
    shows how much each constraint costs at a given rank: PCA >= NMF >= k-means.
    """
    X_shuf = shuffled(X, n_cells, rng)
    r2 = {m: np.full((1, K_MAX), np.nan) for m in MODEL_COLORS}
    frac = lambda Y, Y_hat: 1 - ((Y - Y_hat) ** 2).sum() / (Y ** 2).sum()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for k in range(1, K_MAX + 1):
            U, S, Vt = randomized_svd(X, k, random_state=0)
            r2['PCA'][0, k - 1] = frac(X, (U * S) @ Vt)
            nmf = NMF(k, init='nndsvda', max_iter=300, random_state=0)
            r2['NMF'][0, k - 1] = frac(X, (nmf.fit_transform(X.T) @ nmf.components_).T)
            r2['k-means'][0, k - 1] = frac(X, fit_once(X, k, 'kmeans')[0])
            r2['k-means shuffle'][0, k - 1] = frac(X_shuf, fit_once(X_shuf, k, 'kmeans')[0])
    return r2


def choose_k(r2):
    ''' smallest rank whose mean test R^2 is within one SD (over holdouts) of the best '''
    m, s = r2.mean(axis=0), r2.std(axis=0)
    best = int(np.argmax(m))
    return int(np.flatnonzero(m >= m[best] - s[best])[0]) + 1


# ---------------------------------------------------------------------------
# Assemblies on the full data
# ---------------------------------------------------------------------------
def fit_assemblies(X, k, method=None):
    """
    Returns loadings (k, channels) and an activation function mapping any
    (channels, bins) matrix to (k, bins), with the loadings fixed:
      nmf              nonnegative least squares on the fixed patterns
      kmeans, cells    mean of the assembly's member channels
      kmeans, bins     1 when the bin is in that state, else 0
    """
    method = method or ASSEMBLY_METHOD
    if method == 'nmf':
        nmf = NMF(k, init='nndsvda', max_iter=1000, random_state=0).fit(X.T)
        return nmf.components_, lambda Y: nmf.transform(Y.T).T
    if method == 'kmeans' and KMEANS_CLUSTER == 'cells':
        km = KMeans(k, n_init=20, random_state=0).fit(X)
        onehot = np.stack([km.labels_ == j for j in range(k)]).astype(float)
        return onehot, lambda Y: (onehot @ Y) / onehot.sum(axis=1, keepdims=True)
    if method == 'kmeans' and KMEANS_CLUSTER == 'bins':
        km = KMeans(k, n_init=20, random_state=0).fit(X.T)
        return km.cluster_centers_, lambda Y: (km.predict(Y.T)[None, :] == np.arange(k)[:, None]).astype(float)
    raise ValueError(f'unknown ASSEMBLY_METHOD {method!r}')


def shift_cells(X, n_cells, rng=RNG):
    """ circularly shift each cell (all its channels together) by its own random lag """
    lags = np.tile(rng.integers(X.shape[1], size=n_cells), X.shape[0] // n_cells)
    return np.stack([np.roll(x, lag) for x, lag in zip(X, lags)])


def to_frames(A, n_frames):
    ''' (k, n_bins) -> (k, n_frames), each bin repeated BIN_FRAMES times '''
    F = np.repeat(A, BIN_FRAMES, axis=1)
    return np.pad(F, ((0, 0), (0, n_frames - F.shape[1])), mode='edge')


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

    events = ram.load_session_events(data_dir, n_frames, dt=DT, max_check_dur=MAX_CHECK_DUR,
                                     visit_window=VISIT_WINDOW, busy_with=BUSY_WITH)
    pad = int(round(INTERACTION_PAD_S / DT))
    free_mask = ~ram.intervals_to_mask(*events['busy'], n_frames, pad_frames=pad)
    check_on = np.sort(np.concatenate([events[t] for t in CHECK_TYPES]))

    norm_fr = ram.normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG,
                                  sd_bin_frames=SD_BIN_FRAMES, dt=DT)
    X = session_matrix(spike_fr, norm_fr)
    print(f'  {bird}_{session_id}: {n_cells} cells, {X.shape[1]} bins of {BIN_FRAMES * 1000 // FPS} ms'
          + (f'; cross-validating ranks 1-{K_MAX}' if RUN_CV else f'; fitting {K_MAX} components'))

    # 1. number of assemblies: cross-validation, or fit K_MAX and keep those above the null
    states = ASSEMBLY_METHOD == 'kmeans' and KMEANS_CLUSTER == 'bins'
    if RUN_CV:
        r2 = cross_validate(X, n_cells)
        k = choose_k(r2[{'nmf': 'NMF', 'kmeans': 'k-means'}[ASSEMBLY_METHOD]])
    else:
        r2, k = in_sample_r2(X, n_cells), K_MAX

    # 2. assemblies on all the data, their activation, and the shift null
    load, transform = fit_assemblies(X, k)
    A = transform(X)                                               # (k, n_bins)
    if states:                       # activation is state membership (0 / 1); no null
        null, thresh_null, frac_above = None, np.full(k, 0.5), A.mean(axis=1)
    else:
        null = np.stack([transform(shift_cells(X, n_cells)) for _ in range(N_NULL)])   # (N_NULL, k, n_bins)
        thresh_null = np.percentile(null, PEAK_PCT, axis=(0, 2))
        frac_above = (A > thresh_null[:, None]).mean(axis=1)       # fraction of bins above the null
    kept = (frac_above > KEEP_ABOVE_FRAC) if (not RUN_CV and not states) else np.ones(k, bool)
    if not kept.any():
        print(f'    no component above the null more than {KEEP_ABOVE_FRAC:.1%} of the time')
        return None
    load, A, thresh_null = load[kept], A[kept], thresh_null[kept]
    null = None if null is None else null[:, kept]
    k = int(kept.sum())
    W = cell_weights(load, n_cells)

    # 3. order assemblies by the time of their peak mean activation around checks
    psth_win = window_frames(*PSTH_WINDOW, DT)[:2]
    R = to_frames(A, n_frames)
    R_check = np.stack([event_psth(R[a][None], check_on, psth_win, dt=1.0)[0][0] for a in range(k)])
    order_a = np.argsort(np.argmax(R_check, axis=1))
    load, W, A, R, R_check = load[order_a], W[:, order_a], A[order_a], R[order_a], R_check[order_a]
    thresh_null = thresh_null[order_a]
    null = None if null is None else null[:, order_a]

    # 4. events, labeled everywhere: above the null's PEAK_PCT percentile and PEAK_MAX_FRAC of the way
    #    from the null floor to the assembly's maximum (k-means states: simply being in the state)
    thresh = thresh_null.copy()
    if null is not None and PEAK_MAX_FRAC is not None:
        floor = np.median(null, axis=(0, 2))
        top = np.percentile(A, PEAK_MAX_PCT, axis=1)
        thresh = np.maximum(thresh, floor + PEAK_MAX_FRAC * (top - floor))
    gap = int(round(PEAK_MIN_GAP_S / DT))
    everywhere = np.ones(n_frames, bool)
    found = [car.find_peaks(R[a], everywhere, thresh[a], gap) for a in range(k)]
    peaks = [f[0] for f in found]
    free_min, busy_min = free_mask.sum() * DT / 60, (~free_mask).sum() * DT / 60
    rate_free = np.array([free_mask[p].sum() / free_min for p in peaks])
    rate_busy = np.array([(~free_mask[p]).sum() / busy_min for p in peaks])

    # 5. similarity to the check assemblies of the same session, if available
    sim = None
    check_file = f'{data_dir}{CHECK_ASSEMBLY_FILE}'
    if os.path.isfile(check_file):
        chk = np.load(check_file, allow_pickle=True).item()
        common, ia, ib = np.intersect1d(cluster_ids, chk['cluster_ids'], return_indices=True)
        if common.size and chk['weights'].shape[1]:
            Ws, Wc = W[ia], chk['weights'][ib]
            sim = np.abs((Ws / np.linalg.norm(Ws, axis=0)).T @ (Wc / np.linalg.norm(Wc, axis=0)))

    # 6. check PSTH (sorted on alternate checks, plotted on the others) for the figure
    psth_sort, _ = event_psth(norm_fr, check_on[0::2], psth_win, dt=1.0, sigma_frames=2)
    psth_plot, _ = event_psth(norm_fr, check_on[1::2], psth_win, dt=1.0, sigma_frames=2)
    order = np.argsort(np.argmax(psth_sort, axis=1))

    np.save(f'{data_dir}{GUI_FILE}',
            dict(cluster_ids=cluster_ids, weights=W, R=R.astype(np.float32), thresh=thresh,
                 peaks=peaks, event_starts=[f[1] for f in found], event_ends=[f[2] for f in found],
                 free_mask=free_mask, window='whole session', method=ASSEMBLY_METHOD,
                 kmeans_cluster=KMEANS_CLUSTER, data=DATA, bin_frames=BIN_FRAMES))

    fit_info = (f'test R^2 at k={k}: ' + ', '.join(f'{m} {r2[m][:, k - 1].mean():.3f}' for m in MODEL_COLORS)
                if RUN_CV else f'{k} of {kept.size} components above the null > {KEEP_ABOVE_FRAC:.1%} of the time')
    print(f'    {run_tag()}: {k} assemblies; {fit_info}; events per min free / busy: '
          + ', '.join(f'{f:.1f}/{b:.1f}' for f, b in zip(rate_free, rate_busy)))

    return dict(bird=bird, session_id=session_id, n_cells=n_cells, k=k, r2=r2, W=W,
                frac_above=frac_above, kept=kept,
                R_check=R_check, psth=psth_plot, psth_t=(np.arange(*psth_win) + 0.5) * DT,
                order=order, rate_free=rate_free, rate_busy=rate_busy, sim=sim)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def run_tag():
    """ e.g. 'rate_nmf' or 'rate_kmeans_bins', for titles and filenames """
    return (f'{DATA}_{ASSEMBLY_METHOD}' + (f'_{KMEANS_CLUSTER}' if ASSEMBLY_METHOD == 'kmeans' else '')
            + ('_cv' if RUN_CV else ''))

def r2_label():
    return 'test R$^2$ (cross-validated)' if RUN_CV else 'R$^2$ (in-sample)'


def model_label(name):
    return name.replace('k-means', f'k-means ({KMEANS_CLUSTER})')


def plot_cv(ax, r2, k=None):
    ''' test R^2 vs rank for each model, mean +/- SD over holdouts (as in Low et al. Fig 3C, right) '''
    ks = np.arange(1, K_MAX + 1)
    for name, color in MODEL_COLORS.items():
        m, s = r2[name].mean(axis=0), r2[name].std(axis=0)
        ax.errorbar(ks, m, s, fmt='o-', ms=4, lw=1, color=color, label=model_label(name))
    if k is not None:
        ax.axvline(k, color='k', ls=':', lw=1, label=f'chosen k = {k}')
    ax.set_xticks(ks); ax.set_xlabel('rank (number of assemblies)'); ax.set_ylabel(r2_label())


def plot_session(res, save_path):
    k, W, order, t = res['k'], res['W'], res['order'], res['psth_t']
    cmap = plt.get_cmap('tab10')
    # top row: 3 panels; bottom row: 3 panels, or 4 with the keep criterion (RUN_CV = False)
    n_bottom = 3 if RUN_CV else 4
    f = plt.figure(figsize=(14 if RUN_CV else 17, 7.5))
    gs = f.add_gridspec(2, 12, wspace=4, hspace=0.6)
    ax00 = f.add_subplot(gs[0, 0:4])
    top = [ax00, f.add_subplot(gs[0, 4:7], sharey=ax00), f.add_subplot(gs[0, 8:12])]   # gap for the colorbar
    w = 12 // n_bottom
    bottom = [f.add_subplot(gs[1, j * w:(j + 1) * w]) for j in range(n_bottom)]
    ax = np.array([top, bottom[:3]])

    # check PSTH, cells sorted by peak time
    v = np.percentile(np.abs(res['psth']), 99)
    ax[0, 0].imshow(res['psth'][order], aspect='auto', cmap='bwr', vmin=-v, vmax=v,
                    extent=[t[0], t[-1], len(order), 0])
    ax[0, 0].axvline(0, color='k', ls='--', lw=1)
    ax[0, 0].set_xlabel('time from check onset (s)'); ax[0, 0].set_ylabel('cell (sorted by PSTH peak)')
    ax[0, 0].set_title('check PSTH', fontsize=9, loc='left')

    # weights, same cell order
    vmax = np.abs(W).max()
    im = ax[0, 1].imshow(W[order], aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                         extent=[-0.5, k - 0.5, len(order), 0])
    ax[0, 1].set_xticks(range(k)); ax[0, 1].set_xlabel('assembly')
    ax[0, 1].set_ylabel('cell (sorted by PSTH peak)')
    f.colorbar(im, ax=ax[0, 1], fraction=0.04, pad=0.04, label='weight')

    # activation around checks
    for a in range(k):
        ax[0, 2].plot(t, res['R_check'][a], color=cmap(a % 10), lw=1.2, label=f'assembly {a}')
    ax[0, 2].axvline(0, color='k', ls='--', lw=1)
    ax[0, 2].set_xlabel('time from check onset (s)'); ax[0, 2].set_ylabel('mean activation')
    ax[0, 2].legend(frameon=False, fontsize=8, loc='upper right')

    # model comparison (test R^2 with RUN_CV, in-sample R^2 without)
    plot_cv(ax[1, 0], res['r2'], k if RUN_CV else None)
    ax[1, 0].legend(**LEGEND_BELOW)

    # keep criterion for each fitted component (RUN_CV = False)
    if not RUN_CV:
        b = bottom[3]
        xc = np.arange(res['frac_above'].size)
        b.bar(xc, 100 * res['frac_above'], 0.6, color=np.where(res['kept'], 'k', 'xkcd:light gray'))
        b.axhline(100 * KEEP_ABOVE_FRAC, color='k', ls='--', lw=1, label='keep threshold')
        b.axhline(100 - PEAK_PCT, color='k', ls=':', lw=1, label='chance')
        for color, name in [('k', 'kept'), ('xkcd:light gray', 'dropped')]:
            b.add_patch(plt.Rectangle((0, 0), 0, 0, color=color, label=name))
        b.set_xticks(xc); b.set_xlabel('fitted component')
        b.set_ylabel(f'% of bins above null ({PEAK_PCT}th pct)')
        b.legend(**LEGEND_BELOW)
        b.spines[['top', 'right']].set_visible(False)

    # similarity to the check assemblies
    if res['sim'] is not None:
        imc = ax[1, 1].imshow(res['sim'], cmap='Greys', vmin=0, vmax=1, aspect='auto')
        ax[1, 1].set_xticks(range(res['sim'].shape[1])); ax[1, 1].set_yticks(range(k))
        ax[1, 1].set_xlabel('check assembly'); ax[1, 1].set_ylabel('session assembly')
        ax[1, 1].set_title('|cosine| of weights', fontsize=9, loc='left')
        f.colorbar(imc, ax=ax[1, 1], fraction=0.04, pad=0.04)
    else:
        ax[1, 1].set_axis_off()

    # events per minute, free vs busy time
    xa = np.arange(k)
    ax[1, 2].bar(xa - 0.2, res['rate_free'], 0.4, color=[cmap(a % 10) for a in range(k)], label='free time')
    ax[1, 2].bar(xa + 0.2, res['rate_busy'], 0.4, color=[cmap(a % 10) for a in range(k)], alpha=0.4,
                 label='busy time')
    ax[1, 2].set_xticks(xa); ax[1, 2].set_xlabel('assembly'); ax[1, 2].set_ylabel('events per minute')
    ax[1, 2].legend(**LEGEND_BELOW)

    for a in ax.ravel():
        a.spines[['top', 'right']].set_visible(False)
    f.suptitle(f"{res['bird']}_{res['session_id']}: {res['n_cells']} cells, {k} {run_tag()} "
               f"assemblies from the whole session", fontsize=10, y=0.98)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    plt.close(f)


def plot_counts(ax, results):
    """ number of assemblies per session """
    sess = [f"{r['bird']}_{r['session_id']}" for r in results]
    ax.barh(np.arange(len(sess)), [r['k'] for r in results],
            color=MODEL_COLORS[{'nmf': 'NMF', 'kmeans': 'k-means'}[ASSEMBLY_METHOD]])
    ax.set_yticks(np.arange(len(sess))); ax.set_yticklabels(sess, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel(f'{run_tag()} assemblies ' + ('(cross-validated)' if RUN_CV else '(above null)'))
    ax.spines[['top', 'right']].set_visible(False)


def plot_summary(results, save_path):
    '''
    Left: test R^2 of NMF and k-means vs PCA at COMPARE_K, one point per session
    (as in Low et al. Fig 3C, left). Middle: R^2 relative to PCA vs rank, mean
    over sessions. Right: number of assemblies chosen per session.
    '''
    f, ax = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw={'wspace': 0.45})
    ci = COMPARE_K - 1
    pca = np.array([r['r2']['PCA'][:, ci].mean() for r in results])
    for name in ['NMF', 'k-means', 'k-means shuffle']:
        y = np.array([r['r2'][name][:, ci].mean() for r in results])
        ax[0].scatter(pca, y, s=18, color=MODEL_COLORS[name], label=model_label(name))
    lims = [min(ax[0].get_xlim()[0], ax[0].get_ylim()[0]), max(ax[0].get_xlim()[1], ax[0].get_ylim()[1])]
    ax[0].plot(lims, lims, 'k--', lw=1)
    ax[0].set_xlabel(f'PCA {r2_label()}, rank {COMPARE_K}'); ax[0].set_ylabel(f'model {r2_label()}, rank {COMPARE_K}')
    ax[0].legend(**LEGEND_BELOW)

    ks = np.arange(1, K_MAX + 1)
    for name in ['NMF', 'k-means', 'k-means shuffle']:
        rel = np.array([r['r2'][name].mean(axis=0) / r['r2']['PCA'].mean(axis=0) for r in results])
        ax[1].errorbar(ks, rel.mean(axis=0), rel.std(axis=0) / np.sqrt(len(results)), fmt='o-', ms=4,
                       color=MODEL_COLORS[name], label=model_label(name))
    ax[1].axhline(1, color=MODEL_COLORS['PCA'], lw=1, label='PCA')
    ax[1].set_xticks(ks); ax[1].set_xlabel('rank'); ax[1].set_ylabel('R$^2$ / PCA R$^2$')
    ax[1].legend(**LEGEND_BELOW)

    plot_counts(ax[2], results)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    f.suptitle(f'{len(results)} sessions, whole-session {DATA} data, {BIN_FRAMES * 1000 // FPS} ms bins, '
               + ('cross-validated' if RUN_CV else 'in-sample fits'), fontsize=10, y=1.02)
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
            plot_session(res, f'{SAVE_DIR}{bird}_{session_id}_session_assemblies_{run_tag()}.png')

    if results:
        plot_summary(results, f'{SAVE_DIR}session_assemblies_summary_{run_tag()}.png')
        np.save(f'{SAVE_DIR}session_assemblies_results_{run_tag()}.npy',
                {f"{r['bird']}_{r['session_id']}": r for r in results})

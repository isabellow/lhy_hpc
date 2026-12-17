'''
Are check-related cell assemblies reactivated during free time?

Independent of the MUA-event analyses: only cell selection, free time and
normalization are shared (helpers from remote_activation_mua).

Assembly detection follows Lopes-dos-Santos et al. 2013 (J Neurosci Methods)
and the reactivation-strength measure of Peyrache et al. 2009:

  1. Take the normalized activity (pop_normalize) inside ASSEMBLY_WINDOW
     around every check, binned at ASSEMBLY_BIN_FRAMES, and standardize each
     cell within that epoch.
  2. Eigendecompose the cell x cell correlation matrix; keep the components
     whose eigenvalues exceed a null (EIG_NULL): the largest eigenvalue after
     circularly shifting each cell's epoch activity (default), or the analytic
     Marchenko-Pastur bound. None above = no assemblies in that session.
  3. METHOD = 'ica': rotate the kept components with FastICA (sklearn). Each
     assembly is a signed, unit-norm weight vector over cells: suppressed
     cells get negative weights, so "down" cells are members too.
     METHOD = 'nmf': split each cell into an 'up' and a 'down' channel
     (rectified z) and factorize the check epoch with NMF into that many
     nonnegative patterns; a cell's signed weight is its up minus its down
     loading, so suppressed cells are members here as well.
  4. Activation for every frame of the session: for 'ica' the reactivation
     strength R(t) = z(t)^T P z(t) with P = w w^T and its diagonal zeroed (one
     cell alone cannot drive it); for 'nmf' the nonnegative least-squares
     loading of the rectified activity on the fixed patterns. Both are
     continuous and need no spike-count threshold; 'R' below means either.
  5. Free-time R(t) is compared with (a) R(t) of assemblies extracted the same
     way from VISIT_WINDOW around perch arrivals (same number of frames; a
     behavioral control) and (b) a chance level (NULL_METHOD) built from
     free-time activity only: circular time shifts of each cell within the
     free frames, which keep every weight and every cell's free-time
     statistics but break co-fluctuation, or cell-shuffled weights.
     Assembly "events" are free-time runs of R(t) above the PEAK_PCT percentile
     of the null R and above PEAK_CHECK_FRAC of the assembly's own peak mean
     R(t) over checks (a check-like level of engagement). R_SMOOTH_FRAMES sets the timescale on which co-activation
     is measured in free time.

Per session the script saves <data_dir>assembly_reactivation.npy with the
assembly weights, R(t) per assembly, the peak frames and the threshold, which
run_spike_video_gui.py draws under the ethogram (where they can be compared
with MUA events by eye).
'''

import os
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.decomposition import FastICA, NMF
from sklearn.exceptions import ConvergenceWarning
from scipy.ndimage import uniform_filter1d

# this script lives in neural/; helpers in utils/ and behavior/
import sys
sys.path.append("..//utils/")
sys.path.append("..//behavior/")

import remote_activation_mua as ram
from event_psth import window_frames, event_psth
import cell_filters

# ---------------------------------------------------------------------------
# Params (copies of remote_activation_mua, plus the assembly settings)
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SAVE_DIR = "../figures/remote_activation/assemblies/"

FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5
VISIT_WINDOW = (-0.5, 0.1)       # visits: free mask and the visit (control) assemblies
INTERACTION_PAD_S = 0.1           # free time = outside every BUSY_WITH interval, padded
BUSY_WITH = ('site', 'feeder', 'eating', 'visit')

NORMALIZE = 'pop_normalize'
STD_REG = 0.6
SD_BIN_FRAMES = None

LHY_ONLY = True
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 6]
MIN_WIDTH_MS = 0
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')
MIN_CELLS = 10

# assemblies
METHOD = 'nmf'                    # 'ica': PCA + ICA (Lopes-dos-Santos 2013), signed weights, R = z'Pz
                                  # 'nmf': NMF on rectified activity (each cell split into an 'up' and a
                                  #        'down' channel so suppressed cells can belong to a pattern);
                                  #        activation = nonnegative least squares with the patterns fixed.
                                  #        Number of patterns = the eigenvalue count (or K_NMF)
K_NMF = None                      # 'nmf' only: fixed number of patterns; None = eigenvalue count
NULL_FRAMES = 50000               # free frames used for the chance level (speed; None = all)
ASSEMBLY_WINDOW = (-0.2, 0.4)      # s relative to check onset, used to BUILD the assemblies;
                                  # try (-0.2, 0.1) etc.
ASSEMBLY_BIN_FRAMES = 3           # bin size (frames) for the correlation matrix the assemblies are
                                  # built from (1 = 20 ms, 5 = 100 ms); coarser = cleaner, less temporal detail
R_SMOOTH_FRAMES = ASSEMBLY_BIN_FRAMES   # timescale (frames) of the free-time reactivation measure:
                                  # activity is averaged over this many frames before R(t) is computed
NULL_METHOD = 'shift'             # chance level for R: 'shift' = circularly shift each cell's activity by
                                  # its own random lag (keeps every cell's weight and statistics, breaks
                                  # co-fluctuation); 'shuffle' = permute the weights across cells
CHECK_TYPES = ('cached check', 'empty check')   # one type: ('empty check',) -- note the comma
MIN_CHECKS = 20
PSTH_WINDOW = (-0.5, 0.5)         # s around check onset for the check PSTH and each assembly's
                                  # activation time course. Cells are sorted by the time of their peak
                                  # on alternate checks (half 0) and plotted on the other half (half 1),
                                  # as in plot_summary_empty_checks; assemblies are numbered by the time
                                  # of their peak mean R(t) in this window
MIN_CHECK_R_FRAC = 0.25           # drop assemblies whose peak mean R(t) over checks is below this
                                  # fraction of the strongest assembly's peak in the session (None = keep all)
PEAK_PCT = 99                     # chance level, per assembly: this percentile of the assembly's null R
PEAK_CHECK_FRAC = 0.25            # and a check-like level: null floor (median) + this fraction of the way
                                  # from the floor to the assembly's peak mean R(t) over checks;
                                  # None = chance level only. Stated on ICA's squared scale (R = z'Pz);
                                  # for NMF, whose loading is the linear projection, the square root is
                                  # applied so the same number means the same level of engagement
PEAK_MIN_GAP_S = 0.1              # merge assembly peaks closer than this
N_SHUFFLE = 50                    # null repeats (shifts or shuffles) for the chance level
ICA_RESTARTS = 10                 # FastICA restarts until one converges
EIG_NULL = 'mp'                   # eigenvalue threshold for keeping components:
                                  # 'mp'    = EIG_FACTOR x the Marchenko-Pastur bound (1 + sqrt(n/T))^2
                                  # 'shift' = EIG_PCT percentile of the top eigenvalue after circularly
                                  #           shifting each cell's epoch activity. Caution: the epoch is
                                  #           check windows laid end to end, so cells whose random lags
                                  #           agree modulo the window length stay aligned; this null
                                  #           keeps real PSTH structure and is too conservative
EIG_FACTOR = 1.5                  # 'mp': multiplier on the bound (1.0 = the raw bound, which admits
                                  # components of a few % variance when there are thousands of checks)
EIG_PCT = 99                      # 'shift': percentile of the null top eigenvalue
N_EIG_SHIFTS = 50                 # 'shift': number of shifts

RNG = np.random.default_rng(0)
COLORS = {'check assembly': 'xkcd:scarlet', 'visit assembly': 'xkcd:dark gray',
          'null': 'xkcd:light gray'}
LEGEND_KW, LEGEND_BELOW = ram.LEGEND_KW, ram.LEGEND_BELOW


# ---------------------------------------------------------------------------
# Assembly detection
# ---------------------------------------------------------------------------
def epoch_matrix(norm_fr, onsets, window, bin_frames=ASSEMBLY_BIN_FRAMES):
    ''' (n_cells, T) activity concatenated over the windows, binned by averaging '''
    n_cells, n_frames = norm_fr.shape
    chunks = []
    for o in onsets:
        a, b = o + window[0], o + window[1]
        if a < 0 or b > n_frames:
            continue
        seg = norm_fr[:, a:b]
        n_bins = seg.shape[1] // bin_frames
        chunks.append(seg[:, :n_bins * bin_frames].reshape(n_cells, n_bins, bin_frames).mean(axis=2))
    return np.concatenate(chunks, axis=1) if chunks else np.zeros((n_cells, 0))


def standardize(X):
    """ z-score each row; a flat row becomes all zeros """
    sd = X.std(axis=1, keepdims=True)
    sd[sd < 1e-6] = np.inf
    return (X - X.mean(axis=1, keepdims=True)) / sd


def rectify(Z):
    """ (n_cells, T) signed -> (2 n_cells, T) nonnegative: 'up' channels then 'down' channels """
    return np.concatenate([np.maximum(Z, 0), np.maximum(-Z, 0)], axis=0)


def n_components(Z, rng=RNG, verbose=False):
    """ number of eigenvalues of the cell correlation matrix above the EIG_NULL threshold """
    n_cells, T = Z.shape
    C = Z @ Z.T / T
    evals, evecs = np.linalg.eigh(C)
    if EIG_NULL == 'mp':
        lam_max = EIG_FACTOR * (1 + np.sqrt(n_cells / T)) ** 2
    elif EIG_NULL == 'shift':
        top = []
        for _ in range(N_EIG_SHIFTS):
            Zs = np.stack([np.roll(z, lag) for z, lag in zip(Z, rng.integers(T, size=n_cells))])
            top.append(np.linalg.eigvalsh(Zs @ Zs.T / T)[-1])
        lam_max = np.percentile(top, EIG_PCT)
    else:
        raise ValueError(f'unknown EIG_NULL {EIG_NULL!r}')
    keep = evals > lam_max
    if verbose:
        top5 = ', '.join(f'{v:.2f}' for v in evals[::-1][:5])
        print(f'      eigenvalues (top 5): {top5}; threshold {lam_max:.2f} ({EIG_NULL}) -> {int(keep.sum())} kept')
    return int(keep.sum()), evecs[:, keep], Z


def detect_assemblies(X, rng=RNG, verbose=False):
    """
    X: (n_cells, T) activity in the check (or visit) epoch. Returns
    (weights, model): weights (n_cells, k) signed, unit norm, largest-magnitude
    weight positive; model is None for ICA and the fitted NMF for 'nmf'
    (needed to compute activations). k = 0 when nothing passes the
    eigenvalue threshold.
    """
    k, V, Z = n_components(standardize(X), rng=rng, verbose=verbose)
    n_cells = X.shape[0]
    if METHOD == 'nmf' and K_NMF is not None:
        k = K_NMF
    if k == 0:
        return np.zeros((n_cells, 0)), None

    if METHOD == 'ica':
        if k == 1:
            W = V
        else:
            proj = V.T @ Z                                   # (k, T)
            # tight tolerance and several restarts, keeping the fit whose sources are
            # most non-Gaussian (ICA's own objective): a loose or unlucky fit stops at
            # mixtures (sum / difference) of the true assemblies
            best, best_score = None, -np.inf
            for attempt in range(ICA_RESTARTS):
                ica = FastICA(n_components=k, random_state=int(rng.integers(1 << 31)), max_iter=5000, tol=1e-6)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', ConvergenceWarning)
                    S = ica.fit_transform(proj.T)
                S = (S - S.mean(axis=0)) / S.std(axis=0)
                score = np.abs((S ** 4).mean(axis=0) - 3).sum()
                if score > best_score:
                    best, best_score = ica, score
            W = V @ best.components_.T                       # (n_cells, k)
        model = None
    elif METHOD == 'nmf':
        # patterns over the 2n rectified channels; a cell's signed weight is up - down
        model = NMF(n_components=k, init='nndsvda', max_iter=1000, random_state=0)
        model.fit(rectify(Z).T)                              # samples = time bins
        H = model.components_                                # (k, 2 n_cells)
        W = (H[:, :n_cells] - H[:, n_cells:]).T              # (n_cells, k)
    else:
        raise ValueError(f'unknown METHOD {METHOD!r}')

    W = W / np.linalg.norm(W, axis=0, keepdims=True)
    flip = np.sign(W[np.argmax(np.abs(W), axis=0), np.arange(W.shape[1])])
    if METHOD == 'ica':
        W = W * flip
    return W, model


def activation(Z, W, model=None):
    '''
    Per-assembly activation over time, (n_assemblies, n_frames).
      ICA: R(t) = z^T P z with P = w w^T minus its diagonal (Peyrache 2009)
      NMF: nonnegative least squares of the rectified activity on the fixed
           patterns, i.e. how much of each pattern is present at each frame
    '''
    if W.shape[1] == 0:
        return np.zeros((0, Z.shape[1]))
    if METHOD == 'nmf':
        return model.transform(rectify(Z).T).T
    proj = W.T @ Z                                       # (k, n_frames)
    return proj ** 2 - (W ** 2).T @ Z ** 2


def find_peaks(R, free_mask, thresh, min_gap_frames):
    '''
    Free-time runs where R exceeds thresh. Returns (peaks, starts, ends): the
    local maximum of each run and the run's extent; runs closer than
    min_gap_frames are merged.
    '''
    above = (R > thresh) & free_mask
    d = np.diff(np.concatenate(([0], above.astype(int), [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    runs = []
    for s_, e_ in zip(starts, ends):
        if runs and s_ - runs[-1][1] < min_gap_frames:
            runs[-1][1] = e_
        else:
            runs.append([s_, e_])
    starts = np.array([r[0] for r in runs], dtype=int)
    ends = np.array([r[1] for r in runs], dtype=int)
    peaks = np.array([s_ + int(np.argmax(R[s_:e_])) for s_, e_ in runs], dtype=int)
    return peaks, starts, ends


# ---------------------------------------------------------------------------
# Per-session analysis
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

    check_types = (CHECK_TYPES,) if isinstance(CHECK_TYPES, str) else tuple(CHECK_TYPES)
    check_on = np.concatenate([events[t] for t in check_types])
    visit_on = events['visit'][0]
    if check_on.size < MIN_CHECKS:
        print(f'  skipping {bird}_{session_id}: {check_on.size} checks')
        return None

    norm_fr = ram.normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG,
                                  sd_bin_frames=SD_BIN_FRAMES, dt=DT)
    win = window_frames(*ASSEMBLY_WINDOW, DT)[:2]

    # assemblies from checks, and from an equal amount of visit data as control
    X_check = epoch_matrix(norm_fr, check_on, win)
    W, model = detect_assemblies(X_check, verbose=True)
    vis_win = window_frames(*VISIT_WINDOW, DT)[:2]     # visit (control) assemblies use VISIT_WINDOW
    X_visit = epoch_matrix(norm_fr, RNG.permutation(visit_on), vis_win)[:, :X_check.shape[1]]
    W_visit, model_visit = (detect_assemblies(X_visit) if X_visit.shape[1] >= n_cells
                            else (np.zeros((n_cells, 0)), None))
    if W.shape[1] == 0:
        print(f'  {bird}_{session_id}: {n_cells} cells, {check_on.size} checks, no check assemblies')
        return None

    # reactivation strength over the session (z-scored activity, same scale everywhere)
    Z = standardize(norm_fr)
    if R_SMOOTH_FRAMES > 1:                               # reactivation timescale
        Z = uniform_filter1d(Z, R_SMOOTH_FRAMES, axis=1, mode='nearest')
    R = activation(Z, W, model)                           # (k, n_frames)

    # number the assemblies by the time of their peak mean R(t) around check onset
    psth_win = window_frames(*PSTH_WINDOW, DT)[:2]
    R_check = np.stack([event_psth(R[a][None], check_on, psth_win, dt=1.0)[0][0] for a in range(W.shape[1])])
    a_keep = np.argsort(np.argmax(R_check, axis=1))      # component index, in display order

    # drop assemblies that are hardly active during checks
    n_found = W.shape[1]
    if MIN_CHECK_R_FRAC is not None:
        peak_R = R_check[a_keep].max(axis=1)
        a_keep = a_keep[peak_R >= MIN_CHECK_R_FRAC * peak_R.max()]
    W_all, model_all = W, model                            # the fitted set (NMF transform returns all of it)
    W, R, R_check = W[:, a_keep], R[a_keep], R_check[a_keep]
    R_visit = activation(Z, W_visit, model_visit)
    # chance level from FREE-TIME activity only: the shift is applied within the
    # free frames, so check and visit responses (the largest bursts) cannot be
    # rolled into the null. Read out on a subsample of the free frames.
    Z_free = Z[:, free_mask]
    n_free = Z_free.shape[1]
    sub = (np.sort(RNG.choice(n_free, NULL_FRAMES, replace=False))
           if NULL_FRAMES is not None and n_free > NULL_FRAMES else np.arange(n_free))

    def null_Z():
        if NULL_METHOD == 'shift':
            return np.stack([np.roll(z, lag) for z, lag in zip(Z_free, RNG.integers(n_free, size=n_cells))])
        if NULL_METHOD == 'shuffle':            # shuffle cells = shuffle weights across cells
            return Z_free[RNG.permutation(n_cells)]
        raise ValueError(f'unknown NULL_METHOD {NULL_METHOD!r}')

    null = [activation(null_Z()[:, sub], W_all, model_all)[a_keep] for _ in range(N_SHUFFLE)]
    free_R = R[:, free_mask]
    free_R_shuf = np.stack(null)                          # (N_SHUFFLE, k, n_sub)
    # per-assembly chance level and null floor
    thresh_null = np.percentile(free_R_shuf, PEAK_PCT, axis=(0, 2))
    floor = np.median(free_R_shuf, axis=(0, 2))
    # event threshold: chance level, and a check-like level measured from the floor
    thresh = thresh_null.copy()
    if PEAK_CHECK_FRAC is not None:
        frac = np.sqrt(PEAK_CHECK_FRAC) if METHOD == 'nmf' else PEAK_CHECK_FRAC   # linear vs squared scale
        thresh = np.maximum(thresh, floor + frac * (R_check.max(axis=1) - floor))
    # excess over chance: how often free time is above the chance level, relative to the 1 - PEAK_PCT
    # expected by chance (1 = chance). The mean of R is not informative for NMF (nonnegative loadings),
    # so this is the statistic reported for both methods
    chance = 1 - PEAK_PCT / 100
    excess = (free_R > thresh_null[:, None]).mean(axis=1) / chance
    # the same for the visit (control) assemblies, with their own null
    if W_visit.shape[1]:
        null_v = [activation(null_Z()[:, sub], W_visit, model_visit) for _ in range(N_SHUFFLE)]
        thresh_null_v = np.percentile(np.stack(null_v), PEAK_PCT, axis=(0, 2))
        excess_visit = (R_visit[:, free_mask] > thresh_null_v[:, None]).mean(axis=1) / chance
    else:
        excess_visit = np.zeros(0)

    # assembly events in free time, per assembly
    gap = int(round(PEAK_MIN_GAP_S / DT))
    found = [find_peaks(R[a], free_mask, thresh[a], gap) for a in range(W.shape[1])]
    peaks = [f[0] for f in found]
    event_starts = [f[1] for f in found]
    event_ends = [f[2] for f in found]
    all_peaks = np.unique(np.concatenate(peaks)) if peaks else np.zeros(0, int)
    free_min = free_mask.sum() * DT / 60

    # check PSTH: cells sorted by peak time on alternate checks (half 0), plotted on
    # the other half (half 1), as in plot_summary_empty_checks
    # dt=1: norm_fr is already a normalized rate, not counts
    ordered = np.sort(check_on)
    psth_sort, _ = event_psth(norm_fr, ordered[0::2], psth_win, dt=1.0, sigma_frames=2)
    psth_plot, _ = event_psth(norm_fr, ordered[1::2], psth_win, dt=1.0, sigma_frames=2)
    order = np.argsort(np.argmax(psth_sort, axis=1))
    psth_t = (np.arange(psth_win[0], psth_win[1]) + 0.5) * DT

    # why do assemblies split? per-check peak R of each assembly inside the
    # assembly window, correlated across checks between assemblies
    a0, a1 = win
    ok_c = (check_on + a0 >= 0) & (check_on + a1 <= n_frames)
    check_peak_R = np.stack([[R[a, c + a0:c + a1].max() for c in check_on[ok_c]]
                             for a in range(W.shape[1])])             # (k, n_checks)
    check_corr = np.corrcoef(check_peak_R) if W.shape[1] > 1 else np.ones((1, 1))

    per_events = np.array([p.size for p in peaks])

    # for the GUI
    np.save(f'{data_dir}assembly_reactivation.npy',
            dict(cluster_ids=cluster_ids, weights=W, R=R, thresh=thresh, thresh_null=thresh_null,
                 peaks=peaks, event_starts=event_starts, event_ends=event_ends,
                 window=ASSEMBLY_WINDOW, free_mask=free_mask))

    print(f'  {bird}_{session_id}: {n_cells} cells, {check_on.size} checks -> {W.shape[1]} check '
          f'assemblies kept of {n_found} found ({W_visit.shape[1]} visit assemblies); '
          f'free time above chance level, x chance: check ' + ', '.join(f'{e:.1f}' for e in excess) +
          (f'; visit ' + ', '.join(f'{e:.1f}' for e in excess_visit) if excess_visit.size else '') +
          f'; {all_peaks.size} assembly events in {free_min:.0f} free min ({all_peaks.size / free_min:.1f} per min)')

    return dict(bird=bird, session_id=session_id, n_cells=n_cells, cluster_ids=cluster_ids,
                weights=W, weights_visit=W_visit, n_found=n_found, thresh=thresh, thresh_null=thresh_null,
                excess=excess, excess_visit=excess_visit, free_min=free_min,
                free_R=free_R, free_R_visit=R_visit[:, free_mask],
                free_R_shuf=free_R_shuf.reshape(-1, free_R_shuf.shape[-1]), peaks=peaks, n_events=int(all_peaks.size),
                psth=psth_plot, psth_t=psth_t, order=order, R_check=R_check,
                per_events=per_events,
                check_corr=check_corr, check_peak_R=check_peak_R)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_session(res, save_path):
    """
    Top row: check PSTH (half 1 of the checks) with cells sorted by their peak
    time on half 0; assembly weights in the same cell order; each assembly's
    mean R(t) around check onset. Bottom row: free-time R distributions;
    per-assembly free-time R vs null and event rate.
    """
    W, k, order = res['weights'], res['weights'].shape[1], res['order']
    cmap = plt.get_cmap('tab10')
    f = plt.figure(figsize=(14, 7.5))
    gs = f.add_gridspec(2, 3, wspace=0.6, hspace=0.6)
    ax00 = f.add_subplot(gs[0, 0])
    ax = np.array([[ax00, f.add_subplot(gs[0, 1], sharey=ax00), f.add_subplot(gs[0, 2])],
                   [f.add_subplot(gs[1, 0]), f.add_subplot(gs[1, 1]), f.add_subplot(gs[1, 2])]])

    # PSTH, sorted by peak time; dotted lines at the assembly window
    v = np.percentile(np.abs(res['psth']), 99)
    t = res['psth_t']
    ax[0, 0].imshow(res['psth'][order], aspect='auto', cmap='bwr', vmin=-v, vmax=v,
                    extent=[t[0], t[-1], len(order), 0])
    ax[0, 0].axvline(0, color='k', ls='--', lw=1)
    for edge in ASSEMBLY_WINDOW:
        ax[0, 0].axvline(edge, color='k', ls=':', lw=1)
    ax[0, 0].set_xlabel('time from check onset (s)'); ax[0, 0].set_ylabel('cell (sorted by PSTH peak)')
    ax[0, 0].set_title('check PSTH (dotted: assembly window)', fontsize=9, loc='left')

    # weights, cells on the y axis in the same order as the PSTH (rows aligned)
    vmax = np.abs(W).max()
    im = ax[0, 1].imshow(W[order], aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                         extent=[-0.5, k - 0.5, len(order), 0])
    ax[0, 1].set_xlabel('assembly'); ax[0, 1].set_xticks(range(k))
    ax[0, 1].set_ylabel('cell (sorted by PSTH peak)')
    f.colorbar(im, ax=ax[0, 1], fraction=0.04, pad=0.04, label='weight')

    # assembly activation around checks
    for a in range(k):
        ax[0, 2].plot(t, res['R_check'][a], color=cmap(a % 10), lw=1.2, label=f'assembly {a}')
    ax[0, 2].axvline(0, color='k', ls='--', lw=1); ax[0, 2].axhline(0, color='k', lw=0.5)
    for edge in ASSEMBLY_WINDOW:
        ax[0, 2].axvline(edge, color='k', ls=':', lw=1)
    ax[0, 2].set_xlabel('time from check onset (s)'); ax[0, 2].set_ylabel('mean R(t) over checks')
    ax[0, 2].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1, 1))

    # free-time R distributions
    allR = np.concatenate([res['free_R'].ravel(), res['free_R_shuf'].ravel()])
    hi = np.percentile(allR, 99.9)
    bins = np.linspace(min(allR.min(), -1), hi, 80)
    ax[1, 0].hist(res['free_R_shuf'].ravel(), bins=bins, density=True, color=COLORS['null'], label=f'{NULL_METHOD} null')
    if res['free_R_visit'].size:
        ax[1, 0].hist(res['free_R_visit'].ravel(), bins=bins, density=True, histtype='step', lw=1.2,
                      color=COLORS['visit assembly'], label=f'visit assemblies (n={res["weights_visit"].shape[1]})')
    for a in range(k):
        ax[1, 0].hist(res['free_R'][a], bins=bins, density=True, histtype='step', lw=1.2,
                      color=cmap(a % 10), label=f'check assembly {a}')
    for a in range(k):
        ax[1, 0].axvline(res['thresh_null'][a], color=cmap(a % 10), ls=':', lw=1)
        ax[1, 0].axvline(res['thresh'][a], color=cmap(a % 10), ls='--', lw=1)
    ax[1, 0].plot([], [], color='k', ls=':', lw=1, label=f'chance level ({PEAK_PCT}th pct of null)')
    ax[1, 0].plot([], [], color='k', ls='--', lw=1, label='event threshold')
    ax[1, 0].set_yscale('log')
    ax[1, 0].set_xlabel('R(t), free time'); ax[1, 0].set_ylabel('density')
    ax[1, 0].legend(**LEGEND_BELOW)

    # per assembly: time above the chance level relative to chance (1 = chance), and events per free minute
    xa = np.arange(k)
    ax[1, 1].bar(xa, res['excess'], 0.5, color=[cmap(a % 10) for a in range(k)], label='check assemblies')
    if res['excess_visit'].size:
        ax[1, 1].axhline(res['excess_visit'].mean(), color=COLORS['visit assembly'], lw=1.2,
                         label=f'visit assemblies (mean of {res["excess_visit"].size})')
    ax[1, 1].axhline(1, color='k', ls=':', lw=1, label='chance')
    ax[1, 1].set_xticks(xa); ax[1, 1].set_xlabel('assembly')
    ax[1, 1].set_ylabel(f'free time above chance level\n(x chance)')
    ax2 = ax[1, 1].twinx()
    rate = res['per_events'] / res['free_min']
    ax2.plot(xa, rate, 'k_', ms=14, mew=2, label='events / free min')
    ax2.set_ylabel('assembly events per free minute')
    ax2.set_ylim(0, max(1, 1.2 * rate.max()))
    ax2.spines[['top']].set_visible(False)
    h1, l1 = ax[1, 1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[1, 1].legend(h1 + h2, l1 + l2, **LEGEND_BELOW)

    # why assemblies split: correlation across checks of each assembly's per-check peak R
    cc = res['check_corr']
    if k > 1:
        imc = ax[1, 2].imshow(cc, cmap='RdBu_r', vmin=-1, vmax=1)
        ax[1, 2].set_xticks(range(k)); ax[1, 2].set_yticks(range(k))
        ax[1, 2].set_xlabel('assembly'); ax[1, 2].set_ylabel('assembly')
        ax[1, 2].set_title('per-check peak R, correlation across checks', fontsize=9, loc='left')
        f.colorbar(imc, ax=ax[1, 2], fraction=0.04, pad=0.04, label='r')
        ax[1, 2].set_anchor('E')
        for s_ in ['top', 'right', 'bottom', 'left']:
            ax[1, 2].spines[s_].set_visible(False)
    else:
        ax[1, 2].set_axis_off()

    for a in ax.ravel():
        if a is not None and a is not ax[1, 2]:
            a.spines[['top', 'right']].set_visible(False)
    f.suptitle(f"{res['bird']}_{res['session_id']}: {res['n_cells']} cells, {k} of {res['n_found']} check assemblies kept, "
               f"{res['n_events']} assembly events in {res['free_min']:.0f} free min, window {ASSEMBLY_WINDOW} s ({METHOD})",
               fontsize=10, y=0.98)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    plt.close(f)


def plot_summary(results, save_path):
    ''' per session: mean free-time R for check vs visit vs null assemblies; assembly event rate '''
    sess = [f"{r['bird']}_{r['session_id']}" for r in results]
    y = np.arange(len(sess))
    f, ax = plt.subplots(1, 2, figsize=(9, 0.3 * len(results) + 1.8), sharey=True,
                         gridspec_kw={'width_ratios': [2, 1], 'wspace': 0.1})
    ax[0].barh(y - 0.2, [r['excess'].mean() for r in results], 0.4, color=COLORS['check assembly'],
               label='check assemblies (mean over assemblies)')
    ax[0].barh(y + 0.2, [r['excess_visit'].mean() if r['excess_visit'].size else np.nan for r in results], 0.4,
               color=COLORS['visit assembly'], label='visit assemblies')
    ax[0].axvline(1, color='k', ls=':', lw=1, label='chance')
    ax[0].set_xlabel('free time above chance level (x chance)')
    ax[0].set_yticks(y); ax[0].set_yticklabels(sess, fontsize=8); ax[0].invert_yaxis()
    ax[0].legend(**LEGEND_BELOW)
    ax[1].barh(y, [r['n_events'] / r['free_min'] for r in results], 0.5, color=COLORS['check assembly'])
    ax[1].set_xlabel('assembly events per free minute')
    for i, r in enumerate(results):
        ax[1].text(1.03, i, f"{r['weights'].shape[1]}", va='center', ha='left', fontsize=8,
                   transform=ax[1].get_yaxis_transform(), clip_on=False)
    ax[1].text(1.03, -0.7, 'N\nassemblies', va='bottom', ha='left', fontsize=8,
               transform=ax[1].get_yaxis_transform(), clip_on=False)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    f.suptitle(f'{len(results)} sessions, {METHOD.upper()} assemblies from checks, window {ASSEMBLY_WINDOW} s, '
               f'{ASSEMBLY_BIN_FRAMES * 20} ms bins, R over {R_SMOOTH_FRAMES * 20} ms', fontsize=10, y=1.0)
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
            plot_session(res, f'{SAVE_DIR}{bird}_{session_id}_assemblies.png')

    if results:
        tag = f'{METHOD}_win{int(ASSEMBLY_WINDOW[0] * 1000)}to{int(ASSEMBLY_WINDOW[1] * 1000)}ms_bin{ASSEMBLY_BIN_FRAMES}_R{R_SMOOTH_FRAMES}_{NULL_METHOD}'
        plot_summary(results, f'{SAVE_DIR}assembly_summary_{tag}.png')
        np.save(f'{SAVE_DIR}assembly_results_{tag}.npy',
                {f"{r['bird']}_{r['session_id']}": {k: v for k, v in r.items() if k not in ('free_R', 'free_R_visit', 'free_R_shuf')}
                 for r in results})

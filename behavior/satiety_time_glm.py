'''
Is LHy activity modulated by elapsed time or by satiety?  (first pass)

Satiety is approximated by the time the beak has spent at the feet so far
(format_behavior_data.get_feet_pecks; thresholds in FEET_PARAMS below).

For each session with behavior + ephys:
  1. Mask every eating frame, so the motor / sensory side of pecking can't
     pass for satiety, then bin what is left in BIN_S bins. Bins differ in how
     much non-eating time they hold, so the model is fit to rates and each
     bin is weighted by that time (the same as a Poisson offset).
  2. Regressors per bin: elapsed time, satiety, head speed, and the cell's own
     spike amplitude (recording drift, measured separately from time).
  3. One Poisson GLM per cell:

        rate ~ exp(b0 + b_time*time + b_sat*satiety + b_speed*speed + b_amp*amplitude)

     Regressors are z-scored, so each b is the change in log rate per SD.
  4. Three tests of the time and satiety terms:
     - held-out gain: how much worse the model predicts held-out blocks of
       the session when the term is removed (time and satiety)
     - pseudo-session null: refit with the satiety traces of every OTHER
       session. Two slow signals correlate by chance, so the real trace has
       to fit better than most mismatched ones (satiety only)
     - ate vs. fasted (model-free): change in rate between bins LAG_MIN apart
       when the bird ate a lot in between, minus the change when it ate little
  5. Population: PCA on the binned rates; do the top PCs follow the clock
     (a ramp) or the eating (steps at the feeder openings)?

Time and satiety both only go up, so sessions where they are correlated above
MAX_TIME_SAT_CORR are skipped: they can't tell the two apart. The correlation
is reported for every session, used or not.

The beak-on-feet state is detected once per session and saved in its
behavior_data folder (FEET_FILE), so later runs just load it. It is
re-detected whenever FEET_PARAMS no longer match the saved ones.

What is reused
--------------
format_behavior_data.get_feet_pecks      beak-on-feet state (satiety proxy)
format_behavior_data.get_eating_bouts    merged eating bouts, for masking frames
format_behavior_data.get_position/speed  head speed
format_behavior_data.get_feeder_periods  feeder open periods, for the figures
cell_filters.select_cells/filter_cells   LHy + waveform + rate selection, as remote_activation_mua
'stability_chunks' in the data dict      per-cell spike amplitude over the session
                                         (spike_amplitudes.chunk_amplitudes, saved by build_data_dict)
sklearn PoissonRegressor / PCA           the model and the population view
'''

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import lfilter
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.decomposition import PCA

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
for sub in ['utils', 'neural']:
    sys.path.append(os.path.join(REPO_ROOT, '..', sub))

import cell_filters
import format_behavior_data as fbd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = "Z:/Isabel/data/lhy_implants/"
DATA_FILE = f"{ROOT_DIR}good_session_data.npy"
SESSION_INFO_FILE = f"{ROOT_DIR}good_sessions.xlsx"
ARENA_DIR = "C:/Users/Isabel/Documents/code/il_rig_control/arena_alignment/"
ARENA_ITEMS_FILE = "arena_items_2.mat"
SAVE_DIR = "../figures/satiety_time/"
FEET_FILE = "beak_on_feet.npy"    # saved in each session's behavior_data folder

# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------
FPS = 50
DT = 1 / FPS

# beak-on-feet detection; defaults are those of get_site_interactions.py
FEET_PARAMS = dict(
    reproj_thresh=10,             # max reprojection error for a valid frame (px)
    speed_thresh=1 / 2,           # feet 'not moving' (norm units/s)
    beak_foot_dist_thresh=0.03,   # beak close enough to the feet
    state_median_win=5,           # median filter on the state (frames), to kill blips
)

SATIETY_TAU_MIN = None            # None: total time at the feet so far. A number: that time
                                  # decays with this time constant (min), i.e. leaky satiety

BIN_S = 30                        # s per bin
BIN_FRAMES = int(round(BIN_S / DT))
MIN_FREE_S = 10                   # drop bins with less non-eating time than this

COLS = ['time', 'satiety', 'speed', 'amplitude']    # columns of the design matrix
ALPHA = 0.01                      # small ridge penalty, keeps the fit stable when
                                  # time and satiety are correlated
MAX_TIME_SAT_CORR = 0.95          # skip sessions where time and satiety are more correlated
MIN_BINS = 40                     # skip sessions with fewer usable bins
MIN_CELLS = 5
P_SAT = 0.05                      # pseudo-session null; only reachable with >= 19 other sessions

# held-out gain: the session is cut into CV_BLOCK_MIN blocks, dealt out to
# N_FOLDS folds in turn, so every fold samples the whole session
CV_BLOCK_MIN = 5
N_FOLDS = 5

# ate vs. fasted
LAG_MIN = 15                      # compare bins this far apart; long enough to span a feeder period
MIN_PAIRS = 5                     # of each kind, else nan

N_PCS = 3

# cell selection: putative somatic LHy cells, as remote_activation_mua
LHY_ONLY = True
KEEP_CLUSTERS = [-1, 0, 2, 3, 4, 5]
MIN_WIDTH_MS = 0.1
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')


# ---------------------------------------------------------------------------
# Satiety
# ---------------------------------------------------------------------------
def load_beak_on_feet(data_dict, bird, session_id, arena_data):
    '''
    Beak-on-feet state in every frame, bool (n_frames,). Loaded from FEET_FILE
    if it was saved with the current FEET_PARAMS, else detected and saved.
    '''
    data_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/"
    feet_path = f"{data_dir}{FEET_FILE}"
    if os.path.isfile(feet_path):
        saved = np.load(feet_path, allow_pickle=True).item()
        if saved['params'] == FEET_PARAMS:
            return saved['beak_on_feet']

    pred_file = f"{data_dict[bird][session_id]['pred_date']}_posture_2stage_face.npy"
    _, _, beak_on_feet = fbd.get_feet_pecks(data_dir, arena_data, pred_file,
                                            params=FEET_PARAMS, return_state=True)
    np.save(feet_path, dict(beak_on_feet=beak_on_feet, params=FEET_PARAMS))
    return beak_on_feet


def load_all_beak_on_feet(data_dict, arena_data):
    '''
    Beak-on-feet state for every session with behavior data, ephys or not:
    {(bird, session_id): bool (n_frames,)}. Sessions other than the one being
    analyzed supply the pseudo-session null.
    '''
    all_feet = {}
    for bird in data_dict:
        for session_id in data_dict[bird]['all_sessions']:
            session_data = data_dict[bird][session_id]
            if ('behavior' not in session_data['preprocessed_data']) or ('pred_date' not in session_data):
                continue
            try:
                all_feet[(bird, session_id)] = load_beak_on_feet(data_dict, bird, session_id, arena_data)
            except FileNotFoundError as err:
                print(f'  no beak-on-feet state for {bird}_{session_id}: {err}')
    return all_feet


def satiety_trace(beak_on_feet, n_frames, tau_min=SATIETY_TAU_MIN):
    '''
    Satiety proxy in every frame: seconds the beak has spent at the feet so
    far, or with tau_min, the same total leaking away exponentially.
    Cut or padded (holding the last value) to n_frames, so that a trace from
    another session can stand in for this one.
    '''
    if tau_min is None:
        trace = np.cumsum(beak_on_feet) * DT
    else:
        decay = np.exp(-DT / (tau_min * 60))
        trace = lfilter([DT], [1, -decay], beak_on_feet.astype(float))
    trace = trace[:n_frames]
    return np.pad(trace, (0, n_frames - len(trace)), mode='edge')


# ---------------------------------------------------------------------------
# Binning and other regressors
# ---------------------------------------------------------------------------
def bin_frames(x):
    ''' sum over bins: (..., n_frames) -> (..., n_bins); leftover frames at the end are dropped '''
    n_bins = x.shape[-1] // BIN_FRAMES
    x = x[..., :n_bins * BIN_FRAMES].reshape(*x.shape[:-1], n_bins, BIN_FRAMES)
    return x.sum(axis=-1)


def bin_mean(x, free):
    ''' mean of x over the free (non-eating) frames of each bin; nan if a bin has none '''
    ok = free & np.isfinite(x)
    with np.errstate(invalid='ignore'):
        return bin_frames(np.where(ok, x, 0)) / bin_frames(ok)


def zscore(x):
    ''' z-score a 1d array; all zeros if it is constant '''
    sd = np.std(x)
    return (x - np.mean(x)) / sd if sd > 0 else np.zeros(len(x))


def amplitude_trace(chunks, at_frames):
    '''
    One cell's spike amplitude at each frame in at_frames, interpolated from
    its stability chunks (median amplitude per >= 60 s chunk, saved by
    build_data_dict). Zeros if the cell has no amplitude measurements.
    '''
    if chunks is None:
        return np.zeros(len(at_frames))
    measured = np.isfinite(chunks['med_amp'])
    if np.sum(measured) < 2:
        return np.zeros(len(at_frames))
    return np.interp(at_frames, chunks['centers'][measured], chunks['med_amp'][measured])


def feeder_periods(bird, session_id):
    ''' feeder (open, close) times in minutes from the session spreadsheet; None if unavailable '''
    try:
        return fbd.get_feeder_periods(SESSION_INFO_FILE, bird, session_id)
    except Exception as err:
        print(f'  no feeder times for {bird}_{session_id}: {err}')
        return None


# ---------------------------------------------------------------------------
# Model and tests
# ---------------------------------------------------------------------------
def fit_glm(X, rate, free_s):
    ''' Poisson GLM on rates, each bin weighted by its non-eating time '''
    return PoissonRegressor(alpha=ALPHA, max_iter=300).fit(X, rate, sample_weight=free_s)


def heldout_deviance(X, rate, free_s, fold):
    ''' mean Poisson deviance on each fold when it is left out of the fit (lower = better) '''
    dev = []
    for k in np.unique(fold):
        test = fold == k
        model = fit_glm(X[~test], rate[~test], free_s[~test])
        dev.append(mean_poisson_deviance(rate[test], model.predict(X[test]), sample_weight=free_s[test]))
    return np.mean(dev)


def ate_vs_fasted(rate, feet_s, bin_idx):
    '''
    Model-free check. Take every pair of kept bins LAG_MIN apart. The same
    time passes in every pair, so a cell that follows the clock (or drifts
    steadily) changes by the same amount however much the bird ate in
    between; a cell that follows satiety changes more when it ate more.

    Params
    ------
    rate : (n_cells, n_kept)   Hz
    feet_s : (n_kept,)         total time at the feet so far (s, not leaky)
    bin_idx : (n_kept,)        position of each kept bin in the session

    Returns
    -------
    diff : (n_cells,)
        mean rate change over the 'ate' pairs minus the 'fasted' pairs, as a
        fraction of the cell's mean rate. 'ate' / 'fasted' are the top /
        bottom third of pairs by time at the feet in between. nan if there
        are fewer than MIN_PAIRS pairs of either kind, or no difference.
    '''
    lag = int(round(LAG_MIN * 60 / BIN_S))
    i = np.flatnonzero(np.isin(bin_idx + lag, bin_idx))
    j = np.searchsorted(bin_idx, bin_idx[i] + lag)
    d_rate = (rate[:, j] - rate[:, i]) / rate.mean(axis=1, keepdims=True)
    d_feet = feet_s[j] - feet_s[i]
    if len(d_feet) < 3 * MIN_PAIRS:
        return np.full(rate.shape[0], np.nan)

    lo, hi = np.percentile(d_feet, [100 / 3, 200 / 3])
    if lo == hi:
        return np.full(rate.shape[0], np.nan)
    fasted, ate = d_feet <= lo, d_feet >= hi
    return d_rate[:, ate].mean(axis=1) - d_rate[:, fasted].mean(axis=1)


# ---------------------------------------------------------------------------
# Per-session analysis
# ---------------------------------------------------------------------------
def analyze_session(data_dict, bird, session_id, all_feet):
    '''
    Returns a dict for every session. res['skipped'] is None for a session
    that was analyzed, else the reason it wasn't; res['time_sat_r'] is the
    time-satiety correlation whenever it could be computed.
    '''
    session_data = data_dict[bird][session_id]
    data_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/"
    res = dict(bird=bird, session_id=session_id, skipped=None, time_sat_r=np.nan)

    def skip(reason):
        print(f'  skipping {bird}_{session_id}: {reason}')
        res['skipped'] = reason
        return res

    # behavior-aligned spikes for putative somatic LHy cells
    spike_fr = np.load(f'{data_dir}aligned_spikes.npy')
    n_cells = spike_fr.shape[0]
    keep, reason = cell_filters.select_cells(
        session_data, n_cells, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
        min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
    if keep is None:
        return skip(reason)
    fr_keep, _ = cell_filters.filter_cells(data_dict, bird, session_id, n_cells,
                                           verbose=False, **CELL_FILTERS)
    keep &= fr_keep

    # each kept cell's amplitude over the session (None if never computed)
    features = session_data.get('wf_features_v2', session_data.get('wf_features', {}))
    all_chunks = features.get('stability_chunks', [None] * n_cells)
    chunks = [all_chunks[c] for c in np.flatnonzero(keep)]

    # behavior: head speed, and the frames to mask (merged eating bouts from
    # count_data, plus any other frame with the beak at the feet)
    _, count_data = fbd.load_behavior_data(data_dir)
    speed = fbd.get_speed(fbd.get_position(data_dir))
    n_frames = min(spike_fr.shape[1], speed.shape[0])
    speed = speed[:n_frames]
    beak_on_feet = all_feet[(bird, session_id)]
    eating = np.zeros(n_frames, dtype=bool)
    eating[:len(beak_on_feet)] = beak_on_feet[:n_frames]
    for eat_on, eat_off in zip(*np.atleast_1d(*fbd.get_eating_bouts(count_data))):
        eating[eat_on:eat_off] = True
    free = ~eating

    # bin the non-eating frames
    free_s = bin_frames(free) * DT                                # non-eating time per bin
    frame_min = np.arange(n_frames) * DT / 60
    time_min = bin_mean(frame_min, free)
    satiety = bin_mean(satiety_trace(beak_on_feet, n_frames), free)
    bin_speed = bin_mean(speed, free)
    use = (free_s >= MIN_FREE_S) & np.isfinite(bin_speed)
    bin_idx = np.flatnonzero(use)
    centers = (np.arange(len(use)) + 0.5) * BIN_FRAMES            # frames

    # for the figures: the whole satiety trace and the feeder open periods
    res.update(trace_min=frame_min[::FPS], trace_sat=satiety_trace(beak_on_feet, n_frames)[::FPS],
               feeder_min=feeder_periods(bird, session_id))

    # can this session tell time from satiety?
    if np.sum(use) < MIN_BINS:
        return skip(f'{np.sum(use)} usable bins (< MIN_BINS)')
    if np.std(satiety[use]) == 0:
        return skip('beak never at the feet')
    res['time_sat_r'] = np.corrcoef(time_min[use], satiety[use])[0, 1]
    if res['time_sat_r'] > MAX_TIME_SAT_CORR:
        return skip(f'time and satiety too correlated (> {MAX_TIME_SAT_CORR})')
    if np.sum(keep) < MIN_CELLS:
        return skip(f'{np.sum(keep)} cells after selection (< MIN_CELLS)')

    # rates, regressors shared by all cells, satiety traces from the other
    # sessions, and the fold each bin belongs to
    free_s = free_s[use]
    rate = bin_frames(spike_fr[keep, :n_frames] * free)[:, use] / free_s      # Hz
    shared = np.column_stack([zscore(time_min[use]), zscore(satiety[use]), zscore(bin_speed[use])])
    null_sat = [zscore(bin_mean(satiety_trace(feet, n_frames), free)[use])
                for key, feet in all_feet.items() if key != (bird, session_id)]
    null_sat = [s for s in null_sat if np.any(s)]                # drop sessions with no eating
    block_bins = int(round(CV_BLOCK_MIN * 60 / BIN_S))
    fold = (bin_idx // block_bins) % N_FOLDS

    # fit each cell
    n_cells = rate.shape[0]
    beta = np.full((n_cells, len(COLS)), np.nan)
    gain = {'time': np.full(n_cells, np.nan), 'satiety': np.full(n_cells, np.nan)}
    p_sat = np.full(n_cells, np.nan)
    for c in range(n_cells):
        y = rate[c]
        X = np.column_stack([shared, zscore(amplitude_trace(chunks[c], centers[use]))])
        model = fit_glm(X, y, free_s)
        beta[c] = model.coef_

        # held-out gain: fraction of held-out deviance the term removes
        dev_full = heldout_deviance(X, y, free_s, fold)
        for term in gain:
            X_without = np.delete(X, COLS.index(term), axis=1)
            gain[term][c] = 1 - dev_full / heldout_deviance(X_without, y, free_s, fold)

        # pseudo-session null: does the real satiety trace fit better than
        # the traces from other sessions?
        fit_real = model.score(X, y, sample_weight=free_s)
        fit_null = []
        for s in null_sat:
            X_null = X.copy()
            X_null[:, COLS.index('satiety')] = s
            fit_null.append(fit_glm(X_null, y, free_s).score(X_null, y, sample_weight=free_s))
        p_sat[c] = (1 + np.sum(np.asarray(fit_null) >= fit_real)) / (1 + len(fit_null))

    # model-free check, always on the total (not leaky) time at the feet
    feet_s = bin_mean(satiety_trace(beak_on_feet, n_frames, tau_min=None), free)[use]
    ate_fasted = ate_vs_fasted(rate, feet_s, bin_idx)

    # population view: PCA across cells, one sample per bin
    z = np.asarray([zscore(cell) for cell in rate])
    pcs = PCA(n_components=N_PCS).fit_transform(z.T)             # (n_kept, N_PCS)

    print(f"  {bird}_{session_id}: {n_cells} cells, {np.sum(use)}/{len(use)} bins used, "
          f"r(time, satiety) = {res['time_sat_r']:.2f}, {len(null_sat)} null sessions, "
          f"{np.sum(p_sat < P_SAT)} cells with p_sat < {P_SAT}")
    res.update(beta=beta, gain=gain, p_sat=p_sat, ate_fasted=ate_fasted, n_null=len(null_sat),
               time_min=time_min[use], pcs=pcs)
    return res


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_session(res, save_path):
    ''' top PCs against time with the satiety trace and feeder periods, and the per-cell coefficients '''
    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(11, 3.5), width_ratios=[2, 1])
    if res['feeder_min'] is not None:
        for f_open, f_close in zip(*res['feeder_min']):
            ax.axvspan(f_open, f_close, color='xkcd:light gray', lw=0)
    for k in range(res['pcs'].shape[1]):
        ax.plot(res['time_min'], res['pcs'][:, k], '.', ms=4, label=f'PC{k + 1}')
    ax.set_xlabel('time in session (min); shaded = feeders open')
    ax.set_ylabel('PC projection')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax_sat = ax.twinx()
    ax_sat.plot(res['trace_min'], res['trace_sat'], color='k', lw=1.5)
    ax_sat.set_ylabel('satiety (s with beak at feet)')
    ax.set_title(f"{res['bird']}_{res['session_id']}   r(time, satiety) = {res['time_sat_r']:.2f}")

    plot_betas(ax_b, [res])
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_betas(ax, results):
    ''' b_satiety against b_time, one dot per cell; filled = passes the pseudo-session null '''
    beta = np.concatenate([r['beta'] for r in results])
    sig = np.concatenate([r['p_sat'] for r in results]) < P_SAT
    b_time, b_sat = beta[:, COLS.index('time')], beta[:, COLS.index('satiety')]
    ax.scatter(b_time[~sig], b_sat[~sig], s=10, facecolors='none', edgecolors='xkcd:gray')
    ax.scatter(b_time[sig], b_sat[sig], s=10, color='xkcd:deep green', label=f'p_sat < {P_SAT}')
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)
    ax.set_xlabel('b_time (log rate / SD)')
    ax.set_ylabel('b_satiety (log rate / SD)')
    ax.legend(frameon=False, fontsize=8)


def plot_summary(all_res, save_path):
    '''
    All cells from the sessions that were used: coefficients, held-out gain
    for each term, the model-free check; and the time-satiety correlation of
    every session, used or not.
    '''
    results = [r for r in all_res if r['skipped'] is None]
    fig, (ax_b, ax_g, ax_m, ax_r) = plt.subplots(1, 4, figsize=(16, 3.8))
    plot_betas(ax_b, results)

    bins = np.linspace(-0.2, 1, 61)
    for term, color in zip(['time', 'satiety'], ['xkcd:dark gray', 'xkcd:deep green']):
        g = np.concatenate([r['gain'][term] for r in results])
        ax_g.hist(np.clip(g, bins[0], bins[-1]), bins=bins, histtype='step', color=color,
                  label=f'{term}: {np.mean(g > 0):.0%} of cells > 0')
    ax_g.axvline(0, color='k', lw=0.5)
    ax_g.set_xlabel('held-out gain (fraction of deviance)')
    ax_g.set_ylabel('cells')
    ax_g.legend(frameon=False, fontsize=8)

    b_sat = np.concatenate([r['beta'][:, COLS.index('satiety')] for r in results])
    ate_fasted = np.concatenate([r['ate_fasted'] for r in results])
    ok = np.isfinite(ate_fasted)
    ax_m.scatter(b_sat[ok], ate_fasted[ok], s=10, color='xkcd:dark gray')
    ax_m.axhline(0, color='k', lw=0.5)
    ax_m.axvline(0, color='k', lw=0.5)
    ax_m.set_xlabel('b_satiety (log rate / SD)')
    ax_m.set_ylabel(f'rate change, ate - fasted\n({LAG_MIN} min apart, frac. of mean rate)')
    if np.sum(ok) > 2:
        ax_m.set_title(f'r = {np.corrcoef(b_sat[ok], ate_fasted[ok])[0, 1]:.2f}', fontsize=10)

    # time-satiety correlation per session: filled = used, open = skipped
    with_r = sorted([r for r in all_res if np.isfinite(r['time_sat_r'])], key=lambda r: r['time_sat_r'])
    for x, r in enumerate(with_r):
        ax_r.plot(x, r['time_sat_r'], 'o', ms=4, color='xkcd:dark gray',
                  fillstyle='full' if r['skipped'] is None else 'none')
    ax_r.axhline(MAX_TIME_SAT_CORR, color='k', lw=0.5, ls='--')
    ax_r.set_xticks(range(len(with_r)))
    ax_r.set_xticklabels([f"{r['bird']}_{r['session_id']}" for r in with_r], rotation=90, fontsize=5)
    ax_r.set_ylabel('r(time, satiety)')
    ax_r.set_title('filled = used, open = skipped', fontsize=10)

    n_cells = len(b_sat)
    n_sig = np.sum(np.concatenate([r['p_sat'] for r in results]) < P_SAT)
    fig.suptitle(f'{len(results)}/{len(all_res)} sessions used, {n_cells} cells; '
                 f'{n_sig} ({n_sig / n_cells:.0%}) pass the pseudo-session null at {P_SAT}', fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    data_dict = np.load(DATA_FILE, allow_pickle=True).item()
    arena_data = loadmat(f'{ARENA_DIR}{ARENA_ITEMS_FILE}', squeeze_me=True)

    print('loading the beak-on-feet state for every session...')
    all_feet = load_all_beak_on_feet(data_dict, arena_data)

    all_res = []
    for bird in data_dict:
        print(f'\n{bird}')
        for session_id in data_dict[bird]['all_sessions']:
            pre = data_dict[bird][session_id]['preprocessed_data']
            if not (('behavior' in pre) and ('ephys' in pre) and ((bird, session_id) in all_feet)):
                continue
            res = analyze_session(data_dict, bird, session_id, all_feet)
            all_res.append(res)
            if res['skipped'] is None:
                plot_session(res, f'{SAVE_DIR}{bird}_{session_id}_satiety_time.png')

    # time-satiety correlation of every session, used or not
    n_used = sum(r['skipped'] is None for r in all_res)
    print(f'\n{n_used}/{len(all_res)} sessions used.  r(time, satiety):')
    for r in all_res:
        print(f"  {r['bird']}_{r['session_id']}: {r['time_sat_r']:.3f}  "
              f"{'used' if r['skipped'] is None else 'skipped: ' + r['skipped']}")

    if n_used:
        plot_summary(all_res, f'{SAVE_DIR}satiety_time_summary.png')
    np.save(f'{SAVE_DIR}satiety_time_results.npy',
            {f"{r['bird']}_{r['session_id']}": r for r in all_res})


if __name__ == '__main__':
    main()

'''
How similar are MUA (reactivation) events to one another?

Same cell selection, event definitions and MUA detection as
remote_activation_mua / remote_activation_next_action (helpers imported,
params copied below). Vectors are pop_normalize rates in MUA_WINDOW around
each MUA peak; the reference is always free windows (random free-time
windows outside MUA events) treated identically.

  A. Overall: Pearson correlation between every pair of MUA events in a
     session, binned by the time between the two events, vs the same for
     pairs of free windows. Answers whether reactivations repeat a pattern
     (high r at short lags) and how fast that pattern drifts.

  Pairs whose windows overlap (lag < MIN_PAIR_LAG_S) are dropped: they share
  frames and would correlate with themselves. Free windows are drawn with the
  same minimum spacing, so the reference pairs obey the same rule.

  B. Within pre-check windows: each MUA event is assigned to the next check
     if it starts within T_BEFORE_S and no site interaction intervenes (as in
     remote_activation_next_action). For every window holding at least
     MIN_PAIR_EVENTS MUA events, the mean pairwise r among those events is one
     value; the same number of free windows is drawn from the same pre-check
     window (time- and count-matched) and gives the paired reference. The
     per-window values are split by the type of the upcoming check (cached vs
     empty). Stats: Wilcoxon (MUA vs matched free, paired by window) and
     Mann-Whitney (cached vs empty, on the MUA values).
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# this script lives in neural/; helpers in utils/ and behavior/
import sys
sys.path.append("..//utils/")
sys.path.append("..//behavior/")

import remote_activation_mua as ram
from remote_activation_next_action import load_checks, assign_to_next_check, _boot_binned, _boot_mean
from event_psth import window_frames
import cell_filters

# ---------------------------------------------------------------------------
# Params (copies of remote_activation_mua / _next_action)
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SAVE_DIR = "../figures/remote_activation/mua_similarity/"

FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5
VISIT_WINDOW = (-0.5, 0.1)
MUA_WINDOW = (-0.04, 0.04)
MUA_VECTOR = 'window'

MUA_METHOD = 'mean_z'
MUA_SMOOTH_S = 0.02
MUA_THRESH_SD = 1.5
MUA_EDGE_SD = 0.0
MUA_MIN_DUR_S = 0.0
MUA_MIN_GAP_S = 0.04
MUA_FREE_RULE = 'peak'
MUA_FREE_HALF_FRAMES = 2          # for MUA_FREE_RULE = 'peak'
FREE_MAX_SD = 1.0                # control windows only where the detection trace < this SD; None = no limit
INTERACTION_PAD_S = 0.1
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

T_BEFORE_S = 60                   # pre-check window, cut at the previous site interaction
MIN_PAIR_EVENTS = 2               # MUA events a pre-check window needs to contribute
FREE_SPACING_S = MUA_WINDOW[1] - MUA_WINDOW[0]   # min spacing between free (control) windows: no overlap
MIN_PAIR_LAG_S = FREE_SPACING_S                  # pairs closer than this share frames and are dropped
LAG_BINS_S = np.array([MIN_PAIR_LAG_S, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1200])  # bin edges, part A
MAX_LAG_S = LAG_BINS_S[-1]
N_BOOT = 1000                     # bootstrap resamples over sessions for CIs
GAP_UNITS = 'sd'                   # right panel of the lag figure: 'r' = MUA - free correlation per
                                  # session; 'sd' = that difference divided by the SD of the
                                  # session's free-pair correlations in the bin (effect size)

RNG = np.random.default_rng(0)
COLORS = ram.COLORS
LEGEND_KW = ram.LEGEND_KW
LEGEND_BELOW = ram.LEGEND_BELOW


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def pairwise_r(vecs):
    ''' upper-triangle Pearson correlations between rows of vecs, and the pair indices '''
    n = vecs.shape[0]
    if n < 2:
        return np.zeros(0), (np.zeros(0, int), np.zeros(0, int))
    c = np.corrcoef(vecs)
    i, j = np.triu_indices(n, k=1)
    return c[i, j], (i, j)


def free_centers_in(free_mask, mua_start, mua_end, lo, hi, window, n, z=None, rng=RNG):
    ''' n free-window centers restricted to frames [lo, hi) '''
    local = np.zeros_like(free_mask)
    local[lo:hi] = free_mask[lo:hi]
    return ram.sample_free_centers(local, mua_start, mua_end, window, n, rng=rng,
                                   z=z, max_sd=FREE_MAX_SD,
                                   min_spacing=int(round(MIN_PAIR_LAG_S / DT)))


# ---------------------------------------------------------------------------
# Per-session analysis
# ---------------------------------------------------------------------------
def analyze_session(data_dict, bird, session_id):
    data_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/"
    spike_fr = np.load(f'{data_dir}aligned_spikes.npy')
    n_cells, n_frames = spike_fr.shape

    keep, reason = cell_filters.select_cells(
        data_dict[bird][session_id], n_cells, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
        min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
    if keep is None:
        print(f'  skipping {bird}_{session_id}: {reason}')
        return None
    fr_keep, _ = cell_filters.filter_cells(data_dict, bird, session_id, n_cells, **CELL_FILTERS)
    spike_fr = spike_fr[keep & fr_keep]
    n_cells = spike_fr.shape[0]
    if n_cells < MIN_CELLS:
        print(f'  skipping {bird}_{session_id}: {n_cells} cells (< MIN_CELLS)')
        return None

    events = ram.load_session_events(data_dir, n_frames, dt=DT, max_check_dur=MAX_CHECK_DUR,
                                     visit_window=VISIT_WINDOW, busy_with=BUSY_WITH)
    pad = int(round(INTERACTION_PAD_S / DT))
    free_mask = ~ram.intervals_to_mask(*events['busy'], n_frames, pad_frames=pad)
    mua_start, mua_end, mua_peak, mua_z = ram.detect_mua_events(
        spike_fr, free_mask, DT, smooth_s=MUA_SMOOTH_S, thresh_sd=MUA_THRESH_SD,
        edge_sd=MUA_EDGE_SD, min_dur_s=MUA_MIN_DUR_S, min_gap_s=MUA_MIN_GAP_S,
        method=MUA_METHOD, free_rule=MUA_FREE_RULE,
        free_half_frames=MUA_FREE_HALF_FRAMES)
    if mua_peak.size < 2:
        print(f'  {bird}_{session_id}: {mua_peak.size} MUA events, skipping')
        return None

    norm_fr = ram.normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG,
                                  sd_bin_frames=SD_BIN_FRAMES, dt=DT)
    mua_win = window_frames(*MUA_WINDOW, DT)[:2]
    if MUA_VECTOR == 'window':
        mua_vecs, ok = ram.pop_vectors(norm_fr, mua_peak, mua_win)
        mua_peak = mua_peak[ok]
    else:
        mua_vecs = np.stack([norm_fr[:, s:e].mean(axis=1) for s, e in zip(mua_start, mua_end)])

    # ---- A: all pairs vs time lag, MUA events and session-wide free windows
    spacing = int(round(MIN_PAIR_LAG_S / DT))
    free_c = ram.sample_free_centers(free_mask, mua_start, mua_end, mua_win, mua_peak.size, rng=RNG,
                                      z=mua_z, max_sd=FREE_MAX_SD, min_spacing=spacing)
    free_vecs, ok = ram.pop_vectors(norm_fr, free_c, mua_win)
    free_c = free_c[ok]
    lag_r = {}
    for name, frames, vecs in [('MUA event', mua_peak, mua_vecs), ('free window', free_c, free_vecs)]:
        r, (i, j) = pairwise_r(vecs)
        lag = np.abs(frames[i] - frames[j]) * DT
        sel = (lag >= MIN_PAIR_LAG_S) & (lag <= MAX_LAG_S)
        lag_r[name] = dict(r=r[sel], lag=lag[sel])

    # ---- B: within pre-check windows, time- and count-matched free windows
    checks = load_checks(data_dir)
    t_before = int(round(T_BEFORE_S / DT))
    nxt, window_len = assign_to_next_check(mua_peak, checks, t_before)
    win_r, win_r_free, win_type, win_n = [], [], [], []
    for c in np.unique(nxt[nxt >= 0]):
        idx = np.where(nxt == c)[0]
        if idx.size < MIN_PAIR_EVENTS:
            continue
        c_on = checks['on'][c]
        lo = c_on - window_len[c]
        fc = free_centers_in(free_mask, mua_start, mua_end, lo, c_on, mua_win, idx.size, z=mua_z)
        fv, _ = ram.pop_vectors(norm_fr, fc, mua_win)
        if fv.shape[0] < MIN_PAIR_EVENTS:
            continue        # not enough free time left in this window for a matched reference
        r_m, (a, b) = pairwise_r(mua_vecs[idx])
        far = np.abs(mua_peak[idx][a] - mua_peak[idx][b]) * DT >= MIN_PAIR_LAG_S
        if far.sum() == 0:
            continue
        win_r.append(r_m[far].mean())
        win_r_free.append(pairwise_r(fv)[0].mean())
        win_type.append(checks['type'][c])
        win_n.append(idx.size)
    win_r, win_r_free = np.asarray(win_r), np.asarray(win_r_free)
    win_type, win_n = np.asarray(win_type), np.asarray(win_n)

    short = lag_r['MUA event']['lag'] <= 10
    print(f'  {bird}_{session_id}: {n_cells} cells, {mua_peak.size} MUA events; '
          f'pairs within 10 s: MUA r = {np.mean(lag_r["MUA event"]["r"][short]):.3f}, '
          f'free r = {np.mean(lag_r["free window"]["r"][lag_r["free window"]["lag"] <= 10]):.3f}; '
          f'{win_r.size} pre-check windows with >= {MIN_PAIR_EVENTS} events '
          f'({np.sum(win_type == "cached check")} cached / {np.sum(win_type == "empty check")} empty), '
          f'within-window MUA r = {np.mean(win_r) if win_r.size else np.nan:.3f}, '
          f'free r = {np.mean(win_r_free) if win_r.size else np.nan:.3f}')

    return dict(bird=bird, session_id=session_id, n_cells=n_cells, n_mua=mua_peak.size,
                lag_r=lag_r, win_r=win_r, win_r_free=win_r_free, win_type=win_type, win_n=win_n)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _title(results, label):
    return (f'{label}: {len(results)} sessions, {sum(r["n_mua"] for r in results)} MUA events\n'
            f'{NORMALIZE} vectors, MUA window {int(round((MUA_WINDOW[1] - MUA_WINDOW[0]) * 1000))} ms, '
            f'{MUA_METHOD} at {MUA_THRESH_SD} SD')


def _session_bin_stats(res, name, n_bins):
    ''' per-bin sum, count and sum of squares of pairwise r for one session and event kind '''
    r, lag = res['lag_r'][name]['r'], res['lag_r'][name]['lag']
    idx = np.digitize(lag, LAG_BINS_S) - 1
    ok = (idx >= 0) & (idx < n_bins)
    S = np.bincount(idx[ok], weights=r[ok], minlength=n_bins)[:n_bins]
    C = np.bincount(idx[ok], minlength=n_bins)[:n_bins]
    Q = np.bincount(idx[ok], weights=r[ok] ** 2, minlength=n_bins)[:n_bins]
    return S, C, Q


def plot_lag(results, save_path, label='all birds'):
    '''
    Left: pairwise r vs time between events, pooled over sessions, MUA pairs vs
    free-window pairs, 95% CI from a bootstrap over sessions. Right: the
    within-session gap, MUA minus free (gray per session, black equal-weight
    mean, shaded 95% CI over sessions). GAP_UNITS = 'sd' divides each
    session's gap by the SD of its free-pair correlations in the bin.
    '''
    centers = np.sqrt(LAG_BINS_S[:-1] * LAG_BINS_S[1:])   # geometric bin centers
    n_bins = len(centers)
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={'wspace': 0.35})

    stats_by = {name: [_session_bin_stats(res, name, n_bins) for res in results]
                for name in ['MUA event', 'free window']}
    for name, off in [('MUA event', 0.95), ('free window', 1.05)]:
        sums = [S for S, C, Q in stats_by[name]]
        counts = [C for S, C, Q in stats_by[name]]
        m, lo, hi = _boot_binned(sums, counts, n_boot=N_BOOT)
        with np.errstate(invalid='ignore', divide='ignore'):
            for S_, C_ in zip(sums, counts):
                ax[0].plot(centers * off, S_ / C_, '-', color=COLORS[name], lw=0.5, alpha=0.25)
        ax[0].errorbar(centers * off, m, [m - lo, hi - m], fmt='o-', ms=4, lw=1, color=COLORS[name],
                       label=f'{name} pairs ({len(results)} sessions)')
    ax[0].set_xscale('log')
    ax[0].axhline(0, color='k', lw=0.5)
    ax[0].set_xlabel('time between events (s)')
    ax[0].set_ylabel('pairwise correlation')
    ax[0].legend(**LEGEND_BELOW)
    ax[0].spines[['top', 'right']].set_visible(False)

    gaps = np.full((len(results), n_bins), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        for k in range(len(results)):
            S_m, C_m, _ = stats_by['MUA event'][k]
            S_f, C_f, Q_f = stats_by['free window'][k]
            gap = S_m / C_m - S_f / C_f
            if GAP_UNITS == 'sd':
                var_f = Q_f / C_f - (S_f / C_f) ** 2
                gap = gap / np.sqrt(np.where(var_f > 0, var_f, np.nan))
            gaps[k] = gap
    ylabel = 'MUA - free, within session' + ('' if GAP_UNITS == 'r' else ' (SDs of free-pair r)')
    ram.gap_panel(ax[1], centers, gaps, results, label, 'time between events (s)', ylabel,
                  n_boot=N_BOOT, log_x=True)

    f.suptitle(_title(results, label), fontsize=10, y=1.02)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    plt.show()


def plot_precheck(results, save_path, label='all birds', bins=np.linspace(-0.6, 1.0, 41)):
    '''
    Left: per-window mean pairwise r among MUA events, by upcoming check type
    (filled), with the time- and count-matched free windows as outlines.
    Right: the per-window difference MUA - matched free, by type, with the
    equal-weight session mean and its 95% CI drawn per type. Stats printed.
    '''
    r = np.concatenate([res['win_r'] for res in results])
    rf = np.concatenate([res['win_r_free'] for res in results])
    t = np.concatenate([res['win_type'] for res in results])
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={'wspace': 0.35})
    print(f'[{label}] pre-check windows, mean pairwise r among MUA events vs matched free:')
    for ct in ['cached check', 'empty check']:
        sel = t == ct
        if not sel.any():
            continue
        ax[0].hist(r[sel], bins=bins, color=COLORS[ct], alpha=0.7,
                   label=f'next = {ct}: MUA (n={sel.sum()} windows)')
        ax[0].hist(rf[sel], bins=bins, histtype='step', color=COLORS[ct], lw=1.2,
                   label='matched free')
        ax[1].hist(r[sel] - rf[sel], bins=np.linspace(-1, 1, 41), color=COLORS[ct], alpha=0.7,
                   label=f'next = {ct} (n={sel.sum()} windows)')
        g, glo, ghi, ns = ram.session_mean_ci([res['win_r'][res['win_type'] == ct] for res in results],
                                              [res['win_r_free'][res['win_type'] == ct] for res in results])
        ram.mean_ci_vline(ax[1], g, glo, ghi, color=COLORS[ct])
        p_pair = stats.wilcoxon(r[sel] - rf[sel]).pvalue if sel.sum() > 1 else np.nan
        print(f'    next = {ct:12s}: pooled MUA {r[sel].mean():.3f}, free {rf[sel].mean():.3f}, '
              f'Wilcoxon p = {p_pair:.3g}; session-mean gap {g:.3f} [{glo:.3f}, {ghi:.3f}] ({ns} sessions)')
    c, e = t == 'cached check', t == 'empty check'
    if c.sum() > 1 and e.sum() > 1:
        print(f'    cached vs empty: Mann-Whitney p = {stats.mannwhitneyu(r[c], r[e]).pvalue:.3g} (MUA r), '
              f'{stats.mannwhitneyu(r[c] - rf[c], r[e] - rf[e]).pvalue:.3g} (difference)')
    for a in ax:
        a.axvline(0, color='k', lw=0.5)
        a.set_ylabel('pre-check windows')
        a.legend(**LEGEND_BELOW)
        a.spines[['top', 'right']].set_visible(False)
    ax[0].set_xlabel('mean pairwise r among events in the window')
    ax[1].set_xlabel('MUA - matched free (per window); dashed = session mean, band = 95% CI')
    f.suptitle(_title(results, label) + f', windows of {T_BEFORE_S} s before a check', fontsize=10, y=1.02)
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
            if res is not None:
                results.append(res)

    if results:
        tag = f'mua{int(round((MUA_WINDOW[1] - MUA_WINDOW[0]) * 1000))}ms_{MUA_METHOD}{MUA_THRESH_SD:g}sd_{NORMALIZE}'
        for bird in data_dict:
            br = [r for r in results if r['bird'] == bird]
            if not br:
                continue
            bird_dir = f'{SAVE_DIR}{bird}/'
            os.makedirs(bird_dir, exist_ok=True)
            plot_lag(br, f'{bird_dir}mua_similarity_lag_{tag}.png', label=bird)
            plot_precheck(br, f'{bird_dir}mua_similarity_precheck_{tag}.png', label=bird)
        plot_lag(results, f'{SAVE_DIR}mua_similarity_lag_{tag}.png')
        plot_precheck(results, f'{SAVE_DIR}mua_similarity_precheck_{tag}.png')
        np.save(f'{SAVE_DIR}mua_similarity_{tag}.npy',
                {f"{r['bird']}_{r['session_id']}": r for r in results})

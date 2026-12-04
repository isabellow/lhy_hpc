'''
Which cells take part in check responses, which in MUA (reactivation) events,
and are they the same cells?

Per session, with the same cell selection, event definitions and MUA
detection as remote_activation_mua (helpers imported, params copied below):

  Check modulation (Chettih et al. 2024 Fig 2B-E in spirit)
    For each cell: firing rate in EVENT_WINDOW after each check vs a baseline
    window before the same check (CHECK_BASELINE_WINDOW), paired across
    checks. Wilcoxon signed-rank p and a modulation index
    (event - base) / (event + base). Class: 'up', 'down' or 'none'.

  MUA participation
    For each cell: pop_normalize rate in MUA_WINDOW around each MUA peak vs
    the same in count-matched free windows, Mann-Whitney p, and the mean
    difference ('mua_index'). Also the fraction of MUA events in which the
    cell fires at least one spike, minus the same fraction in free windows
    ('mua_participation'). Class: 'up', 'down' or 'none' by p and sign.

  Overlap
    2 x 2 table of check-modulated (up or down) vs MUA participant (up) with a
    Fisher exact test; scatter of the two indices coloured by waveform cluster.

Outputs per session: a CSV with one row per cell (phy ID, waveform cluster,
width, rate, both indices and p-values, classes) and a printed list of phy
IDs per class, ready to paste into run_spike_video_gui.cell_ids. Across
sessions: pooled scatter and the per-session overlap.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# this script lives in neural/; helpers in utils/ and behavior/
import sys
sys.path.append("..//utils/")
sys.path.append("..//behavior/")

import remote_activation_mua as ram
from remote_activation_next_action import load_checks
from event_psth import window_frames
import cell_filters
from plot_feature_grid import CLUSTER_COLORS, CODE_STYLE   # waveform-cluster colors, kept in one place

# ---------------------------------------------------------------------------
# Params (copies of remote_activation_mua, plus the baseline window and alpha)
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SAVE_DIR = "../figures/remote_activation/cell_participation/"

FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5
EVENT_WINDOW = (0.1, 0.4)             # s relative to check onset
CHECK_BASELINE_WINDOW = (-1.5, -0.5)  # s relative to check onset, the paired baseline
VISIT_WINDOW = (-0.5, 0.12)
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
FREE_SPACING_S = MUA_WINDOW[1] - MUA_WINDOW[0]   # min spacing between free (control) windows: no overlap
FREE_MAX_SD = None                # control windows only where the detection trace < this SD; None = no limit
INTERACTION_PAD_S = 0.1
BUSY_WITH = ('site', 'feeder', 'eating', 'visit')

NORMALIZE = 'pop_normalize'
STD_REG = 0.6
SD_BIN_FRAMES = None

LHY_ONLY = True
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 6]
MIN_WIDTH_MS = 0.1
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')
MIN_CELLS = 10

MIN_CHECKS = 20                 # checks needed to test a session
MIN_MUA_EVENTS = 20             # MUA events needed to test a session
ALPHA = 0.01                    # per-cell significance; see BONFERRONI
BONFERRONI = False              # divide ALPHA by the number of cells in the session
CHECK_TYPES = ('cached check', 'empty check')   # which checks define check modulation

RNG = np.random.default_rng(0)
LEGEND_KW = ram.LEGEND_KW
LEGEND_BELOW = ram.LEGEND_BELOW


# ---------------------------------------------------------------------------
# Per-cell tests
# ---------------------------------------------------------------------------
def paired_modulation(event_rates, base_rates):
    '''
    event_rates, base_rates : (n_events, n_cells) rates in the two windows.
    Returns per-cell modulation index and Wilcoxon p (nan if untestable).
    '''
    ev, ba = event_rates.mean(axis=0), base_rates.mean(axis=0)
    index = (ev - ba) / (ev + ba + 1e-9)
    p = np.full(ev.size, np.nan)
    for c in range(ev.size):
        d = event_rates[:, c] - base_rates[:, c]
        if np.any(d != 0):
            p[c] = stats.wilcoxon(d, zero_method='zsplit').pvalue
    return index, p


def unpaired_difference(a, b):
    '''
    a, b : (n_a, n_cells), (n_b, n_cells). Per-cell mean(a) - mean(b) and
    Mann-Whitney p.
    '''
    diff = a.mean(axis=0) - b.mean(axis=0)
    p = np.full(diff.size, np.nan)
    for c in range(diff.size):
        if np.ptp(np.concatenate([a[:, c], b[:, c]])) > 0:
            p[c] = stats.mannwhitneyu(a[:, c], b[:, c], alternative='two-sided').pvalue
    return diff, p


def classify(index, p, alpha):
    out = np.array(['none'] * index.size, dtype=object)
    sig = np.isfinite(p) & (p < alpha)
    out[sig & (index > 0)] = 'up'
    out[sig & (index < 0)] = 'down'
    return out


# ---------------------------------------------------------------------------
# Per-session analysis
# ---------------------------------------------------------------------------
def analyze_session(data_dict, bird, session_id):
    session_data = data_dict[bird][session_id]
    data_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/"
    spike_fr = np.load(f'{data_dir}aligned_spikes.npy')
    cluster_ids = np.load(f'{data_dir}aligned_spikes_ids.npy')
    n_all, n_frames = spike_fr.shape

    keep, reason = cell_filters.select_cells(
        session_data, n_all, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
        min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
    if keep is None:
        print(f'  skipping {bird}_{session_id}: {reason}')
        return None
    fr_keep, _ = cell_filters.filter_cells(data_dict, bird, session_id, n_all, **CELL_FILTERS)
    sel = keep & fr_keep
    spike_fr, cluster_ids = spike_fr[sel], cluster_ids[sel]
    n_cells = spike_fr.shape[0]
    if n_cells < MIN_CELLS:
        print(f'  skipping {bird}_{session_id}: {n_cells} cells (< MIN_CELLS)')
        return None

    # per-cell descriptors, where the data dict has them
    def per_cell(key, sub=None):
        if key not in session_data:
            return np.full(n_cells, np.nan)
        v = session_data[key][sub] if sub else session_data[key]
        v = np.asarray(v, dtype=float)
        return v[sel] if v.shape[0] == n_all else np.full(n_cells, np.nan)
    wf_cluster = per_cell('wf_cluster')
    width_ms = per_cell('wf_features_v2', 'width_ms')
    asymmetry = per_cell('wf_features_v2', 'asymmetry')
    mean_rate_hz = spike_fr.mean(axis=1) / DT

    # events: checks, MUA events, free windows (as in the other scripts)
    events = ram.load_session_events(data_dir, n_frames, dt=DT, max_check_dur=MAX_CHECK_DUR,
                                     visit_window=VISIT_WINDOW, busy_with=BUSY_WITH)
    pad = int(round(INTERACTION_PAD_S / DT))
    free_mask = ~ram.intervals_to_mask(*events['busy'], n_frames, pad_frames=pad)
    mua_start, mua_end, mua_peak, z_trace = ram.detect_mua_events(
        spike_fr, free_mask, DT, smooth_s=MUA_SMOOTH_S, thresh_sd=MUA_THRESH_SD,
        edge_sd=MUA_EDGE_SD, min_dur_s=MUA_MIN_DUR_S, min_gap_s=MUA_MIN_GAP_S,
        method=MUA_METHOD, free_rule=MUA_FREE_RULE,
        free_half_frames=MUA_FREE_HALF_FRAMES)
    checks = load_checks(data_dir)
    check_on = checks['on'][np.isin(checks['type'], CHECK_TYPES)]
    if check_on.size < MIN_CHECKS or mua_peak.size < MIN_MUA_EVENTS:
        print(f'  skipping {bird}_{session_id}: {check_on.size} checks, {mua_peak.size} MUA events')
        return None

    rate_hz = spike_fr / DT
    norm_fr = ram.normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG,
                                  sd_bin_frames=SD_BIN_FRAMES, dt=DT)
    ev_win = window_frames(*EVENT_WINDOW, DT)[:2]
    base_win = window_frames(*CHECK_BASELINE_WINDOW, DT)[:2]
    mua_win = window_frames(*MUA_WINDOW, DT)[:2]
    alpha = ALPHA / n_cells if BONFERRONI else ALPHA

    # check modulation: event window vs paired pre-check baseline, in Hz
    ev_rates, ok_e = ram.pop_vectors(rate_hz, check_on, ev_win)
    base_rates, ok_b = ram.pop_vectors(rate_hz, check_on, base_win)
    both = ok_e & ok_b
    ev_rates = ram.pop_vectors(rate_hz, check_on[both], ev_win)[0]
    base_rates = ram.pop_vectors(rate_hz, check_on[both], base_win)[0]
    check_index, check_p = paired_modulation(ev_rates, base_rates)
    check_class = classify(check_index, check_p, alpha)

    # MUA participation: normalized rate in MUA windows vs free windows
    mua_z, ok = ram.pop_vectors(norm_fr, mua_peak, mua_win)
    mua_peak = mua_peak[ok]
    free_c = ram.sample_free_centers(free_mask, mua_start, mua_end, mua_win, mua_peak.size, rng=RNG,
                                      z=z_trace, max_sd=FREE_MAX_SD,
                                      min_spacing=int(round(FREE_SPACING_S / DT)))
    free_z, _ = ram.pop_vectors(norm_fr, free_c, mua_win)
    mua_index, mua_p = unpaired_difference(mua_z, free_z)
    mua_class = classify(mua_index, mua_p, alpha)
    # fraction of events with at least one spike from the cell
    mua_counts = ram.pop_vectors(spike_fr, mua_peak, mua_win)[0] * (mua_win[1] - mua_win[0])
    free_counts = ram.pop_vectors(spike_fr, free_c, mua_win)[0] * (mua_win[1] - mua_win[0])
    mua_participation = (mua_counts > 0.5).mean(axis=0) - (free_counts > 0.5).mean(axis=0)

    # overlap
    check_mod = check_class != 'none'
    mua_part = mua_class == 'up'
    table = np.array([[np.sum(check_mod & mua_part), np.sum(check_mod & ~mua_part)],
                      [np.sum(~check_mod & mua_part), np.sum(~check_mod & ~mua_part)]])
    fisher_p = stats.fisher_exact(table)[1]

    df = pd.DataFrame(dict(
        bird=bird, session_id=session_id, phy_id=cluster_ids, wf_cluster=wf_cluster,
        width_ms=width_ms, asymmetry=asymmetry, mean_rate_hz=mean_rate_hz,
        check_index=check_index, check_p=check_p, check_class=check_class,
        mua_index=mua_index, mua_p=mua_p, mua_participation=mua_participation,
        mua_class=mua_class))

    print(f'  {bird}_{session_id}: {n_cells} cells, {int(both.sum())} checks, {mua_peak.size} MUA events; '
          f'check up/down: {np.sum(check_class == "up")}/{np.sum(check_class == "down")}, '
          f'MUA up/down: {np.sum(mua_class == "up")}/{np.sum(mua_class == "down")}, '
          f'both (check-modulated & MUA up): {table[0, 0]}, Fisher p = {fisher_p:.3g}')
    for name, mask in [('check up', check_class == 'up'), ('check down', check_class == 'down'),
                       ('MUA up', mua_part), ('both', check_mod & mua_part)]:
        print(f'      {name:10s} phy IDs: {cluster_ids[mask].tolist()}')

    return dict(bird=bird, session_id=session_id, df=df, table=table, fisher_p=fisher_p)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def wf_color(code):
    """ color of a waveform-cluster code, as in plot_feature_grid """
    code = int(code)
    if code < 0:
        return CODE_STYLE.get(code, CODE_STYLE[-1])[1]
    return CLUSTER_COLORS[code % len(CLUSTER_COLORS)]


def plot_scatter(df, save_path, title):
    """
    Check modulation index vs MUA index per cell, colored by waveform cluster.
    Filled circle: modulated by checks (up or down) and MUA up. Open circle:
    one of the two. Small dot: neither.
    """
    f, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={'width_ratios': [2, 1], 'wspace': 0.35})
    check_mod = df['check_class'] != 'none'
    mua_up = df['mua_class'] == 'up'
    both, one, neither = check_mod & mua_up, check_mod ^ mua_up, ~(check_mod | mua_up)
    codes = sorted(df['wf_cluster'].dropna().unique(), key=lambda c: (c < 0, c))
    x, y = df['check_index'], df['mua_index']
    for k in codes:
        sel = df['wf_cluster'] == k
        color = wf_color(k)
        name = f'wf cluster {int(k)}' if k >= 0 else CODE_STYLE.get(int(k), CODE_STYLE[-1])[0]
        ax[0].scatter(x[sel & neither], y[sel & neither], s=6, color=color, lw=0, alpha=1)
        ax[0].scatter(x[sel & one], y[sel & one], s=28, facecolors='none', edgecolors=color, lw=1, alpha=1)
        ax[0].scatter(x[sel & both], y[sel & both], s=28, color=color, lw=0, alpha=1)
        ax[0].scatter([], [], s=28, color=color, lw=0, label=f'{name} (n={sel.sum()})')
    for m, lab in [(dict(s=28, color='xkcd:gray', lw=0), 'check-modulated and MUA up'),
                   (dict(s=28, facecolors='none', edgecolors='xkcd:gray', lw=1), 'one of the two'),
                   (dict(s=6, color='xkcd:gray', lw=0), 'neither')]:
        ax[0].scatter([], [], label=lab, **m)
    ax[0].axhline(0, color='k', lw=0.5); ax[0].axvline(0, color='k', lw=0.5)
    ax[0].set_xlabel('check modulation index\n(event - baseline) / (event + baseline)')
    ax[0].set_ylabel('MUA index\nmean z in MUA events - free windows')
    ax[0].legend(ncol=2, **LEGEND_BELOW)

    cats = ['check up', 'check down', 'MUA up', 'both']
    counts = [np.sum(df['check_class'] == 'up'), np.sum(df['check_class'] == 'down'),
              int(mua_up.sum()), int(both.sum())]
    ax[1].bar(cats, counts, color=['xkcd:deep green', 'xkcd:apple green', 'xkcd:scarlet', 'xkcd:dark gray'])
    ax[1].set_ylabel(f'cells (of {len(df)})')
    ax[1].tick_params(axis='x', rotation=30)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    f.suptitle(title, fontsize=10, y=1.0)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    plt.close(f)


def plot_overlap_summary(results, save_path):
    """ per session: fraction of check-modulated cells that are MUA participants, and vice versa """
    sess = [f"{r['bird']}_{r['session_id']}" for r in results]
    t = np.array([r['table'] for r in results])
    f_check_in_mua = t[:, 0, 0] / np.maximum(t[:, 0].sum(axis=1), 1)
    f_mua_in_check = t[:, 0, 0] / np.maximum(t[:, :, 0].sum(axis=1), 1)
    f, ax = plt.subplots(figsize=(6, 0.3 * len(results) + 1.8))
    y = np.arange(len(sess))
    ax.barh(y - 0.2, f_check_in_mua, 0.4, color='xkcd:deep green', label='check-modulated cells that are MUA up')
    ax.barh(y + 0.2, f_mua_in_check, 0.4, color='xkcd:scarlet', label='MUA-up cells that are check-modulated')
    for i, r in enumerate(results):
        ax.text(1.03, i, str(r['table'][0, 0]), va='center', ha='left', fontsize=8,
                transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(1.03, -0.7, 'N cells\n(both)', va='bottom', ha='left', fontsize=8,
            transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_yticks(y); ax.set_yticklabels(sess, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel('fraction')
    ax.legend(**LEGEND_BELOW)
    ax.spines[['top', 'right']].set_visible(False)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    print('Fisher exact p per session (check-modulated x MUA up): ' +
          ', '.join(f"{s_}: {r['fisher_p']:.2g}" for s_, r in zip(sess, results)))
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
            tag = f'{bird}_{session_id}'
            res['df'].to_csv(f'{SAVE_DIR}{tag}_cell_participation.csv', index=False)
            plot_scatter(res['df'], f'{SAVE_DIR}{tag}_cell_participation.png',
                         f'{tag}: {len(res["df"])} cells, Fisher p = {res["fisher_p"]:.3g}')

    if results:
        all_df = pd.concat([r['df'] for r in results], ignore_index=True)
        all_df.to_csv(f'{SAVE_DIR}all_sessions_cell_participation.csv', index=False)
        plot_scatter(all_df, f'{SAVE_DIR}all_sessions_cell_participation.png',
                     f'all sessions: {len(all_df)} cells')
        plot_overlap_summary(results, f'{SAVE_DIR}overlap_summary.png')

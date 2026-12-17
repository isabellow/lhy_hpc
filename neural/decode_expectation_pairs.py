"""
Can the population tell apart checks and retrievals of seeds the bird expects,
seeds it doesn't expect, and empty sites? If so, when relative to onset?

Event types, by what the bird should expect to find in the site
(format_behavior_data.get_expectation_status):
    empty/baited visit  (INCLUDE_VISITS) hop to the perch of a site the bird
                        believes is empty: empty, or holding a bait it hasn't
                        found. Visits are perch arrivals with no eating or site
                        interaction during the stay, as in
                        check_visit_reactivation; perches without a cache site
                        are left out
    cached visit        (INCLUDE_VISITS) hop to the perch of a site holding a
                        seed the bird cached
    empty check         check of an empty site
    cached check      check of a site holding a seed the bird cached
    baited retrieval  retrieval of a bait on the bird's first interaction with
                      the site (it can't know the seed is there)
    cached retrieval  retrieval of a seed the bird cached
With DISCOVERED_BAIT = 'drop', visits, checks and retrievals of a bait the
bird has already found are left out.

Per session and per pair of event types, as in decode_check_expectation:
  1. The population vector at each time point t (T_FIRST to T_LAST, every
     T_STEP) is the mean normalized activity in a BIN_WIDTH window attached to
     t (WINDOW_ALIGN; 'end' = t = 0 uses only pre-onset activity).
  2. Bins of a check / retrieval within OVERLAP_PAD_S of another interaction
     (OVERLAP_WITH) are unusable; bins of a visit outside the stay are unusable.
  3. Each event of the rarer type is time-matched to MATCH_RATIO events of the
     other within TIME_MATCH_S. If that leaves fewer than MIN_PER_CLASS of
     either type and ALL_IF_TOO_FEW, every event is used instead.
     TIME_MATCH_S = None always uses every event.
  4. Stratified K-fold cross-validation, one classifier per time point,
     out-of-fold predictions pooled before scoring. Null: N_SHUFFLE label
     shuffles with the folds fixed.

Figures
  per session: row 1, PSTH of every cell around each event type (sorted by
    peak time on alternate empty checks, empty checks plotted on the others).
    Below, a triangle of decoder panels sharing the PSTH time axes: column j
    compares TYPES[j] with each type to its right, the last type on top.
  summary: the same triangle, mean +/- bootstrap SEM over sessions.
"""

import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

# this script lives in neural/, next to check_visit_reactivation.py
sys.path.append("..//utils/")
sys.path.append("..//behavior/")
import remote_activation_mua as ram          # normalize_rates, fbd (format_behavior_data)
import cell_filters
from pop_decoder_utils import (list_sessions, window_offsets, events_in_bounds, event_vectors,
                               usable_bins, interaction_intervals, match_events, analysis_periods,
                               in_periods, make_classifier, score_predictions, boot_sem)
fbd = ram.fbd

# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SESSION_INFO_FILE = f"{ROOT_DIR}good_sessions.xlsx"    # feeder open / close times
SAVE_DIR = "../figures/decoder/expectation_pairs/"
BIRDS = None                      # None = all birds, or e.g. ['TRQ82']
SESSIONS = None                   # None = all sessions, or e.g. ['260813']
EXCLUDE_BIRDS = []

FPS = 50
DT = 1 / FPS
ANALYSIS_PERIODS = 'all'   # 'all' | 'feeder_closed' | 'feeder_open' | [(start_min, end_min), ...]

# events
INCLUDE_VISITS = True             # add empty/baited and cached visits to the PSTHs and the decoder grid
MAX_CHECK_DUR = 1.5               # s
DISCOVERED_BAIT = 'cached'          # 'drop' leaves out events at baits the bird already found; 'cached' pools them with cached
OVERLAP_WITH = ('site', 'eating', 'feeder')          # any of 'site', 'eating', 'feeder'
OVERLAP_PAD_S = 0.1

# cells (as in check_visit_reactivation)
LHY_ONLY = True
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 7]   # waveform clusters; None = all
MIN_WIDTH_MS = 0
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=0.1, cell_type='all')
MIN_CELLS = 10
STD_REG = 0.6                     # Hz added to each cell's SD in pop_normalize

# sliding window
BIN_WIDTH = 0.1                   # s
T_FIRST, T_LAST = -0.5, 0.52       # s from onset
T_STEP = 0.02                     # s between time points
WINDOW_ALIGN = 'end'              # 'end' | 'start' | 'center' (see window_offsets)

# event selection
TIME_MATCH_S = 60 * 30            # s; None = always use every event
MATCH_RATIO = 3                   # events of the commoner type per event of the rarer type
ALL_IF_TOO_FEW = True             # fall back to every event if matching leaves < MIN_PER_CLASS
MIN_PER_CLASS = 4                 # events of each type needed to decode a pair

# decoder
CLASSIFIER, C = 'logistic', 1.0   # 'logistic' | 'lda'; C = inverse L2 strength for logistic
SCORE_TYPE = 'auc'                # 'auc' | 'balanced_accuracy'
N_FOLDS = 5                       # reduced automatically to the size of the rarer class
GROUP_BY_SITE = False             # hold out whole sites (StratifiedGroupKFold)
N_SHUFFLE = 100                   # label shuffles per pair per session
N_BOOT = 1000
RNG = np.random.default_rng(354512)

# plots
PSTH_SMOOTH = 2                   # frames, Gaussian SD
TYPE_COLORS = {'empty/baited visit': 'xkcd:gray', 'cached visit': 'xkcd:dark grey',
               'empty check': 'xkcd:apple green', 'cached check': 'xkcd:deep green',
               'baited retrieval': 'xkcd:lavender', 'cached retrieval': 'xkcd:purple'}

# ---------------------------------------------------------------------------
# Derived
# ---------------------------------------------------------------------------
TYPES = ((['empty/baited visit', 'cached visit'] if INCLUDE_VISITS else [])
         + ['empty check', 'cached check', 'baited retrieval', 'cached retrieval'])
# event type: (source, expectation statuses it takes)
EVENT_DEFS = {'empty/baited visit': ('visit', (fbd.SITE_EMPTY, fbd.SITE_BAITED)),
              'cached visit': ('visit', (fbd.SITE_CACHED,)),
              'empty check': ('check', (fbd.SITE_EMPTY,)),
              'cached check': ('check', (fbd.SITE_CACHED,)),
              'baited retrieval': ('retrieval', (fbd.SITE_BAITED,)),
              'cached retrieval': ('retrieval', (fbd.SITE_CACHED,))}
# decoder panel (row r, column j) compares TYPES[j] with TYPES[-1 - r]
GRID = {(r, j): (TYPES[j], TYPES[-1 - r]) for r in range(len(TYPES) - 1) for j in range(len(TYPES) - 1 - r)}

TIME_POINTS = np.arange(T_FIRST, T_LAST + 1e-9, T_STEP)
START_OFF, END_OFF = window_offsets(TIME_POINTS, BIN_WIDTH, DT, align=WINDOW_ALIGN)
F_START = np.arange(int(round(T_FIRST / DT)), int(round(T_LAST / DT)))     # PSTH: one-frame bins
F_END = F_START + 1
SCORE_LABEL = 'decoder AUC' if SCORE_TYPE == 'auc' else 'balanced accuracy'
PERIOD_LABEL = ANALYSIS_PERIODS if isinstance(ANALYSIS_PERIODS, str) else 'custom periods'


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_session(data_dict, bird, session_id):
    ''' filtered, normalized activity (cells, n_frames) and behavior; None if the session is skipped '''
    pre = data_dict[bird][session_id]['preprocessed_data']
    if not (('behavior' in pre) and ('ephys' in pre)):
        return None
    data_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/"
    spike_fr = np.load(f'{data_dir}aligned_spikes.npy')
    n_cells, n_frames = spike_fr.shape

    keep, reason = cell_filters.select_cells(
        data_dict[bird][session_id], n_cells, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
        min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
    if keep is None:
        print(f'  skipping: {reason}')
        return None
    fr_keep, _ = cell_filters.filter_cells(data_dict, bird, session_id, n_cells, **CELL_FILTERS)
    spike_fr = spike_fr[keep & fr_keep]
    if spike_fr.shape[0] < MIN_CELLS:
        print(f'  skipping: {spike_fr.shape[0]} cells (< MIN_CELLS)')
        return None

    seed_struct, count_data = fbd.load_behavior_data(data_dir)
    periods = analysis_periods(dict(n_frames=n_frames, bird=bird, session_id=session_id),
                               ANALYSIS_PERIODS, SESSION_INFO_FILE, FPS, verbose=True)
    F = ram.normalize_rates(spike_fr, how='pop_normalize', std_reg=STD_REG, sd_bin_frames=None, dt=DT)
    return dict(bird=bird, session_id=session_id, F=F, n_frames=n_frames,
                count_data=count_data, seed_struct=seed_struct, periods=periods)


def session_events(sess, start, end):
    '''
    Onsets, sites (fold groups) and usable bins (n_bins, n_events) of each type
    in TYPES, for the bins [onset + start, onset + end) in frames. Events outside
    the recording or the analysis periods, or with no usable bin, are dropped.
    '''
    cd, ss, n_frames = sess['count_data'], sess['seed_struct'], sess['n_frames']
    times = {k: fbd.get_event_times(cd, ss, k, max_check_dur=MAX_CHECK_DUR, dt=DT,
                                    discovered_bait=DISCOVERED_BAIT) for k in ('check', 'retrieval')}
    if INCLUDE_VISITS:
        # window truncated to the stay; the arrival is the one perch onset inside each window.
        # perchNum < n_sites is the 0-indexed cache site (as in build_data_dict); the site's
        # status at arrival is what the bird should expect to find there
        v0, v1, perch = fbd.get_visits_refined(cd, n_frames, dt=DT, exclude_feeders=True,
                                               window=(start[0] * DT, end[-1] * DT))
        perch_on = np.sort(np.asarray(cd['newPerch']).astype(int))
        v_on = perch_on[np.searchsorted(perch_on, v0)]
        has_site = perch < np.atleast_2d(ss['seedChanges']).shape[1]
        v_on, v0, v1, v_site = v_on[has_site], v0[has_site], v1[has_site], perch[has_site]
        v_status, _ = fbd.get_expectation_status(cd, ss, v_on, v_site, discovered_bait=DISCOVERED_BAIT)
    other_on, other_off = interaction_intervals(cd, OVERLAP_WITH)
    pad = int(round(OVERLAP_PAD_S / DT))
    out = {}
    for typ in TYPES:
        source, codes = EVENT_DEFS[typ]
        if source == 'visit':
            i = np.isin(v_status, codes)
            on, site = v_on[i], v_site[i]
            usable = (on[None] + start[:, None] >= v0[i][None]) & (on[None] + end[:, None] <= v1[i][None])
        else:
            on, off, site, status = times[source]
            i = np.isin(status, codes)
            on, off, site = on[i], off[i], site[i]
            usable = usable_bins(on, off, other_on, other_off, start, end, pad)
        ok = events_in_bounds(on, start, end, n_frames) & in_periods(on, sess['periods']) & usable.any(axis=0)
        out[typ] = dict(on=on[ok], site=site[ok], usable=usable[:, ok])
    return out


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------
def pick_events(on_a, on_b):
    '''
    Indices into a and b of the events to decode, and whether they are
    time-matched (each event of the rarer type matched to MATCH_RATIO of the
    other within TIME_MATCH_S, by match_events) or all events.
    '''
    if TIME_MATCH_S is not None:
        swap = len(on_a) > len(on_b)          # the rarer type goes first, as in decode_check_expectation
        i_rare, i_other = match_events(*((on_b, on_a) if swap else (on_a, on_b)), TIME_MATCH_S, MATCH_RATIO)
        ia, ib = (i_other, i_rare) if swap else (i_rare, i_other)
        if min(len(ia), len(ib)) >= MIN_PER_CLASS or not ALL_IF_TOO_FEW:
            return np.asarray(ia), np.asarray(ib), True
    return np.arange(len(on_a)), np.arange(len(on_b)), False


def make_folds(y, groups):
    k = int(min(N_FOLDS, np.bincount(y).min()))
    seed = int(RNG.integers(1e9))
    if GROUP_BY_SITE:
        return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros_like(y), y, groups))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros_like(y), y))


def decode(X, y, usable, folds):
    '''
    Cross-validated score at each time point: a classifier per time point, fit
    on the training events usable there, applied to the held-out events usable
    there; predictions pooled over folds before scoring.
    X : (n_t, n_events, n_cells); usable : (n_t, n_events). nan where a class is missing.
    '''
    pred = np.full(usable.shape, np.nan)
    for tr, te in folds:
        for i in range(len(TIME_POINTS)):
            tr_i, te_i = tr[usable[i, tr]], te[usable[i, te]]
            if min(np.sum(y[tr_i] == 1), np.sum(y[tr_i] == 0)) < 2 or te_i.size == 0:
                continue
            clf = make_classifier(CLASSIFIER, C).fit(X[i, tr_i], y[tr_i])
            pred[i, te_i] = clf.predict_proba(X[i, te_i])[:, 1]
    return np.array([score_predictions(y, p, SCORE_TYPE) for p in pred])


def decode_pair(E, ev, a, b):
    ''' score over time for type a (1) vs type b (0), its label-shuffle null, and the events used '''
    ia, ib, matched = pick_events(ev[a]['on'], ev[b]['on'])
    if min(len(ia), len(ib)) < MIN_PER_CLASS:
        return None
    X = np.concatenate([E[a][:, ia], E[b][:, ib]], axis=1)
    usable = np.concatenate([ev[a]['usable'][:, ia], ev[b]['usable'][:, ib]], axis=1)
    y = np.r_[np.ones(len(ia), int), np.zeros(len(ib), int)]
    folds = make_folds(y, np.r_[ev[a]['site'][ia], ev[b]['site'][ib]])
    score = decode(X, y, usable, folds)
    null = np.stack([decode(X, RNG.permutation(y), usable, folds) for _ in range(N_SHUFFLE)])
    return dict(score=score, null=null, n=(len(ia), len(ib)), matched=matched)


# ---------------------------------------------------------------------------
# Per session
# ---------------------------------------------------------------------------
def session_psth(sess, ev):
    '''
    Mean smoothed activity (cells, n_frames) around each event type, usable
    frames only, and the cell order: peak time on alternate empty checks
    (0, 2, 4, ...), with empty checks plotted on the others (1, 3, 5, ...).
    '''
    norm = gaussian_filter1d(sess['F'], PSTH_SMOOTH, axis=1)

    def psth(typ, idx):
        if len(idx) == 0:
            return np.full((norm.shape[0], len(F_START)), np.nan)
        X = np.array(event_vectors(norm, ev[typ]['on'][idx], F_START, F_END), dtype=float)  # (n_t, n_ev, cells)
        X[~ev[typ]['usable'][:, idx]] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # frames with no usable event
            return np.nanmean(X, axis=1).T

    n_e = len(ev['empty check']['on'])
    sort_on = np.nan_to_num(psth('empty check', np.arange(0, n_e, 2)), nan=-np.inf)
    order = np.argsort(np.argmax(sort_on, axis=1), kind='stable')
    out = {t: psth(t, np.arange(len(ev[t]['on']))) for t in TYPES}
    out['empty check'] = psth('empty check', np.arange(1, n_e, 2))
    return order, out


def analyze_session(data_dict, bird, session_id):
    sess = load_session(data_dict, bird, session_id)
    if sess is None:
        return None
    ev = session_events(sess, START_OFF, END_OFF)
    counts = {t: len(ev[t]['on']) for t in TYPES}
    E = {t: event_vectors(sess['F'], ev[t]['on'], START_OFF, END_OFF)       # (n_t, n_events, cells)
         for t in TYPES if counts[t] >= MIN_PER_CLASS}
    pairs = {f'{a} vs {b}': decode_pair(E, ev, a, b) if (a in E and b in E) else None
             for a, b in GRID.values()}

    ev_psth = session_events(sess, F_START, F_END)
    order, psth = session_psth(sess, ev_psth)

    n_cells = sess['F'].shape[0]
    print(f'  {n_cells} cells, events {counts}')
    for key, p in pairs.items():
        if p is None:
            print(f'    {key}: too few events')
        else:
            i = np.nanargmax(p['score']) if np.isfinite(p['score']).any() else 0
            print(f"    {key}: n = {p['n'][0]} / {p['n'][1]} ({'time-matched' if p['matched'] else 'all events'}), "
                  f"peak {SCORE_TYPE} {p['score'][i]:.2f} at {TIME_POINTS[i]:+.2f} s "
                  f"(null 97.5%: {np.nanpercentile(p['null'][:, i], 97.5):.2f})")
    return dict(bird=bird, session_id=session_id, n_cells=n_cells, counts=counts, pairs=pairs,
                order=order, psth=psth, psth_counts={t: len(ev_psth[t]['on']) for t in TYPES})


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_decoders(f, gs, row0, results, sharex=None):
    '''
    Triangle of decoder panels from gridspec row row0: panel (row0 + r, j)
    compares TYPES[j] with TYPES[-1 - r]. Mean over the sessions in results
    that have the pair (+/- bootstrap SEM when there are several), and the
    2.5-97.5 percentile band of the session-averaged label-shuffle null.
    sharex : per-column axes to share the time axis with (the PSTHs).
    '''
    first = None
    for (r, j), (a, b) in GRID.items():
        ax = f.add_subplot(gs[row0 + r, j], sharex=None if sharex is None else sharex[j], sharey=first)
        first = first or ax
        got = [s['pairs'][f'{a} vs {b}'] for s in results if s['pairs'][f'{a} vs {b}'] is not None]
        if got:
            score = np.array([g['score'] for g in got])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)       # time points no session could score
                avg = np.nanmean(score, axis=0)
                lo, hi = np.nanpercentile(np.nanmean([g['null'] for g in got], axis=0), [2.5, 97.5], axis=0)
            ax.fill_between(TIME_POINTS, lo, hi, color='xkcd:light grey', lw=0)
            ax.plot(TIME_POINTS, avg, color='k', lw=1)
            if len(got) > 1:
                sem = boot_sem(score, RNG, N_BOOT)
                ax.fill_between(TIME_POINTS, avg - sem, avg + sem, color='k', lw=0, alpha=0.3)
            if len(results) == 1:
                note = f"n = {got[0]['n'][0]} / {got[0]['n'][1]}, " + \
                       ('time-matched' if got[0]['matched'] else 'all events')
            else:
                n_all = sum(not g['matched'] for g in got)
                note = f'{len(got)} sessions' + (f' ({n_all} with all events)' if n_all else '')
        else:
            note = f'< {MIN_PER_CLASS} events'
        ax.text(0.02, 0.98, note, transform=ax.transAxes, va='top', fontsize=7)
        ax.axhline(0.5, color='xkcd:gray', lw=0.5)
        ax.axvline(0, color='k', ls='--', lw=1)
        ax.set_title(a, loc='left', fontsize=9, color=TYPE_COLORS[a])
        ax.set_title(f'vs {b}', loc='right', fontsize=9, color=TYPE_COLORS[b])
        ax.set_xlim(T_FIRST, T_LAST)
        if j == 0:
            ax.set_ylabel(SCORE_LABEL)
        if r == len(TYPES) - 2 - j:                    # lowest panel in its column
            ax.set_xlabel(f'time from onset (s)\n({WINDOW_ALIGN} of {BIN_WIDTH * 1000:g} ms window)')
        ax.spines[['top', 'right']].set_visible(False)

    # legend in the empty bottom-right corner of the triangle
    if len(TYPES) >= 3:
        ax = f.add_subplot(gs[row0 + len(TYPES) - 2, len(TYPES) - 2])
        ax.axis('off')
        handles = [Line2D([], [], color='k', lw=1, label=f'{SCORE_LABEL} (cross-validated)'),
                   Patch(color='xkcd:light grey', label='label shuffle (95%)')]
        if len(results) > 1:
            handles.append(Patch(color='k', alpha=0.3, label='+/- SEM (bootstrap over sessions)'))
        ax.legend(handles=handles, frameon=False, fontsize=8, loc='center left')


def plot_session(res, save_path):
    n = len(TYPES)
    f = plt.figure(figsize=(4.2 * n, 3.2 * n))
    gs = f.add_gridspec(n, n, wspace=0.35, hspace=0.6, top=0.94)
    v = max(np.nanpercentile(np.abs(p), 99) for p in res['psth'].values() if np.isfinite(p).any())
    top = []
    for j, typ in enumerate(TYPES):
        ax = f.add_subplot(gs[0, j], sharey=top[0] if top else None)
        ax.imshow(res['psth'][typ][res['order']], aspect='auto', cmap='bwr', vmin=-v, vmax=v,
                  extent=[T_FIRST, T_LAST, len(res['order']), 0])
        ax.axvline(0, color='k', ls='--', lw=1)
        note = ', every other' if typ == 'empty check' else ''
        ax.set_title(f"{typ} (n={res['psth_counts'][typ]}{note})", fontsize=9, loc='left', color=TYPE_COLORS[typ])
        ax.set_xlabel('time from onset (s)')
        ax.spines[['top', 'right']].set_visible(False)
        top.append(ax)
    top[0].set_ylabel('cell (sorted by peak on alternate\nempty checks)')
    plot_decoders(f, gs, 1, [res], sharex=top)
    f.suptitle(f"{res['bird']}_{res['session_id']}: {res['n_cells']} cells, {CLASSIFIER} decoder, "
               f"{BIN_WIDTH * 1000:g} ms window ({WINDOW_ALIGN}), {PERIOD_LABEL}", fontsize=11)
    f.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f'  saved {os.path.abspath(save_path)}')
    plt.close(f)


def plot_summary(results, save_path):
    n = len(TYPES) - 1
    f = plt.figure(figsize=(4.2 * n, 3.2 * n))
    gs = f.add_gridspec(n, n, wspace=0.35, hspace=0.6, top=0.9)
    plot_decoders(f, gs, 0, results)
    f.suptitle(f"{len(results)} sessions, {sum(r['n_cells'] for r in results)} cells, {CLASSIFIER} decoder, "
               f"{BIN_WIDTH * 1000:g} ms window ({WINDOW_ALIGN}), {PERIOD_LABEL}", fontsize=11)
    f.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'saved {os.path.abspath(save_path)}')


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    data_dict = np.load(DATA_FILE, allow_pickle=True).item()
    results = []
    for bird, session_id in list_sessions(data_dict, BIRDS, SESSIONS, EXCLUDE_BIRDS):
        print(f'\n{bird}_{session_id}')
        res = analyze_session(data_dict, bird, session_id)
        if res is None:
            continue
        results.append(res)
        plot_session(res, f'{SAVE_DIR}{bird}_{session_id}_decode_expectation_pairs.png')
    if not results:
        print('no sessions with enough events')
        return
    np.save(f'{SAVE_DIR}decode_expectation_pairs_results.npy',
            dict(results=results, time_points=TIME_POINTS, types=TYPES), allow_pickle=True)
    plot_summary(results, f'{SAVE_DIR}decode_expectation_pairs_summary.png')
    plt.show()


if __name__ == '__main__':
    main()

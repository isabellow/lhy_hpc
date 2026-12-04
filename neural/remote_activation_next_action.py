'''
Does remote activation before a check predict the upcoming check?

MUA events are detected and vectorized exactly as in remote_activation_mua
(same parameters below, same helper functions). Each MUA event is assigned to
the NEXT check if that check starts within T_BEFORE_S and no other site
interaction (check, cache or retrieval) happens in between; MUA events whose
next site interaction is not a check, or is too far away, are dropped. Free
windows (random free-time windows outside MUA events) are assigned the same
way and serve as the reference throughout: they answer "does a random free
moment before this check look like it too?".

Two questions, from general to specific:

  A. Type of the upcoming check. For each pre-check MUA event, correlate its
     vector with the cached-check and empty-check templates built from checks
     within +/- TEMPLATE_WINDOW_S / 2 of the MUA event (a sliding window, so
     slow drift is tracked without rigid blocks), count-matched, and take
     r(next type) - r(other type). The same quantity for free windows is the
     comparison: do MUA events predict the next check better than a random
     free moment before the same check?

  B. Site of the upcoming check. Build one template per site from all checks
     at that site in the session, correlate each pre-check MUA event with
     every site template, and bin by the distance between that site and the
     upcoming site (Chettih-style distance curve), MUA events vs free
     windows. Also r(upcoming site) - mean r(other sites).

Design choices:
  - the upcoming check stays in the templates unless LEAVE_ONE_OUT = True
  - type templates use a sliding window centered on each event; site
    templates use the whole session (too few checks per site otherwise)
  - no permutation null for now: the free windows are the reference. A
    Mann-Whitney U test between MUA events and free windows is reported.
  - SEM across events on the distance curve; bootstrap over sessions is the
    stricter version, as in pop_vector_expectation
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy import stats

# this script lives in neural/; helpers in utils/ and behavior/
import sys
sys.path.append("..//utils/")
sys.path.append("..//behavior/")

import remote_activation_mua as ram
from event_psth import window_frames
import cell_filters
import format_behavior_data as fbd

# ---------------------------------------------------------------------------
# Params: copies of remote_activation_mua, plus the pre-check window
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SAVE_DIR = "../figures/remote_activation/next_action/"
ARENA_DIR = "C:/Users/Isabel/Documents/code/il_rig_control/arena_alignment/"
ARENA_ITEMS_FILE = "arena_items_2.mat"

FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5
EVENT_WINDOW = (0.1, 0.4)         # s relative to check onset
VISIT_WINDOW = (-0.5, 0.12)
MUA_WINDOW = (-0.04, 0.04)
MUA_VECTOR = 'window'

MUA_METHOD = 'mean_z'             # 'sum' | 'mean_z' | 'coactive', see remote_activation_mua.mua_trace
MUA_SMOOTH_S = 0.02
MUA_THRESH_SD = 1.5
MUA_EDGE_SD = 0.0
MUA_MIN_DUR_S = 0.0
MUA_MIN_GAP_S = 0.04
MUA_FREE_RULE = 'peak'
MUA_FREE_HALF_FRAMES = 2          # for MUA_FREE_RULE = 'peak'
FREE_SPACING_S = MUA_WINDOW[1] - MUA_WINDOW[0]   # min spacing between free (control) windows: no overlap
FREE_MAX_SD = None                # control windows only where the detection trace < this SD; None = no limit           # 'event' (whole excursion free) | 'peak', see remote_activation_mua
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

TEMPLATE_WINDOW_S = 600           # type templates use checks within +/- half this of the event
MIN_EVENTS_PER_TEMPLATE = 3       # checks per template
N_SUBSAMPLE = 20
LEAVE_ONE_OUT = False             # drop the upcoming check from the templates it belongs to

# new here
T_BEFORE_S = 60                   # MUA events this far before a check count as "before it";
                                  # the window is cut at the previous site interaction
MIN_CHECKS_PER_SITE = 3           # for site templates
N_BOOT = 1000                     # bootstrap resamples over sessions for the error bars / CIs
CONVERT_NORM_TO_CM = 13 * 2.54    # arena coords -> cm, as in pop_vector_correlations_raw
PERCH_DIST_BINS = np.asarray([0, 0.01, 0.25, 0.45, 0.62, 0.76, 0.92, 1.12, 1.29, np.inf])
PERCH_DIST_CENTERS = (PERCH_DIST_BINS[:-1] + PERCH_DIST_BINS[1:]) / 2
PERCH_DIST_CENTERS[-1] = 1.5

RNG = np.random.default_rng(0)
COLORS = ram.COLORS
LEGEND_KW = ram.LEGEND_KW
LEGEND_BELOW = ram.LEGEND_BELOW


# ---------------------------------------------------------------------------
# Behavior
# ---------------------------------------------------------------------------
def load_perch_loc():
    arena = loadmat(f'{ARENA_DIR}{ARENA_ITEMS_FILE}', squeeze_me=True)
    perch = arena['perch_w_site']
    return np.asarray([perch[i]['Centroid'] for i in range(perch.shape[0])], dtype=float)


def load_checks(data_dir):
    '''
    Cached / empty checks with their sites, plus every site interaction
    interval (used to cut the pre-check window). Baited and mixed checks are
    dropped from the check list but still count as site interactions.
    '''
    seed_struct, count_data = fbd.load_behavior_data(data_dir)
    on, off, site, status = fbd.get_event_times(count_data, seed_struct, 'check',
                                                max_check_dur=MAX_CHECK_DUR, dt=DT)
    keep = (status == fbd.SITE_CACHED) | (status == fbd.SITE_EMPTY)
    ctype = np.where(status == fbd.SITE_CACHED, 'cached check', 'empty check')
    site_on = np.asarray(count_data['newSite']).astype(int)
    site_off = np.asarray(count_data['endSite']).astype(int)
    return dict(on=on[keep], off=off[keep], site=site[keep], type=ctype[keep],
                site_on=site_on, site_off=site_off)


def assign_to_next_check(frames, checks, t_before_frames):
    '''
    For each frame (MUA peak or free-window center), the index of the next
    check if it starts within t_before_frames and no site interaction ends in
    between; -1 otherwise.
    '''
    next_check = np.full(frames.shape[0], -1)
    window_len = np.zeros(checks['on'].shape[0], int)
    for i in np.argsort(checks['on']):           # earliest check claims an event first
        c_on = checks['on'][i]
        start = c_on - t_before_frames
        prev_off = checks['site_off'][checks['site_off'] < c_on]
        if prev_off.size:
            start = max(start, prev_off.max())
        window_len[i] = max(c_on - start, 0)
        sel = (frames >= start) & (frames < c_on) & (next_check == -1)
        next_check[sel] = i
    return next_check, window_len


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def template(vecs, idx, exclude=None, n_match=None, rng=RNG):
    '''
    Mean of vecs[idx]; `exclude` (an index into vecs) is removed when
    LEAVE_ONE_OUT; downsampled to n_match rows when given. Returns (mean, n).
    '''
    idx = np.asarray(idx)
    if LEAVE_ONE_OUT and exclude is not None:
        idx = idx[idx != exclude]
    if n_match is not None and idx.size > n_match:
        idx = rng.choice(idx, n_match, replace=False)
    if idx.size == 0:
        return None, 0
    return vecs[idx].mean(axis=0), idx.size


def type_contrast(v, t, check_vecs, check_on, check_type, target, half_window):
    '''
    r(template of the target check's type) - r(other type). Both templates
    come from checks within half_window frames of t (sliding window) and are
    count-matched. nan if either template has too few checks.
    '''
    near = np.abs(check_on - t) <= half_window
    same = np.where(near & (check_type == check_type[target]))[0]
    other = np.where(near & (check_type != check_type[target]))[0]
    n_same = same.size - (1 if LEAVE_ONE_OUT and target in same else 0)
    n = min(n_same, other.size)
    if n < MIN_EVENTS_PER_TEMPLATE:
        return np.nan
    d = 0.0
    for _ in range(N_SUBSAMPLE):
        t_same, _ = template(check_vecs, same, exclude=target, n_match=n)
        t_other, _ = template(check_vecs, other, n_match=n)
        d += ram.pearson_rows(v[None], t_same)[0] - ram.pearson_rows(v[None], t_other)[0]
    return d / N_SUBSAMPLE


def site_correlations(v, check_vecs, check_site, target, sites):
    '''
    r between v and each site's template (all checks at that site in the
    session). Array over `sites`, nan where a site has too few checks.
    '''
    r = np.full(len(sites), np.nan)
    for j, s in enumerate(sites):
        t, n = template(check_vecs, np.where(check_site == s)[0], exclude=target)
        if n >= MIN_CHECKS_PER_SITE:
            r[j] = ram.pearson_rows(v[None], t)[0]
    return r


# ---------------------------------------------------------------------------
# Per-session analysis
# ---------------------------------------------------------------------------
def analyze_session(data_dict, bird, session_id, perch_loc):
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

    # MUA events and free windows, as in remote_activation_mua
    events = ram.load_session_events(data_dir, n_frames, dt=DT, max_check_dur=MAX_CHECK_DUR,
                                     visit_window=VISIT_WINDOW, busy_with=BUSY_WITH)
    pad = int(round(INTERACTION_PAD_S / DT))
    free_mask = ~ram.intervals_to_mask(*events['busy'], n_frames, pad_frames=pad)
    mua_start, mua_end, mua_peak, mua_z = ram.detect_mua_events(
        spike_fr, free_mask, DT, smooth_s=MUA_SMOOTH_S, thresh_sd=MUA_THRESH_SD,
        edge_sd=MUA_EDGE_SD, min_dur_s=MUA_MIN_DUR_S, min_gap_s=MUA_MIN_GAP_S,
        method=MUA_METHOD, free_rule=MUA_FREE_RULE,
        free_half_frames=MUA_FREE_HALF_FRAMES)
    if mua_peak.size == 0:
        print(f'  {bird}_{session_id}: no MUA events')
        return None

    norm_fr = ram.normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG,
                                  sd_bin_frames=SD_BIN_FRAMES, dt=DT)
    ev_win = window_frames(*EVENT_WINDOW, DT)[:2]
    mua_win = window_frames(*MUA_WINDOW, DT)[:2]

    # checks with sites; vectors over EVENT_WINDOW
    checks = load_checks(data_dir)
    check_vecs, ok = ram.pop_vectors(norm_fr, checks['on'], ev_win)
    for k in ['on', 'off', 'site', 'type']:
        checks[k] = checks[k][ok]
    half_window = int(round(TEMPLATE_WINDOW_S / 2 / DT))
    if checks['on'].size < MIN_EVENTS_PER_TEMPLATE + 1:
        print(f'  {bird}_{session_id}: only {checks["on"].size} checks')
        return None

    # MUA and free-window vectors
    if MUA_VECTOR == 'window':
        mua_vecs, ok = ram.pop_vectors(norm_fr, mua_peak, mua_win)
        mua_peak = mua_peak[ok]
    else:
        mua_vecs = np.stack([norm_fr[:, s:e].mean(axis=1) for s, e in zip(mua_start, mua_end)])
    free_c = ram.sample_free_centers(free_mask, mua_start, mua_end, mua_win, mua_peak.size, rng=RNG,
                                      z=mua_z, max_sd=FREE_MAX_SD,
                                      min_spacing=int(round(FREE_SPACING_S / DT)))
    free_vecs, ok = ram.pop_vectors(norm_fr, free_c, mua_win)
    free_c = free_c[ok]

    # assign each MUA event / free window to the upcoming check
    t_before = int(round(T_BEFORE_S / DT))
    sites = np.unique(checks['site'])
    out = {}
    for name, frames, vecs in [('MUA event', mua_peak, mua_vecs), ('free window', free_c, free_vecs)]:
        nxt, window_len = assign_to_next_check(frames, checks, t_before)
        use = nxt >= 0
        frames, vecs, nxt = frames[use], vecs[use], nxt[use]
        n = frames.size

        # A: type of the upcoming check (sliding-window templates)
        d_type = np.array([type_contrast(vecs[i], frames[i], check_vecs, checks['on'],
                                         checks['type'], nxt[i], half_window) for i in range(n)])

        # B: site of the upcoming check
        r_site = np.stack([site_correlations(vecs[i], check_vecs, checks['site'], nxt[i], sites)
                           for i in range(n)]) if n else np.zeros((0, sites.size))
        next_site = checks['site'][nxt]
        dist = np.linalg.norm(perch_loc[sites][None, :, :] - perch_loc[next_site][:, None, :], axis=2)
        is_next = sites[None, :] == next_site[:, None]
        with np.errstate(invalid='ignore'):
            d_site = (r_site[np.arange(n), np.argmax(is_next, axis=1)]
                      - np.nanmean(np.where(is_next, np.nan, r_site), axis=1)) if n else np.zeros(0)

        out[name] = dict(n=n, frames=frames, next_check=nxt, next_type=checks['type'][nxt],
                         d_type=d_type, r_site=r_site, dist=dist * CONVERT_NORM_TO_CM,
                         is_next=is_next, d_site=d_site)

    nm = out['MUA event']
    n_type = {t: int(np.sum(checks['type'] == t)) for t in ['cached check', 'empty check']}
    mean_or_nan = lambda a: np.nanmean(a) if np.any(np.isfinite(a)) else np.nan
    print(f'  {bird}_{session_id}: {n_cells} cells, {checks["on"].size} checks at '
          f'{np.unique(checks["site"]).size} sites '
          f'({n_type["cached check"]} cached / {n_type["empty check"]} empty), '
          f'{mua_peak.size} MUA events, {nm["n"]} within {T_BEFORE_S} s before a check '
          f'({np.sum(nm["next_type"] == "cached check")} before cached / '
          f'{np.sum(nm["next_type"] == "empty check")} before empty), '
          f'type contrast mean = {mean_or_nan(nm["d_type"]):.3f}, '
          f'site contrast mean = {mean_or_nan(nm["d_site"]):.3f}')
    # why might one check type get no MUA events? the free time available before it
    for t in ['cached check', 'empty check']:
        w = window_len[checks['type'] == t] * DT
        if w.size:
            print(f'      pre-{t} window: median {np.median(w):.1f} s, '
                  f'{np.mean(w > 2 * INTERACTION_PAD_S + 1):.0%} of checks have > '
                  f'{2 * INTERACTION_PAD_S + 1:.0f} s of free time before them')

    return dict(bird=bird, session_id=session_id, n_cells=n_cells, n_checks=checks['on'].size, **out)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _pool(results, kind, key):
    ''' concatenate across sessions; 2-D (event x site) arrays are flattened first '''
    return np.concatenate([np.asarray(r[kind][key]).ravel() for r in results])


def _boot_binned(per_session_sums, per_session_counts, n_boot=N_BOOT, rng=RNG):
    '''
    Bootstrap over sessions of a binned mean. per_session_sums / counts are
    (n_sessions, n_bins). Returns mean, lower and upper 95% CI per bin.
    '''
    S, C = np.asarray(per_session_sums), np.asarray(per_session_counts)
    n_sess = S.shape[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = S.sum(axis=0) / C.sum(axis=0)
        boots = np.empty((n_boot, S.shape[1]))
        for b in range(n_boot):
            pick = rng.integers(n_sess, size=n_sess)
            boots[b] = S[pick].sum(axis=0) / C[pick].sum(axis=0)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return mean, lo, hi


def _boot_mean(per_session_values, n_boot=N_BOOT, rng=RNG):
    '''
    Bootstrap over sessions of a pooled mean: per_session_values is a list of
    1-D arrays. Returns mean and 95% CI.
    '''
    vals = [np.asarray(v)[np.isfinite(v)] for v in per_session_values]
    vals = [v for v in vals if v.size]
    if not vals:
        return np.nan, np.nan, np.nan
    sums = np.array([v.sum() for v in vals]); counts = np.array([v.size for v in vals])
    mean = sums.sum() / counts.sum()
    pick = rng.integers(len(vals), size=(n_boot, len(vals)))
    boots = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, lo, hi


def _mwu(a, b):
    ''' two-sided Mann-Whitney U p-value between two samples (nan if either is empty) '''
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return np.nan
    return stats.mannwhitneyu(a, b, alternative='two-sided').pvalue


def _title(results, label):
    n_mua = sum(r['MUA event']['n'] for r in results)
    return (f'{label}: {len(results)} sessions, {n_mua} MUA events within {T_BEFORE_S} s before a check\n'
            f'{NORMALIZE} vectors, MUA window {int(round((MUA_WINDOW[1] - MUA_WINDOW[0]) * 1000))} ms')


def plot_type_contrast(results, save_path, label='all birds', bin_width=0.02):
    '''
    r(next type) - r(other type). Top: MUA events, stacked by the type of the
    upcoming check. Bottom: free windows before the same checks. Black dashed
    line and band: equal-weight mean over sessions and its 95% CI. Stats printed.
    '''
    f, ax = plt.subplots(2, 1, figsize=(4.5, 5.5), sharex=True)
    d_all = {k: _pool(results, k, 'd_type') for k in ['MUA event', 'free window']}
    nt_all = {k: _pool(results, k, 'next_type') for k in d_all}
    both = np.concatenate(list(d_all.values()))
    both = both[np.isfinite(both)]
    lo_ = min(-0.5, np.floor(both.min() / bin_width) * bin_width) if both.size else -0.5
    hi_ = max(0.5, np.ceil(both.max() / bin_width) * bin_width) if both.size else 0.5
    bins = np.arange(lo_, hi_ + bin_width / 2, bin_width)
    for a, kind in zip(ax, ['MUA event', 'free window']):
        d, nt = d_all[kind], nt_all[kind]
        ok = np.isfinite(d)
        d, nt = d[ok], nt[ok]
        a.set_title(kind, fontsize=10, loc='left')
        if d.size == 0:
            continue
        a.hist([d[nt == 'cached check'], d[nt == 'empty check']], bins=bins, stacked=True,
               color=[COLORS['cached check'], COLORS['empty check']],
               alpha=1 if kind == 'MUA event' else 0.45,
               label=[f'next = cached check (n={np.sum(nt == "cached check")})',
                      f'next = empty check (n={np.sum(nt == "empty check")})'])
        g, glo, ghi, ns = ram.session_mean_ci([res[kind]['d_type'] for res in results])
        ram.mean_ci_vline(a, g, glo, ghi, color='k', label=f'mean of {ns} sessions, 95% CI')
        a.axvline(0, color='k', lw=0.5)
        a.set_ylabel('count')
        a.legend(**LEGEND_KW); a.spines[['top', 'right']].set_visible(False)
    ax[-1].set_xlabel('r(next check type) - r(other type)')
    f.suptitle(_title(results, label), fontsize=10, y=1.0)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    p = _mwu(d_all['MUA event'], d_all['free window'])
    g, glo, ghi, ns = ram.session_mean_ci([res['MUA event']['d_type'] for res in results],
                                          [res['free window']['d_type'] for res in results])
    print(f'[{label}] type contrast, MUA - free: session mean {g:.3f} [{glo:.3f}, {ghi:.3f}] '
          f'({ns} sessions); Mann-Whitney p = {p:.3g}')
    plt.show()


def plot_site_distance(results, save_path, label='all birds', bin_width=0.02):
    '''
    Left: correlation with each site's check template vs distance from the
    upcoming site, pooled over sessions (95% CI, bootstrap over sessions),
    MUA events and free windows. Middle: the within-session gap, MUA - free
    (gray per session, black mean, shaded 95% CI over sessions). Right:
    r(upcoming site) - mean r(other sites), with the session-mean gap drawn.
    '''
    f, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={'wspace': 0.35})
    centers_cm = PERCH_DIST_CENTERS * CONVERT_NORM_TO_CM
    bins_cm = PERCH_DIST_BINS * CONVERT_NORM_TO_CM
    n_bins = len(centers_cm)
    binned = {}
    for kind, off in [('MUA event', -0.4), ('free window', 0.4)]:
        sums, counts = [], []
        for res in results:
            r = np.asarray(res[kind]['r_site']).ravel()
            d = np.asarray(res[kind]['dist']).ravel()
            ok = np.isfinite(r)
            idx = np.digitize(d[ok], bins_cm) - 1
            sums.append(np.bincount(idx, weights=r[ok], minlength=n_bins)[:n_bins])
            counts.append(np.bincount(idx, minlength=n_bins)[:n_bins])
        binned[kind] = (sums, counts)
        mean, lo, hi = _boot_binned(sums, counts)
        with np.errstate(invalid='ignore', divide='ignore'):
            for S_, C_ in zip(sums, counts):
                ax[0].plot(centers_cm + off, S_ / C_, '-', color=COLORS[kind], lw=0.5, alpha=0.25)
        ax[0].errorbar(centers_cm + off, mean, [mean - lo, hi - mean], fmt='o', ms=4, color=COLORS[kind],
                       label=f'{kind} ({len(results)} sessions)')
    ax[0].axhline(0, color='k', lw=0.5)
    ax[0].set_xlabel('distance from upcoming check site (cm)')
    ax[0].set_ylabel('correlation with site check template')
    ax[0].legend(**LEGEND_BELOW)

    with np.errstate(invalid='ignore', divide='ignore'):
        gaps = np.array([Sm / Cm - Sf / Cf for (Sm, Cm), (Sf, Cf)
                         in zip(zip(*binned['MUA event']), zip(*binned['free window']))])
    ram.gap_panel(ax[1], centers_cm, gaps, results, label,
                  'distance from upcoming check site (cm)', 'MUA - free, within session', n_boot=N_BOOT)

    d_all = {k: _pool(results, k, 'd_site') for k in ['MUA event', 'free window']}
    both = np.concatenate(list(d_all.values()))
    both = both[np.isfinite(both)]
    lo_ = min(-0.5, np.floor(both.min() / bin_width) * bin_width) if both.size else -0.5
    hi_ = max(0.5, np.ceil(both.max() / bin_width) * bin_width) if both.size else 0.5
    bins = np.arange(lo_, hi_ + bin_width / 2, bin_width)
    for kind, style in [('MUA event', dict(alpha=0.9)), ('free window', dict(histtype='step', lw=1))]:
        d = d_all[kind]
        d = d[np.isfinite(d)]
        if d.size:
            ax[2].hist(d, bins=bins, color=COLORS[kind], label=f'{kind} (n={d.size})', **style)
    g, glo, ghi, ns = ram.session_mean_ci([res['MUA event']['d_site'] for res in results],
                                          [res['free window']['d_site'] for res in results])
    ram.mean_ci_vline(ax[2], g, glo, ghi, color='k', label=f'MUA - free, mean of {ns} sessions, 95% CI')
    ax[2].axvline(0, color='k', lw=0.5)
    ax[2].set_xlabel('r(upcoming site) - mean r(other sites)')
    ax[2].set_ylabel('count')
    ax[2].legend(**LEGEND_BELOW)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    f.suptitle(_title(results, label), fontsize=10, y=1.02)
    f.savefig(save_path, dpi=300, bbox_inches='tight'); print(f'saved {os.path.abspath(save_path)}')
    p = _mwu(d_all['MUA event'], d_all['free window'])
    print(f'[{label}] site contrast, MUA - free: session mean {g:.3f} [{glo:.3f}, {ghi:.3f}] '
          f'({ns} sessions); Mann-Whitney p = {p:.3g}')
    plt.show()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)
    data_dict = np.load(DATA_FILE, allow_pickle=True).item()
    perch_loc = load_perch_loc()

    results = []
    for bird in data_dict:
        print(f'\n{bird}')
        for session_id in data_dict[bird]['all_sessions']:
            pre = data_dict[bird][session_id]['preprocessed_data']
            if not (('behavior' in pre) and ('ephys' in pre)):
                continue
            res = analyze_session(data_dict, bird, session_id, perch_loc)
            if res is not None:
                results.append(res)

    if results:
        tag = (f'T{T_BEFORE_S}s_mua{int(round((MUA_WINDOW[1] - MUA_WINDOW[0]) * 1000))}ms_'
               f'ev{int(round((EVENT_WINDOW[1] - EVENT_WINDOW[0]) * 1000))}ms_{NORMALIZE}'
               + ('_loo' if LEAVE_ONE_OUT else ''))
        for bird in data_dict:
            br = [r for r in results if r['bird'] == bird]
            if not br:
                continue
            bird_dir = f'{SAVE_DIR}{bird}/'
            os.makedirs(bird_dir, exist_ok=True)
            plot_type_contrast(br, f'{bird_dir}next_check_type_{tag}.png', label=bird)
            plot_site_distance(br, f'{bird_dir}next_check_site_{tag}.png', label=bird)
        plot_type_contrast(results, f'{SAVE_DIR}next_check_type_{tag}.png')
        plot_site_distance(results, f'{SAVE_DIR}next_check_site_{tag}.png')
        np.save(f'{SAVE_DIR}next_action_results_{tag}.npy',
                {f"{r['bird']}_{r['session_id']}": r for r in results})

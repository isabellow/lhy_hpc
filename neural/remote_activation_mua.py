'''
Remote activation of check-related activity: MUA events vs. event templates.

For each session:
  1. Build a "free" mask: frames when the bird is not interacting with a site
     (visit / cache / retrieval / check, onset to offset, padded) and not eating.
  2. Detect multi-unit activity (MUA) events during free frames, after Gillespie
     et al. 2021: sum spikes over all cells, smooth, z-score against the free-
     frame baseline, and take excursions above `MUA_THRESH_SD` whose edges are
     where the trace comes back down to `MUA_EDGE_SD`.
  3. Population vector per event (checks split into cached-occupied / empty,
     over `EVENT_WINDOW` around check onset; visits over the `VISIT_WINDOW`
     from get_visits_refined, truncated at perch departures) and per MUA event over
     `MUA_WINDOW` around its peak.
  4. Within each `ANALYSIS_WINDOW_S` block of the session, average the event
     vectors of each type into a template, and Pearson-correlate every MUA
     vector in that block with the three templates.
  5. Two null models:
     - free windows: random windows drawn from free frames outside MUA events,
       count-matched to the MUA events in each block and run through the same
       correlations. Shown as the gray outline on the within-condition
       histograms: do MUA events resemble the templates more than any other
       free moment does?
     - label shuffle: for the paired contrasts r(check) - r(visit) and
       r(cached check) - r(empty check), the two event pools are first
       downsampled to equal size within the block (so both templates have the
       same reliability), then the labels are shuffled across the pooled
       events and the templates rebuilt. This keeps everything about elevated
       activity and destroys only event identity. The band on the contrast
       histograms is the 95% interval of the pooled-mean contrast under shuffle.
  6. Pool across sessions and plot: within-condition histograms (one row per
     event type) and contrast histograms (one row per contrast).

Baited checks (seed placed by the experimenter) are dropped.  Movement speed
is ignored: MUA events during locomotion and stillness are both kept.

What is reused
--------------
format_waveform_data.pop_normalize       optional baseline-subtracted normalization
cell_filters.select_cells/filter_cells   LHy + waveform-cluster selection, rate filter
event_psth.window_frames                 seconds -> frames, consistently
format_behavior_data.get_event_times     checks with expectation status (as pop_vector_expectation)
format_behavior_data.get_visits_refined  visits (window kwarg); count_data newSite/endSite, newFeeder, newBeakPerch
                                         for the free-frame mask

Frame conventions follow event_psth.py: windows are (start, end) frame offsets,
half-open, start normally negative.
'''

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# this script lives in neural/; helpers in utils/ and behavior/
sys.path.append("..//utils/")
sys.path.append("..//behavior/")

import format_waveform_data
import helpers
import cell_filters
from event_psth import window_frames
import format_behavior_data as fbd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = "Z:/Isabel/data/lhy_implants/"
DATA_FILE = f"{ROOT_DIR}good_session_data.npy"
SAVE_DIR = "../figures/remote_activation/"

# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------
FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5    # s; as in pop_vector_expectation

# event-locked population vectors: seconds relative to onset, half-open
EVENT_WINDOW = (0.1, 0.4)         # relative to check onset
VISIT_WINDOW = (-0.5, 0.12)        # relative to perch arrival, passed to get_visits_refined;
                                  # defines both the visit vector (mean over the truncated
                                  # window) and the frames a visit removes from free time.
MUA_WINDOW = (-0.04, 0.04)        # centered on the MUA peak; shrink if
                                  # remote events turn out to be faster
MUA_VECTOR = 'window'             # 'window' (fixed MUA_WINDOW) | 'event' (start:end)

# MUA detection, after Gillespie et al. 2021 STAR Methods: summed spikes,
# Gaussian smoothing (15 ms SD), mean/SD taken over the "baseline" frames
# (their immobility; here the free frames), events exceed 3 SD and run from
# the preceding to the following return to the baseline mean.
MUA_METHOD = 'mean_z'             # 'sum' (summed counts, original) | 'mean_z' (per-cell
                                  # z-score, then mean across cells) | 'coactive' (cells active)
MUA_SMOOTH_S = 0.02               # gaussian SD; 1 frame at 50 Hz, so nearly no-op
MUA_THRESH_SD = 1.5               # event must exceed this
MUA_EDGE_SD = 0.0                 # event edges: trace returns to this (0 = the mean)
MUA_MIN_DUR_S = 0.0               # the paper sets no minimum; raise to drop 1-frame events
MUA_MIN_GAP_S = 0.04               # merge events closer than this (0 = never)
FREE_SPACING_S = MUA_WINDOW[1] - MUA_WINDOW[0]   # min spacing between free (control) windows: no overlap
FREE_MAX_SD = None                # free (control) windows are drawn only where the detection
                                  # trace stays below this many SD across the window; None = no
                                  # limit. E.g. threshold 2 with FREE_MAX_SD = 1 leaves the
                                  # ambiguous 1-2 SD stretches out of both MUA and control sets.
MUA_FREE_RULE = 'peak'           # 'event': the whole excursion above MUA_EDGE_SD must be free
                                  #          (original rule)
                                  # 'peak' : only peak +/- MUA_FREE_HALF_FRAMES must be free and
                                  #          event edges are clipped to the free run
MUA_FREE_HALF_FRAMES = 2          # for MUA_FREE_RULE = 'peak' (2 = the 80 ms MUA window)
INTERACTION_PAD_S = 0.1           # exclude this much on either side of anything in BUSY_WITH
BUSY_WITH = ('site', 'feeder', 'eating', 'visit')
                                  # 'site'   : every site interaction (newSite/endSite)
                                  # 'visit'  : non-feeder perch visits over VISIT_WINDOW
                                  # 'feeder' : beak at feeder (newFeeder/endFeeder)
                                  # 'eating' : beak on feet (newBeakPerch/endBeakPerch)

# templates
ANALYSIS_WINDOW_S = 600           # 10 min blocks; vectors compared within block
MIN_EVENTS_PER_TEMPLATE = 3       # per type per block, else that comparison is nan
MIN_CELLS = 10                    # sessions with fewer cells after selection are skipped:
                                  # Pearson r across a handful of cells piles up at +/-1

# paired contrasts: name -> (A, B); each pool is downsampled to the smaller
# size within the block, N_SUBSAMPLE times, and the contrast averaged
CONTRASTS = {'check vs visit': ('check', 'visit'),
             'cached vs empty check': ('cached check', 'empty check')}
N_SUBSAMPLE = 20                  # downsampling repeats for the real contrast
N_SHUFFLE = 200                   # label shuffles per block

# normalization of firing rate before building vectors
#   'zscore'        rate / (SD + reg); no baseline subtraction ("raw" vectors)
#   'pop_normalize' format_waveform_data.pop_normalize (z-score minus 30 min running mean)
NORMALIZE = 'pop_normalize'
STD_REG = 0.6                     # same regularizer as collect_population_vectors
SD_BIN_FRAMES = None              # frames summed before measuring each cell's SD; None = 20 ms
                                  # frames (original behavior), 10 = 200 ms as in pca_dimensionality

# cell selection: putative somatic LHy cells (cell_filters.select_cells, shared with
# pca_dimensionality and cluster_event_vectors), then the firing-rate filter
LHY_ONLY = True                   # keep only cells in or near LHy ('in_lhy')
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 6]  # waveform clusters to keep; None keeps all
MIN_WIDTH_MS = 0.1
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')  # as pop_vector_expectation

RNG = np.random.default_rng(0)

EVENT_TYPES = ['cached check', 'empty check', 'visit']
COLORS = {'cached check': 'xkcd:deep green',    # same as pop_vector_expectation
          'empty check': 'xkcd:apple green',
          'visit': 'xkcd:dark gray',
          'MUA event': 'xkcd:scarlet',           # as in the spike video GUI (purple = retrievals)
          'free window': 'xkcd:gray'}


# ---------------------------------------------------------------------------
# Behavior events
# ---------------------------------------------------------------------------
def load_session_events(data_dir, n_frames, dt=None, max_check_dur=None,
                        visit_window=None, busy_with=None):
    '''
    Behavior events for one session, in frames.

    Checks come from get_event_times('check'), the same call and labeling as
    pop_vector_expectation: expectation status SITE_CACHED keeps checks of a
    site holding a seed the bird cached itself; SITE_EMPTY keeps empty-site
    checks; SITE_BAITED (experimenter-placed seed) and SITE_MIXED are dropped.

    Returns a dict with
        'cached check', 'empty check' : onsets (int arrays)
        'visit' : (onsets, offsets) of the truncated VISIT_WINDOW around each
                  non-feeder perch arrival; empty windows are dropped
        'busy' : (onsets, offsets) of everything in BUSY_WITH, for the free mask
        'n_dropped_checks' : baited / mixed / unknown checks left out
    '''
    # defaults are this script's params; other scripts pass their own
    dt = DT if dt is None else dt
    max_check_dur = MAX_CHECK_DUR if max_check_dur is None else max_check_dur
    visit_window = VISIT_WINDOW if visit_window is None else visit_window
    busy_with = BUSY_WITH if busy_with is None else busy_with

    seed_struct, count_data = fbd.load_behavior_data(data_dir)

    chk_on, chk_off, chk_site, chk_status = fbd.get_event_times(
        count_data, seed_struct, 'check', max_check_dur=max_check_dur, dt=dt)
    vis_on, vis_off, _ = fbd.get_visits_refined(count_data, n_frames, dt=dt,
                                                exclude_feeders=True, window=visit_window)
    nonempty = vis_off > vis_on
    vis_on, vis_off = vis_on[nonempty], vis_off[nonempty]

    busy_on, busy_off = [], []
    if 'site' in busy_with:
        busy_on.append(np.asarray(count_data['newSite']))
        busy_off.append(np.asarray(count_data['endSite']))
    if 'visit' in busy_with:
        busy_on.append(vis_on)
        busy_off.append(vis_off)
    if 'feeder' in busy_with:
        f_on, f_off, _ = fbd.get_feeder_ints(count_data, use_beak=True)
        busy_on.append(np.asarray(f_on))
        busy_off.append(np.asarray(f_off))
    if 'eating' in busy_with:
        e_on, e_off = fbd.get_eating_bouts(count_data)
        busy_on.append(e_on)
        busy_off.append(e_off)
    busy = (np.concatenate(busy_on).astype(int), np.concatenate(busy_off).astype(int))

    kept = (chk_status == fbd.SITE_CACHED) | (chk_status == fbd.SITE_EMPTY)
    return {
        'cached check': chk_on[chk_status == fbd.SITE_CACHED].astype(int),
        'empty check': chk_on[chk_status == fbd.SITE_EMPTY].astype(int),
        'visit': (vis_on.astype(int), vis_off.astype(int)),
        'busy': busy,
        'n_dropped_checks': int(np.sum(~kept)),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def intervals_to_mask(onsets, offsets, n_frames, pad_frames=0):
    ''' True on frames inside any [onset - pad, offset + pad) interval. '''
    mask = np.zeros(n_frames, dtype=bool)
    for s, e in zip(onsets, offsets):
        mask[max(s - pad_frames, 0): min(e + pad_frames, n_frames)] = True
    return mask


def cell_sd(spike_fr, dt, sd_bin_frames=None):
    '''
    Per-cell SD of the firing rate, shape (n_cells, 1). With sd_bin_frames,
    spikes are first summed over that many frames, so the SD reflects rate
    modulation on that time scale instead of frame-level Poisson noise
    (same idea as BIN_FRAMES in pca_dimensionality; 10 frames = 200 ms).
    Uses ddof=1 like pop_normalize.
    '''
    if sd_bin_frames is None or sd_bin_frames <= 1:
        rate = spike_fr / dt
    else:
        n_cells, n_frames = spike_fr.shape
        n_bins = n_frames // sd_bin_frames
        rate = spike_fr[:, :n_bins * sd_bin_frames].reshape(n_cells, n_bins, sd_bin_frames).sum(axis=2)
        rate = rate / (dt * sd_bin_frames)
    return np.std(rate, axis=1, ddof=1, keepdims=True)


def normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG, sd_bin_frames=SD_BIN_FRAMES, dt=DT):
    '''
    (n_cells, n_frames) spike counts -> normalized rate.
      'pop_normalize': (rate - 30 min running baseline) / (SD + std_reg), as
                       format_waveform_data.pop_normalize
      'zscore'       : (rate - mean) / (SD + std_reg)
    sd_bin_frames sets the time scale on which the SD is measured (see cell_sd);
    None reproduces the original frame-level SD.
    '''
    rate = spike_fr / dt
    sd = cell_sd(spike_fr, dt, sd_bin_frames) + std_reg
    if how == 'pop_normalize':
        baseline = helpers.moving_avg(rate, fs=1 / dt, window=30)
        return (rate - baseline) / sd
    if how == 'zscore':
        return (rate - rate.mean(axis=1, keepdims=True)) / sd
    raise ValueError(f'unknown NORMALIZE {how!r}')


def mua_trace(spike_fr, free_mask, dt, method='sum', smooth_s=0.0):
    '''
    The population trace that MUA detection thresholds, z-scored against free
    frames. (n_cells, n_frames) spike counts -> (n_frames,).

    method
      'sum'      summed spike counts, smoothed, then z-scored (original;
                 dominated by the highest-rate cells)
      'mean_z'   each cell's smoothed rate is z-scored against its own free-
                 frame mean and SD, then averaged across cells, so a sparse
                 cell and a tonic cell contribute equally; the average is
                 z-scored again so thresh_sd keeps its meaning
      'coactive' number of cells with any spike in each frame (each cell votes
                 once), smoothed, then z-scored: least sensitive to tonic cells
    '''
    sigma = smooth_s / dt
    def smooth(x):
        return gaussian_filter1d(x, sigma, axis=-1, mode='nearest') if sigma > 0 else x
    def zscore_free(x):
        mu, sd = x[..., free_mask].mean(axis=-1, keepdims=True), x[..., free_mask].std(axis=-1, keepdims=True)
        return (x - mu) / np.where(sd > 0, sd, 1.0)

    x = spike_fr.astype(float)
    if method == 'sum':
        return zscore_free(smooth(x.sum(axis=0)))
    if method == 'mean_z':
        return zscore_free(zscore_free(smooth(x)).mean(axis=0))
    if method == 'coactive':
        return zscore_free(smooth((x > 0).astype(float).sum(axis=0)))
    raise ValueError(f'unknown MUA method {method!r}')


def detect_mua_events(spike_fr, free_mask, dt,
                      smooth_s=MUA_SMOOTH_S, thresh_sd=MUA_THRESH_SD,
                      edge_sd=MUA_EDGE_SD, min_dur_s=MUA_MIN_DUR_S,
                      min_gap_s=MUA_MIN_GAP_S, method=MUA_METHOD,
                      free_rule=MUA_FREE_RULE, free_half_frames=MUA_FREE_HALF_FRAMES):
    '''
    MUA events from frame-binned spikes, after Gillespie et al. 2021: the
    summed trace is z-scored against the free frames (their immobility
    periods), an event exceeds thresh_sd, and its start/end are the nearest
    returns to edge_sd before and after. An event touching a busy frame is
    dropped.

    Returns
    -------
    starts, ends : int arrays (frames, half-open)
    peaks        : int array, frame of the maximum inside each event
    z            : the z-scored MUA trace

    Free-time rule (free_rule):
      'event' the whole excursion above edge_sd must lie in free frames
      'peak'  only the peak +/- free_half_frames must be free; the event's
              start and end are clipped to the free run around the peak

    Note: at 50 Hz a 40 ms event is two frames. If events look truncated,
    rebin format_waveform_data.get_spike_times at ~5 ms, detect there, and map
    the peaks back to frames.
    '''
    z = mua_trace(spike_fr, free_mask, dt, method=method, smooth_s=smooth_s)

    above = z > edge_sd
    # excursions above the edge level
    d = np.diff(np.concatenate(([0], above.astype(int), [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]

    # keep excursions that reach threshold, satisfy the free-time rule, and
    # are long enough
    n_frames = z.shape[0]
    keep = []
    for s, e in zip(starts, ends):
        if z[s:e].max() < thresh_sd:
            continue
        if free_rule == 'event':
            if not free_mask[s:e].all():
                continue
        elif free_rule == 'peak':
            p = s + int(np.argmax(z[s:e]))
            lo, hi = max(p - free_half_frames, 0), min(p + free_half_frames + 1, n_frames)
            if not free_mask[lo:hi].all():
                continue
            while s < p and not free_mask[s]:      # clip to the free run around the peak
                s += 1
            while e > p + 1 and not free_mask[e - 1]:
                e -= 1
        else:
            raise ValueError(f'unknown free_rule {free_rule!r}')
        if (e - s) * dt < min_dur_s:
            continue
        keep.append((s, e))
    if not keep:
        return (np.zeros(0, int),) * 3 + (z,)

    # merge near-coincident events
    merged = [list(keep[0])]
    for s, e in keep[1:]:
        if (s - merged[-1][1]) * dt < min_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    starts = np.array([m[0] for m in merged])
    ends = np.array([m[1] for m in merged])
    peaks = np.array([s + np.argmax(z[s:e]) for s, e in zip(starts, ends)])
    return starts, ends, peaks, z


def sample_free_centers(free_mask, mua_start, mua_end, window, n, rng=RNG,
                        z=None, max_sd=FREE_MAX_SD, min_spacing=0):
    '''
    Centers of n random windows that lie entirely in free frames and do not
    touch any MUA event (events padded by the window half-width). With z (the
    detection trace) and max_sd, every frame in the window must also have
    z < max_sd, so near-threshold stretches are excluded from the controls.
    With min_spacing (frames), chosen centers are at least that far apart, so
    control windows do not overlap one another. Returns fewer than n if there
    are not enough candidates.
    '''
    n_frames = free_mask.shape[0]
    half = max(-window[0], window[1])
    ok = free_mask & ~intervals_to_mask(mua_start, mua_end, n_frames, pad_frames=half)
    if z is not None and max_sd is not None:
        ok &= np.asarray(z) < max_sd
    # a center is valid if every frame in [c + w0, c + w1) is ok
    cs = np.concatenate(([0], np.cumsum(ok)))
    c = np.arange(-window[0], n_frames - window[1])
    full = (cs[c + window[1]] - cs[c + window[0]]) == (window[1] - window[0])
    cand = c[full]
    if min_spacing <= 0:
        if cand.size <= n:
            return cand
        return np.sort(rng.choice(cand, n, replace=False))
    # greedy: walk candidates in random order, accept those not within
    # min_spacing of an accepted center
    blocked = np.zeros(n_frames, dtype=bool)
    chosen = []
    for f in rng.permutation(cand):
        if blocked[f]:
            continue
        chosen.append(f)
        blocked[max(f - min_spacing + 1, 0): f + min_spacing] = True
        if len(chosen) == n:
            break
    return np.sort(np.asarray(chosen, dtype=int))


def mean_template(vecs, idx=None):
    return vecs.mean(axis=0) if idx is None else vecs[idx].mean(axis=0)


def pop_vectors(norm_fr, align_frames, window):
    '''
    Mean normalized rate per cell in `window` (frame offsets) around each
    alignment frame. Events whose window leaves the session are dropped.

    Returns vectors (n_kept, n_cells) and the boolean mask of kept events.
    '''
    n_frames = norm_fr.shape[1]
    a = np.asarray(align_frames).astype(int)
    ok = (a + window[0] >= 0) & (a + window[1] <= n_frames)
    vecs = np.stack([norm_fr[:, f + window[0]: f + window[1]].mean(axis=1)
                     for f in a[ok]]) if ok.any() else np.zeros((0, norm_fr.shape[0]))
    return vecs, ok


def session_mean_ci(per_session_a, per_session_b=None, n_boot=1000, rng=RNG):
    '''
    Equal weight per session: the mean over sessions of each session's mean of
    a (or of mean(a) - mean(b) when b is given), with a 95% CI from resampling
    sessions. Sessions with no finite values are dropped. Returns
    (mean, lo, hi, n_sessions).
    '''
    vals = []
    for k, a in enumerate(per_session_a):
        a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
        if a.size == 0:
            continue
        v = a.mean()
        if per_session_b is not None:
            b = np.asarray(per_session_b[k], dtype=float); b = b[np.isfinite(b)]
            if b.size == 0:
                continue
            v -= b.mean()
        vals.append(v)
    vals = np.asarray(vals)
    if vals.size == 0:
        return np.nan, np.nan, np.nan, 0
    boots = vals[rng.integers(vals.size, size=(n_boot, vals.size))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return vals.mean(), lo, hi, vals.size


def pearson_rows(vecs, template):
    ''' Pearson r between each row of vecs and a single template. '''
    v = vecs - vecs.mean(axis=1, keepdims=True)
    t = template - template.mean()
    denom = np.linalg.norm(v, axis=1) * np.linalg.norm(t)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (v @ t) / denom


# ---------------------------------------------------------------------------
# Per-session analysis
# ---------------------------------------------------------------------------
def analyze_session(data_dict, bird, session_id):
    session_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/"
    data_dir = f"{session_dir}behavior_data/"

    # load behavior-aligned neural activity
    spike_fr = np.load(f'{data_dir}aligned_spikes.npy')
    n_cells, n_frames = spike_fr.shape

    # filter cells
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
        print(f'  skipping {bird}_{session_id}: {n_cells} cells after selection (< MIN_CELLS)')
        return None

    # get events onsets
    events = load_session_events(data_dir, n_frames)

    # free frames: no site interaction / eating, padded
    pad = int(round(INTERACTION_PAD_S / DT))
    busy_mask = intervals_to_mask(*events['busy'], n_frames, pad_frames=pad)
    free_mask = ~busy_mask

    # MUA events
    mua_start, mua_end, mua_peak, z = detect_mua_events(spike_fr, free_mask, DT)
    if mua_peak.size == 0:
        print(f'  {bird}_{session_id}: no MUA events')
        return None

    # normalized rates and vectors
    norm_fr = normalize_rates(spike_fr)
    ev_win = window_frames(*EVENT_WINDOW, DT)[:2]
    if MUA_VECTOR == 'window':
        mua_win = window_frames(*MUA_WINDOW, DT)[:2]
        mua_vecs, ok = pop_vectors(norm_fr, mua_peak, mua_win)
        mua_peak = mua_peak[ok]
    else:
        mua_vecs = np.stack([norm_fr[:, s:e].mean(axis=1) for s, e in zip(mua_start, mua_end)])

    ev_vecs, ev_frames = {}, {}
    for et in ['cached check', 'empty check']:
        v, ok = pop_vectors(norm_fr, events[et], ev_win)
        ev_vecs[et], ev_frames[et] = v, events[et][ok]
    # visit vector: mean over the truncated VISIT_WINDOW; block membership by window start
    vis_on, vis_off = events['visit']
    ev_vecs['visit'] = (np.stack([norm_fr[:, s:e].mean(axis=1) for s, e in zip(vis_on, vis_off)])
                        if vis_on.size else np.zeros((0, n_cells)))
    ev_frames['visit'] = vis_on

    # count-matched free windows (null for the within-condition histograms)
    free_centers = sample_free_centers(free_mask, mua_start, mua_end, mua_win, mua_peak.size,
                                       z=z, max_sd=FREE_MAX_SD,
                                       min_spacing=int(round(FREE_SPACING_S / DT)))
    free_vecs, _ = pop_vectors(norm_fr, free_centers, mua_win)

    # block index for every vector
    block_len = int(round(ANALYSIS_WINDOW_S / DT))
    mua_block = mua_peak // block_len
    free_block = free_centers // block_len
    ev_block = {et: ev_frames[et] // block_len for et in EVENT_TYPES}

    n_mua = mua_peak.size
    corr = {et: np.full(n_mua, np.nan) for et in EVENT_TYPES}
    corr_free = {et: np.full(free_centers.size, np.nan) for et in EVENT_TYPES}
    contrast = {c: np.full(n_mua, np.nan) for c in CONTRASTS}
    contrast_null = {c: np.full((N_SHUFFLE, n_mua), np.nan) for c in CONTRASTS}

    for b in np.unique(mua_block):
        in_block = mua_block == b
        M = mua_vecs[in_block]
        F = free_vecs[free_block == b]

        # event vectors of this block; 'check' pools cached + empty
        ev = {et: ev_vecs[et][ev_block[et] == b] for et in EVENT_TYPES}
        ev['check'] = np.concatenate([ev['cached check'], ev['empty check']])

        # within-condition: MUA events and free windows vs the full template
        for et in EVENT_TYPES:
            if ev[et].shape[0] < MIN_EVENTS_PER_TEMPLATE:
                continue
            t = mean_template(ev[et])
            corr[et][in_block] = pearson_rows(M, t)
            if F.shape[0]:
                corr_free[et][free_block == b] = pearson_rows(F, t)

        # paired contrasts with count matching and a label shuffle
        for name, (ka, kb) in CONTRASTS.items():
            A, B = ev[ka], ev[kb]
            n = min(A.shape[0], B.shape[0])
            if n < MIN_EVENTS_PER_TEMPLATE:
                continue
            # real: average over random downsamples of the larger pool
            reps = 1 if A.shape[0] == B.shape[0] else N_SUBSAMPLE
            d = np.zeros(M.shape[0])
            for _ in range(reps):
                ia = RNG.choice(A.shape[0], n, replace=False)
                ib = RNG.choice(B.shape[0], n, replace=False)
                d += pearson_rows(M, mean_template(A, ia)) - pearson_rows(M, mean_template(B, ib))
            contrast[name][in_block] = d / reps
            # null: shuffle labels across the pooled events, n per side
            pool = np.concatenate([A, B])
            for k in range(N_SHUFFLE):
                perm = RNG.permutation(pool.shape[0])
                ta = mean_template(pool, perm[:n])
                tb = mean_template(pool, perm[n:2 * n])
                contrast_null[name][k, in_block] = pearson_rows(M, ta) - pearson_rows(M, tb)

    n_ev = {et: int(ev_frames[et].size) for et in EVENT_TYPES}
    print(f'  {bird}_{session_id}: {n_cells} cells, {mua_peak.size} MUA events '
          f'({100 * free_mask.mean():.0f}% of frames free), events: {n_ev}, '
          f'{events["n_dropped_checks"]} baited/mixed checks dropped')

    return dict(bird=bird, session_id=session_id, n_cells=n_cells,
                mua_peak=mua_peak, mua_start=mua_start, mua_end=mua_end, mua_z=z,
                mua_block=mua_block, free_centers=free_centers,
                corr=corr, corr_free=corr_free,
                contrast=contrast, contrast_null=contrast_null, n_events=n_ev)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
# legends outside the axes, top-aligned to the right of each panel (as in pop_vector_expectation)
LEGEND_KW = dict(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
# legend under the axes, so it never sits on data
LEGEND_BELOW = dict(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.22), borderaxespad=0)
SESSION_LINE = dict(color='xkcd:gray', lw=0.6, alpha=0.6)        # per-session curves in gap panels


def session_tag(res):
    ''' short session label for per-bird figures: last 4 digits of the session ID '''
    return str(res['session_id'])[-4:]


def label_line(ax, x, y, text, color='xkcd:gray'):
    ''' small text just right of the last finite point of a per-session curve '''
    ok = np.isfinite(y)
    if not ok.any():
        return
    i = np.flatnonzero(ok)[-1]
    ax.annotate(text, (x[i], y[i]), xytext=(3, 0), textcoords='offset points',
                fontsize=6, color=color, va='center', clip_on=False)


def darker(color, factor=0.45):
    ''' the same hue, much darker, so a mean line stands out on its histogram '''
    import matplotlib.colors as mcolors
    rgb = np.asarray(mcolors.to_rgb(color))
    return tuple(rgb * factor)


def mean_ci_vline(ax, mean, lo, hi, color='k', label=None):
    '''
    Dashed vertical line at a mean with its CI shaded. The band keeps the
    histogram's color; the line is a much darker version of it so it reads
    against the histogram.
    '''
    ax.axvspan(lo, hi, color=color, alpha=0.15, lw=0)          # band: the histogram's own color
    ax.axvline(mean, color=darker(color), ls='--', lw=2, label=label)   # line: much darker


def gap_panel(ax, x, gaps, results, label, xlabel, ylabel, n_boot=1000, rng=RNG, log_x=False):
    '''
    Within-session gap curves (gray, one per session, labeled with the
    session tag on per-bird figures), their equal-weight mean (black) with
    95% CI error bars from resampling sessions. gaps: (n_sessions, n_bins).
    '''
    gaps = np.asarray(gaps, dtype=float)
    per_bird = label != 'all birds'
    for g, res in zip(gaps, results):
        ax.plot(x, g, '-', **SESSION_LINE)
        if per_bird:
            label_line(ax, x, g, session_tag(res))
    mean = np.nanmean(gaps, axis=0)
    pick = rng.integers(len(results), size=(n_boot, len(results)))
    boots = np.nanmean(gaps[pick], axis=1)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    ax.errorbar(x, mean, [mean - lo, hi - mean], fmt='o-', ms=4, lw=1.3, color='k',
                label=f'mean of {len(results)} sessions, 95% CI')
    ax.axhline(0, color='k', lw=0.5)
    if log_x:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(**LEGEND_BELOW)
    ax.spines[['top', 'right']].set_visible(False)


def _title(results, label='all birds'):
    n_sess = len(results)
    n_mua = sum(res['mua_peak'].size for res in results)
    return (f'{label}: {n_sess} sessions, {n_mua} MUA events\n'
            f'{ANALYSIS_WINDOW_S // 60} min blocks, {NORMALIZE} vectors, '
            f'MUA window {int(round((MUA_WINDOW[1] - MUA_WINDOW[0]) * 1000))} ms')


def plot_histograms(results, save_path, label='all birds', bins=np.linspace(-1, 1, 81)):
    '''
    MUA-event correlation to each template, with count-matched free windows
    as the reference. Dashed lines: medians. Stats are printed, not drawn.
    '''
    f, ax = plt.subplots(len(EVENT_TYPES), 1, figsize=(4, 7.5), sharex=True)
    print(f'[{label}] MUA - free correlation with template, mean of sessions [95% CI]:')
    for i, et in enumerate(EVENT_TYPES):
        r = np.concatenate([res['corr'][et] for res in results])
        r0 = np.concatenate([res['corr_free'][et] for res in results])
        r, r0 = r[np.isfinite(r)], r0[np.isfinite(r0)]
        ax[i].hist(r, bins=bins, color=COLORS[et], alpha=0.9, label=f'MUA events (n={r.size})')
        ax[i].hist(r0, bins=bins, histtype='step', color='xkcd:gray', lw=1,
                   label=f'free windows (n={r0.size})')
        ax[i].axvline(0, color='k', lw=0.5)
        if r.size:
            ax[i].axvline(np.median(r), color=COLORS[et], lw=1.5, ls='--')
        if r0.size:
            ax[i].axvline(np.median(r0), color='xkcd:gray', lw=1.5, ls='--')
        ax[i].set_ylabel('count')
        ax[i].set_title(et, fontsize=10, loc='left')
        ax[i].legend(**LEGEND_KW)
        ax[i].spines[['top', 'right']].set_visible(False)
        g, lo, hi, ns = session_mean_ci([res['corr'][et] for res in results],
                                        [res['corr_free'][et] for res in results])
        print(f'    {et:13s}: {g:.3f} [{lo:.3f}, {hi:.3f}] ({ns} sessions)')
    ax[-1].set_xlabel('correlation with template')
    f.suptitle(_title(results, label), fontsize=10, y=1.0)
    f.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'saved {os.path.abspath(save_path)}')
    plt.show()


def plot_contrasts(results, save_path, label='all birds', bin_width=0.02):
    '''
    Per-MUA-event contrasts. Gray band: 95% interval of the pooled-mean
    contrast under the label shuffle. Black dashed line and band: the
    equal-weight mean over sessions and its 95% CI. Stats are printed.
    '''
    all_d = np.concatenate([res['contrast'][c] for res in results for c in CONTRASTS])
    all_d = all_d[np.isfinite(all_d)]
    lo_ = min(-0.5, np.floor(all_d.min() / bin_width) * bin_width) if all_d.size else -0.5
    hi_ = max(0.5, np.ceil(all_d.max() / bin_width) * bin_width) if all_d.size else 0.5
    bins = np.arange(lo_, hi_ + bin_width / 2, bin_width)

    f, ax = plt.subplots(len(CONTRASTS), 1, figsize=(4, 5.5), sharex=True)
    ax = np.atleast_1d(ax)
    print(f'[{label}] contrasts:')
    for i, (name, (ka, kb)) in enumerate(CONTRASTS.items()):
        d = np.concatenate([res['contrast'][name] for res in results])
        null = np.concatenate([res['contrast_null'][name] for res in results], axis=1)
        ok = np.isfinite(d)
        d, null = d[ok], null[:, ok]
        ax[i].set_title(f'r({ka}) - r({kb})', fontsize=10, loc='left')
        if d.size == 0:
            continue
        null_mean = null.mean(axis=1)
        slo, shi = np.percentile(null_mean, [2.5, 97.5])
        p = (np.sum(null_mean >= d.mean()) + 1) / (null_mean.size + 1)
        g, glo, ghi, ns = session_mean_ci([res['contrast'][name] for res in results])
        color = COLORS.get(ka, 'xkcd:dark gray')
        ax[i].hist(d, bins=bins, color=color, alpha=0.9, label=f'MUA events (n={d.size})')
        ax[i].axvspan(slo, shi, color='xkcd:light gray', alpha=0.7, lw=0, label='label shuffle (95%)')
        mean_ci_vline(ax[i], g, glo, ghi, color='k', label=f'mean of {ns} sessions, 95% CI')
        ax[i].axvline(0, color='k', lw=0.5)
        ax[i].set_ylabel('count')
        ax[i].legend(**LEGEND_KW)
        ax[i].spines[['top', 'right']].set_visible(False)
        print(f'    {name:24s}: pooled mean {d.mean():.3f} (shuffle p = {p:.3g}); '
              f'session mean {g:.3f} [{glo:.3f}, {ghi:.3f}] ({ns} sessions)')
    ax[-1].set_xlabel('correlation difference (count-matched templates)')
    f.suptitle(_title(results, label), fontsize=10, y=1.0)
    f.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'saved {os.path.abspath(save_path)}')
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
        mua_ms = int(round((MUA_WINDOW[1] - MUA_WINDOW[0]) * 1000))
        ev_ms = int(round((EVENT_WINDOW[1] - EVENT_WINDOW[0]) * 1000))
        vis_ms = int(round((VISIT_WINDOW[1] - VISIT_WINDOW[0]) * 1000))
        tag = f'mua{mua_ms}ms_ev{ev_ms}ms_vis{vis_ms}ms_{NORMALIZE}'

        # per bird (saved under SAVE_DIR/<bird>/, as in the other figure scripts)
        for bird in data_dict:
            bird_results = [r for r in results if r['bird'] == bird]
            if not bird_results:
                continue
            bird_dir = f'{SAVE_DIR}{bird}/'
            os.makedirs(bird_dir, exist_ok=True)
            plot_histograms(bird_results, f'{bird_dir}mua_template_corr_hist_{tag}.png', label=bird)
            plot_contrasts(bird_results, f'{bird_dir}mua_template_contrast_{tag}.png', label=bird)

        # all birds
        plot_histograms(results, f'{SAVE_DIR}mua_template_corr_hist_{tag}.png')
        plot_contrasts(results, f'{SAVE_DIR}mua_template_contrast_{tag}.png')
        np.save(f'{SAVE_DIR}mua_template_corr_{tag}.npy',
                {f"{r['bird']}_{r['session_id']}": r for r in results})

'''
Shared pieces for the population-vector decoders
(decode_check_expectation.py, decode_check_reactivation.py).

Loading, cell filtering, normalization and event extraction are the existing
functions (filter_cells / apply_cell_filter, pop_normalize, load_behavior_data,
get_event_times, get_eating_bouts, get_feeder_ints).  The two window helpers
here (event_vectors, usable_bins) are trailing_vectors / usable_bins from
pop_vector_expectation.py with the window geometry passed in as arguments
instead of read from module globals, so one copy can serve both scripts
whatever bin width, alignment and pad they use.  pop_vector_expectation.py
could be switched over to these later without changing its results.

Frame conventions (as in pop_vector_expectation.py): a window is the
half-open frame range [start, end); an interaction interval (on, off) is
inclusive of its end frame.
'''

import sys
import numpy as np

sys.path.append("..//utils/")
sys.path.append("..//stim/")
sys.path.append("..//neural/")
sys.path.append("..//behavior/")
from format_waveform_data import pop_normalize
from cell_filters import filter_cells, apply_cell_filter
from format_behavior_data import (load_behavior_data, get_event_times, get_eating_bouts,
                                  get_feeder_ints, get_feeder_periods, SITE_EMPTY, SITE_BAITED, SITE_CACHED,
                                  SITE_UNKNOWN, SITE_STATUS_NAMES)

from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score, balanced_accuracy_score


''' Sessions '''
def list_sessions(data_dict, birds=None, sessions=None, exclude_birds=()):
    '''
    (bird, session_id) pairs with both behavior and ephys preprocessed.
    birds / sessions : None for all, else an iterable of ids to keep.
    '''
    out = []
    for bird in data_dict.keys():
        if bird in exclude_birds:
            continue
        if (birds is not None) and (bird not in birds):
            continue
        for session_id in data_dict[bird]['all_sessions']:
            if (sessions is not None) and (session_id not in sessions):
                continue
            pre = data_dict[bird][session_id]['preprocessed_data']
            if ('behavior' in pre) & ('ephys' in pre):
                out.append((bird, session_id))
    return out


def load_session(root_dir, data_dict, bird, session_id, cell_filters, pop_norm_kw,
                 dt=0.02, max_check_dur=1.5, discovered_bait='drop', min_cells=2,
                 verbose=True):
    '''
    Normalized activity plus check events for one session.

    discovered_bait : passed to get_event_times / get_expectation_status.
        'drop' marks checks of a bait the bird already found as SITE_UNKNOWN
        so they fall out of the cached-vs-empty comparison; 'cached' pools
        them with the bird's own caches.

    Returns None if the session has too few cells, else a dict with
    norm_fr (n_cells, n_frames), count_data, seed_struct and the raw check
    onsets / offsets / 0-indexed sites / expectation status.
    '''
    data_dir = f"{root_dir}{bird}/{bird}_{session_id}/behavior_data/"

    spike_fr = np.load(f"{data_dir}aligned_spikes.npy")
    keep_cells, _ = filter_cells(data_dict, bird, session_id, spike_fr.shape[0],
                                 verbose=verbose, **cell_filters)
    spike_fr = apply_cell_filter(keep_cells, spike_fr=spike_fr)['spike_fr']
    if spike_fr.shape[0] < min_cells:
        if verbose:
            print('  too few cells, skipping')
        return None
    norm_fr = pop_normalize(spike_fr, dt=dt, **pop_norm_kw)

    seed_struct, count_data = load_behavior_data(data_dir)
    on, off, site, status = get_event_times(count_data, seed_struct, 'check',
                                            max_check_dur=max_check_dur, dt=dt,
                                            discovered_bait=discovered_bait)
    if verbose:
        counts = {SITE_STATUS_NAMES[s]: int(np.sum(status == s)) for s in np.unique(status)}
        print(f'  {norm_fr.shape[0]} cells, {on.shape[0]} checks: {counts}')

    return dict(bird=bird, session_id=session_id, data_dir=data_dir,
                norm_fr=norm_fr, n_frames=norm_fr.shape[1],
                count_data=count_data, seed_struct=seed_struct,
                check_on=on, check_off=off, check_site=site, check_status=status)


''' Analysis periods '''
def analysis_periods(sess, mode='all', session_info_file=None, fps=50, verbose=True):
    '''
    Stretches of the session to analyze, as an (n_periods, 2) array of frame
    bounds [start, end).
    mode : 'all'            the whole session
           'feeder_closed'  from each feeder close to the next feeder open (or
                            session end): the periods after each open period,
                            when the bird checks and retrieves and both empty
                            and cached checks are numerous
           'feeder_open'    the feeder-open periods themselves
           list of (start_min, end_min) tuples   custom periods in minutes
    Feeder times come from get_feeder_periods(session_info_file, bird, session_id)
    (minutes from session start).  If they cannot be read the whole session
    is returned with a warning, so a missing spreadsheet row does not skip
    the session silently.
    '''
    n_frames = sess['n_frames']
    if mode == 'all':
        return np.asarray([[0, n_frames]], dtype=int)
    if not isinstance(mode, str):
        bounds = np.asarray(mode, dtype=float) * 60 * fps
    else:
        try:
            open_t, close_t = get_feeder_periods(session_info_file, sess['bird'], sess['session_id'])
        except Exception as err:
            if verbose:
                print(f'  warning! no feeder periods ({err!r}); analyzing the whole session')
            return np.asarray([[0, n_frames]], dtype=int)
        open_fr, close_fr = open_t * 60 * fps, close_t * 60 * fps
        if mode == 'feeder_closed':
            bounds = np.column_stack([close_fr, np.append(open_fr[1:], n_frames)])
        elif mode == 'feeder_open':
            bounds = np.column_stack([open_fr, close_fr])
        else:
            raise ValueError("analysis_periods must be 'all', 'feeder_closed', 'feeder_open' or a list of (start, end) minutes")
    bounds = np.clip(np.rint(bounds).astype(int), 0, n_frames)
    bounds = bounds[bounds[:, 1] > bounds[:, 0]]
    if verbose:
        spans = ', '.join(f'{b0/fps/60:.0f}-{b1/fps/60:.0f}' for b0, b1 in bounds)
        print(f'  analysis periods (min): {spans}')
    return bounds


def in_periods(frames, bounds):
    '''True for frames inside any [start, end) period.'''
    frames = np.asarray(frames)
    return np.any((frames[:, None] >= bounds[None, :, 0]) & (frames[:, None] < bounds[None, :, 1]), axis=1)


''' Interactions '''
def interaction_intervals(count_data, kinds=('site', 'eating', 'feeder')):
    '''
    (onsets, offsets) of every interaction of the requested kinds, pooled.
    'site' : any cache-site interaction (check, cache, retrieval)
    'eating' : beak on feet (get_eating_bouts)
    'feeder' : beak at a feeder (get_feeder_ints, use_beak=True)
    '''
    on, off = [], []
    if 'site' in kinds:
        on.append(np.asarray(count_data['newSite']))
        off.append(np.asarray(count_data['endSite']))
    if 'eating' in kinds:
        e_on, e_off = get_eating_bouts(count_data)
        on.append(e_on)
        off.append(e_off)
    if 'feeder' in kinds:
        f_on, f_off, _ = get_feeder_ints(count_data, use_beak=True)
        on.append(np.asarray(f_on))
        off.append(np.asarray(f_off))
    if not on:
        return np.asarray([], dtype=int), np.asarray([], dtype=int)
    return (np.concatenate(on).astype(int), np.concatenate(off).astype(int))


def busy_mask(n_frames, on, off, pad_fr=0):
    '''True for every frame within pad_fr of an interaction (inclusive end frame).'''
    busy = np.zeros(n_frames, dtype=bool)
    for s, e in zip(on, off):
        busy[max(s - pad_fr, 0):min(e + 1 + pad_fr, n_frames)] = True
    return busy


''' Windows '''
def window_offsets(time_points, width, dt, align='end'):
    '''
    Frame offsets (relative to an event onset) of the window attached to
    each time point: window = [onset + start_off, onset + end_off).
    align : 'end'    window ends at t (trailing; t = 0 uses only pre-onset activity)
            'start'  window starts at t
            'center' window centred on t
    '''
    w_fr = int(round(width / dt))
    t_fr = np.rint(np.asarray(time_points) / dt).astype(int)
    if align == 'end':
        start_off = t_fr - w_fr
    elif align == 'start':
        start_off = t_fr
    elif align == 'center':
        start_off = t_fr - w_fr // 2
    else:
        raise ValueError("align must be 'end', 'start' or 'center'")
    return start_off, start_off + w_fr


def events_in_bounds(onsets, start_off, end_off, n_frames):
    '''Mask of events whose every window lies inside the recording.'''
    onsets = np.asarray(onsets).astype(int)
    return (onsets + np.min(start_off) >= 0) & (onsets + np.max(end_off) <= n_frames)


def event_vectors(norm_fr, onsets, start_off, end_off):
    '''
    Mean activity in [onset + start_off[t], onset + end_off[t]) for every
    event and time point: (n_t, n_events, n_cells).  Same as
    pop_vector_expectation.trailing_vectors with explicit offsets.
    '''
    onsets = np.asarray(onsets).astype(int)
    cs = np.concatenate([np.zeros((norm_fr.shape[0], 1)), np.cumsum(norm_fr, axis=1)], axis=1)
    s = onsets[:, None] + start_off[None, :]
    e = onsets[:, None] + end_off[None, :]
    vec = (cs[:, e] - cs[:, s]) / (e - s)          # (n_cells, n_events, n_t)
    return np.transpose(vec, (2, 1, 0))


def window_vectors(norm_fr, starts, w_fr):
    '''Mean activity in [start, start + w_fr) for arbitrary starts: (n_windows, n_cells).'''
    starts = np.asarray(starts).astype(int)
    cs = np.concatenate([np.zeros((norm_fr.shape[0], 1)), np.cumsum(norm_fr, axis=1)], axis=1)
    return ((cs[:, starts + w_fr] - cs[:, starts]) / w_fr).T


def usable_bins(on, off, other_on, other_off, start_off, end_off, pad_fr):
    '''
    (n_t, n_events) True where the event's window lies at least pad_fr after
    the end of the last other interaction that started before the onset, and
    at least pad_fr before the start of the next other interaction after it.
    Everything beyond an intervening interaction is cut, not only the frames
    it covers; the event's own interaction (same onset and offset) is ignored.
    Same rule as pop_vector_expectation.usable_bins.
    '''
    on, off = np.asarray(on).astype(int), np.asarray(off).astype(int)
    other_on, other_off = np.asarray(other_on).astype(int), np.asarray(other_off).astype(int)
    w_start = on[:, None] + start_off[None, :]
    w_end = on[:, None] + end_off[None, :]
    usable = np.ones(w_start.shape, dtype=bool)
    for i in range(on.shape[0]):
        other = ~((other_on == on[i]) & (other_off == off[i]))
        before = other & (other_on < on[i])
        after = other & (other_on >= on[i])
        lo = np.max(other_off[before]) + 1 + pad_fr if np.any(before) else -np.inf
        hi = np.min(other_on[after]) - pad_fr if np.any(after) else np.inf
        usable[i] = (w_start[i] >= lo) & (w_end[i] <= hi)
    return usable.T


''' Event matching '''
def match_events(on_a, on_b, window_s, ratio=1):
    '''
    Subsample the majority class B so that each A event is matched in time to
    `ratio` B events, each within window_s of it (repeated 1:1 assignment with
    pop_vector_expectation.pair_by_time, removing matched B events each round).
    With ~1000 empty and tens of cached checks, matching controls for the
    cached checks piling up late in the session while still using several
    empty checks per cached one.  Returns (idx_a, idx_b) into on_a / on_b;
    A events with no partner in the first round are dropped.
    window_s=None keeps every event of both classes.
    '''
    from pop_vector_expectation import pair_by_time
    on_a, on_b = np.asarray(on_a), np.asarray(on_b)
    if window_s is None:
        return np.arange(on_a.shape[0]), np.arange(on_b.shape[0])
    ia, ib = pair_by_time(on_a, on_b, window_s)
    keep_a, keep_b = [ia], [ib]
    remaining = np.setdiff1d(np.arange(on_b.shape[0]), ib)
    for _ in range(int(ratio) - 1):
        if (remaining.shape[0] == 0) | (ia.shape[0] == 0):
            break
        ja, jb = pair_by_time(on_a[ia], on_b[remaining], window_s)
        keep_b.append(remaining[jb])
        remaining = np.setdiff1d(remaining, remaining[jb])
    return ia, np.concatenate(keep_b)


''' Decoding '''
def make_classifier(kind='logistic', C=1.0):
    '''
    'logistic' : L2 logistic regression, classes re-weighted to balance.
    'lda'      : LDA with automatic (Ledoit-Wolf) shrinkage; faster, no C.
    The activity is already z-scored per cell by pop_normalize, so no extra
    feature scaling is applied.
    '''
    if kind == 'logistic':
        return LogisticRegression(C=C, class_weight='balanced', max_iter=2000)
    if kind == 'lda':
        return LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    raise ValueError("classifier must be 'logistic' or 'lda'")


def score_predictions(y_true, p, score='auc'):
    '''
    One number from held-out class probabilities; nan if only one class is
    present.  'auc' is insensitive to class imbalance and to the 0.5
    threshold; 'balanced_accuracy' thresholds at 0.5.
    '''
    y_true = np.asarray(y_true)
    p = np.asarray(p)
    ok = np.isfinite(p)
    y_true, p = y_true[ok], p[ok]
    if (y_true.shape[0] == 0) or (np.unique(y_true).shape[0] < 2):
        return np.nan
    if score == 'auc':
        return roc_auc_score(y_true, p)
    if score == 'balanced_accuracy':
        return balanced_accuracy_score(y_true, (p > 0.5).astype(int))
    raise ValueError("score must be 'auc' or 'balanced_accuracy'")


def boot_sem(x, rng, n_boot=1000):
    '''Bootstrap-over-sessions SEM of the nanmean along axis 0 (nan for one session).'''
    x = np.asarray(x)
    if x.shape[0] < 2:
        return np.full(x.shape[1:], np.nan)
    draws = rng.integers(0, x.shape[0], size=(n_boot, x.shape[0]))
    with np.errstate(invalid='ignore'):
        return np.nanstd(np.nanmean(x[draws], axis=1), axis=0, ddof=1)

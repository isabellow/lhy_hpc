'''
Poisson GLM of single-cell activity during site interactions, with a layered
design: a motor layer shared by every interaction, action-type modifiers on
top of it, and expectation (status) modifiers on top of those.

Fitting follows Hardcastle et al. 2017 (Neuron): one-hot binned predictors,
Poisson log-likelihood maximised with a smoothness penalty across
neighbouring bins, 10-fold CV, performance as log-likelihood increase over a
mean-rate model in bits/spike, one-sided signed-rank tests across folds.
Instead of the full forward search, this fits the full model plus one
drop-one model per variable; a variable's unique contribution is the CV
log-likelihood lost when it is removed.

Variables (one weight per bin, exponential link, cell-specific intercept):

  slow
    feeder          feeder open (1 weight)
    time            time in session, N_TIME_BINS one-hot bins
    n_seeds         seeds in the arena, one bin per count up to MAX_SEEDS

  motor layer -- every landing, beak-in-site and eating bout, whatever it leads to
    hop             kernel aligned to perch arrival (newPerch), HOP_EDGES
    site            kernel aligned to site-interaction onset (newSite), SITE_EDGES
    eat             kernel aligned to eating-bout onset (newBeakPerch), EAT_EDGES
                    A visit is a hop with no site term; a check is hop + site;
                    a retrieval is typically hop + site + retrieve + eat.

  action modifiers -- how a retrieval or cache differs from a check (baseline)
    retrieve        coarse kernel, ACTION_EDGES, on retrieval onsets
    cache           coarse kernel, ACTION_EDGES, on cache onsets

  status modifiers -- what the bird should expect to find
    check_cached    STATUS_EDGES weights on checks of a site holding a seed the
                    bird expects (baseline: empty checks)
    retrieve_baited STATUS_EDGES weights on retrievals of a bait the bird has
                    never seen (baseline: cached retrievals)

Every modifier is a deviation from the layer beneath it, so exp(weight) is
the multiplicative gain relative to that baseline.

Kernels are truncated as in the *_refined functions of format_behavior_data,
so one event's kernel never reaches into a neighbouring perch stay:
    site (and its modifiers)  active from the end of the previous perch stay
                              to the start of the next one
    hop                       from the end of the previous stay to the bird's
                              own departure from this perch
    eat                       within the perch stay the bout belongs to  STATUS_EDGES default to
[pre-onset | 0-0.4 s | 0.4-1.5 s], separating a brief response around the
moment the site contents become visible from a sustained change.

Options:
    USE_STABLE_CHUNKS   fit each cell only on stretches where it was well
                        recorded (wf_features_v2['stability_chunks']); a
                        control for apparent time-in-session coding
    CHECK_WITHOUT_TIME  also fit feeder / n_seeds drop-one models with time
                        removed, since time can absorb both

Outputs (per session, in SAVE_DIR):
    {bird}_{session}_glm.npy   weights, CV log-likelihoods, design info
    {bird}_{session}_glm.pdf   variable summary + per-cell kernels
'''

import numpy as np
from scipy import sparse, stats
from scipy.optimize import minimize
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.append("..//utils/")
sys.path.append("..//neural/")
from cell_filters import filter_cells, apply_cell_filter
from format_behavior_data import (load_behavior_data, get_checks_raw,
                                  get_retrieve_ints, get_cache_ints,
                                  get_eating_bouts, get_feeder_periods,
                                  _seed_provenance_timeline,
                                  get_expectation_status,
                                  SITE_EMPTY, SITE_BAITED, SITE_CACHED,
                                  SITE_STATUS_NAMES)
from build_data_dict import load_aligned_spikes
import waveform_analysis

''' File paths '''
root_dir = "Z:/Isabel/data/lhy_implants/"
data_file = f"{root_dir}good_session_data.npy"
session_info_file = f"{root_dir}good_sessions.xlsx"
SAVE_DIR = "../figures/glm/"

''' Data params '''
bird = 'ROS107'
session_list = ['261004']
fps = 50
dt = 1 / fps

CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=0.1, cell_type='all')

''' Event params (match plot_baited_cached_activity.py) '''
max_check_dur = 1.5
discovered_bait = 'cached'
removal_rule = 'cached_first'
use_init_counts = True
min_events = 5          # a modifier needs at least this many events

''' GLM params '''
BIN_FRAMES = 1          # time bins = BIN_FRAMES video frames (1 -> 20 ms)
N_TIME_BINS = 10
MAX_SEEDS = 20          # seed counts above this share the top bin
N_FOLDS = 10
N_CHUNKS = 100          # contiguous chunks dealt round-robin into folds
USE_STABLE_CHUNKS = False
CHECK_WITHOUT_TIME = True

# lag-bin edges (s from event onset) for each event-aligned variable
HOP_EDGES = np.arange(-0.5, 0.5 + 1e-9, 0.1)       # 25 weights
SITE_EDGES = np.arange(-0.24, 2.5 + 1e-9, 0.1)      # 40 weights
EAT_EDGES = np.arange(-0.24, 10.0 + 1e-9, 0.1)       # 25 weights
ACTION_EDGES = np.arange(-0.24, 2.5 + 1e-9, 0.5)    # 8 weights
STATUS_EDGES = np.array([-1.0, 0.0, 0.4, 1.5])     # pre | early | late

# smoothness penalty per variable (beta in Hardcastle); 0 = none
BETA = dict(feeder=0, time=10, n_seeds=10, hop=10, site=10, eat=10,
            retrieve=5, cache=5, check_cached=0, retrieve_baited=0)

# layer of each variable, for the plots
LAYERS = {'motor': ['hop', 'site', 'eat'], 'action': ['retrieve', 'cache'],
          'status': ['check_cached', 'retrieve_baited']}
COLORS = dict(hop='xkcd:grey', site='k', eat='xkcd:brown',
              retrieve='xkcd:purple', cache='xkcd:orange',
              check_cached='xkcd:deep green', retrieve_baited='xkcd:dark grey')


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------
def step_function(change_frames, values_after, n_bins, init_value):
    '''Piecewise-constant signal: init_value, then values_after[i] from change_frames[i].'''
    x = np.full(n_bins, float(init_value))
    order = np.argsort(change_frames)
    for f, v in zip(change_frames[order], np.asarray(values_after)[order]):
        b = int(f) // BIN_FRAMES
        if b < n_bins:
            x[b:] = v
    return x


def one_hot(bin_idx, n_levels):
    '''Sparse (n_bins, n_levels) one-hot matrix; rows with bin_idx < 0 stay empty.'''
    rows = np.flatnonzero(bin_idx >= 0)
    return sparse.csr_matrix((np.ones(rows.size), (rows, bin_idx[rows])),
                             shape=(bin_idx.size, n_levels))


def perch_windows(onsets, count_data, n_frames, lo='prev_end', hi='next_start'):
    '''
    (n_events, 2) frame window each event's kernel may occupy, bounded by the
    neighbouring perch stays as in the *_refined functions.
    lo : 'prev_end'  end of the previous perch stay | 'own_start' arrival here
    hi : 'next_start' start of the next perch stay | 'own_end'   departure
    '''
    p_start = np.asarray(count_data['newPerch']).astype(int)
    p_end = np.asarray(count_data['endPerch']).astype(int)
    order = np.argsort(p_start)
    p_start, p_end = p_start[order], p_end[order]
    own = np.searchsorted(p_start, np.asarray(onsets).astype(int), side='right') - 1
    prev_end = np.where(own > 0, p_end[np.clip(own - 1, 0, None)], 0)
    next_start = np.where(own + 1 < p_start.size,
                          p_start[np.clip(own + 1, None, p_start.size - 1)], n_frames)
    own_start = np.where(own >= 0, p_start[np.clip(own, 0, None)], 0)
    own_end = np.where(own >= 0, p_end[np.clip(own, 0, None)], n_frames)
    lo_f = dict(prev_end=prev_end, own_start=own_start)[lo]
    hi_f = dict(next_start=next_start, own_end=own_end)[hi]
    return np.column_stack([lo_f, hi_f])


def event_kernel_matrix(onsets, n_bins, lag_edges, windows=None):
    '''
    Sparse (n_bins, n_lags) matrix: entry (t, k) = 1 when time bin t falls in
    lag bin k (lag_edges[k] <= lag < lag_edges[k+1], seconds from onset) for
    any event.  Fine edges give a kernel; a few edges give interval weights.
    windows : (n_events, 2) frames, optional; bins outside [lo, hi) are dropped
    '''
    lag_edges = np.asarray(lag_edges, dtype=float)
    n_lags = lag_edges.size - 1
    lag_bins = np.round(lag_edges / (dt * BIN_FRAMES)).astype(int)
    onsets = np.asarray(onsets).astype(int)
    if windows is None:
        windows = np.column_stack([np.zeros_like(onsets), np.full_like(onsets, n_bins * BIN_FRAMES)])
    windows = np.asarray(windows).astype(int) // BIN_FRAMES
    rows, cols = [], []
    for on, (lo, hi) in zip(onsets // BIN_FRAMES, windows):
        for k in range(n_lags):
            t = np.arange(on + lag_bins[k], on + lag_bins[k + 1])
            t = t[(t >= max(lo, 0)) & (t < min(hi, n_bins))]
            rows.append(t)
            cols.append(np.full(t.size, k))
    rows = np.concatenate(rows) if rows else np.zeros(0, int)
    cols = np.concatenate(cols) if cols else np.zeros(0, int)
    X = sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_bins, n_lags))
    X.data[:] = 1.0        # overlapping events -> still 1
    return X


def build_design(data_dir, n_frames, feeder_open, feeder_close):
    '''
    Returns
    -------
    blocks : dict  name -> sparse (n_bins, n_weights)
    info   : dict  per-variable axis / edges and event counts
    '''
    n_bins = n_frames // BIN_FRAMES
    seed_struct, count_data = load_behavior_data(data_dir)
    timeline = _seed_provenance_timeline(count_data, seed_struct,
                                         use_init_counts=use_init_counts,
                                         removal_rule=removal_rule)
    blocks, info = {}, {}

    ''' slow variables '''
    # feeder open/closed: step function from the session spreadsheet (minutes)
    open_f = np.asarray(feeder_open) * 60 * fps
    close_f = np.asarray(feeder_close) * 60 * fps
    feeder = step_function(np.concatenate([open_f, close_f]),
                           np.concatenate([np.ones_like(open_f), np.zeros_like(close_f)]),
                           n_bins, 0)
    blocks['feeder'] = sparse.csr_matrix(feeder[:, None])
    info['feeder'] = dict(axis=np.array([1.0]), frac_open=feeder.mean())

    # time in session: equal bins
    t_idx = np.minimum((np.arange(n_bins) * N_TIME_BINS) // n_bins, N_TIME_BINS - 1)
    blocks['time'] = one_hot(t_idx, N_TIME_BINS)
    info['time'] = dict(axis=(np.arange(N_TIME_BINS) + 0.5) / N_TIME_BINS
                        * n_frames * dt / 60)                       # minutes

    # seeds in the arena: cumulative seed changes stepped at each interaction
    site_on = np.asarray(count_data['newSite']).astype(int)
    changes = np.sum(np.atleast_2d(np.asarray(seed_struct['seedChanges'])), axis=1)
    n_init = np.sum(seed_struct['initSeedCounts']) if use_init_counts else 0
    order = np.argsort(site_on, kind='stable')
    n_seeds = step_function(site_on[order], n_init + np.cumsum(changes[order]),
                            n_bins, n_init)
    s_idx = np.clip(np.round(n_seeds), 0, MAX_SEEDS).astype(int)
    blocks['n_seeds'] = one_hot(s_idx, MAX_SEEDS + 1)
    info['n_seeds'] = dict(axis=np.arange(MAX_SEEDS + 1),
                           occupancy=np.bincount(s_idx, minlength=MAX_SEEDS + 1))

    ''' events '''
    hop_on = np.asarray(count_data['newPerch']).astype(int)          # every landing
    check_on, _, check_site = get_checks_raw(count_data, seed_struct,
                                             max_check_dur=max_check_dur, dt=dt)
    ret_on, _, ret_site = get_retrieve_ints(count_data, seed_struct, return_site_idx=True)
    cache_on, _, _ = get_cache_ints(count_data, seed_struct, return_site_idx=True)
    eat_on, _ = get_eating_bouts(count_data)

    kw = dict(timeline=timeline, use_init_counts=use_init_counts,
              removal_rule=removal_rule, discovered_bait=discovered_bait)
    check_status, _ = get_expectation_status(count_data, seed_struct, check_on, check_site, **kw)
    ret_status, _ = get_expectation_status(count_data, seed_struct, ret_on, ret_site, **kw)

    # truncation rule per event type (see perch_windows)
    site_w = dict(lo='prev_end', hi='next_start')
    hop_w = dict(lo='prev_end', hi='own_end')
    eat_w = dict(lo='own_start', hi='own_end')
    events = {
        # motor layer
        'hop':             (hop_on, HOP_EDGES, hop_w),
        'site':            (site_on, SITE_EDGES, site_w),
        'eat':             (eat_on, EAT_EDGES, eat_w),
        # action modifiers (baseline: check)
        'retrieve':        (ret_on, ACTION_EDGES, site_w),
        'cache':           (cache_on, ACTION_EDGES, site_w),
        # status modifiers
        'check_cached':    (check_on[check_status == SITE_CACHED], STATUS_EDGES, site_w),
        'retrieve_baited': (ret_on[ret_status == SITE_BAITED], STATUS_EDGES, site_w),
    }
    for name, (onsets, edges, trunc) in events.items():
        if onsets.size < min_events:
            print(f'  {name}: only {onsets.size} events, left out of the model')
            continue
        edges = np.asarray(edges, dtype=float)
        windows = perch_windows(onsets, count_data, n_frames, **trunc)
        blocks[name] = event_kernel_matrix(onsets, n_bins, edges, windows)
        info[name] = dict(axis=(edges[:-1] + edges[1:]) / 2, edges=edges,
                          n_events=int(onsets.size))

    print(f'  {hop_on.size} hops, {eat_on.size} eating bouts, {site_on.size} site interactions '
          f'({check_on.size} checks <= {max_check_dur}s, {ret_on.size} retrievals, '
          f'{cache_on.size} caches)')
    for label, st in [('checks', check_status), ('retrievals', ret_status)]:
        tally = ', '.join(f'{np.sum(st == g)} {SITE_STATUS_NAMES[g]}'
                          for g in [SITE_EMPTY, SITE_BAITED, SITE_CACHED] if np.any(st == g))
        print(f'  {label}: {tally}')
    return blocks, info


# ---------------------------------------------------------------------------
# Poisson GLM (Hardcastle-style: exp link, smoothness penalty, L-BFGS)
# ---------------------------------------------------------------------------
def assemble(blocks, names):
    '''Stack the chosen variable blocks (+ intercept) and record column slices.'''
    n_bins = blocks[names[0]].shape[0]
    mats, slices, col = [sparse.csr_matrix(np.ones((n_bins, 1)))], {}, 1
    for n in names:
        mats.append(blocks[n])
        slices[n] = slice(col, col + blocks[n].shape[1])
        col += blocks[n].shape[1]
    return sparse.hstack(mats).tocsr(), slices


def smoothness_penalty(w, slices):
    '''beta * sum of squared differences between neighbouring weights, per block.'''
    f, g = 0.0, np.zeros_like(w)
    for name, sl in slices.items():
        beta = BETA.get(name, 0)
        if beta == 0 or sl.stop - sl.start < 2:
            continue
        d = np.diff(w[sl])
        f += beta * np.sum(d ** 2)
        gb = np.zeros(sl.stop - sl.start)
        gb[:-1] -= 2 * beta * d
        gb[1:] += 2 * beta * d
        g[sl] += gb
    return f, g


def fit_glm(X, y, slices, w0=None):
    '''Minimise penalised negative Poisson log-likelihood for one cell.'''
    def nll(w):
        u = X @ w
        rate = np.exp(u)
        f = np.sum(rate - y * u)
        g = X.T @ (rate - y)
        fp, gp = smoothness_penalty(w, slices)
        return f + fp, g + gp
    if w0 is None:
        w0 = np.zeros(X.shape[1])
        w0[0] = np.log(max(y.mean(), 1e-6))
    res = minimize(nll, w0, jac=True, method='L-BFGS-B', options=dict(maxiter=500))
    return res.x


def loglik_bits_per_spike(X, y, w):
    '''Held-out LLH increase over a mean-rate model, in bits per spike.'''
    u = X @ w
    llh_model = np.sum(y * u - np.exp(u))
    mean_rate = max(y.mean(), 1e-9)
    llh_null = np.sum(y * np.log(mean_rate) - mean_rate)
    return (llh_model - llh_null) / max(y.sum(), 1) / np.log(2)


def cv_folds(n_bins):
    '''Deal N_CHUNKS contiguous chunks round-robin into N_FOLDS folds.'''
    chunk = np.minimum(np.arange(n_bins) * N_CHUNKS // n_bins, N_CHUNKS - 1)
    return chunk % N_FOLDS


def rebin_spikes(spike_fr):
    n_bins = spike_fr.shape[1] // BIN_FRAMES
    return spike_fr[:, :n_bins * BIN_FRAMES].reshape(spike_fr.shape[0], n_bins, BIN_FRAMES).sum(2)


def stable_bin_mask(data_dict, bird, session_id, cell_ids, frame_t, n_bins):
    '''
    (n_cells, n_bins) bool: time bins where each cell was well recorded, from
    wf_features_v2['stability_chunks'] via waveform_analysis.stable_intervals
    (list of (start, end) seconds on the frame_times clock).  Cells with no
    chunk info are kept throughout; cells with no stable stretch at all come
    back all-False and are dropped by the caller.
    '''
    feats = data_dict[bird][session_id]['wf_features_v2']
    feat_ids = np.asarray(feats['cluster_id']).astype(int)
    mask = np.ones((cell_ids.size, n_bins), dtype=bool)
    for c, cid in enumerate(cell_ids):
        row = np.flatnonzero(feat_ids == cid)
        chunks = feats['stability_chunks'][row[0]] if row.size else None
        if chunks is None:
            continue
        m = np.zeros(n_bins, dtype=bool)
        for s_, e_ in waveform_analysis.stable_intervals(chunks, frame_t, dt):
            b0, b1 = np.searchsorted(frame_t, [s_, e_]) // BIN_FRAMES
            m[b0:min(b1, n_bins)] = True
        mask[c] = m
    print(f'  stability mask keeps {100 * mask.mean():.0f}% of cell-bins')
    return mask


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_session(pdf, weights, slices, info, cv_llh, cell_ids, var_names):
    full = cv_llh['full'].mean(0)                                   # (n_cells,)

    # summary: unique contribution of each variable = full - drop-one
    contrib = np.column_stack([full - cv_llh[f'no_{v}'].mean(0) for v in var_names])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(contrib, labels=var_names, showfliers=False)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_ylabel('CV LLH loss when dropped\n(bits/spike)')
    ax.set_title(f'full model: median {np.median(full):.3f} bits/spike')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # per-cell kernels, one panel per layer; exp(w) = gain over the layer below
    for c in range(weights.shape[0]):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        for ax, (layer, names) in zip(axes, LAYERS.items()):
            for v in names:
                if v not in slices:
                    continue
                gain = np.exp(weights[c, slices[v]])
                lbl = f"{v} (n={info[v]['n_events']})"
                if gain.size <= 3:
                    ax.stairs(gain, info[v]['edges'], color=COLORS[v], lw=1.5, label=lbl)
                else:
                    ax.plot(info[v]['axis'], gain, color=COLORS[v], lw=1.5, label=lbl)
            ax.axhline(1, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5, ls='--')
            ax.set_xlabel('time from onset (s)'); ax.set_title(layer); ax.legend(fontsize=7)
        axes[0].set_ylabel('gain over layer below')
        fig.suptitle(f'cell {cell_ids[c]}: {full[c]:.3f} bits/spike (CV, full model)')
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)
    data_dict = np.load(data_file, allow_pickle=True).item()

    for session_id in session_list:
        pre = data_dict[bird][session_id]['preprocessed_data']
        if not (('behavior' in pre) and ('ephys' in pre)):
            continue
        print(f'\n{bird}_{session_id}')
        session_dir = f"{root_dir}{bird}/{bird}_{session_id}/"
        data_dir = f"{session_dir}behavior_data/"

        ''' neural data '''
        spike_fr, reason = load_aligned_spikes(data_dict, bird, session_id, data_dir)
        if spike_fr is None:
            print(f'  skipping: {reason}'); continue
        n_cells_raw, n_frames = spike_fr.shape
        keep, _ = filter_cells(data_dict, bird, session_id, n_cells_raw, **CELL_FILTERS)
        spike_fr = apply_cell_filter(keep, spike_fr=spike_fr)['spike_fr']
        cell_ids = np.load(f"{data_dir}aligned_spikes_ids.npy")[keep]
        Y = rebin_spikes(spike_fr)                     # (n_cells, n_bins)
        n_cells, n_bins = Y.shape

        stable = np.ones((n_cells, n_bins), dtype=bool)
        if USE_STABLE_CHUNKS:
            frame_t = np.squeeze(np.load(f"{data_dir}frame_times.npy"))
            stable = stable_bin_mask(data_dict, bird, session_id, cell_ids, frame_t, n_bins)
            has_data = stable.any(1)
            if not has_data.all():
                print(f'  dropping {np.sum(~has_data)} cells with no stable stretch')
                Y, stable, cell_ids = Y[has_data], stable[has_data], cell_ids[has_data]
                n_cells = Y.shape[0]

        ''' design matrix '''
        feeder_open, feeder_close = get_feeder_periods(session_info_file, bird, session_id)
        blocks, info = build_design(data_dir, n_frames, feeder_open, feeder_close)
        var_names = list(blocks.keys())
        models = {'full': var_names}
        models.update({f'no_{v}': [n for n in var_names if n != v] for v in var_names})
        if CHECK_WITHOUT_TIME and 'time' in var_names:
            for v in ['feeder', 'n_seeds']:
                models[f'no_time_no_{v}'] = [n for n in var_names if n not in ('time', v)]

        ''' cross-validated fits '''
        folds = cv_folds(n_bins)
        cv_llh = {m: np.zeros((N_FOLDS, n_cells)) for m in models}
        for m, names in models.items():
            X, slices = assemble(blocks, names)
            for k in range(N_FOLDS):
                train, test = folds != k, folds == k
                for c in range(n_cells):
                    tr, te = train & stable[c], test & stable[c]
                    w = fit_glm(X[tr], Y[c, tr], slices)
                    cv_llh[m][k, c] = loglik_bits_per_spike(X[te], Y[c, te], w)
            print(f'  {m:>24s}: median {np.median(cv_llh[m].mean(0)):.3f} bits/spike')

        ''' full-data fit of the full model, for the kernels '''
        X, slices = assemble(blocks, var_names)
        weights = np.row_stack([fit_glm(X[stable[c]], Y[c, stable[c]], slices)
                                for c in range(n_cells)])

        # Hardcastle-style significance: does dropping the variable hurt across folds?
        def _p(a, b):
            return stats.wilcoxon(a, b, alternative='greater').pvalue if np.any(a != b) else 1.0
        p_drop = {v: np.array([_p(cv_llh['full'][:, c], cv_llh[f'no_{v}'][:, c])
                               for c in range(n_cells)]) for v in var_names}
        for v in var_names:
            print(f'  {v:>16s}: {np.sum(p_drop[v] < 0.05)}/{n_cells} cells significant')
        if CHECK_WITHOUT_TIME and 'time' in var_names:
            for v in ['feeder', 'n_seeds']:
                d = (cv_llh['no_time'] - cv_llh[f'no_time_no_{v}']).mean(0)
                print(f'  {v:>16s} (time removed): median contribution {np.median(d):.3f} bits/spike')

        ''' save '''
        np.save(f"{SAVE_DIR}{bird}_{session_id}_glm.npy",
                dict(cell_ids=cell_ids, var_names=var_names, slices=slices, info=info,
                     weights=weights, cv_llh=cv_llh, p_drop=p_drop, stable=stable,
                     params=dict(BIN_FRAMES=BIN_FRAMES, HOP_EDGES=HOP_EDGES,
                                 SITE_EDGES=SITE_EDGES, EAT_EDGES=EAT_EDGES,
                                 ACTION_EDGES=ACTION_EDGES,
                                 STATUS_EDGES=STATUS_EDGES, N_TIME_BINS=N_TIME_BINS,
                                 MAX_SEEDS=MAX_SEEDS, BETA=BETA, N_FOLDS=N_FOLDS,
                                 USE_STABLE_CHUNKS=USE_STABLE_CHUNKS)))
        with PdfPages(f"{SAVE_DIR}{bird}_{session_id}_glm.pdf") as pdf:
            plot_session(pdf, weights, slices, info, cv_llh, cell_ids, var_names)

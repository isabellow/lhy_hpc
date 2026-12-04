'''
Cluster event population vectors in neural activity space, session by session.

Vectors are built with the helper functions of remote_activation_mua.py, but
every parameter is set explicitly below so this analysis can be tuned on its
own. Vector types: cached checks, empty checks, visits, MUA events detected
in free time, and count-matched random free windows. Per session:

  1. Firing rates are normalized with NORMALIZE (default pop_normalize:
     z-score minus a 30 min running baseline, so slow drift is removed), then
     each event vector is optionally centered and unit-normalized across
     cells, so Euclidean distance tracks correlation distance (the metric in
     the MUA script) rather than overall activity level.
  2. Clustering runs in the full cell space by default (N_PCS = None). Set
     N_PCS to cluster in a PCA-reduced space instead: useful when cells
     outnumber events per type, at the risk of discarding a low-variance
     direction that separates cached from empty checks. PCA is always
     computed for the plots.
  3. Gaussian mixture models for k = 1..K_MAX, chosen by BIC, with the
     silhouette score as a second opinion. GMM is preferred over k-means here
     because BIC gives a principled k and clusters need not be spherical.
  4. Figure: BIC / silhouette vs k; the vectors on PC1-PC2, PC1-PC3, PC2-PC3
     colored by event type (top row) and by cluster (bottom row); a
     composition matrix (fraction of each event type in each cluster).
  5. Each cluster is named after the behavioral type most enriched in it
     (check, visit, or free), and MUA events are labeled by their cluster's
     name. A summary figure across sessions shows where MUA events land, and
     two adjusted mutual information (AMI) scores say how separable the
     behavior is at all: AMI between cluster labels and the three groups
     (check / visit / free), and AMI among checks only (cached vs empty).
     AMI is 1 when clusters recover the labels exactly and ~0 for a random
     clustering of any k.

Sessions with fewer than MIN_CELLS cells or fewer than MIN_EVENTS checks,
visits, or MUA events are skipped and listed.
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_mutual_info_score

import sys
sys.path.append("..//utils/")
sys.path.append("..//neural/")

import remote_activation_mua as ram      # parameters and vector-building helpers
from event_psth import window_frames
import cell_filters

# ---------------------------------------------------------------------------
# Params. Event definitions start as copies of remote_activation_mua and may
# drift from it; everything is passed to the helpers explicitly.
# ---------------------------------------------------------------------------
ROOT_DIR = ram.ROOT_DIR
DATA_FILE = ram.DATA_FILE
SAVE_DIR = "../figures/remote_activation/clustering/"

FPS = 50
DT = 1 / FPS
MAX_CHECK_DUR = 1.5               # s
EVENT_WINDOW = (0.1, 0.4)         # s relative to check onset
VISIT_WINDOW = (-0.5, 0.12)       # s relative to perch arrival (get_visits_refined)
MUA_WINDOW = (-0.04, 0.04)        # s around the MUA peak
MUA_VECTOR = 'window'             # 'window' | 'event' (start:end)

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

NORMALIZE = 'pop_normalize'       # firing-rate normalization: 'pop_normalize' | 'zscore'
STD_REG = 0.6
SD_BIN_FRAMES = 10                # frames summed before measuring each cell's SD (10 = 200 ms,
                                  # as BIN_FRAMES in pca_dimensionality); None = 20 ms frames

# cell selection, as in pca_dimensionality (cell_filters.select_cells), then rate filter
LHY_ONLY = True                   # keep only cells in or near LHy ('in_lhy')
KEEP_CLUSTERS = [-1, 1, 3, 4, 5, 6]  # waveform clusters to keep; None keeps all
MIN_WIDTH_MS = 0.1
MIN_ABS_ASYMMETRY = None
CELL_FILTERS = dict(use_stim_filter=False, fr_thresh=1.0, cell_type='all')

VECTOR_NORM = 'center_unit'       # per-vector: subtract mean across cells, unit norm; or 'none'
N_PCS = None                      # None: cluster in full cell space; int: cluster on that many PCs
K_MAX = 8                         # mixture components tried: 1..K_MAX
GMM_COV = 'diag'                  # 'diag' is stable with ~100 vectors; 'full' needs more data
N_GMM_INIT = 5
FIT_ON = 'all'                    # 'all': fit the GMM to every vector (MUA events can form their
                                  #        own cluster, which is then named by the few behavioral
                                  #        events that fall into it)
                                  # 'behavior': fit to checks / visits / free windows only, then
                                  #        assign each MUA event to the nearest fitted cluster

MIN_CELLS = 20
MIN_EVENTS = 10                   # pooled checks, visits, and MUA events each >= this

TYPES = ['cached check', 'empty check', 'visit', 'free window', 'MUA event']
COLORS = dict(ram.COLORS, **{'free window': 'xkcd:light gray'})   # MUA event = xkcd:scarlet from ram
BEHAVIOR_GROUPS = {'check': ['cached check', 'empty check'],   # used to name clusters
                   'visit': ['visit'],
                   'free': ['free window']}

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Vectors (mirrors analyze_session in remote_activation_mua, without the stats)
# ---------------------------------------------------------------------------
def collect_session_vectors(data_dict, bird, session_id):
    '''
    Returns (X (n_vectors, n_cells), labels (str array), frames (int array), n_cells),
    or (None, reason) if the session's cells can't be selected.
    '''
    data_dir = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/"
    spike_fr = np.load(f'{data_dir}aligned_spikes.npy')
    n_cells, n_frames = spike_fr.shape
    keep, reason = cell_filters.select_cells(
        data_dict[bird][session_id], n_cells, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
        min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
    if keep is None:
        return None, reason
    fr_keep, _ = cell_filters.filter_cells(data_dict, bird, session_id, n_cells, **CELL_FILTERS)
    spike_fr = spike_fr[keep & fr_keep]
    n_cells = spike_fr.shape[0]

    events = ram.load_session_events(data_dir, n_frames, dt=DT, max_check_dur=MAX_CHECK_DUR,
                                     visit_window=VISIT_WINDOW, busy_with=BUSY_WITH)
    pad = int(round(INTERACTION_PAD_S / DT))
    free_mask = ~ram.intervals_to_mask(*events['busy'], n_frames, pad_frames=pad)
    mua_start, mua_end, mua_peak, mua_z = ram.detect_mua_events(
        spike_fr, free_mask, DT, smooth_s=MUA_SMOOTH_S, thresh_sd=MUA_THRESH_SD,
        edge_sd=MUA_EDGE_SD, min_dur_s=MUA_MIN_DUR_S, min_gap_s=MUA_MIN_GAP_S,
        method=MUA_METHOD, free_rule=MUA_FREE_RULE,
        free_half_frames=MUA_FREE_HALF_FRAMES)

    norm_fr = ram.normalize_rates(spike_fr, how=NORMALIZE, std_reg=STD_REG,
                                  sd_bin_frames=SD_BIN_FRAMES, dt=DT)
    ev_win = window_frames(*EVENT_WINDOW, DT)[:2]
    mua_win = window_frames(*MUA_WINDOW, DT)[:2]

    vecs, labels, frames = [], [], []

    def add(v, f, name):
        vecs.append(v); labels.extend([name] * v.shape[0]); frames.append(f)

    for et in ['cached check', 'empty check']:
        v, ok = ram.pop_vectors(norm_fr, events[et], ev_win)
        add(v, events[et][ok], et)
    vis_on, vis_off = events['visit']
    if vis_on.size:
        add(np.stack([norm_fr[:, s:e].mean(axis=1) for s, e in zip(vis_on, vis_off)]), vis_on, 'visit')
    if mua_peak.size:
        if MUA_VECTOR == 'window':
            v, ok = ram.pop_vectors(norm_fr, mua_peak, mua_win)
            add(v, mua_peak[ok], 'MUA event')
        else:
            add(np.stack([norm_fr[:, s:e].mean(axis=1) for s, e in zip(mua_start, mua_end)]),
                mua_peak, 'MUA event')
        free_c = ram.sample_free_centers(free_mask, mua_start, mua_end, mua_win, mua_peak.size, rng=RNG,
                                      z=mua_z, max_sd=FREE_MAX_SD,
                                      min_spacing=int(round(FREE_SPACING_S / DT)))
        v, ok = ram.pop_vectors(norm_fr, free_c, mua_win)
        add(v, free_c[ok], 'free window')

    X = np.concatenate(vecs) if vecs else np.zeros((0, n_cells))
    return X, np.asarray(labels), np.concatenate(frames).astype(int), n_cells


def prepare_vectors(X, how=VECTOR_NORM):
    if how == 'center_unit':
        X = X - X.mean(axis=1, keepdims=True)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def fit_gmms(Z, k_max=K_MAX):
    ''' GMMs for k = 1..k_max on the PCA scores Z. Returns models, bic, silhouette. '''
    models, bic, sil = [], [], []
    for k in range(1, k_max + 1):
        g = GaussianMixture(k, covariance_type=GMM_COV, n_init=N_GMM_INIT,
                            random_state=0).fit(Z)
        models.append(g)
        bic.append(g.bic(Z))
        sil.append(silhouette_score(Z, g.predict(Z)) if k > 1 else np.nan)
    return models, np.asarray(bic), np.asarray(sil)


def composition(labels, clusters, k):
    ''' fraction of each event type that falls in each cluster: (n_types, k) '''
    M = np.zeros((len(TYPES), k))
    for i, t in enumerate(TYPES):
        sel = labels == t
        if sel.any():
            M[i] = np.bincount(clusters[sel], minlength=k) / sel.sum()
    return M


def name_clusters(labels, clusters, k):
    '''
    Name each cluster after the behavioral group (check / visit / free) most
    enriched in it: enrichment = fraction of the cluster that is group g,
    divided by group g's share of all behavioral vectors. MUA events do not
    vote. A cluster with no behavioral vectors is 'unassigned'.
    '''
    behav = labels != 'MUA event'
    names = []
    for c in range(k):
        in_c = (clusters == c) & behav
        if not in_c.any():
            names.append('unassigned')
            continue
        enrich = {}
        for g, members in BEHAVIOR_GROUPS.items():
            is_g = np.isin(labels, members)
            base = np.mean(is_g[behav])
            enrich[g] = np.mean(is_g[in_c]) / base if base > 0 else 0
        names.append(max(enrich, key=enrich.get))
    return names


def analyze_session(data_dict, bird, session_id):
    out = collect_session_vectors(data_dict, bird, session_id)
    if out[0] is None:
        print(f'  skipping {bird}_{session_id}: {out[1]}')
        return None
    X, labels, frames, n_cells = out
    n_checks = np.sum(np.isin(labels, BEHAVIOR_GROUPS['check']))
    n_visits = np.sum(labels == 'visit')
    n_mua = np.sum(labels == 'MUA event')
    if n_cells < MIN_CELLS or min(n_checks, n_visits, n_mua) < MIN_EVENTS:
        print(f'  skipping {bird}_{session_id}: {n_cells} cells, {n_checks} checks, '
              f'{n_visits} visits, {n_mua} MUA events')
        return None

    Xn = prepare_vectors(X)
    pca = PCA(min(n_cells, Xn.shape[0])).fit(Xn)      # for plotting, and for clustering if N_PCS
    Z = pca.transform(Xn)
    if N_PCS is None:
        space, n_dims = Xn, n_cells
    else:
        n_dims = min(N_PCS, Z.shape[1])
        space = Z[:, :n_dims]

    fit_rows = np.ones(len(labels), bool) if FIT_ON == 'all' else labels != 'MUA event'
    models, bic, sil = fit_gmms(space[fit_rows])
    k = int(np.argmin(bic)) + 1
    clusters = models[k - 1].predict(space)      # every vector, fitted or not
    comp = composition(labels, clusters, k)
    names = name_clusters(labels, clusters, k)

    # separability of behavior: by group (check / visit / free) and within checks
    behav = labels != 'MUA event'
    group_of = {t: g for g, ts in BEHAVIOR_GROUPS.items() for t in ts}
    group_labels = np.asarray([group_of.get(t, t) for t in labels])
    ami_group = adjusted_mutual_info_score(group_labels[behav], clusters[behav])
    is_check = np.isin(labels, BEHAVIOR_GROUPS['check'])
    ami_check = (adjusted_mutual_info_score(labels[is_check], clusters[is_check])
                 if len(np.unique(labels[is_check])) == 2 else np.nan)
    mua_names = np.asarray(names)[clusters[labels == 'MUA event']]

    counts = {t: int(np.sum(labels == t)) for t in TYPES}
    where = 'full cell space' if N_PCS is None else f'{n_dims} PCs ({100 * pca.explained_variance_ratio_[:n_dims].sum():.0f}% var)'
    print(f'  {bird}_{session_id}: {n_cells} cells, {counts}, GMM fit on {FIT_ON} in {where}, best k = {k}, '
          f'AMI group = {ami_group:.2f}, AMI cached/empty = {ami_check:.2f}; MUA events -> ' +
          ', '.join(f'{g}: {np.mean(mua_names == g):.2f}' for g in list(BEHAVIOR_GROUPS) + ['unassigned']))

    return dict(bird=bird, session_id=session_id, n_cells=n_cells, counts=counts,
                X=X, labels=labels, frames=frames, Z=Z, pca_var=pca.explained_variance_ratio_,
                bic=bic, sil=sil, k=k, clusters=clusters, comp=comp, names=names,
                ami_group=ami_group, ami_check=ami_check, mua_names=mua_names)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
LEGEND_KW = dict(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)


def plot_session(res, save_path):
    k, Z, labels, clusters = res['k'], res['Z'], res['labels'], res['clusters']
    ks = np.arange(1, len(res['bic']) + 1)
    pairs = [(0, 1), (0, 2), (1, 2)]
    cmap = plt.get_cmap('tab10')
    t_min = res['frames'] * DT / 60          # time in session, minutes

    f = plt.figure(figsize=(14, 10.5))
    gs = f.add_gridspec(3, 4, width_ratios=[1.1, 1, 1, 1], hspace=0.5, wspace=0.75)

    # model selection
    ax = f.add_subplot(gs[0, 0])
    ax.plot(ks, res['bic'] - res['bic'].min(), 'k.-')
    ax.axvline(k, color='xkcd:gray', ls='--', lw=1)
    ax.set_xlabel('k'); ax.set_ylabel('BIC - min BIC'); ax.set_title('model selection', fontsize=10)
    ax2 = ax.twinx()
    ax2.plot(ks, res['sil'], '.-', color='xkcd:teal')
    ax2.set_ylabel('silhouette', color='xkcd:teal')
    ax2.tick_params(axis='y', colors='xkcd:teal')

    # composition matrix
    ax = f.add_subplot(gs[1, 0])
    ax.imshow(res['comp'], cmap='Greys', vmin=0, vmax=1, aspect='auto')
    ax.set_yticks(range(len(TYPES)))
    ax.set_yticklabels([f"{t} ({res['counts'][t]})" for t in TYPES], fontsize=8)
    ax.set_xticks(range(k))
    ax.set_xticklabels([f'{c}: {n}' for c, n in enumerate(res['names'])], fontsize=7,
                       rotation=45, ha='right', rotation_mode='anchor')
    ax.set_xlabel('cluster'); ax.set_title('fraction of each type per cluster', fontsize=10)
    for i in range(len(TYPES)):
        for j in range(k):
            v = res['comp'][i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6,
                    color='white' if v > 0.5 else 'black')

    # scatter rows: by event type, by cluster, by time in session
    sc = None
    for col, (a, b) in enumerate(pairs, start=1):
        if b >= Z.shape[1]:
            continue
        ax = f.add_subplot(gs[0, col])
        for t in TYPES:
            sel = labels == t
            ax.scatter(Z[sel, a], Z[sel, b], s=8, c=COLORS[t], alpha=0.7, label=t, lw=0)
        ax.set_xlabel(f'PC{a + 1}'); ax.set_ylabel(f'PC{b + 1}')
        if col == 3:
            ax.legend(**LEGEND_KW)

        ax = f.add_subplot(gs[1, col])
        for c in range(k):
            sel = clusters == c
            ax.scatter(Z[sel, a], Z[sel, b], s=8, color=cmap(c % 10), alpha=0.7,
                       label=f"{c}: {res['names'][c]}", lw=0)
        ax.set_xlabel(f'PC{a + 1}'); ax.set_ylabel(f'PC{b + 1}')
        if col == 3:
            ax.legend(**LEGEND_KW)

        ax = f.add_subplot(gs[2, col])
        sc = ax.scatter(Z[:, a], Z[:, b], s=8, c=t_min, cmap='viridis', alpha=0.7, lw=0)
        ax.set_xlabel(f'PC{a + 1}'); ax.set_ylabel(f'PC{b + 1}')
    if sc is not None:
        cax = f.add_subplot(gs[2, 0])
        cax.set_axis_off()
        cb = f.colorbar(sc, ax=cax, fraction=0.5, shrink=0.8)
        cb.set_label('time in session (min)')
    for ax in f.axes:
        ax.spines[['top', 'right']].set_visible(False)

    var = res['pca_var']
    f.suptitle(f"{res['bird']}_{res['session_id']}: {res['n_cells']} cells, "
               f"PC1-3 explain {100 * var[:3].sum():.0f}% of variance, "
               f"best k = {k} (fit on {FIT_ON}), AMI group = {res['ami_group']:.2f}, "
               f"AMI cached/empty = {res['ami_check']:.2f}", fontsize=11, y=0.98)
    f.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(f)


def plot_summary(results, save_path):
    ''' Where MUA events land (by cluster name) per session, plus separability of behavior. '''
    groups = list(BEHAVIOR_GROUPS) + ['unassigned']
    gcolors = {'check': COLORS['empty check'], 'visit': COLORS['visit'],
               'free': COLORS['free window'], 'unassigned': 'white'}
    sess = [f"{r['bird']}_{r['session_id']}" for r in results]
    frac = np.array([[np.mean(r['mua_names'] == g) for g in groups] for r in results])

    f, ax = plt.subplots(1, 3, figsize=(12, 0.3 * len(results) + 2),
                         gridspec_kw={'width_ratios': [3, 1, 1], 'wspace': 0.3}, sharey=True)
    left = np.zeros(len(results))
    for j, g in enumerate(groups):
        ax[0].barh(sess, frac[:, j], left=left, color=gcolors[g], edgecolor='k', lw=0.5, label=g)
        left += frac[:, j]
    ax[0].set_xlabel('fraction of MUA events in clusters named for ...')
    ax[0].set_xlim(0, 1)
    # number of MUA events at the right end of each bar
    for y, r in enumerate(results):
        ax[0].text(1.02, y, str(r['mua_names'].size), va='center', ha='left', fontsize=8,
                   transform=ax[0].get_yaxis_transform(), clip_on=False)
    ax[0].text(1.02, -0.5, 'N MUA', va='bottom', ha='left', fontsize=8,
               transform=ax[0].get_yaxis_transform(), clip_on=False)
    ax[1].barh(sess, [r['ami_group'] for r in results], color='xkcd:gray')
    ax[1].set_xlabel('AMI\ncheck / visit / free')
    ax[2].barh(sess, [np.nan_to_num(r['ami_check']) for r in results], color=COLORS['cached check'])
    ax[2].set_xlabel('AMI\ncached / empty check')
    for a in ax[1:]:
        a.set_xlim(0, 1)
    # legend for the stacked bars, placed to the right of the last panel so it
    # does not overlap the AMI axes
    handles, labels = ax[0].get_legend_handles_labels()
    ax[-1].legend(handles, labels, title='cluster named for', title_fontsize=8, **LEGEND_KW)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    ax[0].invert_yaxis()
    where = 'full cell space' if N_PCS is None else f'{N_PCS}-PC space'
    f.suptitle(f'{len(results)} sessions, GMM/BIC in {where}, {NORMALIZE} + {VECTOR_NORM} vectors',
               fontsize=10, y=1.02)
    f.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)
    data_dict = np.load(ram.DATA_FILE, allow_pickle=True).item()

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
            plot_session(res, f'{SAVE_DIR}{bird}_{session_id}_clusters.png')

    if results:
        plot_summary(results, f'{SAVE_DIR}cluster_summary.png')
        np.save(f'{SAVE_DIR}cluster_results.npy',
                {f"{r['bird']}_{r['session_id']}": r for r in results})

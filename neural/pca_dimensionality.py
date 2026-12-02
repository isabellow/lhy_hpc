'''
PCA on behavior-aligned spikes for every bird/session in the data dict.

For each session with behavior + ephys data:
  1. load aligned_spikes.npy (shape n_cells x n_frames)
  2. keep putative somatic cells in LHy that pass a firing-rate threshold
  3. sum spikes into coarser time bins (optional)
  4. normalize each cell's activity
  5. run PCA with time bins as observations and cells as variables
  6. run the same PCA on circularly shifted data (each cell shifted by its own
     random lag), which keeps each cell's own statistics but removes any
     coordination between cells, as a null for the eigenspectrum

Prints the % variance explained by the top PCs and how many leading PCs beat
the shuffle null. Plots the variance-explained curve for each session (thin
lines), the session average for each bird (thick lines) and the bird's
shuffle null (dashed lines).
'''
import sys
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.append("../utils/")
import color_utils
import helpers
import cell_filters

# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------
ROOT_DIR = "Z:/Isabel/data/lhy_implants/"
DATA_FILE = f"{ROOT_DIR}good_session_data.npy"
save_figs = f"../figures/basic_neural_analysis/"

FPS = 50                # video frame rate (Hz)
BIN_FRAMES = 10          # video frames summed per time bin (1 = 20 ms, 5 = 100 ms, 25 = 500 ms)

# ── cell selection ──────────────────────────────────────────────────────────
LHY_ONLY = True         # keep only cells in or within lhy_tol_um of LHy ('in_lhy', step 8)

# waveform clusters to keep ('wf_cluster' from cluster_waveform_features).
# Clusters are numbered by increasing median width, so 0 is the narrowest.
# Negative codes (unclassified, outlier, noise, ...) are dropped whenever this
# is set. None keeps every cell. If WF_CLUSTER_SETTINGS change and the data
# are re-clustered, the numbers can change: check this list again.
KEEP_CLUSTERS = [-1, 1, 3, 4, 5]  # add 2 to include narrow, trough-dominant units
                        # (possible fast-spiking interneurons)

# per-cell waveform thresholds, from 'wf_features_v2'; applied on top of
# KEEP_CLUSTERS. None disables each one.
MIN_WIDTH_MS = None         # e.g. 0.25
MIN_ABS_ASYMMETRY = None    # e.g. 0.1, drops cells with asymmetry near 0

CELL_FILTERS = dict(
    fr_thresh=0.1,     # Hz, session-average firing rate; None keeps all cells
)
# LHY_ONLY, KEEP_CLUSTERS, MIN_WIDTH_MS, MIN_ABS_ASYMMETRY are applied by
# cell_filters.select_cells (shared with cluster_event_vectors)

# ── normalization ───────────────────────────────────────────────────────────
NORM = 'pop'            # 'pop':    same as the population vectors in build_data_dict
                        #           (subtract running baseline, divide by SD + STD_REG)
                        # 'zscore': subtract each cell's mean, divide by its SD
BASELINE_WINDOW = 30    # minutes, running-average baseline for 'pop'
STD_REG = 0.6           # Hz, added to each cell's SD for 'pop'

# ── shuffle null ────────────────────────────────────────────────────────────
N_SHUFFLES = 20         # circular-shift shuffles per session
NULL_PCT = 95           # percentile of the shuffled spectra used as the null
rng = np.random.default_rng(0)

# ── output ──────────────────────────────────────────────────────────────────
N_PRINT = 5             # number of PCs to print per session
N_PLOT = 20             # number of PCs to plot
MIN_CELLS_AVG = 10      # sessions with fewer cells (after filtering) are still
                        # plotted (dotted) but left out of the bird average and
                        # shuffle line; None includes every session


def bin_spikes(spikes, bin_frames):
    '''
    Sum spikes over bin_frames consecutive video frames; frames left over at
    the end of the session are dropped. Shape (n_cells, n_frames // bin_frames).
    '''
    n_cells, n_frames = spikes.shape
    n_bins = n_frames // bin_frames
    spikes = spikes[:, :n_bins * bin_frames]
    return spikes.reshape(n_cells, n_bins, bin_frames).sum(axis=2)


def normalize_activity(spikes, bin_rate, norm='pop'):
    '''
    Normalize each cell's activity before PCA.

    Params
    ------
    spikes : ndarray, shape (n_cells, n_bins)
        spikes per time bin
    bin_rate : float
        time bins per second
    norm : {'pop', 'zscore'}
        'pop' matches collect_population_vectors in build_data_dict
        'zscore' is a plain z-score of each cell

    Returns
    -------
    norm_fr : ndarray, shape (n_cells, n_bins)
    '''
    inst_firing_rate = spikes * bin_rate    # spikes per bin -> Hz

    if norm == 'pop':
        # moving_avg filters along the last axis, so this is a running
        # baseline for each cell (row) separately
        baseline = helpers.moving_avg(inst_firing_rate, fs=bin_rate, window=BASELINE_WINDOW)
        st_dev_fr = stats.tstd(inst_firing_rate, axis=1) + STD_REG
        return (inst_firing_rate - baseline) / st_dev_fr[:, None]

    if norm == 'zscore':
        st_dev_fr = np.std(inst_firing_rate, axis=1)
        st_dev_fr[st_dev_fr == 0] = 1   # silent cell -> all zeros, adds no variance
        mean_fr = np.mean(inst_firing_rate, axis=1)
        return (inst_firing_rate - mean_fr[:, None]) / st_dev_fr[:, None]

    raise ValueError(f"norm must be 'pop' or 'zscore', got {norm!r}")


def pca_variance_explained(norm_fr):
    '''
    % variance explained by each PC, largest first, shape (n_cells,).
    Time bins are observations and cells are variables, so the data are
    transposed to (n_bins, n_cells) for sklearn.
    '''
    pca = PCA().fit(norm_fr.T)
    return 100 * pca.explained_variance_ratio_


def shuffle_null(norm_fr, n_shuffles=N_SHUFFLES, pct=NULL_PCT):
    '''
    Eigenspectrum expected if cells were independent: shift each cell's
    activity in time by its own random lag (wrapping around), run PCA, and
    take the pct percentile of each PC's % variance across shuffles.
    '''
    n_cells, n_bins = norm_fr.shape
    shuff_var = np.zeros((n_shuffles, n_cells))
    for i in range(n_shuffles):
        lags = rng.integers(n_bins, size=n_cells)
        shuffled = np.stack([np.roll(cell_fr, lag) for cell_fr, lag in zip(norm_fr, lags)])
        shuff_var[i] = pca_variance_explained(shuffled)
    return np.percentile(shuff_var, pct, axis=0)


def pad_to(values, n):
    ''' first n values, padded with NaN if there are fewer than n '''
    out = np.full(n, np.nan)
    m = min(n, values.size)
    out[:m] = values[:m]
    return out


# ---------------------------------------------------------------------------
# Run PCA on each session
# ---------------------------------------------------------------------------
data_dict = np.load(DATA_FILE, allow_pickle=True).item()
bird_ids = list(data_dict.keys())
bird_colors = color_utils.get_bird_colors_da(bird_ids, adjust_colors=True)
bin_rate = FPS / BIN_FRAMES
print(f'time bins: {1000 / bin_rate:.0f} ms')

fig, ax = plt.subplots(figsize=(6, 4))
pc_nums = np.arange(1, N_PLOT + 1)
legend_handles = []

for bird, color in zip(bird_ids, bird_colors):
    print(f'\n{bird}')
    bird_curves = []
    bird_nulls = []
    bird_n_cells = []
    n_excluded = 0

    for session_id in data_dict[bird]['all_sessions']:
        session_data = data_dict[bird][session_id]

        # aligned_spikes.npy only exists for sessions with behavior + ephys
        preprocessed = session_data['preprocessed_data']
        if not (('behavior' in preprocessed) and ('ephys' in preprocessed)):
            continue

        # load spikes
        spike_file = f"{ROOT_DIR}{bird}/{bird}_{session_id}/behavior_data/aligned_spikes.npy"
        spikes = np.load(spike_file)
        n_raw = spikes.shape[0]

        # keep putative somatic LHy cells above the firing-rate threshold
        keep, reason = cell_filters.select_cells(
            session_data, n_raw, lhy_only=LHY_ONLY, keep_clusters=KEEP_CLUSTERS,
            min_width_ms=MIN_WIDTH_MS, min_abs_asymmetry=MIN_ABS_ASYMMETRY)
        if keep is None:
            print(f'  {session_id}: skipping, {reason}')
            continue
        fr_keep, report = cell_filters.filter_cells(
            data_dict, bird, session_id, n_raw, verbose=False, **CELL_FILTERS)
        for note in report['notes']:
            print(f'  warning! {session_id}: {note}')
        spikes = spikes[keep & fr_keep]
        n_cells = spikes.shape[0]
        if n_cells < 2:
            print(f'  {session_id}: only {n_cells} cells after filtering, skipping')
            continue

        # bin, normalize, PCA
        spikes = bin_spikes(spikes, BIN_FRAMES)
        norm_fr = normalize_activity(spikes, bin_rate, norm=NORM)
        var_exp = pca_variance_explained(norm_fr)
        null = shuffle_null(norm_fr)

        # number of leading PCs that explain more variance than the null
        above = var_exp > null
        n_above = above.size if above.all() else int(np.argmin(above))

        top_pcs = ', '.join(f'{v:.1f}' for v in var_exp[:N_PRINT])
        print(f'  {session_id} ({n_cells}/{n_raw} cells): % var explained by '
              f'PC1-{N_PRINT} = {top_pcs}  |  shuffle PC1 = {null[0]:.1f}, '
              f'{n_above} PCs above shuffle')

        # sessions with too few cells are drawn dotted and left out of the averages
        include = (MIN_CELLS_AVG is None) or (n_cells >= MIN_CELLS_AVG)
        if not include:
            print(f'    fewer than {MIN_CELLS_AVG} cells: left out of the {bird} average')
            n_excluded += 1

        curve = pad_to(var_exp, N_PLOT)
        ax.plot(pc_nums, curve, color=color, lw=0.5, alpha=0.5,
                ls='-' if include else ':')
        if include:
            bird_curves.append(curve)
            bird_nulls.append(pad_to(null, N_PLOT))
            bird_n_cells.append(n_cells)

    # session averages for this bird. np.mean (not nanmean) so the average
    # stops at the last PC that every session has, rather than jumping when
    # the smaller sessions drop out
    if bird_curves:
        label = f'{bird} (avg cell N = {np.mean(bird_n_cells):.0f})'
        line, = ax.plot(pc_nums, np.mean(bird_curves, axis=0),
                        color=color, lw=1, alpha=1, label=label)
        ax.plot(pc_nums, np.mean(bird_nulls, axis=0), color=color, lw=1, ls='--')
        legend_handles.append(line)
    elif n_excluded > 0:
        # every session fell below MIN_CELLS_AVG: keep the bird in the legend anyway
        legend_handles.append(Line2D([], [], color=color, lw=1,
                                     label=f'{bird} (no sessions with N >= {MIN_CELLS_AVG})'))

legend_handles.append(Line2D([], [], color='gray', lw=1, ls='--',
                             label=f'shuffle ({NULL_PCT}th pct)'))

ax.set_xlabel('PC')
ax.set_ylabel('% variance explained')
ax.set_xlim(1, N_PLOT)
ax.set_ylim(0, 20)
ax.set_title(f'{1000 / bin_rate:.0f} ms bins')

# legend's upper-left corner pinned just outside the axes' top-right corner
ax.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.02, 1),
          borderaxespad=0, frameon=False)
plt.tight_layout()
plt.show()
fig.savefig(f'{save_figs}pca.png', dpi=300, bbox_inches='tight')

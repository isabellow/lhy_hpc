'''
Code to identify MUA events as in Gillespie et al 2021
and compare them to occupied check empty check vs. visit activity.

Do MUA events correspond more closely to checks than visits?
Do they preferentially encode occupied or empty sites?
Does the correlation to occupied vs. empty relate to the 
upcoming check status?
'''
''' Set file paths '''
root_dir = "Z:/Isabel/data/hpc_implants/"
save_figs_dir = f"../figures/basic_neural_analysis/"
data_file = f"{root_dir}stim_session_data.npy"
session_info_file = f"{root_dir}good_sessions.xlsx"

''' Session info '''
bird
session_id
data_dict = np.load(data_file, allow_pickle=True).item()
session_dir = f"{root_dir}{bird}/{bird}_{session_id}/"
data_dir = f"{session_dir}/behavior_data/"
session_data = data_dict[bird][session_id]


''' Fig params '''
title_size = 14
axis_label = 12
tick_label = 9

''' Parameters '''

''' Get the average population vectors for checks (occupied, empty) and visits '''
# load spike times and get firing rate per cell.
dt = 1 / fps
spike_frame = np.load(f'{data_dir}aligned_spikes.npy')
n_cells, n_frames = spike_frame.shape
inst_firing_rate = spike_frame / dt

# get event onsets, offsets, and perch ids
seed_struct, count_data = load_behavior_data(data_dir)

''' Identify MUA events and compute population vectors '''

''' Compare each MUA vector to occupied/empty checks and visits '''

''' Histogram of correlation values '''


# set paths
`
            # get event onsets, offsets, and perch ids
            seed_struct, count_data = load_behavior_data(data_dir)
            cache_onsets, cache_offsets, cache_ids = get_caches_refined(count_data, seed_struct, n_frames)
            ret_onsets, ret_offsets, ret_ids = get_retrievals_refined(count_data, seed_struct, n_frames)
            visit_onsets, visit_offsets, visit_ids = get_visits_refined(count_data, n_frames)
            cache_ids, ret_ids, visit_ids = cache_ids - 1, ret_ids - 1, visit_ids

            # exclude feeder visits
            visit_onsets = visit_onsets[visit_ids < n_sites]
            visit_offsets = visit_offsets[visit_ids < n_sites]
            visit_ids = visit_ids[visit_ids < n_sites]

            # get event locations in XY arena coords
            n_caches, n_retrieve, n_visits = cache_onsets.shape[0], ret_onsets.shape[0], visit_onsets.shape[0]
            cache_loc = np.asarray([perch_loc[c] for c in cache_ids]).reshape(n_caches, 2)
            ret_loc = np.asarray([perch_loc[r] for r in ret_ids]).reshape(n_retrieve, 2)
            visit_loc = np.asarray([perch_loc[v] for v in visit_ids]).reshape(n_visits, 2)

            # set the window for long events 
            long_thresh_frames = long_thresh / dt
            long_window = int(long_thresh / 2 / dt)
            
            # get the normalized firing rate for each cell
            moving_avg_fr = np.zeros_like(inst_firing_rate)
            for cell in range(n_cells):
                moving_avg_fr[cell] = helpers.moving_avg(inst_firing_rate[cell], window=baseline_window)
            st_dev_fr = stats.tstd(inst_firing_rate, axis=1) + 0.6
            norm_fr = inst_firing_rate.copy() - moving_avg_fr
            for cell in range(n_cells):
                norm_fr[cell] /= st_dev_fr[cell]

            # get the raw population vectors
            def _vectors(onsets, offsets, n_events):
                vecs = np.zeros((n_events, n_cells))
                for i, (s, e) in enumerate(zip(onsets, offsets)):
                    if e - s < long_thresh_frames:
                        vecs[i] = np.mean(norm_fr[:, s:e], axis=1)
                    else:
                        activity = np.column_stack((norm_fr[:, s:s + long_window], norm_fr[:, e - long_window:e]))
                        vecs[i] = np.mean(activity, axis=1)
                return vecs
            visit_vectors_raw = _vectors(visit_onsets, visit_offsets, n_visits)
            cache_vectors_raw = _vectors(cache_onsets, cache_offsets, n_caches)
            ret_vectors_raw = _vectors(ret_onsets, ret_offsets, n_retrieve)
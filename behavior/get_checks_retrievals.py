'''
For each session, save a npy file of onset times and another numpy file of labels
'''
import numpy as np
from format_behavior_data import (load_behavior_data, 
                                  get_checks_raw,
                                  get_retrieve_ints,
                                  _seed_provenance_timeline,
                                  get_expectation_status,
                                  SITE_EMPTY, SITE_BAITED, SITE_CACHED,
                                  SITE_UNKNOWN, SITE_STATUS_NAMES)

''' File paths '''
root_dir = "Z:/Isabel/data/lhy_implants/"
save_figs_dir = f"../figures/basic_neural_analysis/"
data_file = f"{root_dir}good_session_data.npy"
session_info_file = f"{root_dir}good_sessions.xlsx"

''' Data params '''
bird = 'CHC13'  # update as needed
data_dict = np.load(data_file, allow_pickle=True).item()
session_list = data_dict[bird]['all_sessions']
# session_list = ['261125']
fps = 50  # Hz
dt = 1 / fps

''' Event params '''
max_check_dur = 1.5            # s; longer unchanged-content visits are not checks
discovered_bait = 'cached'     # 'cached' | 'drop'  (see get_expectation_status)
removal_rule = 'cached_first'  # 'cached_first' | 'baited_first'
use_init_counts = True
remove_baited_checks = True

''' Get session params '''
# collect sessions with pose tracking & ephys
behavior_sessions = []
for session_id in session_list:
    preprocessed_data = data_dict[bird][session_id]['preprocessed_data']
    if ('behavior' in preprocessed_data) & ('ephys' in preprocessed_data):
        behavior_sessions.append(session_id)

for session_id in behavior_sessions:
    print(f'saving check/retrieval data for {bird}_{session_id}')

    ''' Get the file params '''
    session_dir = f"{root_dir}{bird}/{bird}_{session_id}/"
    data_dir = f"{session_dir}/behavior_data/"

    ''' Load and format behavior data '''
    seed_struct, count_data = load_behavior_data(data_dir)

    ''' Checks and retrievals onsets, offsets, expectation status '''
    timeline = _seed_provenance_timeline(count_data, seed_struct,
                                         use_init_counts=use_init_counts,
                                         removal_rule=removal_rule)
    kw = dict(timeline=timeline, use_init_counts=use_init_counts,
              removal_rule=removal_rule, discovered_bait=discovered_bait)

    # onsets/offsets
    check_on, check_off, check_site = get_checks_raw(
        count_data, seed_struct, max_check_dur=max_check_dur, dt=dt)
    ret_on, ret_off, ret_site = get_retrieve_ints(count_data, seed_struct,
                                                  return_site_idx=True)
    ret_on, ret_off, ret_site = (np.asarray(x).astype(int)
                                 for x in (ret_on, ret_off, ret_site))

    # get expectation status
    check_status, _ = get_expectation_status(count_data, seed_struct, check_on, check_site, **kw)
    ret_status, _ = get_expectation_status(count_data, seed_struct, ret_on, ret_site, **kw)

    # optionally remove baited checks
    if remove_baited_checks:
        check_on = check_on[check_status != SITE_BAITED]
        check_status = check_status[check_status != SITE_BAITED]

    '''
    Reformat to combine check and retrieval onsets into one array
    with a corresponding array of labels:
        empty check = 0, occ check = 1, cached retrieval = 2, baited retrieval = 3
    '''
    # convert statuses to event-status labels
    check_labels = check_status.copy()
    check_labels[check_labels==2] = 1 # occ check
    ret_labels = ret_status.copy()
    ret_labels[ret_labels==1] = 3 # cached retrieval

    # concatenate
    all_onsets = np.append(check_on, ret_on)
    all_labels = np.append(check_labels, ret_labels)

    # save as numpy arrays to behavior data dir
    onset_file = f"{data_dir}check_retrieve_t.npy"
    np.save(onset_file, all_onsets)
    label_file = f"{data_dir}check_retrieve_labels.npy"
    np.save(label_file, all_labels)
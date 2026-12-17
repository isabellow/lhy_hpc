import numpy as np
from lhy_roi_tools import load_lhy_rois
from lhy_boundaries import load_probe_track, probe_geometry
import lhy_3d_plots
import sys
sys.path.append("..//utils/")
import color_utils

# set paths
root_dir = 'Z:/Isabel/data/lhy_implants/'
annotation_folder = 'histology_annotations'
save_figs_dir = f"../figures/basic_neural_analysis/"

# set bird list
bird_ids = ['LMN88', 'TRQ82', 'LIM64', 'ROS107']

# also plot shanks with no histology, inferred from a traced shank of the same probe
plot_inferred = True
data_file = f'{root_dir}good_session_data.npy'  # saved by build_data_dict.py

# get the annotation data per bird
rois_by_bird = {}
for bird in bird_ids: 
    rois_by_bird[bird] = load_lhy_rois(f'{root_dir}{bird}/histology_annotations/{bird}_lhy_rois.json')

# get the inferred shank tracks per bird
inferred_by_bird = {}
if plot_inferred:
    data_dict = np.load(data_file, allow_pickle=True).item()
    for bird in bird_ids:
        bd = data_dict[bird]
        shank_ids = np.ravel(bd['shank_ids'])
        rois, insert, tip = load_probe_track(bird, root_dir, shank_ids,
                                             exclude_shank=bd['exclude_shank'],
                                             **probe_geometry(bd))
        inferred_by_bird[bird] = {
            f'{bird}_{sh}': np.array([[insert[s, 0], insert[s, 1], 0.0], tip[s]])
            for s, sh in enumerate(shank_ids) if rois.shank_source[s] == 'inferred'}

# plot for all birds
bird_colors_list = color_utils.get_bird_colors_da(bird_ids)
bird_colors_dict = {}
for bird, color in zip(bird_ids, bird_colors_list):
    bird_colors_dict[bird] = color
fig, ax, avg = lhy_3d_plots.plot_tracks_and_lhy(rois_by_bird, 
                                                hemisphere='mirror', # 'signed', 'mirror' or 'implant'
                                                colors=bird_colors_dict, 
                                                show_bird_lhy=False,
                                                inferred_tracks=inferred_by_bird)

fig.savefig(f'{save_figs_dir}probe_tracks_lhy_alt.png', dpi=400, bbox_inches='tight')
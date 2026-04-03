from pathlib import Path
import sys

# HACK to import from higher level folders without package configuration
if not __package__:
    # Project dir will be top parent package
    levels_to_project_dir = 1
    current_file_path = Path(__file__).resolve()
    top_package_containing_folder = current_file_path.parents[levels_to_project_dir + 1]
    sys.path.insert(0, str(top_package_containing_folder))
    package_name_parts = current_file_path.parts[-2 - levels_to_project_dir:-1]
    __package__ = '.'.join(package_name_parts)

import fiftyone as fo
import fiftyone.brain as fob
import fiftyone.core.collections as foc
import numpy as np
import yaml
from tqdm import tqdm
from fiftyone import ViewField as F

from .. import app_config


def main(samples: foc.SampleCollection, target_tag='val_clean'):
    # Untag the samples
    samples.untag_samples(target_tag)

    grid_label_counts = samples.count_values(f"grid_label.label")

    filtered_grid_label_counts = {
        k: v for k, v in grid_label_counts.items()
        if 'over' not in k and 'below' not in k
    }

    key_with_lowest_value = min(
        filtered_grid_label_counts,
        key=filtered_grid_label_counts.get)
    
    lowest_value = filtered_grid_label_counts[key_with_lowest_value]

    for grid_label in tqdm(filtered_grid_label_counts.keys()):
        grid_samples_view: fo.DatasetView = (
            samples
            .match(F(f'grid_label.label') == grid_label)
            .take(lowest_value)
        )
        grid_samples_view.tag_samples(target_tag)


    # for sample in tqdm(samples):
    #     sample['grid_label.label'] = 

if __name__ == '__main__':
    # TODO ejecutar de nuevo para procesar con clip

    # embeddings_fields = 'base_model_embeddings_32', 'base_model_embeddings_515'
    # embeddings_fields = 'base_model_embeddings_32'
    # embeddings_fields = 'embeddings_clip_model'
    embeddings_fields = 'embeddings_clip_model', 'base_model_embeddings_32'

    gaze_estimator_config = app_config.load_config()

    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]

    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)
    # ds.untag_samples('val_clean')

    target_view = ds.match_tags('val')

    main(target_view)

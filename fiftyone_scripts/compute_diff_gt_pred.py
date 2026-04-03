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
import numpy as np
from tqdm import tqdm

from .. import app_config


def main(dataset: fo.Dataset):
    for sample in tqdm(ds):
        diff_vector = (
            np.array(sample['gt_gaze_dirvec'])
            - np.array(sample['model_gaze_dirvec']))
        
        sample['diff_gaze_gt_pred_vector'] = diff_vector
        
        sample['diff_gaze_gt_pred_x'] = diff_vector[0]
        sample['diff_gaze_gt_pred_y'] = diff_vector[0]
        sample['diff_gaze_gt_pred_z'] = diff_vector[0]

        sample['diff_gaze_gt_pred_dist'] = np.linalg.norm(diff_vector)

        sample.save()


if __name__ == '__main__':
    gaze_estimator_config = app_config.load_config()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)
    # ds_full_images = fo.load_dataset(f'{dataset_name}FullImages')

    main(ds)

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

import os
from .. import app_config
gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "torch"

import fiftyone as fo

from tqdm import tqdm

NUM_WORKERS = 20


def _update_user_and_img_idx(sample):
    """
    Per-sample function run in parallel by FiftyOne.

    It reads `full_img_annotation_json` and writes `user_idx` and `img_idx`
    directly into the sample.
    """
    annotation = sample["full_img_annotation_json"]

    if annotation:
        parts = annotation.split("/")
        user_idx = parts[1]

        filename = parts[-1]
        img_idx = filename.split("_")[1].split(".")[0]

        sample["user_idx"] = user_idx
        sample["img_idx"] = img_idx
    # No return needed; update_samples() saves the edits


def main():
    dataset_name = str(gaze_estimator_config["dataset_name"])
    ds = fo.load_dataset(dataset_name)

    # For performance, only load the field we need
    view: fo.DatasetView = ds.select_fields(["full_img_annotation_json","user_idx" ,"img_idx"])

    # Parallelized update of all samples
    # - num_workers: override if you want a specific number of processes
    # - batch_size: how many samples per worker batch
    # - progress="workers": progress bar per worker
    view.update_samples(
        _update_user_and_img_idx,
        num_workers=NUM_WORKERS,
        progress=True, #"workers",
    )


if __name__ == '__main__':
    main()

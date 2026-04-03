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
import fiftyone.core.collections as foc
from fiftyone import ViewField as F
import random
import numpy as np


def main(samples: foc.SampleCollection, n_iteration=0):
    target_label_field = 'user_hash'
    label_value_counts: dict = samples.count_values(f"{target_label_field}.label")
    if len(label_value_counts) == 1:
        target_label_field = 'session_name'
        label_value_counts: dict = samples.count_values(
            f"{target_label_field}.label")

    # Calculate the sum of extracted values
    num_samples = len(samples)
    print(f"Total number of samples: {num_samples} from iteration {n_iteration}")

    split = 0.80
    min_numer_of_split = int(num_samples * split)

    sorted_value_counts = sorted(label_value_counts.items(), key=lambda x: x[1])

    n_count = 0
    label_count = 0
    n_samples_train = 0
    n_samples_val = 0
    labels_train = []
    labels_val = []
    # sample_count = n_of_samples_ind
    for label, n_samples_in_label in sorted_value_counts:
        label_count += 1
        if n_count < min_numer_of_split:
            if label_count == len(sorted_value_counts):
                # Ensure that val dataset has at least one user
                if n_samples_in_label > n_count:
                    raise RuntimeError(
                        'There will be more samples in val split than in train split.')
                n_samples_val += n_samples_in_label
                labels_val.append(label)
            else:
                n_samples_train += n_samples_in_label
                labels_train.append(label)
        else:
            n_samples_val += n_samples_in_label
            labels_val.append(label)

        n_count += n_samples_in_label

    assert n_count == num_samples
    assert len(labels_train) + len(labels_val) == len(sorted_value_counts)
    assert len(labels_val) > 0

    print(f'min train split: {split * 100} %')
    print(f'train_{n_iteration} split: {(n_samples_train / num_samples) * 100} %')
    print(f'val_{n_iteration} split: {(n_samples_val / num_samples) * 100} %')

    # Remove previous train and val labels:
    samples.untag_samples((f'train_{n_iteration}', f'val_{n_iteration}'))
    assert len(samples.match_tags((f'train_{n_iteration}', f'val_{n_iteration}'))) == 0

    # Apply new tags
    train_view: fo.DatasetView = samples.match(
        F(f'{target_label_field}.label').is_in(labels_train))

    assert len(train_view) == n_samples_train
    train_view.tag_samples(f'train_{n_iteration}')
    assert len(samples.match_tags(f'train_{n_iteration}')) == n_samples_train

    val_view: fo.DatasetView = samples.match(
        F(f'{target_label_field}.label').is_in(labels_val))

    assert len(val_view) == n_samples_val
    val_view.tag_samples(f'val_{n_iteration}')
    assert len(samples.match_tags(f'val_{n_iteration}')) == n_samples_val

    print('Success!')


if __name__ == '__main__':
    n_iteration = 0

    dataset_name = str(gaze_estimator_config["dataset_name"])
    seed = 42  # or any integer you want
    random.seed(seed)
    np.random.seed(seed)
    ds = fo.load_dataset(dataset_name)

    if n_iteration > 0:
        # Select only samples tagged with "selection_0"
        selected_view = ds.match_tags(f"selected_{n_iteration - 1}")
        print(f"✅ Loaded {selected_view.count()} samples with tag selection_{n_iteration - 1}")
    else:
        selected_view = ds
        print(f"✅ Loaded all {selected_view.count()} samples")

    main(selected_view, n_iteration=n_iteration)

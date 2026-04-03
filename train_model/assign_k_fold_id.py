import multiprocessing as mp
mp.set_start_method("spawn", force=True)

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
from fiftyone import ViewField as F
from collections import defaultdict
from tqdm import tqdm
import numpy as np


from .. import app_config

def assign_kfold_field(
    view: fo.DatasetView,
    user_field: str = "user_hash.label",
    k: int = 5,
    field_name: str = "kfold"
):
    """
    Assigns a fold index to each sample in the dataset using user-based stratified K-folds.
    
    - Users are grouped together into one fold.
    - The number of samples per fold is approximately balanced.
    - Fold index is assigned to `field_name` on each sample.

    Args:
        ds (fo.Dataset): The FiftyOne dataset
        user_field (str): Field representing the user/group (e.g. 'user_id')
        k (int): Number of folds
        field_name (str): Name of the sample field to assign fold index
    """

    print(f"📊 Preparing {k}-fold split by `{user_field}`...")

    # 1. Group sample IDs by user
    print("Getting values for sample IDs and user labels from FiftyOne...")
    sample_ids = view.values("id")
    user_labels = view.values(user_field)

    user_to_sample_ids = defaultdict(list)
    for sid, u in tqdm(zip(sample_ids, user_labels), total=len(sample_ids), desc="📦 Grouping by user"):
        if u is None:
            continue
        user_to_sample_ids[u].append(sid)

    # 2. Sort users by number of samples (descending)
    sorted_user_groups = sorted(
        user_to_sample_ids.items(),
        key=lambda kv: (-len(kv[1]), int(kv[0])),  # (-num_samples, numeric_user_id)
    )

    # 3. Assign users to folds using greedy bin packing
    fold_bins = [[] for _ in range(k)]
    fold_counts = [0] * k

    for user, ids in tqdm(sorted_user_groups, desc="📤 Assigning users to folds"):
        min_fold = np.argmin(fold_counts)
        fold_bins[min_fold].extend(ids)
        fold_counts[min_fold] += len(ids)

    # 4. Prepare assignment map
    assignment_map = {}
    for fold_idx, sample_ids in enumerate(fold_bins):
        for sid in sample_ids:
            assignment_map[sid] = fold_idx

    # 5. Apply the assignments to the dataset
    # set_values requires a key_field when passing a dict mapping; use the dataset's `id` field
    print("Setting fold assignments to FiftyOne...")
    view.set_values(field_name, assignment_map, key_field="id")
    print(f"✅ Field `{field_name}` assigned to all samples")

    # 6. Report final fold sizes
    for i, count in enumerate(fold_counts):
        print(f"📁 Fold {i}: {count} samples")

    # for i, count in view.count_values(field_name).items():
    #     print(f"📁 Fold {i}: {count} samples")


def main():
    gaze_estimator_config = app_config.load_config()

    dataset_name = str(gaze_estimator_config["dataset_name"])
    k_fold = int(gaze_estimator_config["k_fold"])
    ds = fo.load_dataset(dataset_name)
    if ds.has_sample_field("kfold"):
        print("Removing existing `kfold` field...")
        ds.delete_sample_field("kfold")  # Remove existing field if present
    view: fo.DatasetView = ds.match_tags("eye_selection") # Filter out non-eye samples
    assign_kfold_field(view, user_field="user_hash.label", k=k_fold, field_name="kfold")


if __name__ == '__main__':
    main()

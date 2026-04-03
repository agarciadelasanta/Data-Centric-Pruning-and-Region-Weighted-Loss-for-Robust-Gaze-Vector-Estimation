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
import pandas as pd
from tqdm import tqdm

NUM_WORKERS = 20


def parse_vector_string(vec_str):
    # Remove brackets and split by space
    vec_str = vec_str.strip("[]").strip()
    parts = vec_str.split()
    return [float(p) for p in parts]

def main():
    # Define embedding field names as individual variables
    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)

    # Load the CSV

    k_fold = gaze_estimator_config.get("k_fold")
    gaze_map = {}

    for fold_idx in range(k_fold):
        # --- Only keep rows matching the desired split ---
        split_name = f"test_fold_{fold_idx}"
        csv_path = 'dvceval/result_table.csv'
        df = pd.read_csv(csv_path, sep=";")  # Adjust delimiter if needed
        df = df[df["split"] == split_name]
        # Build a mapping from img_idx -> prediction vector

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Parsing CSV"):
            img_idx = str(row["id_img"]).zfill(3)  # Pad with zeros if needed
            pred_vec_str = row["prediction_gaze_vector"]
            try:
                vector = parse_vector_string(pred_vec_str)
                if len(vector) == 3:
                    gaze_map[img_idx] = vector
            except Exception as e:
                print(f"❌ Error parsing vector for {img_idx}: {e}")

    def _update_sample_with_gaze(sample):
        img_idx = sample["img_idx"]
        if img_idx in gaze_map:
            sample["model_gaze_dirvec_0"] = gaze_map[img_idx]

    view: fo.DatasetView = ds.select_fields(["img_idx", "model_gaze_dirvec_0"])

    view.update_samples(
        _update_sample_with_gaze,
        num_workers=NUM_WORKERS,
        progress="workers",
    )

    num_updated_samples = ds.exists("model_gaze_dirvec_0").count()

    print(f"✅ Updated {num_updated_samples} samples with `model_gaze_dirvec_0`")

if __name__ == "__main__":
    main()

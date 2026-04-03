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
import numpy as np


def compute_mae(
    samples: foc.SampleCollection,
    gt_field: str = "gt_gaze_dirvec",
    pred_field: str = "model_gaze_dirvec",
    output_field: str = "MAE_base_model",
):
    """
    Computes Mean Angular Error (MAE) and errors in X (yaw) and Y (pitch) per sample.

    Saves results in degrees to given fields.
    """
    
    output_field_x: str = output_field + "_x"
    output_field_y: str = output_field + "_y"

    for sample in samples.iter_samples(progress=True):
        if gt_field not in sample or pred_field not in sample:
            continue

        gt = np.array(sample[gt_field])
        pred = np.array(sample[pred_field])

        if gt is None or pred is None:
            continue

        # Normalize both vectors
        pred_norm = np.linalg.norm(pred)
        gt_norm = np.linalg.norm(gt)
        if pred_norm == 0 or gt_norm == 0:
            continue
        pred /= pred_norm
        gt /= gt_norm

        # -------- Overall MAE --------
        dot_product = np.clip(np.dot(gt, pred), -1.0, 1.0)
        mae_rad = np.arccos(dot_product)
        mae_deg = float(np.rad2deg(mae_rad))
        sample[output_field] = mae_deg

        # -------- Convert to pitch/yaw --------
        def vec_to_angles(vec):
            x, y, z = vec
            pitch = np.arcsin(-y)  # Vertical angle
            yaw = np.arctan2(-x, -z)  # Horizontal angle
            return np.rad2deg(pitch), np.rad2deg(yaw)

        gt_pitch, gt_yaw = vec_to_angles(gt)
        pred_pitch, pred_yaw = vec_to_angles(pred)

        pitch_error = float(pred_pitch - gt_pitch)
        yaw_error = float(pred_yaw - gt_yaw)

        sample[output_field_y] = pitch_error
        sample[output_field_x] = yaw_error

        sample.save()

def remove_mae_outliers_iqr(
    dataset: fo.Dataset,
    mae_field: str = "MAE_base_model",
    split_field: str = "split"
) -> fo.DatasetView:
    """
    Removes outliers based on MAE per split using the IQR method.

    Returns a merged view of cleaned `train` and `val` splits.
    """

    def iqr_filter(view: fo.DatasetView) -> fo.DatasetView:
        mae_values = [s[mae_field] for s in view.select_fields([mae_field]) if s[mae_field] is not None]
        if len(mae_values) == 0:
            return view  # no filtering

        q1 = np.percentile(mae_values, 25)
        q3 = np.percentile(mae_values, 75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        print(f"IQR bounds: {lower:.2f} - {upper:.2f} (Q1={q1:.2f}, Q3={q3:.2f})")

        return view.match((F(mae_field) >= lower) & (F(mae_field) <= upper))

    # Split views
    train_view = dataset.match(F(split_field) == "train").exists(mae_field)
    val_view = dataset.match(F(split_field) == "val").exists(mae_field)

    train_cleaned = iqr_filter(train_view)
    val_cleaned = iqr_filter(val_view)

    return train_cleaned.concat(val_cleaned)

def main():
    # Define embedding field names as individual variables
    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)
    config = app_config.load_config()
    n_iteration = 0 #config["n_iteration"]

    selected_view = ds
    print(f"✅ Loaded all {selected_view.count()} samples")
    
    schema = selected_view.get_field_schema()
    missing_fields = []

    gt_field="gt_gaze_dirvec"
    pred_field=f"model_gaze_dirvec_{n_iteration}"
    mae_field=f"MAE_model_{n_iteration}"
    
    if gt_field not in schema:
        missing_fields.append(gt_field)
    if pred_field not in schema:
        missing_fields.append(pred_field)

    if missing_fields:
        print(f"[compute_mae] Skipping MAE computation. Missing fields: {missing_fields}")
        exit()
    
    delete_existing_run = True
    delete_existing_embeddings = True

    compute_mae(selected_view,
                gt_field=gt_field,
                pred_field=pred_field,
                output_field=mae_field)

if __name__ == '__main__':
    main()

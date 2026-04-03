from pathlib import Path
import sys

# HACK to import from higher level folders without package configuration
if not __package__:
    levels_to_project_dir = 1
    current_file_path = Path(__file__).resolve()
    top_package_containing_folder = current_file_path.parents[levels_to_project_dir + 1]
    sys.path.insert(0, str(top_package_containing_folder))
    package_name_parts = current_file_path.parts[-2 - levels_to_project_dir:-1]
    __package__ = '.'.join(package_name_parts)

import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')


from tqdm import tqdm
import yaml
import numpy as np
import os
import random

from . import dataset


import numpy as np
import tensorflow as tf

def _yaml_safe(obj):
    """Convert numpy types/arrays (and nested structures) into YAML-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64, np.float16)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, (np.bool_ ,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    return obj


def update_tfrecord_output_yaml(tfrecord_output_path: str, info: dict, key: str = "zonified_weights_info"):
    """
    Loads tfrecord_creation_output.yaml, stores `info` under `key`, and writes it back.
    """
    with open(tfrecord_output_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    data[key] = _yaml_safe(info)

    with open(tfrecord_output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    print(f"✅ Updated {tfrecord_output_path} with '{key}'")

def compute_zonified_sample_weights_bins(
    y_true,
    n_bins=5,
    q=0.01,
    pitch_index=0,
    yaw_index=1,
    clip_outliers=True,
    max_weight=15.0,    
    smoothing=0.5       
):
    if isinstance(y_true, tf.Tensor):
        y = y_true.numpy()
    else:
        y = np.asarray(y_true)

    pitch = y[:, pitch_index].astype(np.float64, copy=False)
    yaw   = y[:, yaw_index].astype(np.float64, copy=False)

    # 1. Calculate Bins
    pitch_lo, pitch_hi = np.quantile(pitch, [q, 1.0 - q])
    yaw_lo, yaw_hi     = np.quantile(yaw,   [q, 1.0 - q])
    pitch_bins = np.linspace(pitch_lo, pitch_hi, n_bins + 1)
    yaw_bins   = np.linspace(yaw_lo,   yaw_hi,   n_bins + 1)

    # 2. Get Counts and Percentages
    counts, _, _ = np.histogram2d(pitch, yaw, bins=[pitch_bins, yaw_bins])
    total = counts.sum()
    percentages = (counts / total * 100.0) if total > 0 else counts.astype(np.float64)

    # 3. Apply Smoothing and Clipping (Alpha Calculation)
    weights_by_region = np.ones_like(percentages)
    nonzero = percentages > 0
    raw_inv_freq = 100.0 / percentages[nonzero]
    
    # Smoothed and Clipped Alpha
    alpha = np.power(raw_inv_freq, (1.0 - smoothing))
    alpha = np.minimum(alpha, max_weight)
    weights_by_region[nonzero] = alpha

    # --- 4. NEW: NORMALIZATION (Mean = 1.0) ---
    # As per LaTeX: w = alpha / (mean of all alphas)
    mean_alpha = np.mean(weights_by_region)
    weights_by_region = weights_by_region / mean_alpha
    # ------------------------------------------

    # 5. Map back to samples
    p_idx = np.clip(np.digitize(pitch, pitch_bins) - 1, 0, n_bins - 1)
    y_idx = np.clip(np.digitize(yaw, yaw_bins) - 1, 0, n_bins - 1)
    sample_weights = weights_by_region[p_idx, y_idx]

    info = {
        "n_bins": n_bins,
        "smoothing": smoothing,
        "max_weight_before_norm": max_weight,
        "mean_alpha_used_for_norm": float(mean_alpha),
        "pitch_limits": [float(pitch_lo), float(pitch_hi)],
        "yaw_limits": [float(yaw_lo), float(yaw_hi)],
        "weights_by_region": weights_by_region, # Now has a mean of 1.0
        "counts": counts,
        "percentages": percentages,
    }

    return sample_weights.astype(np.float32), info

def generate_zonified_sample_weights(
    tfrecord_output_path="tfrecord_creation_output.yaml",
    general_params_path="params.yaml",
    output_weights_path="zonified_sample_weights.npy",
    batch_size=128,
    q=0.01,
):
    with open(general_params_path) as f:
        params = yaml.safe_load(f)

    with open(tfrecord_output_path) as f:
        params_train = yaml.safe_load(f)

    n_bins = params["train"]["grid_size"]
    print("📦 Loading training dataset...")
    train_dataset = dataset.load_tfrecord_dataset(
        params_train["train_dataset"],
        params["data"]["img_size"],
        params["data"]["margin_size"],
        batch_size=batch_size,
        augment=False,
        shuffle=False,
        repeat=False,
    )
    print("✅ Dataset loaded")

    num_samples = params_train["train_n_samples"]
    num_batches = int(np.ceil(num_samples / batch_size))

    y_true_list = []
    for batch in tqdm(train_dataset, total=num_batches, desc='🔄 Extracting y_true'):
        if len(batch) == 2:
            _, y = batch
        elif len(batch) == 3:
            _, y, _ = batch
        else:
            raise ValueError("Unexpected batch format")
        y_true_list.append(y)

    y_true_train = tf.concat(y_true_list, axis=0)

    # ✅ auto-limits from filtered data + n_bins x n_bins grid
    sample_weights, info = compute_zonified_sample_weights_bins(
        y_true_train,
        n_bins=n_bins,           # Matches your current YAML grid
        q=q,             # Standard 1% outlier trimming
        pitch_index=0,
        yaw_index=1,
        clip_outliers=True, 
        smoothing=0.5,      # Apply Square Root smoothing (highly recommended)
        max_weight=15.0     # Cap the influence of the rarest corners
    )

    np.save(output_weights_path, sample_weights.astype(np.float32))
    print(f"✅ Sample weights saved to {output_weights_path}")
    print("📐 pitch_limits:", info["pitch_limits"])
    print("📐 yaw_limits:", info["yaw_limits"])
    print("📊 counts:\n", info["counts"])
    print("📊 percentages:\n", info["percentages"])
    print("📊 weights_by_region:\n", info["weights_by_region"])

    update_tfrecord_output_yaml(tfrecord_output_path, info, key="zonified_weights_info")

    np.save(output_weights_path, sample_weights.astype(np.float32))

if __name__ == "__main__":
    generate_zonified_sample_weights()

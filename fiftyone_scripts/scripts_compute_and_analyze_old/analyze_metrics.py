import fiftyone as fo
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
import matplotlib.pyplot as plt

# HACK to import from higher level folders without package configuration
if not __package__:
    levels_to_project_dir = 2
    current_file_path = Path(__file__).resolve()
    top_package_containing_folder = current_file_path.parents[levels_to_project_dir + 1]
    sys.path.insert(0, str(top_package_containing_folder))
    package_name_parts = current_file_path.parts[-2 - levels_to_project_dir:-1]
    __package__ = '.'.join(package_name_parts)

from ... import app_config
gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "torch"

dataset_name = str(gaze_estimator_config["dataset_name"])
ds = fo.load_dataset(dataset_name)

# Print all sample fields in the dataset
print("All sample fields in ds:")
print(ds.get_field_schema().keys())

# List of metric fields to extract (add/remove as needed)
metric_fields = [
    # CLIP metrics
    "uniqueness_embeddings_clip_model_combined",
    "uniqueness_embeddings_clip_model",
    "representativeness_embeddings_clip_model_combined",
    "representativeness_embeddings_clip_model",
    "similarity_clip_score_composite",
    "similarity_clip_score_left",
    "similarity_clip_score_right",
    "similarity_clip_score",
    # SigLIP metrics
    "uniqueness_embeddings_siglip_model_combined",
    "uniqueness_embeddings_siglip_model",
    "representativeness_embeddings_siglip_model_combined",
    "representativeness_embeddings_siglip_model",
    "similarity_siglip_score_composite",
    "similarity_siglip_score_left",
    "similarity_siglip_score_right",
    "similarity_siglip_score",
    # Add more fields if needed
]
# Print which metric_fields are present in ds
present_metric_fields = [f for f in metric_fields if f in ds.get_field_schema()]
#print("metric_fields present in ds:")
#print(present_metric_fields)

output_csv = "metrics_export.csv"

z_score_val = 3
# Check if the CSV already exists
if os.path.exists(output_csv):
    print(f"{output_csv} already exists. Skipping export.")

    df = pd.read_csv(output_csv)

    # Z-score outlier threshold calculation for each metric
    print("\nZ-score Outlier Thresholds (|z| > 3):")
    for field in metric_fields:
        if field in df.columns:
            values = df[field].dropna()
            if len(values) == 0:
                print(f"{field}: No data available.")
                continue
            arr = np.array(values.astype(float))
            mean = np.mean(arr)
            std = np.std(arr)
            upper = mean + z_score_val * std
            lower = mean - z_score_val * std
            print(f"{field}: Lower threshold = {lower:.4f}, Upper threshold = {upper:.4f}")
    
else:
    rows = []
    for sample in ds.iter_samples(progress=True):
        row = {"id": sample.id}
        for field in metric_fields:
            value = getattr(sample, field, None)
            # If value is a numpy array, convert to list or string
            if isinstance(value, np.ndarray):
                value = value.tolist()
            row[field] = value
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Metrics saved to {output_csv}")

# Group metrics by model type
clip_fields = [
    "uniqueness_embeddings_clip_model_combined",
    "uniqueness_embeddings_clip_model",
    "representativeness_embeddings_clip_model_combined",
    "representativeness_embeddings_clip_model",
    "similarity_clip_score_composite",
    "similarity_clip_score_left",
    "similarity_clip_score_right",
    "similarity_clip_score",
]
siglip_fields = [
    "uniqueness_embeddings_siglip_model_combined",
    "uniqueness_embeddings_siglip_model",
    "representativeness_embeddings_siglip_model_combined",
    "representativeness_embeddings_siglip_model",
    "similarity_siglip_score_composite",
    "similarity_siglip_score_left",
    "similarity_siglip_score_right",
    "similarity_siglip_score",
]
# Define outlier removal helpers
def zscore_bounds(data, z=3):
    mean = np.mean(data)
    std = np.std(data)
    return mean - z * std, mean + z * std

def quantile_bounds(data, lower_q=0.01, upper_q=0.99):
    return data.quantile(lower_q), data.quantile(upper_q)

quantile = 0.01
# Plot CLIP metrics
plt.figure(figsize=(16, 10))
for i, field in enumerate(clip_fields, 1):
    plt.subplot(2, (len(clip_fields) + 1) // 2, i)
    data = df[field].dropna().astype(float)
    plt.hist(data, bins=30, color='skyblue', edgecolor='black')

    if len(data) > 0:
        # Z-score thresholds
        lower_z, upper_z = zscore_bounds(data, z_score_val)
        plt.axvline(lower_z, color='red', linestyle='--', label="Z-score")
        plt.axvline(upper_z, color='red', linestyle='--')

        # Annotate
        plt.text(lower_z, plt.ylim()[1]*0.5, f'{lower_z:.3f}', color='red', ha='right', fontsize=7, backgroundcolor='white')
        plt.text(upper_z, plt.ylim()[1]*0.5, f'{upper_z:.3f}', color='green', ha='left', fontsize=7, backgroundcolor='white')

        # Quantile thresholds
        lower_q, upper_q = quantile_bounds(data, quantile, 1-quantile)
        plt.axvline(lower_q, color='blue', linestyle=':', label="1% Quant.")
        plt.axvline(upper_q, color='blue', linestyle=':')

        # Annotate
        plt.text(lower_q, plt.ylim()[1]*0.4, f'{lower_q:.3f}', color='blue', ha='right', fontsize=7, backgroundcolor='white')
        plt.text(upper_q, plt.ylim()[1]*0.4, f'{upper_q:.3f}', color='blue', ha='left', fontsize=7, backgroundcolor='white')

    plt.title(field, fontsize=9)
    plt.xlabel("")
    plt.ylabel("Freq")
    plt.legend()

plt.tight_layout()
plt.suptitle("CLIP Metrics Histograms (Z-score + Quantile Bounds)", y=1.02)
plt.show()


# Plot SigLIP metrics
plt.figure(figsize=(16, 10))
for i, field in enumerate(siglip_fields, 1):
    plt.subplot(2, (len(siglip_fields) + 1) // 2, i)
    data = df[field].dropna().astype(float)
    plt.hist(data, bins=30, color='orange', edgecolor='black')

    if len(data) > 0:
        # Z-score thresholds
        lower_z, upper_z = zscore_bounds(data, z_score_val)
        plt.axvline(lower_z, color='red', linestyle='--', label="Z-score")
        plt.axvline(upper_z, color='red', linestyle='--')

        plt.text(lower_z, plt.ylim()[1]*0.5, f'{lower_z:.3f}', color='red', ha='right', fontsize=7, backgroundcolor='white')
        plt.text(upper_z, plt.ylim()[1]*0.5, f'{upper_z:.3f}', color='green', ha='left', fontsize=7, backgroundcolor='white')

        # Quantile thresholds
        lower_q, upper_q = quantile_bounds(data, quantile, 1-quantile)
        plt.axvline(lower_q, color='blue', linestyle=':', label="1% Quant.")
        plt.axvline(upper_q, color='blue', linestyle=':')
        plt.text(lower_q, plt.ylim()[1]*0.4, f'{lower_q:.3f}', color='blue', ha='right', fontsize=7, backgroundcolor='white')
        plt.text(upper_q, plt.ylim()[1]*0.4, f'{upper_q:.3f}', color='blue', ha='left', fontsize=7, backgroundcolor='white')

    plt.title(field, fontsize=9)
    plt.xlabel("")
    plt.ylabel("Freq")
    plt.legend()

plt.tight_layout()
plt.suptitle("SigLIP Metrics Histograms (Z-score + Quantile Bounds)", y=1.02)
plt.show()
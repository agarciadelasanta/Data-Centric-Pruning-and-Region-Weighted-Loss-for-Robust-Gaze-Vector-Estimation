import fiftyone as fo
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
import matplotlib.pyplot as plt

# HACK to import from higher level folders without package configuration
if not __package__:
    levels_to_project_dir = 1
    current_file_path = Path(__file__).resolve()
    top_package_containing_folder = current_file_path.parents[levels_to_project_dir + 1]
    sys.path.insert(0, str(top_package_containing_folder))
    package_name_parts = current_file_path.parts[-2 - levels_to_project_dir:-1]
    __package__ = '.'.join(package_name_parts)

from .. import app_config
gaze_estimator_config = app_config.load_config()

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
    "representativeness_embeddings_clip_model_combined"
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


output_csv = "metrics_export.csv"

# Check if the CSV already exists
if os.path.exists(output_csv):
    print(f"{output_csv} already exists. Skipping export.")

    df = pd.read_csv(output_csv)
    print(f"Metrics loaded from {output_csv}")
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
    #"similarity_clip_score_left",
    #"similarity_clip_score_right",
    "similarity_clip_score",
]
siglip_fields = [
    "uniqueness_embeddings_siglip_model_combined",
    "uniqueness_embeddings_siglip_model",
    "representativeness_embeddings_siglip_model_combined",
    "representativeness_embeddings_siglip_model",
    "similarity_siglip_score_composite",
    #"similarity_siglip_score_left",
    #"similarity_siglip_score_right",
    "similarity_siglip_score",
]

import scipy.stats as st

def check_beta_fit(series, field_name, plot=True):
    data = series.dropna().astype(float)

    # Beta requires values strictly in (0,1)
    data = data[(data > 0) & (data < 1)]

    # Fit alpha, beta parameters
    a, b, loc, scale = st.beta.fit(data, floc=0, fscale=1)

    print(f"\n--- {field_name} ---")
    print(f"Fitted Beta params: alpha={a:.3f}, beta={b:.3f}")

    # Goodness-of-fit: KS test
    ks_stat, pval = st.kstest(data, 'beta', args=(a, b, loc, scale))
    print(f"Kolmogorov-Smirnov test p-value: {pval:.4f}")
    if pval < 0.05:
        print("⚠️ Reject Beta fit at 5% level")
    else:
        print("✅ Cannot reject Beta fit")

    # Plot
    if plot:
        plt.figure()
        plt.hist(data, bins=30, density=True, alpha=0.6, label="Observed")
        x = np.linspace(0, 1, 200)
        plt.plot(x, st.beta.pdf(x, a, b, loc, scale), "r-", lw=2, label="Fitted Beta PDF")
        plt.title(f"Beta fit: {field_name}")
        plt.legend()
        plt.show()

# Example: run for all clip metrics
for field in clip_fields + siglip_fields:
    if field in df.columns:
        check_beta_fit(df[field], field)

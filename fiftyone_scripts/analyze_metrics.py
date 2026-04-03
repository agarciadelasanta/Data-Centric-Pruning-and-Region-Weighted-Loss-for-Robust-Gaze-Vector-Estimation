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
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import stats

# Define outlier removal helpers
def zscore_bounds(data, z=3):
    mean = np.mean(data)
    std = np.std(data)
    return mean - z * std, mean + z * std


def quantile_bounds(data, lower_q=0.01, upper_q=0.99):
    return data.quantile(lower_q), data.quantile(upper_q) , data.quantile(0.5)


def iqr_bounds(data, k=1.5):
    """
    Computes lower and upper bounds for outlier detection using the IQR method.

    Args:
        data (array-like): Numeric values (e.g., MAE per sample)
        k (float): IQR multiplier (default 1.5)

    Returns:
        (lower_bound, upper_bound): Values outside this range are considered outliers
    """
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr
    return lower_bound, upper_bound

def plot_mae_hist_box_shared(df, mae_fields, n_iteration, z_score_val=3, quantile=0.01, k_iqr=1.5):
    """
    Plots histograms and boxplots for each field and its _x, _y variations
    in a 3x2 grid with shared axis limits.
    """
    labels = ["all", "train", "val"]
    # n = len(labels)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True)
    fig.subplots_adjust(hspace=0.4)
    for mae_field in mae_fields:
        for col, label in enumerate(labels):
            if col >= 3:
                continue
            field = f"{mae_field}_{label.lower()}_{n_iteration}"
            if field not in df:
                print(f"Field '{field}' not in dataframe. Skipping.")
                continue
            data = df[field].dropna().astype(float)
            ax_hist = axes[0, col]
            ax_box = axes[1, col]
            ax_hist.hist(data, bins=30, alpha=0.7, edgecolor='black', color='skyblue')
            
            # --- Normality Test ---
            if len(data) > 8:  # Minimum for Shapiro
                if len(data) > 5000:
                    stat, pval = stats.normaltest(data)
                    test_name = "D’Agostino"
                else:
                    stat, pval = stats.shapiro(data)
                    test_name = "Shapiro"
                norm_result = f"{test_name} p={pval:.3e}"
                print(f"{field}: {test_name} statistic={stat:.4f}, p-value={pval:.3e}")
            else:
                norm_result = "Too few samples"
                pval = np.nan

            ax_hist.set_title(f"{label} - Histogram\n{norm_result}")
            ax_hist.set_ylabel("Frequency")
            if len(data):
                ymax = ax_hist.get_ylim()[1]
                lower_z, upper_z = zscore_bounds(data, z=z_score_val)
                ax_hist.axvline(lower_z, color='red', linestyle='--', label=f"Z-score {z_score_val}")
                ax_hist.axvline(upper_z, color='red', linestyle='--')
                ax_hist.text(lower_z, ymax * 0.5, f'{lower_z:.2f}', color='red', ha='right', fontsize=7, backgroundcolor='white')
                ax_hist.text(upper_z, ymax * 0.5, f'{upper_z:.2f}', color='red', ha='left', fontsize=7, backgroundcolor='white')
                lower_q, upper_q, median_q = quantile_bounds(data, quantile, 1 - quantile)
                ax_hist.axvline(lower_q, color='blue', linestyle=':', label=f"{int(quantile*100)}% Quant.")
                ax_hist.axvline(upper_q, color='blue', linestyle=':')
                ax_hist.axvline(median_q, color='blue', linestyle=':')
                ax_hist.text(lower_q, ymax * 0.4, f'{lower_q:.2f}', color='blue', ha='right', fontsize=7, backgroundcolor='white')
                ax_hist.text(upper_q, ymax * 0.4, f'{upper_q:.2f}', color='blue', ha='left', fontsize=7, backgroundcolor='white')
                ax_hist.text(median_q, ymax * 0.4, f'{median_q:.2f}', color='blue', ha='left', fontsize=7, backgroundcolor='white')
                lower_iq, upper_iq = iqr_bounds(data, k=k_iqr)
                ax_hist.axvline(lower_iq, color='orange', linestyle='-.', label=f"IQR (k={k_iqr})")
                ax_hist.axvline(upper_iq, color='orange', linestyle='-.')
                ax_hist.text(lower_iq, ymax * 0.3, f'{lower_iq:.2f}', color='orange', ha='right', fontsize=7, backgroundcolor='white')
                ax_hist.text(upper_iq, ymax * 0.3, f'{upper_iq:.2f}', color='orange', ha='left', fontsize=7, backgroundcolor='white')
            ax_hist.legend(fontsize=7)
            ax_box.boxplot(data, vert=False, patch_artist=True,
                        boxprops=dict(facecolor='lightgreen', color='black'),
                        medianprops=dict(color='red'))
            data = np.array(data)
            q1 = np.percentile(data, 25)
            q3 = np.percentile(data, 75)
            median = np.median(data)
            min_val = np.min(data)
            max_val = np.max(data)
            y_pos = 1
            ax_box.text(min_val, y_pos + 0.1, f"Min: {min_val:.2f}", ha='center', fontsize=7, backgroundcolor='white')
            ax_box.text(q1,     y_pos + 0.2, f"Q1: {q1:.2f}",     ha='center', fontsize=7, backgroundcolor='white')
            ax_box.text(median, y_pos + 0.3, f"Med: {median:.2f}", ha='center', fontsize=7, backgroundcolor='white')
            ax_box.text(q3,     y_pos + 0.2, f"Q3: {q3:.2f}",     ha='center', fontsize=7, backgroundcolor='white')
            ax_box.text(max_val, y_pos + 0.1, f"Max: {max_val:.2f}", ha='center', fontsize=7, backgroundcolor='white')
            ax_box.set_title(f"{label} - Boxplot")
            ax_box.set_xlabel("MAE (degrees)")
        fig.suptitle(f"MAE Metrics: {mae_field}", fontsize=16)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
        plt.savefig(f"plots_metrics/mae_{mae_field}_hist_box_shared_{n_iteration}.png")


def main():
    Path("plots_metrics").mkdir(parents=True, exist_ok=True)
    
    # Argument parsing for flexibility
    model_type = "siglip"
    custom_model = "custom_model_embedding"
    n_iteration = int(gaze_estimator_config["n_iteration"])

    dataset_name = str(gaze_estimator_config["dataset_name"])
    ds = fo.load_dataset(dataset_name)

    selected_view = ds.match_tags("eye_selection")
    #selected_view = selected_view.match_tags(f"train_{n_iteration}")

    selected_view = selected_view
    print(f"✅ Loaded all {selected_view.count()} samples")

    # Print all sample fields in the dataset
    print("All sample fields in ds:")
    print(selected_view.get_field_schema().keys())


    # Dynamically construct metric fields based on model_type and n_iteration
    metric_fields = [
        f"uniqueness_{custom_model}_32_eye_selection_{n_iteration}",
        f"uniqueness_{custom_model}_524_eye_selection_{n_iteration}",
        f"uniqueness_embeddings_{model_type}_model_{n_iteration}",
        f"representativeness_{custom_model}_32_eye_selection_{n_iteration}",
        f"representativeness_{custom_model}_524_eye_selection_{n_iteration}",
        f"representativeness_embeddings_{model_type}_model_{n_iteration}",
        f"similarity_{model_type}_score_{n_iteration}_right",
        f"similarity_{model_type}_score_{n_iteration}",
    ]

    mae_base_fields = [
        f"MAE_model_{n_iteration}",
        f"MAE_model_{n_iteration}_x",
        f"MAE_model_{n_iteration}_y",
    ]



    output_csv = f"metrics_export_{model_type}_{n_iteration}.csv"

    # Print which metric_fields are present in ds
    present_metric_fields = [f for f in metric_fields if f in selected_view.get_field_schema()]

    # Check if the CSV already exists
    if os.path.exists(output_csv):
        print(f"{output_csv} already exists. Skipping export.")
        df = pd.read_csv(output_csv)
        print(f"Loaded existing metrics from {output_csv}")
        print(f"Columns in the loaded CSV: {df.columns.tolist()}")
    else:
        rows = []
        for sample in selected_view.iter_samples(progress=True):
            row = {"id": sample.id}
            for field in metric_fields:
                value = getattr(sample, field, None)
                if isinstance(value, np.ndarray):
                    value = value.tolist()
                row[field] = value
            tags = sample.tags
            for field in mae_base_fields:
                val = getattr(sample, field, None)
                row[f"{field}_all_{n_iteration}"] = val
                if isinstance(tags, list):
                    if f"train_{n_iteration}" in tags:
                        row[f"{field}_train_{n_iteration}"] = val
                    if f"val_{n_iteration}" in tags:
                        row[f"{field}_val_{n_iteration}"] = val
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(output_csv, index=False)
        print(f"Metrics saved to {output_csv}")


    # Group metrics by model type
    fields_to_plot = metric_fields
    mae_fields = [mae_base_fields[0]]

    quantile = 0.01
    k_iqr = 1.5
    z_score_val = 3

    # Plot metrics
    plt.figure(figsize=(16, 10))
    for i, field in enumerate(fields_to_plot, 1):
        plt.subplot(2, (len(fields_to_plot) + 1) // 2, i)
        data = df[field].dropna().astype(float)
        color = 'skyblue' if model_type == 'clip' else 'orange'
        plt.hist(data, bins=30, color=color, edgecolor='black')

        if len(data) > 0:
            lower_z, upper_z = zscore_bounds(data, z_score_val)
            plt.axvline(lower_z, color='red', linestyle='--', label="Z-score")
            plt.axvline(upper_z, color='red', linestyle='--')
            plt.text(lower_z, plt.ylim()[1]*0.5, f'{lower_z:.3f}', color='red', ha='right', fontsize=7, backgroundcolor='white')
            plt.text(upper_z, plt.ylim()[1]*0.5, f'{upper_z:.3f}', color='green', ha='left', fontsize=7, backgroundcolor='white')

            lower_q, upper_q, median_q = quantile_bounds(data, quantile, 1-quantile)
            plt.axvline(lower_q, color='blue', linestyle=':', label="1% Quant.")
            plt.axvline(upper_q, color='blue', linestyle=':')
            plt.axvline(median_q, color='blue', linestyle=':')
            plt.text(lower_q, plt.ylim()[1]*0.4, f'{lower_q:.3f}', color='blue', ha='right', fontsize=7, backgroundcolor='white')
            plt.text(upper_q, plt.ylim()[1]*0.4, f'{upper_q:.3f}', color='blue', ha='left', fontsize=7, backgroundcolor='white')
            plt.text(median_q, plt.ylim()[1]*0.4, f'{median_q:.3f}', color='blue', ha='left', fontsize=7, backgroundcolor='white')

            lower_iq, upper_iq = iqr_bounds(data, k=k_iqr)
            plt.axvline(lower_iq, color='orange', linestyle='-.', label=f"IQR_{k_iqr}")
            plt.axvline(upper_iq, color='orange', linestyle='-.')
            plt.text(lower_iq, plt.ylim()[1]*0.3, f'{lower_iq:.3f}', color='orange', ha='right', fontsize=7, backgroundcolor='white')
            plt.text(upper_iq, plt.ylim()[1]*0.3, f'{upper_iq:.3f}', color='orange', ha='left', fontsize=7, backgroundcolor='white')

        plt.title(field, fontsize=9)
        plt.xlabel("")
        plt.ylabel("Freq")
        plt.legend()

    plt.tight_layout()
    plt.suptitle(f"{model_type.upper()} Metrics Histograms (Z-score + Quantile Bounds + IQR)", y=1.02)
    plt.show()
    plt.savefig(f"plots_metrics/{model_type}_metrics_histograms_{n_iteration}.png")

    mae_fields = [mae_base_fields[0]]
    plot_mae_hist_box_shared(df, mae_fields, n_iteration, z_score_val, quantile, k_iqr)

    mae_fields = [mae_base_fields[1]]
    plot_mae_hist_box_shared(df, mae_fields, n_iteration, z_score_val, quantile, k_iqr)

    mae_fields = [mae_base_fields[2]]
    plot_mae_hist_box_shared(df, mae_fields, n_iteration, z_score_val, quantile, k_iqr)

if __name__ == '__main__':
    main()
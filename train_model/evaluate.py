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


import tensorflow as tf
from PIL import Image
import yaml

# tf.config.run_functions_eagerly(False)
import scipy.ndimage
import os
import pandas as pd
import tqdm
import numpy as np
import matplotlib.pyplot as plt
import cv2
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import zscore
import gc
from matplotlib.colors import LinearSegmentedColormap
import numpy.ma as ma
from matplotlib.patches import Patch

from .utils import calc_vec_and_xy_angles_error

def get_error_caracteristics(abs_vec_rot_errors):
    mean_vec_rot_error = round(abs_vec_rot_errors.mean(), 2)
    std_vec_rot_error = round(np.std(abs_vec_rot_errors), 2)
    median_vec_rot_error = round(np.median(abs_vec_rot_errors), 2)

    return mean_vec_rot_error, std_vec_rot_error, median_vec_rot_error

def plot_eye_gaze_binocular(l_eye_img, r_eye_img, head_rot, y_gt, y_pred):
    # l_eye_img = np.array(x1 * 255, "uint8")
    # r_eye_img = np.array(x2 * 255, "uint8")
    # head_rot = x3

    combo_image = cv2.hconcat([r_eye_img, l_eye_img])

    vector_length = 100
    vector_pt1 = (
        int(combo_image.shape[1] / 2 + 0.5),
        int(combo_image.shape[0] / 2 + 0.5),
    )
    vector_pt2_head_rot = (
        int(vector_pt1[0] + head_rot[0] * vector_length + 0.5),
        int(vector_pt1[1] + head_rot[1] * vector_length + 0.5),
    )
    cv2.line(combo_image, vector_pt1, vector_pt2_head_rot, (0, 0, 255), 2)
    vector_pt2_gt_eye_gaze = (
        int(vector_pt1[0] + y_gt[0] * vector_length + 0.5),
        int(vector_pt1[1] + y_gt[1] * vector_length + 0.5),
    )
    cv2.arrowedLine(combo_image, vector_pt1, vector_pt2_gt_eye_gaze, (255, 0, 0), 4)
    vector_pt2_pred_eye_gaze = (
        int(vector_pt1[0] + y_pred[0] * vector_length + 0.5),
        int(vector_pt1[1] + y_pred[1] * vector_length + 0.5),
    )
    cv2.arrowedLine(
        combo_image, vector_pt1, vector_pt2_pred_eye_gaze, (0, 255, 0), 4
    )

    return combo_image
    
def plot_regional_mae_analysis(raw_data_df, tfrecord_output_path, split, live):
    """
    Calculates MAE for each 2D bin defined in the YAML and logs them to 
    metrics.json (via live.summary) and creates a visual heatmap.
    """
    try:
        with open(tfrecord_output_path, 'r', encoding="utf-8") as f:
            full_info = yaml.safe_load(f) or {}
            info = full_info.get("zonified_weights_info", {})
    except Exception as e:
        print(f"⚠️ Could not load YAML for regional analysis: {e}")
        return

    if not info:
        print("⚠️ No 'zonified_weights_info' found in YAML. Skipping regional evaluation.")
        return

    n_bins = info["n_bins"]
    
    # The YAML only stores [min, max], so we must generate the intermediate bin edges
    p_min, p_max = info["pitch_limits"]
    y_min, y_max = info["yaw_limits"]
    
    p_bins = np.linspace(p_min, p_max, n_bins + 1)
    y_bins = np.linspace(y_min, y_max, n_bins + 1)

    # Map evaluation samples to the training grid bins
    # Uses the gt_gaze_x/y columns created in evaluate_binocular_extra_info
    p_idx = np.clip(np.digitize(raw_data_df["gt_gaze_x"], p_bins) - 1, 0, n_bins - 1)
    y_idx = np.clip(np.digitize(raw_data_df["gt_gaze_y"], y_bins) - 1, 0, n_bins - 1)

    mae_grid = np.zeros((n_bins, n_bins))
    
    # Iterate through the grid to calculate local MAE
    for p in range(n_bins):
        for y in range(n_bins):
            mask = (p_idx == p) & (y_idx == y)
            zone_key = f"mae_zone_p{p}_y{y}"
            
            if mask.any():
                mae = raw_data_df.loc[mask, "gt_pred_error"].mean()
                mae_grid[p, y] = mae
                # Write to summary (this ends up in metrics.json)
                if zone_key not in live.summary:
                    live.summary[zone_key] = {}
                live.summary[zone_key][split] = float(round(mae, 4))
            else:
                mae_grid[p, y] = np.nan
                if zone_key not in live.summary:
                    live.summary[zone_key] = {}
                live.summary[zone_key][split] = None

    # --- Visual Representation ---
    fig, ax = plt.subplots(figsize=(10, 8))
    # Note: we transpose or use origin='lower' to match spatial intuition (Pitch=Y, Yaw=X)
    sns.heatmap(mae_grid, annot=True, fmt=".3f", cmap="YlOrRd", 
                xticklabels=np.round(y_bins[:-1], 2), 
                yticklabels=np.round(p_bins[:-1], 2), ax=ax)
    
    ax.set_title(f"Spatial MAE Distribution: {split} (Degrees)")
    ax.set_xlabel("Yaw (Horizontal)")
    ax.set_ylabel("Pitch (Vertical)")
    
    img = save_fig(fig)
    plot_name = f"regional_mae_heatmap-{split}.png"
    live.log_image(split + os.sep + plot_name, img)

    #live.log_image(f"{split}/regional_mae_heatmap.png", img)
    print(f"📊 Regional MAE heatmap saved for {split}")
    
def evaluate_binocular_extra_info(model, dataset: tf.data.TFRecordDataset, split, n_samples, create_img, batch_size, live):
    """
    Dump all evaluation metrics and plots for given datasets.

    Args:
        model (BinocularGazeModel): Trained model.
        dataset (tf.data.TFRecordDataset): Input dataset.
        split (str): Dataset name.
        n_samples (int): Number of data samples.
        live (dvclive.Live): Dvclive instance.
    """
    print(f'Evaluation of {model.name} over {split}.')

    # Initialize lists for storing metrics
    pred_rot_errors = []
    hpe_values = []
    gt_values = []
    gt_gaze_values = []
    pred_gaze_values = []
    gt_intersection_values = []
    x_rot_values = []
    y_rot_values = []
    vec_rot_values = []
    left_eye_center_values = []
    right_eye_center_values = []
    eye_3d_center_values = []

    id_user_values = []
    id_calibration_values = []
    id_cluster_values = []
    img_name_values = []

    # Prepare the dataset with batching and take the required number of samples
    batched_dataset = dataset.take(n_samples).batch(batch_size)
    
    for idx, sample in tqdm.tqdm(enumerate(dataset.take(n_samples))):
        (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), y = sample
        head_rot = x3[0].numpy()
        left_eye_center = x4[0].numpy()
        right_eye_center = x5[0].numpy()
        eye_3d_center = x6[0].numpy()
        id_user = x7[0].numpy()
        id_calibration = x8[0].numpy()
        id_cluster = x9[0].numpy()
        img_name = x10[0].numpy()

        gt_gaze = y[0].numpy()
        pred_gaze = model.predict((x1, x2, x3, x4, x5, x6))[0]
        
        # # We only plot the first 50 images
        l_eye_img = np.array(x1[0].numpy() * 255, "uint8")
        r_eye_img = np.array(x2[0].numpy() * 255, "uint8")

        binocular_image = plot_eye_gaze_binocular(l_eye_img, r_eye_img, head_rot, gt_gaze, pred_gaze)
        live.log_image(split + "/samples/" + str(idx) + ".jpg", binocular_image)

        del pred_gaze, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, y
        gc.collect()

        if idx > 10:
            break

    # tf.keras.backend.clear_session()
    
    for batch in tqdm.tqdm(batched_dataset):
        # Unpack the batch
        (x1_batch, x2_batch, x3_batch, x4_batch, x5_batch, x6_batch, x7_batch, x8_batch, x9_batch, x10_batch), y_batch = batch
        
        x1_batch = tf.reshape(x1_batch, [-1, 224, 224, 3])  # Now (1024, 224, 224, 3)
        x2_batch = tf.reshape(x2_batch, [-1, 224, 224, 3])  # Now (1024, 224, 224, 3)
        x3_batch = tf.reshape(x3_batch, [-1, 3])            # Now (1024, 3)
        x4_batch = tf.reshape(x4_batch, [-1, 3])            # Now (1024, 3)
        x5_batch = tf.reshape(x5_batch, [-1, 3])            # Now (1024, 3)
        x6_batch = tf.reshape(x6_batch, [-1, 3])            # Now (1024, 3)

        x7_batch = tf.reshape(x7_batch, [-1, 1])            # Now (1024, 1)
        x8_batch = tf.reshape(x8_batch, [-1, 1])            # Now (1024, 1)
        x9_batch = tf.reshape(x9_batch, [-1, 1])            # Now (1024, 1)
        x10_batch = tf.reshape(x10_batch, [-1, 1])          # Now (1024,1)

        # Perform batched prediction
        pred_gazes = model.predict((x1_batch, x2_batch, x3_batch, x4_batch, x5_batch, x6_batch))

        # Loop through each sample in the batch
        for i in range(pred_gazes.shape[0]):
            pred_gaze = pred_gazes[i]
            gt_gaze = y_batch[i][0].numpy()
            
            vec_rot, x_abs_rot, y_abs_rot, x_rot, y_rot = calc_vec_and_xy_angles_error(gt_gaze, pred_gaze, error_per_component=True, abs=False)
            if i==0:
                print(
                    f"gt_gaze: {gt_gaze}, pred_gaze: {pred_gaze}, vec_rot: {vec_rot:.2f}, x_rot: {x_abs_rot:.2f}, y_rot: {y_abs_rot:.2f}"
                )
            
            # Append metrics for the current sample
            pred_rot_errors.append([vec_rot, x_abs_rot, y_abs_rot])
            head_rot = x3_batch[i].numpy()
            left_eye_center = x4_batch[i].numpy()
            right_eye_center = x5_batch[i].numpy()
            eye_3d_center = x6_batch[i].numpy()

            id_user = x7_batch[i].numpy()
            id_calibration = x8_batch[i].numpy()
            id_cluster = x9_batch[i].numpy()
            img_name = x10_batch[i].numpy()

            x_rot_values.append(x_rot)
            y_rot_values.append(y_rot)
            vec_rot_values.append(vec_rot)
            hpe_values.append(head_rot)
            left_eye_center_values.append(left_eye_center)
            right_eye_center_values.append(right_eye_center)
            eye_3d_center_values.append(eye_3d_center)
            
            id_user_values.append(id_user[0].decode('utf-8'))
            id_calibration_values.append(id_calibration[0].decode('utf-8'))
            id_cluster_values.append(id_cluster[0])
            img_name_values.append(img_name[0].decode('utf-8'))

            pred_gaze_values.append(pred_gaze)
            gt_gaze_values.append(gt_gaze)
            gt_intersection_values.append(intersect_gaze(gt_gaze))

        del pred_gazes, x1_batch, x2_batch, x3_batch, x4_batch, x5_batch, x6_batch, x7_batch, x8_batch, x9_batch, x10_batch, y_batch
        gc.collect()

    hpe_values = np.array(hpe_values)
    eye_3d_center_values = np.array(eye_3d_center_values)
    left_eye_center_values = np.array(left_eye_center_values)
    right_eye_center_values = np.array(right_eye_center_values)

    # # Are they strings?
    # print(type(img_name_values[0]), "example:", img_name_values[0])

    # # Find offending names
    # bad = [n for n in img_name_values
    #     if "_img-" not in n or "." not in n.split("_img-")[-1]]
    # print("Bad img_name patterns (showing up to 20):", bad[:20])

    def parse_session_and_img(name: str):
        """
        Accepts:
        - '<session>_img-<id>.<ext>'
        - '<session>_<id>.<ext>'
        - also handles full paths
        Returns (session, img_id) or (None, None) if it can't parse.
        """
        base = os.path.basename(name)
        stem, _ = os.path.splitext(base)

        if "_img-" in stem:                      # old pattern
            session, img_id = stem.split("_img-", 1)
            return session, img_id

        if "_" in stem:                          # new pattern you have
            session, img_id = stem.rsplit("_", 1)
            # guard against empty pieces
            if session and img_id:
                return session, img_id

        return None, None

    id_session_values = []
    id_img_values = []
    bad_names = []

    for name in img_name_values:
        session, img_id = parse_session_and_img(name)
        if session is None:
            bad_names.append(name)
            # keep alignment with other arrays; choose sentinels
            id_session_values.append("")
            id_img_values.append("")
        else:
            id_session_values.append(session)
            id_img_values.append(img_id)

    if bad_names:
        print("Warning: could not parse some img_name values (showing up to 20):", bad_names[:20])

    data = {
        "gt_pred_error": np.array(vec_rot_values),
        "gt_pred_error_x": np.array(x_rot_values),
        "gt_pred_error_y": np.array(y_rot_values),

        "hpe_t_x": eye_3d_center_values[:,0],
        "hpe_t_y": eye_3d_center_values[:,1],
        "hpe_t_z": eye_3d_center_values[:,2],
        "hpe_r_x": hpe_values[:,0],
        "hpe_r_y": hpe_values[:,1],
        "hpe_r_z": hpe_values[:,2],

        "left_eye_center_x": left_eye_center_values[:,0],
        "left_eye_center_y": left_eye_center_values[:,1],
        "left_eye_center_z": left_eye_center_values[:,2],

        "right_eye_center_x": right_eye_center_values[:,0],
        "right_eye_center_y": right_eye_center_values[:,1],
        "right_eye_center_z": right_eye_center_values[:,2],

        "id_user": id_user_values,
        "id_calibration": id_calibration_values,
        "id_cluster": id_cluster_values,
        "prediction_gaze_vector": pred_gaze_values,
        "gt_gaze": gt_gaze_values,
        "img_name": img_name_values,
        "id_session": id_session_values,
        "id_img": id_img_values,
        # "img_name": img_name_values,
        # "id_session": [name.split("_img-")[0] for name in img_name_values],  
        # "id_img": [name.split("img-")[1].split(".")[0] for name in img_name_values]
    }
    
    data_df = pd.DataFrame(data)
    data_df["gt_pred_abs_error_x"] = data_df["gt_pred_error_x"].abs()
    data_df["gt_pred_abs_error_y"] = data_df["gt_pred_error_y"].abs()
    data_df[["gt_gaze_x", "gt_gaze_y", "gt_gaze_z"]] = data_df["gt_gaze"].apply(pd.Series)
    data_df[["prediction_gaze_vector_x", "prediction_gaze_vector_y", "prediction_gaze_vector_z"]] = data_df["prediction_gaze_vector"].apply(pd.Series)

    raw_data_df = data_df[["id_img", "id_user","id_calibration" , "id_session" ,"img_name" ,"id_cluster",
                            "hpe_t_x", "hpe_t_y", "hpe_t_z", 
                            "hpe_r_x", "hpe_r_y", "hpe_r_z",
                            "left_eye_center_x", "left_eye_center_y", "left_eye_center_z", 
                            "right_eye_center_x", "right_eye_center_y", "right_eye_center_z",
                            "gt_gaze", "gt_gaze_x", "gt_gaze_y", "gt_gaze_z", 
                            "prediction_gaze_vector", "prediction_gaze_vector_x", "prediction_gaze_vector_y", "prediction_gaze_vector_z",
                            "gt_pred_error", "gt_pred_abs_error_x", "gt_pred_error_x", "gt_pred_abs_error_y", "gt_pred_error_y"]]#"gt_calibrated_error_x", "gt_calibrated_error_y"

    raw_data_df.loc[:, 'model'] = model.name
    raw_data_df.loc[:, 'split'] = split

    #save pandas
    file_saving = f"dvceval/plots/images/{split}/result_table{split}.csv"
    raw_data_df.to_csv(file_saving, index=False, sep = ';')
    father_file_saving = "dvceval/result_table.csv"

    # Check if the file exists
    file_exists = os.path.isfile(father_file_saving)

    # Append to CSV, write header only if file does not exist
    raw_data_df.to_csv(father_file_saving, mode='a', index=False, sep = ';', header=not file_exists)
    
    raw_data_df = raw_data_df.drop(['id_img', 'id_user', 'id_calibration', 'id_session', 'img_name', 'id_cluster', "split", 'prediction_gaze_vector', 'gt_gaze', "gt_gaze_z"], axis=1)
    
    # filter outliers
    data_df = clean_data_df(raw_data_df, ["gt_pred_abs_error_y", "gt_pred_abs_error_x", "gt_pred_error"], ["hpe_t_x", "hpe_t_y", "hpe_t_z", "hpe_r_x", "hpe_r_y", "hpe_r_z"], percentile=0.98)

    pred_rot_errors = np.array(pred_rot_errors)
    
    abs_vec_rot_errors = pred_rot_errors[:, 0]
    mean_vec_rot_error, std_vec_rot_error, median_vec_rot_error = get_error_caracteristics(pred_rot_errors[:, 0])
    mean_vec_rot_error_x, std_vec_rot_error_x, median_vec_rot_error_x = get_error_caracteristics(pred_rot_errors[:, 1])
    mean_vec_rot_error_y, std_vec_rot_error_y, median_vec_rot_error_y = get_error_caracteristics(pred_rot_errors[:, 2])

    print(
        "mean_vec_rot_error: {:.2f} std_vec_rot_error: {:.2f}, median_vec_rot_error: {:.2f}".format(
            mean_vec_rot_error, std_vec_rot_error, median_vec_rot_error
        )
    )

    if not live.summary:
        live.summary = {
            "mean_vec_rot_error": {},
            "std_vec_rot_error": {},
            "median_vec_rot_error": {},
            "mean_vec_rot_error_x": {},
            "std_vec_rot_error_x": {},
            "median_vec_rot_error_x": {},
            "mean_vec_rot_error_y": {},
            "std_vec_rot_error_y": {},
            "median_vec_rot_error_y": {},
        }
        
    live.summary["mean_vec_rot_error"][split] = mean_vec_rot_error
    live.summary["std_vec_rot_error"][split] = std_vec_rot_error
    live.summary["median_vec_rot_error"][split] = median_vec_rot_error
    live.summary["mean_vec_rot_error_x"][split] = mean_vec_rot_error_x
    live.summary["std_vec_rot_error_x"][split] = std_vec_rot_error_x
    live.summary["median_vec_rot_error_x"][split] = median_vec_rot_error_x
    live.summary["mean_vec_rot_error_y"][split] = mean_vec_rot_error_y
    live.summary["std_vec_rot_error_y"][split] = std_vec_rot_error_y
    live.summary["median_vec_rot_error_y"][split] = median_vec_rot_error_y

    if create_img:
        plot_regional_mae_analysis(raw_data_df, "tfrecord_creation_output.yaml", split, live)
        plot_name = f"correlation_matrix-{split}.png"
        correlation_matrix = plot_correlation_matrix(data_df)
        live.log_image(split + os.sep + plot_name, correlation_matrix)
        
        dist_hpe_t_x, y_tag = plot_error_distribution_over_var_fast(data_df, var_name="hpe_t_x", abs=False, calibration=False)
        for item1, item2 in zip(dist_hpe_t_x, y_tag):
            plot_name = f"dist_hpe_t_x-{split}-{item2}.png"
            live.log_image(split + os.sep + plot_name, item1)

        dist_hpe_t_y, y_tag = plot_error_distribution_over_var_fast(data_df, var_name="hpe_t_y", abs=False, calibration=False, x_axis=[-8, 8])
        for item1, item2 in zip(dist_hpe_t_y, y_tag):
            plot_name = f"dist_hpe_t_y-{split}-{item2}.png"
            live.log_image(split + os.sep + plot_name, item1)

        dist_hpe_t_z, y_tag = plot_error_distribution_over_var_fast(data_df, var_name="hpe_t_z", abs=False, calibration=False)
        for item1, item2 in zip(dist_hpe_t_z, y_tag):
            plot_name = f"dist_hpe_t_z-{split}-{item2}.png"
            live.log_image(split + os.sep + plot_name, item1)

        dist_hpe_r_x, y_tag = plot_error_distribution_over_var_fast(data_df, var_name="hpe_r_x", abs=False, calibration=False, x_axis=[-0.25, 0.25])
        for item1, item2 in zip(dist_hpe_r_x, y_tag):
            plot_name = f"dist_hpe_r_x-{split}-{item2}.png"
            live.log_image(split + os.sep + plot_name, item1)

        dist_hpe_r_y, y_tag = plot_error_distribution_over_var_fast(data_df, var_name="hpe_r_y", abs=False, calibration=False, x_axis=[-0.25, 0.25])
        for item1, item2 in zip(dist_hpe_r_y, y_tag):
            plot_name = f"dist_hpe_r_y-{split}-{item2}.png"
            live.log_image(split + os.sep + plot_name, item1)

        dist_hpe_r_z, y_tag = plot_error_distribution_over_var_fast(data_df, var_name="hpe_r_z", abs=False, calibration=False, x_axis=[-0.25, 0.25])
        for item1, item2 in zip(dist_hpe_r_z, y_tag):
            plot_name = f"dist_hpe_r_z-{split}-{item2}.png"
            live.log_image(split + os.sep + plot_name, item1)

        #Violin plots
        plot_name = f"mean_vec_x_y_rot_error_violin_plot-{split}.png"
        img_violin_plot = plot_violin_plot_histogram(pred_rot_errors, split)
        live.log_image(split + os.sep + plot_name, img_violin_plot)
        hpe_values = np.array(hpe_values)
        gt_values = np.array(gt_values)
        gt_intersection_values = np.array(gt_intersection_values)

        threshold_value = np.percentile(abs_vec_rot_errors, 98)
        abs_vec_rot_clipped_errors = abs_vec_rot_errors.copy()
        abs_vec_rot_clipped_errors[abs_vec_rot_clipped_errors > threshold_value] = threshold_value
        img_hpe_freq_x_y, img_hpe_error_x_y, img_hpe_freq_x_z, img_hpe_error_x_z = plot_distribution_histogram_hpe("hpe", hpe_values, abs_vec_rot_clipped_errors, x_axis_lim=[-0.3, 0.3], y_axis_lim=[-0.3, 0.3], z_axis_lim=[-0.3, 0.3])
        plot_name = f"hpe_x_y_freq_heat_map-{split}.png"
        live.log_image(split + os.sep + plot_name, img_hpe_freq_x_y)
        plot_name = f"hpe_x_y_error_heat_map-{split}.png"
        live.log_image(split + os.sep + plot_name, img_hpe_error_x_y)
        plot_name = f"hpe_x_z_freq_heat_map-{split}.png"
        live.log_image(split + os.sep + plot_name, img_hpe_freq_x_z)
        plot_name = f"hpe_x_z_error_heat_map-{split}.png"
        live.log_image(split + os.sep + plot_name, img_hpe_error_x_z)

        plot_name = f"correlation_matrix-{split}.png"
        correlation_matrix = plot_correlation_matrix(data_df)
        live.log_image(split + os.sep + plot_name, correlation_matrix)


        img_gaze_hist_x_y, img_gaze_error_x_y = plot_distribution_histogram_look_at_point("gazePoG", gt_intersection_values, abs_vec_rot_clipped_errors)
        plot_name = f"look_at_point_x_y_freq_heat_map-{split}.png"
        live.log_image(split + os.sep + plot_name, img_gaze_hist_x_y)
        plot_name = f"look_at_point_x_y_error_heat_map-{split}.png"
        live.log_image(split + os.sep + plot_name, img_gaze_error_x_y)

        img_qq_plot = plot_qq_plot(abs_vec_rot_errors)
        plot_name = f"gaze_qq_plot-{split}.png"
        live.log_image(split + os.sep + plot_name, img_qq_plot)
        
    metrics = {
        "mean_vec_rot_error": mean_vec_rot_error,
        "std_vec_rot_error": std_vec_rot_error,
        "median_vec_rot_error": median_vec_rot_error,
        "mean_vec_rot_error_x": mean_vec_rot_error_x,
        "std_vec_rot_error_x": std_vec_rot_error_x,
        "median_vec_rot_error_x": median_vec_rot_error_x,
        "mean_vec_rot_error_y": mean_vec_rot_error_y,
        "std_vec_rot_error_y": std_vec_rot_error_y,
        "median_vec_rot_error_y": median_vec_rot_error_y,
    }
    
    return metrics
        
    #live.log_file(split + os.sep + plot_name, img_qq_plot)

    print("Done.")

def clean_data_df(data_df, error_feature_list, positioning_feature_list, percentile=98):
    for feature in error_feature_list:
        # Calculate the error_feature_list at the given percentile
        threshold_value = data_df[feature].quantile(percentile)

        # Filter out rows where the column's value is above the threshold
        data_df = data_df[data_df[feature] <= threshold_value]

    for feature in positioning_feature_list:
        threshold_value = data_df[feature].quantile(0.99)
        data_df = data_df[data_df[feature] <= threshold_value]

        threshold_value = data_df[feature].quantile(0.01)
        data_df = data_df[data_df[feature] > threshold_value]

    return data_df

              
def intersect_gaze(gaze, P0 = np.array([0.0, 0.0, 40.0])):
    V0 = np.array([0,0,0])
    n = np.array([0,0,1])

    gaze = gaze.flatten()
    s1 = n.dot(V0-P0) / n.dot(gaze)
    Ps1 = P0 + s1*gaze
    
    return Ps1*np.array([1,-1,1])

def plot_qq_plot(gaze_error):
    # Create a custom subplot for the Q-Q plot
    fig, ax = plt.subplots()

    # Plot the Q-Q plot on the custom axis
    sm.qqplot(gaze_error, line="s", ax=ax)
    
    # Set plot labels and title
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.set_title("Quantile-Quantile Plot og gaze error")

    img = save_fig(fig)

    return img

def plot_freq_heatmap(title, x_axis, y_axis, x, y, x_axis_lim=[], y_axis_lim=[]):
    # Create a figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Generate the data to be plotted (absolute values if needed)
    x_data = x
    y_data = y
    
    # Distribution plot
    sns.kdeplot(x=x_data, y=y_data, fill=True, cmap="Blues", thresh=0, levels=30, ax=axes[0])
    axes[0].set_title("Distribution of PoG " + title)
    axes[0].set_xlabel(x_axis)
    axes[0].set_ylabel(y_axis)
    axes[0].grid()
    if x_axis_lim:
        axes[0].set_xlim(x_axis_lim)
    if y_axis_lim:
        axes[0].set_ylim(y_axis_lim)

    sns.histplot(x=x_data, y=y_data, bins=30, pthresh=0.1, cmap="Blues", fill=True, ax=axes[1])
    axes[1].set_title(f"3D Histplot Plot of {title}")
    axes[1].set_xlabel(x_axis)
    axes[1].set_ylabel(y_axis)
    axes[1].grid()
    if x_axis_lim:
        axes[1].set_xlim(x_axis_lim)
    if y_axis_lim:
        axes[1].set_ylim(y_axis_lim)

    sns.scatterplot(x=x_data, y=y_data, ax=axes[2], alpha=0.6)
    axes[2].set_title(f"Error {title}")
    axes[2].set_xlabel(x_axis)
    axes[2].set_ylabel(y_axis)
    axes[2].grid()
    if x_axis_lim:
        axes[2].set_xlim(x_axis_lim)
    if y_axis_lim:
        axes[2].set_ylim(y_axis_lim)

    fig.canvas.draw()
    img = save_fig(fig)
    
    return img


def plot_freq_heatmap_fast(title, x_axis, y_axis, x, y, x_axis_lim=None, y_axis_lim=None, bins=40, resample_factor=4):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)

    x_data = np.asarray(x)
    y_data = np.asarray(y)

    if x_axis_lim is None:
        x_axis_lim = (x_data.min(), x_data.max())
    if y_axis_lim is None:
        y_axis_lim = (y_data.min(), y_data.max())

    hist2d, xedges, yedges = np.histogram2d(x_data, y_data, bins=bins, range=[x_axis_lim, y_axis_lim])

    # --- 1. Raw 2D histogram
    axes[0].imshow(hist2d.T, origin="lower", aspect="auto",
                   extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                   cmap="Blues")
    axes[0].set_title(f"2D Histogram of {title}")
    axes[0].set_xlabel(x_axis)
    axes[0].set_ylabel(y_axis)

    # --- 2. Subsampled scatterplot
    if len(x_data) > 5000:
        idx = np.random.choice(len(x_data), size=5000, replace=False)
        x_scat = x_data[idx]
        y_scat = y_data[idx]
    else:
        x_scat = x_data
        y_scat = y_data

    axes[1].scatter(x_scat, y_scat, alpha=0.5, s=5)
    axes[1].set_title(f"Scatter: {title}")
    axes[1].set_xlabel(x_axis)
    axes[1].set_ylabel(y_axis)

    for ax in axes:
        ax.grid(True)
        ax.set_xlim(x_axis_lim)
        ax.set_ylim(y_axis_lim)

    fig.canvas.draw()
    img = save_fig(fig)
    return img

def plot_error_heatmap_fast(
    title,
    x_axis,
    y_axis,
    x,
    y,
    error,
    bins=40,
    resample_factor=4,
    x_axis_lim=None,
    y_axis_lim=None
):

    x = np.asarray(x)
    y = np.asarray(y)
    error = np.asarray(error)

    # Axis range setup
    x_range = x_axis_lim if x_axis_lim is not None else (x.min(), x.max())
    y_range = y_axis_lim if y_axis_lim is not None else (y.min(), y.max())

    # Histogram binning with error weights
    error_sum, xedges, yedges = np.histogram2d(x, y, bins=bins, range=[x_range, y_range], weights=error)
    count, _, _ = np.histogram2d(x, y, bins=bins, range=[x_range, y_range])

    # Compute average per bin (avoid div by 0)
    mean_errors = np.divide(error_sum, count, out=np.full_like(error_sum, np.nan), where=count > 0)

    # Handle all-NaN early
    if np.all(np.isnan(mean_errors)):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No valid data in bins", ha='center', va='center')
        ax.set_title(f"2D Heatmap of Error Distribution {title}")
        ax.set_xlabel(x_axis)
        ax.set_ylabel(y_axis)
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.grid(True)
        fig.canvas.draw()
        return save_fig(fig)

    # Fixed color scale
    vmin, vmax = 2, 10

    # Smooth grid: fill NaNs with 0 for interpolation
    smoothed_input = np.nan_to_num(mean_errors, nan=0.0)
    smoothed = scipy.ndimage.zoom(smoothed_input.T, resample_factor, order=2)
    x_smooth = np.linspace(x_range[0], x_range[1], smoothed.shape[1])
    y_smooth = np.linspace(y_range[0], y_range[1], smoothed.shape[0])

    # Mask NaNs explicitly (to differentiate from low values)
    masked_smoothed = ma.masked_where(
        scipy.ndimage.zoom(np.isnan(mean_errors.T), resample_factor, order=0),
        smoothed
    )

    # Custom colormap: green → orange → red
    colors = [(0.0, 'green'), (0.5, 'orange'), (1.0, 'red')]
    cmap = LinearSegmentedColormap.from_list("green_orange_red", colors)
    cmap.set_under("green")   # values < vmin
    cmap.set_bad("white")     # np.nan regions

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.contourf(
        x_smooth,
        y_smooth,
        masked_smoothed,
        levels=np.linspace(vmin, vmax, 30),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extend='both'
    )
    cbar = fig.colorbar(im, ax=ax, label="Error (rad)")

    # Axis settings
    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_axis)
    ax.set_title(f"2D Heatmap of Error Distribution {title}")
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_aspect("auto")
    ax.grid(True)

    # Optional legend to explain color mapping
    legend_elements = [
        Patch(facecolor='white', edgecolor='gray', label='No data (NaN)'),
        Patch(facecolor='green', edgecolor='gray', label='Error < 2'),
        Patch(facecolor='orange', edgecolor='gray', label='Mid error'),
        Patch(facecolor='red', edgecolor='gray', label='Error > 8'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    fig.canvas.draw()
    return save_fig(fig)

def plot_error_heatmap(title, x_axis, y_axis, x, y, error, bins=20):
    # Create a figure and axis
    fig, ax = plt.subplots(figsize=(10,6))

    # Create 2D histogram to represent the mean error in each bin
    heatmap, xedges, yedges = np.histogram2d(x, y, bins=(bins, bins), weights=error)

    # Calculate the mean error for each bin
    mean_errors = heatmap / np.maximum(1, np.histogram2d(x, y, bins=(bins, bins))[0])

    # Create a figure and axis
    fig, ax = plt.subplots()

    # Set a specific color for empty bins
    cmap = plt.get_cmap("viridis")
    cmap.set_under(color="white")

    # Plot the heatmap of mean errors on the axis
    im = ax.imshow(mean_errors.T, origin="lower", extent=[x.min(), x.max(), y.min(), y.max()], cmap=cmap, vmin=0.1)

    # Highlight empty bins
    im.cmap.set_under("white")
    
    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, label="Error rad")

    # Set axis labels and title
    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_axis)
    ax.set_title("2D Heatmap of error distribution " + title)
    ax.set_aspect("auto")

    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim([y.min(), y.max()])

    img = save_fig(fig)

    return img

def plot_distribution_histogram_hpe(rotation_type, rotation_values, pred_rot_errors, x_axis_lim=[-0.2, 0.1], y_axis_lim=[-0.2, 0.2], z_axis_lim=[-0.1, 0.4]):
    # Extract x and y coordinates
    x = rotation_values[:, 0]
    y = rotation_values[:, 1]
    z = rotation_values[:, 2]

    img_freq_x_y = plot_freq_heatmap_fast(rotation_type+"_freq_x_y", "X-axis", "Y-axis", x, y, x_axis_lim=x_axis_lim , y_axis_lim=y_axis_lim)
    img_error_x_y = plot_error_heatmap_fast(rotation_type+"_error_x_y", "X-axis", "Y-axis", x, y, pred_rot_errors, bins=14, x_axis_lim=x_axis_lim , y_axis_lim=y_axis_lim)

    img_freq_x_z = plot_freq_heatmap_fast(rotation_type+"_freq_x_z", "X-axis", "Z-axis", x, z, x_axis_lim=x_axis_lim , y_axis_lim=z_axis_lim)
    img_error_x_z = plot_error_heatmap_fast(rotation_type+"_error_x_z", "X-axis", "Z-axis", x, z, pred_rot_errors, bins=14, x_axis_lim=x_axis_lim , y_axis_lim=y_axis_lim)

    return img_freq_x_y, img_error_x_y, img_freq_x_z, img_error_x_z

@staticmethod
def remove_outliers_zscore(x, y, threshold=3):
    
    # Compute Z-scores for x and y
    x_zscore = zscore(x)
    y_zscore = zscore(y)
    
    # Create a mask where Z-scores are within the specified threshold
    mask = (np.abs(x_zscore) < threshold) & (np.abs(y_zscore) < threshold)
    
    # Apply the mask to filter out outliers
    x_filtered = x[mask]
    y_filtered = y[mask]
    
    return x_filtered, y_filtered


def filter_by_percentile(X, Y, pred_rot_errors, percentil):
    # Define the percentile for outlier filtering

    # Assuming rotation_values is a 2D array where the first column is x and the second column is y

    # Calculate the percentile thresholds for both x and y
    x_lower_bound = np.percentile(X, percentil)
    x_upper_bound = np.percentile(X, 100 - percentil)

    y_lower_bound = np.percentile(Y, percentil)
    y_upper_bound = np.percentile(Y, 100 - (percentil / 2))

    # Filter the data by keeping only the values within the percentile range
    mask = (X >= x_lower_bound) & (X <= x_upper_bound) & \
        (Y >= y_lower_bound) & (Y <= y_upper_bound)

    # Apply the mask to get the filtered x and y values
    x_filtered = X[mask]
    y_filtered = Y[mask]
    pred_rot_errors_filtered = pred_rot_errors[mask]
    return x_filtered, y_filtered,pred_rot_errors_filtered

def plot_distribution_histogram_look_at_point(rotation_type, pog_gt, pred_rot_errors):
    percentil = 5
    # Extract x and y coordinates
    # x = np.clip(rotation_values[:, 0], np.percentile(rotation_values[:, 0], percentil), np.percentile(rotation_values[:, 0], 100-percentil))
    # y = np.clip(rotation_values[:, 1], np.percentile(rotation_values[:, 1], percentil), np.percentile(rotation_values[:, 1], 100-(percentil/2)))

    x, y, rot_errors = filter_by_percentile(pog_gt[:, 0], pog_gt[:, 1], pred_rot_errors, percentil)
    img_freq_x_y = plot_freq_heatmap_fast(rotation_type+"_freq_x_y", "X-axis", "Y-axis", x, y)
    img_error_x_y = plot_error_heatmap_fast(rotation_type+"_error_x_y", "X-axis", "Y-axis", x, y, rot_errors, bins=14)

    return img_freq_x_y, img_error_x_y

@staticmethod
def remove_outliers_zscore(x, y, threshold=3):    
    # Compute Z-scores for x and y
    x_zscore = zscore(x)
    y_zscore = zscore(y)
    
    # Create a mask where Z-scores are within the specified threshold
    mask = (np.abs(x_zscore) < threshold) & (np.abs(y_zscore) < threshold)
    
    # Apply the mask to filter out outliers
    x_filtered = x[mask]
    y_filtered = y[mask]
    
    return x_filtered, y_filtered


def filter_by_percentile(X, Y, pred_rot_errors, percentil):
    # Define the percentile for outlier filtering

    # Assuming rotation_values is a 2D array where the first column is x and the second column is y

    # Calculate the percentile thresholds for both x and y
    x_lower_bound = np.percentile(X, percentil)
    x_upper_bound = np.percentile(X, 100 - percentil)

    y_lower_bound = np.percentile(Y, percentil)
    y_upper_bound = np.percentile(Y, 100 - (percentil / 2))

    # Filter the data by keeping only the values within the percentile range
    mask = (X >= x_lower_bound) & (X <= x_upper_bound) & \
        (Y >= y_lower_bound) & (Y <= y_upper_bound)

    # Apply the mask to get the filtered x and y values
    x_filtered = X[mask]
    y_filtered = Y[mask]
    pred_rot_errors_filtered = pred_rot_errors[mask]
    return x_filtered, y_filtered,pred_rot_errors_filtered

def plot_violin_plot_histogram(pred_rot_errors, split, percentil = 98):
    # Calcular los percentiles por componente
    vec_thresh = np.percentile(pred_rot_errors[:, 0], percentil)
    x_thresh = np.percentile(pred_rot_errors[:, 1], percentil)
    y_thresh = np.percentile(pred_rot_errors[:, 2], percentil)

    # Filtrar las filas que tienen los 3 valores por debajo del percentil 98
    mask = (
        (pred_rot_errors[:, 0] <= vec_thresh) &
        (pred_rot_errors[:, 1] <= x_thresh) &
        (pred_rot_errors[:, 2] <= y_thresh)
    )
    filtered_errors = pred_rot_errors[mask]

    vec_errors_filtered = filtered_errors[:, 0]
    x_errors_filtered = filtered_errors[:, 1]
    y_errors_filtered = filtered_errors[:, 2]

    fig, ax = plt.subplots()
    sns.violinplot(
        [vec_errors_filtered, x_errors_filtered, y_errors_filtered],
    )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Vec", "X", "Y"])
    ax.set_xlabel("Component")
    ax.set_ylabel("Error angle (degrees)")
    ax.set_title("Error for each component " + split)
    fig.canvas.draw()
    
    img = save_fig(fig)

    return img

def save_fig(fig):
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close()
    return img

def save_image_file(img, filename="saved_image.png"):
    """
    Saves the given image (numpy array) as a PNG file.

    Parameters:
        img (numpy.ndarray): Image data returned from save_fig().
        filename (str): Name of the file to save.
    """
    
    # Convert NumPy array to an Image object
    image = Image.fromarray(img)

    # Save the image
    image.save(filename, format="PNG")

    return

def plot_correlation_matrix(df):
    # Select numeric columns for correlation matrix
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Calculate the correlation matrix
    correlation_matrix = df[numeric_cols].corr()
    
    # Set up the matplotlib figure
    fig, ax = plt.subplots(figsize=(12,8))

    # Draw the heatmap with the mask and correct aspect ratio
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": .8}, vmin=-1, vmax=1)
    
    plt.title("Correlation Matrix")
    fig.canvas.draw()     
    img = save_fig(fig)

    return img

def compute_2d_average(
    x, y, z, bins=50, x_range=None, y_range=None, resample_factor=4
):
    """
    Computes a smoothed 2D average heatmap.
    """
    if x_range is None:
        x_range = (np.min(x), np.max(x))
    if y_range is None:
        y_range = (np.min(y), np.max(y))

    # Sum and count per bin
    sum_grid, x_edges, y_edges = np.histogram2d(x, y, bins=bins, range=[x_range, y_range], weights=z)
    count_grid, _, _ = np.histogram2d(x, y, bins=bins, range=[x_range, y_range])

    # Avoid division by zero
    avg_grid = np.divide(sum_grid, count_grid, out=np.zeros_like(sum_grid), where=count_grid > 0)

    # Smooth via interpolation
    smoothed_grid = scipy.ndimage.zoom(avg_grid.T, resample_factor, order=2)

    # Rebuild smoothed axes
    x_smooth = np.linspace(x_range[0], x_range[1], smoothed_grid.shape[1])
    y_smooth = np.linspace(y_range[0], y_range[1], smoothed_grid.shape[0])

    return smoothed_grid, x_smooth, y_smooth

def plot_error_distribution_over_var_fast(
    df, var_name, abs=True, calibration=False, x_axis=None, y_axis=None, bins=50, resample_factor=4
):
    if calibration:
        y_tags = ["gt_calibrated_error", "gt_calibrated_abs_error_x", "gt_calibrated_abs_error_y"] if abs else \
                 ["gt_calibrated_error", "gt_calibrated_error_x", "gt_calibrated_error_y"]
    else:
        y_tags = ["gt_pred_error", "gt_pred_abs_error_x", "gt_pred_abs_error_y"] if abs else \
                 ["gt_pred_error", "gt_pred_error_x", "gt_pred_error_y"]

    img_list = []
    var_vals = df[var_name]
    if abs:
        var_vals = np.abs(var_vals)

    for y_tag in y_tags:
        err_vals = df[y_tag].to_numpy()
        var_vals_np = var_vals.to_numpy()

        fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)


        # 1. Raw 2D Histogram (counts)
        hist, xedges, yedges = np.histogram2d(
            var_vals_np, err_vals, bins=bins, range=[x_axis or [var_vals_np.min(), var_vals_np.max()],
                                                     y_axis or [err_vals.min(), err_vals.max()]]
        )
        axes[0].imshow(hist.T, origin='lower', aspect='auto',
                       extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                       cmap='Blues')
        axes[0].set_title(f"2D Histogram of {var_name} vs. {y_tag}")
        axes[0].set_xlabel(var_name)
        axes[0].set_ylabel(y_tag)

        # 2. Subsampled scatter plot
        if len(df) > 5000:
            idx = np.random.choice(len(df), size=5000, replace=False)
            x_scat = var_vals_np[idx]
            y_scat = err_vals[idx]
        else:
            x_scat = var_vals_np
            y_scat = err_vals

        axes[1].scatter(x_scat, y_scat, alpha=0.5, s=5)
        axes[1].set_title(f"Scatter: {y_tag} vs. {var_name}")
        axes[1].set_xlabel(var_name)
        axes[1].set_ylabel(y_tag)
        if x_axis: axes[1].set_xlim(x_axis)
        if y_axis: axes[1].set_ylim(y_axis)

        for ax in axes:
            ax.grid(True)

        fig.canvas.draw()
        img = save_fig(fig)
        img_list.append(img)

    return img_list, y_tags

def plot_error_distribution_over_var(df, var_name, abs=True, calibration=False, x_axis=[], y_axis=[]):
    if calibration:
        if abs:
            y_tags = ["gt_calibrated_error", "gt_calibrated_abs_error_x", "gt_calibrated_abs_error_y"]
        else:
            y_tags = ["gt_calibrated_error", "gt_calibrated_error_x", "gt_calibrated_error_y"]
    else:
        if abs:
            y_tags = ["gt_pred_error", "gt_pred_abs_error_x", "gt_pred_abs_error_y"]
        else:
            y_tags = ["gt_pred_error", "gt_pred_error_x", "gt_pred_error_y"]
    
    img_list = []

    for y_tag_aux in y_tags:
        # Create a figure with three subplots
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # Distribution plot
        sns.kdeplot(data=df, x=var_name, y=y_tag_aux, fill=True, cmap="Blues", thresh=0, levels=30, ax=axes[0])
        axes[0].set_title("Distribution of " + var_name + " on " + y_tag_aux)
        axes[0].set_xlabel(var_name)
        axes[0].set_ylabel(y_tag_aux)
        axes[0].grid()
        if x_axis:
            axes[0].set_xlim(x_axis)
        if y_axis:
            axes[0].set_ylim(y_axis)

        if abs:
            sns.histplot(data=df, x=np.abs(df[var_name]), y=y_tag_aux, bins=30, pthresh=0.1, cmap="Blues", fill=True, ax=axes[1])
        else:
            sns.histplot(data=df, x=df[var_name], y=y_tag_aux, bins=30, pthresh=0.1, cmap="Blues", fill=True, ax=axes[1])

        if abs:
            axes[1].set_title("3D Histplot Plot of  |" + var_name + "|")
            axes[1].set_xlabel("|" + var_name + "|")
        else:
            axes[1].set_title("3D Histplot Plot of  " + var_name)
            axes[1].set_xlabel(var_name)  
        axes[1].set_ylabel(y_tag_aux)
        axes[1].grid()
        if x_axis:
            axes[1].set_xlim(x_axis)
        if y_axis:
            axes[1].set_ylim(y_axis)

        # Correlation plot for the absolute value of hpe_t_x against the error
        if abs:
            sns.scatterplot(data=df, x=np.abs(df[var_name]), y=df[y_tag_aux], ax=axes[2], alpha=0.6)
        else:
            sns.scatterplot(data=df, x=df[var_name], y=df[y_tag_aux], ax=axes[2], alpha=0.6)

        if abs:
            axes[2].set_title("Error " + y_tag_aux  + " vs. |" + var_name + "|")
            axes[2].set_xlabel("|" + var_name + "|")
        else:
            axes[2].set_title("Error " + y_tag_aux  + " vs. " + var_name)
            axes[2].set_xlabel(var_name)

        axes[2].set_ylabel(y_tag_aux)
        axes[2].grid()
        if x_axis:
            axes[2].set_xlim(x_axis)
        if y_axis:
            axes[2].set_ylim(y_axis)

        fig.canvas.draw()     
        img = save_fig(fig)
        img_list.append(img)

    return img_list, y_tags

def save_fig(fig):
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close()
    return img
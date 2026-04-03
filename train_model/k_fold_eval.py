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
config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(config["gpu_to_use"])
# Ensure Jax does not use gpu memory preallocation
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"

from yaml import safe_load
with open('params.yaml') as f:
    params = safe_load(f)["train"]
os.environ["KERAS_BACKEND"] = str(params["keras_backend"])

import tensorflow as tf
import glob
import re
from dvclive import Live
import fiftyone as fo

tf.config.run_functions_eagerly(False)
from .utils import init_model
from .utils_fiftyone import get_fold_views_with_test
from . import dataset
from .evaluate import evaluate_binocular_extra_info

from ..tfrecord_processing.create_multiple_tfrecord_from_fiftyone import \
    tfrecords_from_fiftyone_tag, create_pipeline_link_file

def main():
    # No noticeable difference for using GPU vs CPU for this script

    import keras
    print("Active backend:", keras.config.backend())

    # keep TensorFlow’s fast NHWC layout (the default)
    assert keras.config.image_data_format() == "channels_last"  # 'NHWC' for tensorflow

    dataset_name = str(config["dataset_name"])
    print(f"✅ Loaded dataset name from config: {dataset_name}")
    gpu_to_use = 0
    use_logs = False
    app_config.select_tf_gpu_to_use(gpu_to_use, use_logs)

    n_iteration = config["n_iteration"]
    model_name = params["model_name"] + "_" + str(n_iteration)
    Path(config['tf_folder_path']).mkdir(parents=True, exist_ok=True)
    ds = fo.load_dataset(dataset_name)

    print("Loading training dataset...")

    n_clusters = config["k_fold"]

    test_dataset = dataset.load_tfrecord_dataset(
        params["test_dataset"],
        params["img_size"],
        8,
        1,
        False,
        False,
        True,
    )

    test_n_samples = params["test_n_samples"]

    with Live("dvceval", dvcyaml=False, save_dvc_exp=False) as live:
        for train_view, val_view, test_view, fold_idx in get_fold_views_with_test(ds, k=n_clusters):
            keras.backend.clear_session()

            # Group the files based on their cluster ID (from file names)
            model_name_cluster = f"{model_name}_{fold_idx}" # Same used for evaluation
            output_model_filename = os.path.join("dvcassets", "models", model_name, model_name_cluster + ".weights.h5")

            print("*******************************************************************")
            print("LOAD DATA")
            print("*******************************************************************")

            (
                output_train_file_path,
                n_samples_train
            ) = tfrecords_from_fiftyone_tag(samples=train_view, 
                                            tag_name=None,
                                            n_iteration=n_iteration,
                                            filter_out_mae=False, 
                                            filter_out_uniqueness=False, 
                                            filter_out_representativeness=False,
                                            filter_out_non_eyes=True,
                                            config=config, 
                                            cluster_id=0,
                                            tf_record_name=f"train_{fold_idx}_{n_iteration}")

            (
                output_val_file_path,
                n_samples_val
            ) = tfrecords_from_fiftyone_tag(samples=val_view, 
                                            tag_name=None, 
                                            n_iteration=n_iteration,
                                            filter_out_mae=False, 
                                            filter_out_uniqueness=False, 
                                            filter_out_representativeness=False,
                                            filter_out_non_eyes=True,
                                            config=config, 
                                            cluster_id=1,
                                            tf_record_name=f"val_{fold_idx}_{n_iteration}")
            
            (
                output_test_fold_file_path,
                n_samples_test_fold
            ) = tfrecords_from_fiftyone_tag(samples=test_view, 
                                            tag_name=None, 
                                            n_iteration=n_iteration,
                                            filter_out_mae=False, 
                                            filter_out_uniqueness=False, 
                                            filter_out_representativeness=False,
                                            filter_out_non_eyes=True,
                                            config=config, 
                                            cluster_id=1,
                                            tf_record_name=f"test_{fold_idx}_{n_iteration}")
            
            create_pipeline_link_file(
                output_train_file_path,
                n_samples_train,
                output_val_file_path,
                n_samples_val,
                output_test_fold_file_path,
                n_samples_test_fold,)

            print("*******************************************************************")
            print("EVALUATE EACH SPLIT")
            print("*******************************************************************")

            val_dataset = dataset.load_tfrecord_dataset(
                output_val_file_path,
                params["img_size"],
                params["margin_size"],
                1,
                False,
                False,
                extra_info=True,
            )

            test_fold_dataset = dataset.load_tfrecord_dataset(
                output_test_fold_file_path,
                params["img_size"],
                params["margin_size"],
                1,
                False,
                False,
                extra_info=True,
            )

            model, _, _ = init_model(model_name=model_name_cluster, params=params, training=False)

            create_img = True
            model.load_weights(output_model_filename)
            model._name = model_name_cluster
            #split_val = "val_fold_" + str(fold_idx)
            #evaluate_binocular_extra_info(model=model, dataset=val_dataset, split=split_val, n_samples=n_samples_val, create_img=create_img, batch_size=128, live=live)

            split_test_fold = "test_fold_" + str(fold_idx)
            evaluate_binocular_extra_info(model=model, dataset=test_fold_dataset, split=split_test_fold, n_samples=n_samples_test_fold, create_img=create_img, batch_size=128, live=live)

            # split_test = "test_" + str(fold_idx)
            # evaluate_binocular_extra_info(model=model, dataset=test_dataset, split=split_test, n_samples=test_n_samples, create_img=create_img, batch_size=128, live=live)

            # live.log_artifact(output_model_filename, type="model")

if __name__ == "__main__":
    main()

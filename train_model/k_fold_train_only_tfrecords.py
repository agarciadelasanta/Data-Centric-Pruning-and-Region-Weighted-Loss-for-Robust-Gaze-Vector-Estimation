# add at the very top, before other imports that may touch DBs
# This prevents 'MongoClient opened before fork' warnings with new threads when
# using the ThreadPoolExecutor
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

import os
from yaml import safe_load, dump
from .. import app_config

config = app_config.load_config()
with open('params.yaml') as f:
    params = safe_load(f)["train"]

os.environ["CUDA_VISIBLE_DEVICES"] = str(config["gpu_to_use"])

os.environ["KERAS_BACKEND"] = str(params["keras_backend"])

# Ensure Jax does not use gpu memory preallocation
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"

import torch # to correctly load cuda drivers before TF
import tensorflow as tf

# tf.config.run_functions_eagerly(False)

from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from dvclive import Live
from dvclive.utils import standardize_metric_name
from dvclive.keras import DVCLiveCallback
import numpy as np
from datetime import datetime
import fiftyone as fo
from fiftyone import ViewField as F
from typing import Dict, Optional

from ..tfrecord_processing.tfrecord_manipulation import join_and_rename_tfrecord
from .utils import init_model, compile_model
from .utils_fiftyone import get_fold_views_with_test
from . import dataset
from .store_gaze_zone_sample_weights_from_tfrecords import generate_zonified_sample_weights

def main():
    import keras
    print("Active backend:", keras.config.backend())

    # keep TensorFlow’s fast NHWC layout (the default)
    assert keras.config.image_data_format() == "channels_last"  # 'NHWC' for tensorflow

    app_config.select_tf_gpu_to_use(
        gpu_to_use=0,
        use_logs=False)

    class DVCLiveCallback(keras.callbacks.Callback):
        # Fixed version for keras 3 (ficed import to be backend agnostic)
        def __init__(
            self,
            save_weights_only: bool = False,
            live: Optional[Live] = None,
            **kwargs,
        ):
            super().__init__()
            self.save_weights_only = save_weights_only
            self.live = live if live is not None else Live(**kwargs)

        def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
            logs = logs or {}
            for metric, value in logs.items():
                self.live.log_metric(
                    standardize_metric_name(metric, __name__), value)
            self.live.next_step()

        def on_train_end(self, logs: Optional[Dict] = None):
            self.live.end()

    dataset_name = str(config["dataset_name"])

    # Imports tensorflow
    from ..tfrecord_processing.create_multiple_tfrecord_from_fiftyone import \
        tfrecords_from_fiftyone_tag, create_pipeline_link_file

    n_iteration = config["n_iteration"]
    n_clusters = config["k_fold"]
    model_name = params["model_name"] + "_" + str(n_iteration)
    Path(config['tf_folder_path']).mkdir(parents=True, exist_ok=True)
    ds = fo.load_dataset(dataset_name)

    for train_view, val_view, test_view, fold_idx in get_fold_views_with_test(ds, k=n_clusters):
        print(f"Training over cluster {n_clusters} started.")

        print(f"Creating train model TFRecords for fold {fold_idx}...")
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
        
        print(f"Creating val model TFRecords for fold {fold_idx}...")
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
        
        print(f"Creating test model TFRecords for fold {fold_idx}...")
        (
            output_test_file_path,
            n_samples_test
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
            output_test_file_path,
            n_samples_test,)


if __name__ == "__main__":
    main()

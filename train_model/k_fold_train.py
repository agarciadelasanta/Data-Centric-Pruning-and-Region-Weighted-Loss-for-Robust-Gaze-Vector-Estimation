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

        sample_weights_path = "zonified_sample_weights.npy"

        print(f"Generating zonified sample weights for fold {fold_idx}...")
        
        generate_zonified_sample_weights(
            params_path="params.yaml",
            tfrecord_output_path="tfrecord_creation_output.yaml",
            output_weights_path=sample_weights_path,
            batch_size=64
        )
        
        print("Sample weight created in: " + sample_weights_path)

        sample_weights = np.load(sample_weights_path, allow_pickle=False)

        with open('tfrecord_creation_output.yaml') as f:
            tfrecord_creation_output = safe_load(f)

        print("Loading training dataset...")
        train_dataset = dataset.load_tfrecord_dataset(
            tfrecord_creation_output["train_dataset"],
            params["img_size"],
            params["margin_size"],
            params["batch_size"],
            True,
            True,
            sample_weights=sample_weights,
        )

        print("Loading val dataset...")
        val_dataset = dataset.load_tfrecord_dataset(
            tfrecord_creation_output["val_dataset"],
            params["img_size"],
            params["margin_size"],
            params["batch_size"],
            False,
            False,
            # sample_weights=sample_weights,
        )
        print("Done loading data.")

        model_name_cluster = f"{model_name}_{fold_idx}" # Same used for evaluation
        model, backbone, init_epoch = init_model(model_name=model_name_cluster, params=params)

        es_callback = EarlyStopping(
            monitor="val_loss", patience=params["patience"]
        )

        mc_callback = ModelCheckpoint(
            os.path.join("checkpoints", model_name + "-e{epoch}.weights.h5"),
            save_best_only=True,
            verbose=1,
            monitor="val_loss",
            save_weights_only=True,
            mode="auto",
        )
        
        live = Live(save_dvc_exp=False)
        dl_callback = DVCLiveCallback(live=live)
        # dl_callback = DVCLiveCallback(save_dvc_exp=True, live=live)

        #tensorboard
        current_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        log_dir = os.path.join("logs", "fit_k_fold", model_name, f"{model_name_cluster}_{current_date}")
        os.makedirs(log_dir, exist_ok=True)
        tb_callback = TensorBoard(log_dir=log_dir, 
                                    histogram_freq=1, 
                                    write_graph=True, 
                                    write_images=True)

        class TerminateOnNaN(keras.callbacks.Callback):
            def on_batch_end(self, batch, logs=None):
                if logs.get('loss') is not None and keras.ops.isnan(logs['loss']):
                    print("NaN loss detected. Stopping training.")
                    self.model.stop_training = True

        all_callbacks = [
            es_callback, mc_callback, tb_callback, dl_callback, TerminateOnNaN()]
            
        print("*******************************************************************")
        print("DO TRANSFER LEARNING (FROZEN BACKBONE)")
        print("*******************************************************************")
        backbone.trainable = False
        steps_per_epoch = (
            tfrecord_creation_output["train_n_samples"] // params["batch_size"]
        )
        validation_steps = tfrecord_creation_output["val_n_samples"] // params["batch_size"]
        model, lr_frozen_final, final_fc1_layer, final_fc2_layer = compile_model(
            model,
            model_name_cluster,
            "frozen",
            params,
            train_dataset,
            val_dataset,
            es_callback,
            steps_per_epoch,
            validation_steps,
        )

        if params["use_ckpt"]:
            num_epochs = int(model.optimizer.iterations.numpy() / steps_per_epoch + 0.5)
            if init_epoch > num_epochs:
                num_epochs = init_epoch
        else:
            num_epochs = init_epoch

        print("Last epoch: " + str(num_epochs))

        model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=params["epochs_frozen"],
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            callbacks=all_callbacks,
            initial_epoch=num_epochs,
            verbose=int(params["verbose"] == True),
        )

        print("*******************************************************************")
        print("DO FINE-TUNING (UNFROZEN BACKBONE)")
        print("*******************************************************************")
        backbone.trainable = True

        num_epochs = int(model.optimizer.iterations.numpy() / steps_per_epoch + 0.5)
        if init_epoch > num_epochs:
            num_epochs = init_epoch
        print("Last epoch: " + str(num_epochs))

        (
            model, lr_unfrozen_final,
            final_fc1_layer, final_fc2_layer
        ) = compile_model(
            model,
            model_name_cluster,
            "unfrozen",
            params,
            train_dataset,
            val_dataset,
            es_callback,
            steps_per_epoch,
            validation_steps,
        )

        model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=params["total_epochs"],
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            callbacks=all_callbacks,
            initial_epoch=num_epochs,
            verbose=int(params["verbose"] == True),
            # sample_weight=sample_weights,  # <-- Quitar este argumento
        )

        os.makedirs(os.path.join("dvcassets", "models", model_name), exist_ok=True)
        backbone.trainable = False  # Freeze before saving

        #save backbone
        model_base_filename = os.path.join(
            "dvcassets", "models", model_name, model_name_cluster + ".weights.h5")
        
        model.save_weights(model_base_filename)

        params_backbone = dict(
            model_name = model_name_cluster,
            size = params["img_size"],
            channels = 3,
            backbone_type = params["backbone_type"],
            use_pretrain = params["use_pretrain"],
            dropout_rate = params["dropout_rate"],
            fc1_layer = params["fc1_layer"], 
            fc2_layer = params["fc2_layer"],
        )
        
        yaml_model_out_filename = os.path.join("dvcassets", "models", model_name,  model_name_cluster + ".yaml")
        with open(yaml_model_out_filename, "w") as outfile:
            dump(params_backbone, outfile, default_flow_style=False)

        # FIXME revisar
        # live.log_artifact(model_base_filename, type="model", name=Path(model_base_filename).stem.replace('.', '_'))

    
if __name__ == "__main__":
    main()

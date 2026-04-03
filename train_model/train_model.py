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
# import tensorflow as tf
# from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard

# Set TensorFlow to run in graph mode (disable
# eager execution for better performance in this case)
# FIXME ver si realmente es necesario
# tf.config.run_functions_eagerly(False)
# # For debugging mode:
# tf.config.run_functions_eagerly(True)
# # Might be needed for debugging some functions: # tf.data.experimental.enable_debug_mode()
# print(f'Executing eagerly: {tf.executing_eagerly()}')

# Import custom utilities and dataset handling
import numpy as np
from yaml import safe_load, dump
from datetime import datetime
from typing import Dict, Optional

from .. import app_config

def main():
    keras_tuner_output = {}

    # Load parameters
    with open('params.yaml') as f:
        params = safe_load(f)["train"]
    with open('tfrecord_creation_output.yaml') as f:
        tfrecord_creation_output = safe_load(f)
    config = app_config.load_config()
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["gpu_to_use"])

    os.environ["KERAS_BACKEND"] = str(params["keras_backend"])

    # Ensure Jax does not use gpu memory preallocation
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"

    import keras
    print("Active backend:", keras.config.backend())

    # Set random seeds for reproducibility
    seed = params.get("random_seed")
    if seed is not None:
        print(f"Setting random seed to {seed}")
        if os.environ.get('PYTHONHASHSEED') is None:
            print("WARNING: PYTHONHASHSEED not set! This may affect reproducibility.")
        else:
            print(f"PYTHONHASHSEED is set to {os.environ['PYTHONHASHSEED']}")
        # os.environ['PYTHONHASHSEED'] = str(seed) # DOES NOT WORK HERE, MUST BE SET BEFORE STARTING THE PROGRAM
        import random
        random.seed(seed)
        np.random.seed(seed)

        keras.utils.set_random_seed(seed)

        # The backend can be tensorflow, torch or jax
        if keras.config.backend() == "tensorflow":
            import tensorflow as tf
            tf.random.set_seed(seed)
            
            # From tensorflow docs: https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism
            # For full reproducibility, you also need to set the environment variable PYTHONHASHSEED and use the tf.config.experimental.enable_op_determinism()
            tf.keras.utils.set_random_seed(seed)
            tf.config.experimental.enable_op_determinism()

        elif keras.config.backend() == "torch":
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        elif keras.config.backend() == "jax":
            # For JAX, the random key must be passed through all functions
            # that use it. We will not implement this here, as it requires
            # significant code changes. We will just print a warning.
            print("WARNING: JAX backend is being used. Full reproducibility requires passing the random key through all functions. This has not been implemented.")

    # keep TensorFlow’s fast NHWC layout (the default)
    assert keras.config.image_data_format() == "channels_last"  # 'NHWC' for tensorflow

    # from ..finetune.keras_conv_layer_with_padding_channels_last import PromptConv2D, PromptDepthwiseConv2D

    from .utils import init_model, compile_model
    from . import dataset

    # Import tensorflow and enable gpu memory growth for the 
    # tensorflow used in the tfrecord dataloader
    app_config.select_tf_gpu_to_use(
        gpu_to_use=0,
        use_logs=False)
    
    # Import DVC Live for experiment tracking
    from dvclive import Live
    from dvclive.utils import standardize_metric_name

    # from dvclive.keras import DVCLiveCallback
    from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard

    # app_config.select_tf_gpu_to_use(
    #     gpu_to_use=int(config["gpu_to_use"]),
    #     use_logs=False)

    class DVCLiveCallback(keras.callbacks.Callback):
        # Fixed version for keras 3 (fixed import to be backend agnostic)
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

        # def on_train_end(self, logs: Optional[Dict] = None):
        #     self.live.end()
    
    sample_weights = np.load("zonified_sample_weights.npy", allow_pickle=False)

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
    print("Done.")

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
    print("Done.")

    model_name = params["model_name"] + "_" + str(config["n_iteration"])
    model, backbone, init_epoch = init_model(model_name=model_name, params=params)

    # TODO pendiente de quitar

    model_name_keras_3 = model_name  # Same used for evaluation
    # model_filename_keras_3 = os.path.join("dvcassets", "models_keras", model_name_keras_3 + ".keras")
    model_filepath_keras_3 = Path("dvcassets", "models_keras", model_name_keras_3 + ".keras")
    model_filepath_keras_3.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_filepath_keras_3))
    # model_filename_keras_3 = os.path.join("dvcassets", "models_keras")
    # model.export(model_filename_keras_3)

    model_weights_filename_keras_3 = os.path.join("dvcassets", "models_keras", model_name_keras_3 + ".weights.h5")

    model.save_weights(model_weights_filename_keras_3)
    # model_filename_keras_3 = os.path.join("dvcassets", "models_keras", "keras3", model_name_keras_3 + ".ckpt")
    # model.save_weights(model_filename_keras_3)

    es_callback = EarlyStopping(
        monitor="val_loss", patience=params["patience"]
    )
    mc_callback = ModelCheckpoint(
        # os.path.join("checkpoints", model_name + "-e{epoch}.ckpt"),
        os.path.join("checkpoints", model_name + "-e{epoch}.weights.h5"),
        save_best_only=True,
        verbose=1,
        monitor="val_loss",
        save_weights_only=True,
        mode="auto",
    )
    live = Live()
    # FIXME revisar
    dl_callback = DVCLiveCallback(save_dvc_exp=True, live=live)

    current_date = datetime.now().strftime("%Y-%m-%d")
    log_dir = os.path.join("logs", "fit_unfrozen", f"{model_name}_{current_date}")
    os.makedirs(log_dir, exist_ok=True)
    tb_callback = TensorBoard(log_dir=log_dir, 
                                histogram_freq=1, 
                                write_graph=True, 
                                write_images=True)

    # NaN loss check on batch end
    class TerminateOnNaN(keras.callbacks.Callback):
        def on_batch_end(self, batch, logs=None):
            # tf.math.is_nan(logs['loss']):
            if logs.get('loss') is not None and keras.ops.isnan(logs['loss']):
                print("NaN loss detected. Stopping training.")
                self.model.stop_training = True

    all_callbacks = [
        es_callback, mc_callback, tb_callback, dl_callback, TerminateOnNaN()]

    print("*******************************************************************")
    print("DO TRANSFER LEARNING (FROZEN BACKBONE)")
    print("*******************************************************************")
    # Prepare the backbone for meta learning, for later few shot training
    # backbone.trainable = True
    # for lyr in backbone.layers:
    #     if isinstance(lyr, (PromptConv2D, PromptDepthwiseConv2D)):
    #         lyr.freeze_kernel(trainable=False)  # Freeze the kernel of prompt layers
    #     else:
    #         lyr.trainable = False
    backbone.trainable = False
    # lyr_counter = 0
    # for lyr in backbone.layers:  # turn prompts back on, to let the move with the head
    #     if isinstance(lyr, (PromptConv2D, PromptDepthwiseConv2D)):
    #         lyr.trainable = True
    #         lyr_counter += 1
    # print(lyr_counter, "prompt layers enabled in the backbone")
    # model.summary(line_length=80)
    steps_per_epoch = (
        tfrecord_creation_output["train_n_samples"] // params["batch_size"]
    )
    validation_steps = tfrecord_creation_output["val_n_samples"] // params["batch_size"]
    model, lr_frozen_final, final_fc1_layer, final_fc2_layer = compile_model(
        model,
        model_name,
        "frozen",
        params,
        # tfrecord_creation_output,
        train_dataset,
        val_dataset,
        es_callback,
        steps_per_epoch,
        validation_steps,
    )
    
    keras_tuner_output['lr_frozen'] = lr_frozen_final
    keras_tuner_output['fc1_layer'] = final_fc1_layer
    keras_tuner_output['fc2_layer'] = final_fc2_layer
    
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
    # for lyr in backbone.layers:
    #     if isinstance(lyr, (PromptConv2D, PromptDepthwiseConv2D)):
    #         # Freeze the kernel of prompt layers
    #         lyr.freeze_kernel(trainable=True)
    #     else:
    #         lyr.trainable = True

    model.summary(line_length=80)

    num_epochs = int(model.optimizer.iterations.numpy() / steps_per_epoch + 0.5)
    if init_epoch > num_epochs:
        num_epochs = init_epoch
    print("Last epoch: " + str(num_epochs))

    (
        model, lr_unfrozen_final,
        final_fc1_layer, final_fc2_layer
    ) = compile_model(
        model,
        model_name,
        "unfrozen",
        params,
        # tfrecord_creation_output,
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

    os.makedirs(os.path.join("dvcassets", "models"), exist_ok=True)
    # model_filename = os.path.join("dvcassets", "models", model_name + ".h5")
    backbone.trainable = False  # Freeze before saving
    # model.save_weights(model_filename)
    # live.log_artifact(model_filename, type="model") # FIXME ver para guardar el modelo

    keras_tuner_output['lr_unfrozen'] = lr_unfrozen_final

    with open('keras_tuner_output.yaml', 'w') as f:
        dump(keras_tuner_output, f)

    # with open("params.yaml", "w") as outfile:
    #     dump(params, outfile, default_flow_style=False)

    #save backbone
    model_out_name = model_name
    model_base_filename = os.path.join(
        "dvcassets", "models", model_out_name + ".weights.h5")
    model.save_weights(model_base_filename)
    params_backbone = dict(
        model_name = model_name,
        size = params["img_size"],
        channels = 3,
        backbone_type = params["backbone_type"],
        use_pretrain = params["use_pretrain"],
        dropout_rate = params["dropout_rate"],
        fc1_layer = params["fc1_layer"], 
        fc2_layer = params["fc2_layer"],
    )
    
    yaml_model_out_filename = os.path.join("dvcassets", "models", model_out_name + ".yaml")
    with open(yaml_model_out_filename, "w") as outfile:
        dump(params_backbone, outfile, default_flow_style=False)

    # FIXME revisar
    # live.log_artifact(model_base_filename, type="model", name=Path(model_base_filename).stem.replace('.', '_'))


if __name__ == "__main__":
    main()

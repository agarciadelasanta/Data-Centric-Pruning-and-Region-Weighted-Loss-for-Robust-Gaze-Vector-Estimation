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
# tf.config.run_functions_eagerly(False)
import yaml
from dvclive import Live
# import numpy as np

from .. import app_config
# from .utils import calc_rad_error_mean


def main():
    # Load parameters
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]
    with open('tfrecord_creation_output.yaml') as f:
        tfrecord_creation_output = yaml.safe_load(f)
    config = app_config.load_config()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["gpu_to_use"])
    os.environ["KERAS_BACKEND"] = str(params["keras_backend"])

    # Ensure Jax does not use gpu memory preallocation
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    import keras
    print('Active backend:', keras.config.backend())

    # keep TensorFlow’s fast NHWC layout (the default)
    assert keras.config.image_data_format() == "channels_last"  # 'NHWC' for tensorflow

    # from ..finetune.keras_conv_layer_with_padding_channels_last import PromptConv2D, PromptDepthwiseConv2D
    from .utils import init_model
    from .evaluate import evaluate_binocular_extra_info 
    from . import dataset

    # Import tensorflow and enable gpu memory growth for the
    # tensorflow used in the tfrecord dataloader
    app_config.select_tf_gpu_to_use(
        gpu_to_use=0,
        use_logs=False)

    print("Loading val dataset...")
    val_dataset = dataset.load_tfrecord_dataset(
        tfrecord_creation_output["val_dataset"],
        params["img_size"],
        8,
        1,
        False,
        False,
        extra_info=True,
    )

    print("Loading test dataset...")
    test_dataset = dataset.load_tfrecord_dataset(
        params["test_dataset"],
        params["img_size"],
        8,
        1,
        False,
        False,  # True,
        extra_info=True,
    )

    print("Loading train dataset...")
    train_dataset = dataset.load_tfrecord_dataset(
        tfrecord_creation_output["train_dataset"],
        params["img_size"],
        8,
        1,
        False,
        False,
        extra_info=True,
    )

    print("Done.")

    model_name = params["model_name"] + "_" + str(config["n_iteration"])#"model_out_f_m_0"
    model, backbone, _ = init_model(
        model_name=model_name, params=params, training=False)
    # backbone.trainable = True
    # counter = 0
    # for lyr in backbone.layers:
    #     if isinstance(lyr, (PromptConv2D, PromptDepthwiseConv2D)):
    #         # Unreeze the kernel of prompt layers
    #         lyr.freeze_kernel(trainable=True)
    #         counter += 1
    #     else:
    #         lyr.trainable = True
    # print(f"Backbone has {counter} prompt layers with prompts.")

    # for lyr in backbone.layers:
    #     if isinstance(lyr, (PromptConv2D, PromptDepthwiseConv2D)):
    #         k_ok = np.any(lyr.kernel.numpy())        # restored weights ≠ zeros
    #         tb_ok = np.allclose(lyr.prompt_tb, 0.0)  # still zero?
    #         print(f"{lyr.name:23} class={PromptConv2D.__name__ if isinstance(lyr, (PromptConv2D)) else PromptDepthwiseConv2D.__name__:18} kernel_loaded={k_ok} prompt_zero={tb_ok}")

    
    model_weights_filename = os.path.join("dvcassets", "models", model_name + ".weights.h5")

    # test = keras.models.load_model(
    #     'test_copy.keras',
    #     custom_objects={
    #         "PromptConv2D": PromptConv2D,
    #         "PromptDepthwiseConv2D": PromptDepthwiseConv2D,
    #         "calc_rad_error_mean": calc_rad_error_mean
    #     }
    # )

    # with keras.utils.custom_object_scope({"PromptConv2D": PromptConv2D}):
    #     # keras.models.load_model('test.h5')
    #     model.load_weights(os.path.join(
    #         "dvcassets", "models", model_name + ".keras"))
    model.load_weights(model_weights_filename)
    # model.load_weights('test.h5', by_name=True)
    # model.load_weights(os.path.join("dvcassets", "models", model_name + ".keras"))

    # model_filename = os.path.join("dvcassets", "models", model_name + ".keras")
    # model: keras.Model = keras.models.load_model(
    #     model_filename,
    #     custom_objects={
    #         "PromptConv2D": PromptConv2D,
    #         "PromptDepthwiseConv2D": PromptDepthwiseConv2D,
    #         "calc_rad_error_mean": calc_rad_error_mean
    #     }
    # )
    # model.summary()

    batch_Size = 256
    with Live("dvceval", dvcyaml=False, save_dvc_exp=False) as live:
        # evaluate_binocular_extra_info(
        #     model, val_dataset, "val",
        #     tfrecord_creation_output["val_n_samples"],
        #     create_img=True, batch_size=batch_Size, live=live)
        evaluate_binocular_extra_info(
            model, test_dataset, "test",
            params["test_n_samples"],
            create_img=True, batch_size=batch_Size, live=live)
        # evaluate_binocular_extra_info(
        #     model, test_dataset, "test_raw",
        #     params["test_raw_n_samples"],
        #     create_img=True, batch_size=batch_Size, live=live)
        # evaluate_binocular_extra_info(
        #     model, train_dataset, "val_raw",
        #     params["val_raw_n_samples"],
        #     create_img=True, batch_size=batch_Size, live=live)
if __name__ == "__main__":
    main()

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
import tensorflow as tf
# tf.config.run_functions_eagerly(False)
import yaml
from dvclive import Live

from .utils import init_model
from .evaluate import evaluate_binocular_extra_info, evaluate_binocular
from . import dataset
from .. import app_config

def main():
    # Load parameters
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    with open('tfrecord_creation_output.yaml') as f:
        tfrecord_creation_output = yaml.safe_load(f)
    config = app_config.load_config()

    # os.environ["CUDA_VISIBLE_DEVICES"] = str(params["gpu"])
    app_config.select_tf_gpu_to_use(
        gpu_to_use=int(config['gpu_to_use']),
        # FIXME poner como antes
        # gpu_to_use=0,
        use_logs=False)

    # print("Loading val dataset...")
    # val_dataset = dataset.load_tfrecord_dataset(
    #     tfrecord_creation_output["val_dataset"],
    #     params["img_size"],
    #     8,
    #     1,
    #     False,
    #     False,
    # )

    print("Loading test dataset...")
    test_dataset = dataset.load_tfrecord_dataset(
        params["train"]["test_dataset"],
        params["train"]["img_size"],
        8,
        1,
        augment = False,
        shuffle = False,
        extra_info=True
    )

    # print("Loading train dataset...")
    # train_dataset = dataset.load_tfrecord_dataset(
    #     tfrecord_creation_output["train_dataset"],
    #     params["img_size"],
    #     8,
    #     1,
    #     False,
    #     False,
    # )

    print("Done.")

    # model_name = params["model_name"]
    # model_name = 'model_out_curated_val_clean'
    # model_name = params["test"]["model_name"]
    model_file = Path(params["test"]["model_path"]).resolve()
    model, _, _ = init_model(model_name=model_file.stem,
                             params=params["train"], training=False)
    # model_filename = str(Path('trained_models', f'{model_name}.h5'))
    # model_filename = os.path.join("dvcassets", "models", model_name + ".h5")
    model.load_weights(str(model_file), by_name=True)
    model.summary()

    with Live("dvceval", dvcyaml=False) as live:
        # evaluate(model, val_dataset, "val",
        #          tfrecord_creation_output["val_n_samples"], 128, live)
        evaluate_binocular(
            model, 
            test_dataset, 
            "test",
            n_samples=params["train"]["test_n_samples"],
            create_img=True,
            batch_size=128,
            live=live)
        # evaluate(model, train_dataset, "train",
        #          tfrecord_creation_output["train_n_samples"], 128, live)

if __name__ == "__main__":
    main()

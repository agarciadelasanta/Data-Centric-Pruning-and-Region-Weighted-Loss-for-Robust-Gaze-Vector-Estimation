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

import cv2
import numpy as np
import os
import yaml
import tqdm

from .. import app_config
# from modules.dataset import load_tfrecord_dataset
from .dataset import load_tfrecord_dataset


def draw_dataset(
    tfrecord_path,
    img_size,
    margin_size,
    data_check_n_samples,
    total_n_samples,
    augment,
    shuffle,
    data_check_path,
):
    dataset = load_tfrecord_dataset(
        tfrecord_path, img_size, margin_size, 1, augment, shuffle
    )

    os.makedirs(data_check_path, exist_ok=True)
    for idx, parsed_record in tqdm.tqdm(enumerate(dataset.take(total_n_samples))):
        (x1, x2, x3), y = parsed_record

        if x1.shape[3] < 3 or x2.shape[3] < 3 or x3.shape[1] < 3 or y.shape[1] < 3:
            print("ERROR")
            print(
                "idx: {} x1: {}, x2: {}, x3: {}, y: {}".format(
                    idx,
                    x1.shape,
                    x2.shape,
                    x3.shape,
                    y.shape,
                )
            )

        if idx < data_check_n_samples:
            # print(
            #     "idx: {} x1: {}, x2: {}, x3: {}, y: {}".format(
            #         idx,
            #         x1.shape,
            #         x2.shape,
            #         x3.shape,
            #         y.shape,
            #     )
            # )

            l_eye_img = np.array(x1[0].numpy() * 255, "uint8")
            r_eye_img = np.array(x2[0].numpy() * 255, "uint8")
            head_rot = x3[0].numpy()
            eye_gaze = y[0].numpy()

            combo_image = cv2.hconcat([l_eye_img, r_eye_img])
            combo_image = cv2.cvtColor(combo_image, cv2.COLOR_RGB2BGR)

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
            vector_pt2_eye_gaze = (
                int(vector_pt1[0] + eye_gaze[0] * vector_length + 0.5),
                int(vector_pt1[1] + eye_gaze[1] * vector_length + 0.5),
            )
            cv2.arrowedLine(combo_image, vector_pt1, vector_pt2_eye_gaze, (255, 0, 0), 4)

            sample_img_path = os.path.join(
                data_check_path,
                str(idx) + ".jpg",
            )
            cv2.imwrite(sample_img_path, combo_image)
            print("Sample path: " + sample_img_path)
            
    print("Done.")


def main():
    # Load parameters
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    with open('tfrecord_creation_output.yaml') as f:
        tfrecord_creation_output = yaml.safe_load(f)
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(params["data"]["gpu"])
    config = app_config.load_config()
    app_config.select_tf_gpu_to_use(
        gpu_to_use=int(config["gpu_to_use"]),
        # gpu_to_use=int(params["data"]["gpu"]),
        use_logs=False)
    # BUG need to implement this correctly with the new way of loading tfrecords from fiftyone tags
    draw_dataset(
        tfrecord_creation_output["train_dataset"],
        params["data"]["img_size"],
        params["data"]["margin_size"],
        params["data"]["data_check_n_samples"],
        tfrecord_creation_output["train_n_samples"],
        False,
        False,
        params["data"]["train_data_check_path"],
    )
    draw_dataset(
        tfrecord_creation_output["val_dataset"],
        params["data"]["img_size"],
        params["data"]["margin_size"],
        params["data"]["data_check_n_samples"],
        tfrecord_creation_output["val_n_samples"],
        False,
        False,
        params["data"]["val_data_check_path"],
    )
    draw_dataset(
        params["train"]["test_dataset"],
        params["data"]["img_size"],
        params["data"]["margin_size"],
        params["train"]["test_n_samples"],
        False,
        False,
        params["data"]["test_data_check_path"],
    )


if __name__ == "__main__":
    main()

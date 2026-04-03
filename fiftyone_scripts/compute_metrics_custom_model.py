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
from .. import app_config, utils

gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "torch"
# os.environ["FIFTYONE_DB_ARGS"] = "--wiredTigerCacheSizeGB 0.25"
# os.environ["FIFTYONE_DB_PORT"] = "27100"

import fiftyone as fo
import fiftyone.zoo as foz
import fiftyone.brain as fob
import fiftyone.core.collections as foc
from fiftyone import ViewField as F #import fiftyone.ViewField as F


import numpy as np
import yaml
from tqdm import tqdm
import torch
import os
from PIL import Image
import onnxruntime as ort
import numpy.typing as npt
import cv2

from compute_metrics import (
    embeddings_visualization,
    #uniqueness,
    representativeness,
    reset_field_if_exists
)

from .. custom_fiftyone.custom_fiftyone import uniqueness, representativeness

def run_onnx_model(
    onnx_session: ort.InferenceSession,
    output_names: list[str],
    eye_patch_left_img: npt.ArrayLike,
    eye_patch_right_img: npt.ArrayLike,
    hpe_rotvec: npt.ArrayLike,
    left_eye_center: npt.ArrayLike,
    right_eye_center: npt.ArrayLike,
    eye_3d_center: npt.ArrayLike,
):
    # FIXME ver si hay algo más de preprocesado que hay que hacer antes de meterlo al modelo
    input_dict = {
        "l_eye_img": np.expand_dims(
            np.asarray(eye_patch_left_img, dtype=np.float32) / 255,
            axis=0
        ),
        "r_eye_img": np.expand_dims(
            np.asarray(eye_patch_right_img, dtype=np.float32) / 255,
            axis=0
        ),
        "head_rot": np.expand_dims(
            np.asarray(hpe_rotvec, dtype=np.float32),
            axis=0
        ),

        "left_eye_center": np.expand_dims(
            np.asarray(left_eye_center, dtype=np.float32),
            axis=0
        ),

        "right_eye_center": np.expand_dims(
            np.asarray(right_eye_center, dtype=np.float32),
            axis=0
        ),

        "eye_3d_center": np.expand_dims(
            np.asarray(eye_3d_center, dtype=np.float32),
            axis=0
        ),
    }

    # Request all outputs for robustness (calling with None returns all outputs)
    outputs = onnx_session.run(output_names, input_dict)

    # Ensure we have the expected number of outputs
    if len(outputs) < 3:
        raise RuntimeError(
            f"ONNX session returned {len(outputs)} outputs but 3 were expected. "
            f"Requested output names: {output_names}"
        )

    gaze_output: np.ndarray = outputs[0][0]
    embeddings_524: np.ndarray = outputs[1][0]
    embeddings_32: np.ndarray = outputs[2][0]

    return gaze_output, embeddings_524, embeddings_32

def annotate_emebedding_over_custom_model(dataset: fo.Dataset, session: ort.InferenceSession, n_iteration: int):
    print("Annotating dataset with model gaze vectors...")
    
    model_gaze_dirvec = f"model_gaze_dirvec_mae_{n_iteration}"
    custom_model_embedding_32 = f"custom_model_mae_32_{n_iteration}"
    custom_model_embedding_524 = f"custom_model_mae_524_{n_iteration}"

    outputs = session.get_outputs()
    output_names = [o.name for o in outputs]
    print(f"ONNX model output names: {output_names}")
    # Basic sanity check: require at least 3 outputs (gaze + 2 embedding tensors)
    # if len(output_names) < 3:
    #     print(f"[Error] ONNX model has {len(output_names)} outputs but at least 3 are required. Aborting annotation.")
    #     return
    for sample in dataset.iter_samples(progress=True, autosave=True):
        try:
            # Skip if already annotated
            # if sample.has_field(model_gaze_dirvec) and sample[model_gaze_dirvec] is not None:
            #     continue
            # if sample.has_field(custom_model_embedding_32) and sample[custom_model_embedding_32] is not None:
            #     continue

            # Get input fields
            l_img_path = sample["filepath_left"]
            r_img_path = sample["filepath_right"]
            head_rot = sample["gt_hpe_rotvec"]
            left_eye_center = sample["left_eye_center"]
            right_eye_center = sample["right_eye_center"]
            eye_3d_center = sample["eye_3d_center"]

            l_eye_img = cv2.imread(l_img_path)
            r_eye_img = cv2.imread(r_img_path)

            # If OpenCV couldn't read an image, skip this sample
            if l_eye_img is None or r_eye_img is None:
                raise ValueError(f"could not read left or right image: {l_img_path}, {r_img_path}")

            # Run inference
            pred_gaze, embeddings_524, embeddings_32 = run_onnx_model(
                session,
                output_names,
                l_eye_img,
                r_eye_img,
                head_rot,
                left_eye_center,
                right_eye_center,
                eye_3d_center,
            )

            sample[custom_model_embedding_32] = np.asarray(embeddings_32)
            sample[custom_model_embedding_524] = np.asarray(embeddings_524)

            # if sample.has_field(model_gaze_dirvec) and sample[model_gaze_dirvec] is not None:
            #     continue

            # Store output
            sample[model_gaze_dirvec] = np.asarray(pred_gaze)

        except Exception as e:
            print(f"[Warning] Skipping sample {sample.id} due to error: {e}")

def load_onnx_session(model_path: str) -> ort.InferenceSession:
    print(f"Loading ONNX model from {model_path}")
    return ort.InferenceSession(model_path)


if __name__ == "__main__":
    with open('params.yaml') as f:
        params = yaml.safe_load(f)
        
    gaze_estimator_config = app_config.load_config()

    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    # Load FiftyOne dataset
    print(f"Loading dataset: {dataset_name}")
    ds = fo.load_dataset(dataset_name)

    n_iteration = int(gaze_estimator_config["n_iteration"])

    selected_view = ds
    print(f"✅ Loaded all {selected_view.count()} samples")

    model_name = params["train"]["model_name"]  # Same used for evaluation

    model_onnx_filename = os.path.join("dvcassets", "models_onnx",  f"{model_name}_{n_iteration}.onnx")

    # Load model
    app_config.set_torch_gpu(0)
    target_gpu = gaze_estimator_config["gpu_to_use"]
    # onnx_session = app_config.set_onnx_model_with_gpu( # TODO ponerle mi modelo, comprobar que las capas son las que son
    #     model_onnx_filename,
    #     target_gpu,
    #     model_name=model_name,
    #     n_iteration = n_iteration
    # )

    # # TODO cuidado con tomar el sample view de las imágenes que queremos hacer.
    # # al principio sobre la completa, luego sobre las seleccionadas
    # annotate_emebedding_over_custom_model(dataset = selected_view, session = onnx_session, n_iteration = n_iteration)

    model_gaze_dirvec = f"model_gaze_dirvec_{n_iteration}"
    custom_model_embedding_32 = f"custom_model_embedding_32_{n_iteration}"
    custom_model_embedding_524 = f"custom_model_embedding_524_{n_iteration}"

    fields = [custom_model_embedding_32, custom_model_embedding_524]

    tag_names = ["eye_selection"]
    # embeddings_visualization(ds, embeddings_fields=fields, tag_names=tag_names)

    # tag_names = ["eye_selection", f"train_{n_iteration}"]
    # embeddings_visualization(ds, embeddings_fields=fields, tag_names=tag_names)

    # tag_names = ["eye_selection", f"val_{n_iteration}"]
    # embeddings_visualization(ds, embeddings_fields=fields, tag_names=tag_names)

    #eye_view = ds.match_tags(f"eye_selection")

    tag_names = ["eye_selection", f"mae_inlier_{n_iteration}"]
    #embeddings_visualization(ds, embeddings_fields=fields, tag_names=tag_names)

    # tag_names = ["eye_selection", f"mae_inlier_{n_iteration}", f"train_{n_iteration}"]
    # embeddings_visualization(ds, embeddings_fields=fields, tag_names=tag_names)

    # tag_names = ["eye_selection", f"mae_inlier_{n_iteration}", f"val_{n_iteration}"]
    # embeddings_visualization(ds, embeddings_fields=fields, tag_names=tag_names)

    eye_view = ds.match_tags(f"eye_selection")
    #eye_view = eye_view.match_tags(f"train_{n_iteration}")
    # tag_names = ["eye_selection"]
    # uniqueness(ds, embeddings_fields=fields, tag_names=tag_names)
    # representativeness(ds, embeddings_fields=fields, tag_names=tag_names)

    tag_names = ["eye_selection"]
    uniqueness(ds, embeddings_fields=fields, tag_names=tag_names, k=3)
    uniqueness(ds, embeddings_fields=fields, tag_names=tag_names, k=10)

    representativeness(
        samples=ds,
        embeddings_fields=fields,
        tag_names=tag_names,          # or "" for all samples
        grid_width=params["train"]["grid_width"],
        grid_height=params["train"]["grid_height"],
        pitch_limits=(
            np.deg2rad(params["train"]["grid_pitch_limit_below_deg"]),
            np.deg2rad(params["train"]["grid_pitch_limit_over_deg"])
        ),
        yaw_limits=(
            np.deg2rad(params["train"]["grid_yaw_limit_below_deg"]),
            np.deg2rad(params["train"]["grid_yaw_limit_over_deg"])
        ),
        pitch_field="gt_gaze_pitch.value",
        yaw_field="gt_gaze_yaw.value",
        metric="cosine",                  # or "cosine"
    )

from pathlib import Path
import sys

import onnx

# HACK to import from higher level folders without package configuration
if not __package__:
    # Project dir will be top parent package
    levels_to_project_dir = 1
    current_file_path = Path(__file__).resolve()
    top_package_containing_folder = current_file_path.parents[levels_to_project_dir + 1]
    sys.path.insert(0, str(top_package_containing_folder))
    package_name_parts = current_file_path.parts[-2 - levels_to_project_dir:-1]
    __package__ = '.'.join(package_name_parts)

import fiftyone as fo
import onnxruntime as ort
from tqdm import tqdm
import fiftyone.core.labels as fol
import numpy as np
import numpy.typing as npt

from .create_fiftyone_dataset import work_json_and_get_prediction
from .. import app_config, utils


def add_embeddings(
    sample: fo.Sample,
    dataset_dir: Path,
    onnx_session: ort.InferenceSession,
    output_names: list[str],
):
    eye_patches_json_containing_folder = (
        (dataset_dir / sample['eye_patches_annotation_json'])
        .parent
    )

    full_img_json = (
        dataset_dir / sample['full_img_annotation_json'])

    (
        has_completed,
        full_img_annotation, eye_patches_annotation,
        eye_patches_json, gaze_output, embeddings_515, embeddings_32
    ) = work_json_and_get_prediction(
        onnx_session,
        output_names,
        eye_patches_json_containing_folder,
        full_img_json,)

    sample['base_model_embeddings_515'] = embeddings_515
    sample['base_model_embeddings_32'] = embeddings_32

def main():
    gaze_estimator_config = app_config.load_config()

    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])
    model_path = Path(gaze_estimator_config["model_path"])

    target_gpu = int(gaze_estimator_config['gpu_to_use'])
    app_config.set_torch_gpu(target_gpu)
    ort_session = app_config.set_onnx_model_with_gpu(model_path, target_gpu)

    output_names = [o.name for o in ort_session.get_outputs()]

    ds = fo.load_dataset(dataset_name)

    # inputs = session.get_inputs()
    # input_names = [i.name for i in inputs]
    # # ['l_eye_img', 'r_eye_img', 'head_rot']

    for sample in tqdm(ds):
        add_embeddings(
            sample,
            dataset_dir,
            ort_session,
            output_names,)
        sample.save()


if __name__ == '__main__':
    main()

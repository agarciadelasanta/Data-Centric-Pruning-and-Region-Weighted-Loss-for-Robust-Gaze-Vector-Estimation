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

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
import os
from glob import glob
import json
import fiftyone as fo
from tqdm import tqdm
import cv2
import fiftyone.core.labels as fol
import numpy as np
import numpy.typing as npt
import logging
import onnxruntime as ort

from .. import app_config, utils


def find_matching_eye_patches_folder(
    capture_session_dir: Path,
    mamu_original_images_dir: Path
):
    try:
        found_full_img_json = next(capture_session_dir.glob('*.json'))
    except StopIteration:
        return None

    # with open(str(found_full_img_json)) as f:
    #     json_dict = json.load(f)

    # try:
    #     img_res = json_dict["img_res"]
    # except KeyError:
    #     img_res = {'width': 1920, 'height': 1080}

    capture_session_user = found_full_img_json.parent.name
    target_eye_patches_folder_name = 'crops'
    target_eye_patches_dir = mamu_original_images_dir.parent / target_eye_patches_folder_name

    # capture_session_dir_relative_path = capture_session_dir.relative_to(
    #     mamu_original_images_dir)
    # capture_session_user = (
    #     capture_session_dir_relative_path.parents[-2]
    #     if len(capture_session_dir_relative_path.parents) > 1
    #     else capture_session_dir_relative_path
    # )

    target_session_name = capture_session_dir.name
    # target_session_name = json_dict['session_name']
    # target_session_name = found_full_img_json.name.split('_img')[0]

    try:
        found_eye_patches_json = next(
            (target_eye_patches_dir / capture_session_user).glob(f'{target_session_name}*.json'))
            # (target_eye_patches_dir / capture_session_user).rglob(f'{target_session_name}*.json'))
    except StopIteration:
        logging.warning(
            f'No matching JSON found for {found_full_img_json}')
        return None

    eye_patches_json_containing_dir = found_eye_patches_json.parent

    return eye_patches_json_containing_dir


def add_mae(sample):
    """
    Mean Angular Error (MAE).
    """
    gt_gaze_dirvec = sample['gt_gaze_dirvec']
    model_gaze_dirvec = sample['model_gaze_dirvec']
    # normalize vector
    model_gaze_dirvec /= np.linalg.norm(model_gaze_dirvec)

    # Mean Angular Error: https://github.com/erkil1452/gaze360/issues/48
    clipped_dot_product = np.clip(
        np.dot(gt_gaze_dirvec, model_gaze_dirvec), -1.0, 1.0)
    mae = np.arccos(clipped_dot_product)
    sample['MAE_base_model'] = float(np.rad2deg(mae))


def add_labels_for_V2(sample, eye_patches_annotation_json):
    sample['left_eye_center'] = np.asarray(
        eye_patches_annotation_json['leftEyeCenter'])
    sample['right_eye_center'] = np.asarray(
        eye_patches_annotation_json['rightEyeCenter'])
    sample['eye_3d_center'] = np.asarray(
        eye_patches_annotation_json['eye3DCenter'])
    # session_id is the session label
    # user_id is the user_hash label
    # img_id is the image name (from filename)


def add_gaze_and_hpe_vectors(sample, eye_patches_annotation):
    sample['gt_gaze_dirvec'] = np.asarray(
        eye_patches_annotation['gaze'])
        # full_img_annotation['gaze']['vector'])

    sample['gt_hpe_rotvec'] = np.asarray(eye_patches_annotation['rotation'])
    # sample['gt_hpe_rotvec'] = np.asarray(full_img_annotation['hpe']['6d'][:3])


def add_user_hash(sample: fo.Sample):
    sample['user_hash'] = fol.Classification(
        label=Path(sample['full_img_annotation_json']).parents[-3].name)


def add_patch_size_classification(sample: fo.Sample):
    sample['patch_size_class'] = fol.Classification(
        label=Path(sample['eye_patches_annotation_json']).parents[-2].name)


def add_session_name(sample: fo.Sample):
    sample['session_name'] = fol.Classification(
        label=Path(sample['full_img_annotation_json']).parent.name)
        # label=Path(sample['full_img_annotation_json']).name.split('_img')[0])


def add_image_center(sample):
    sample['image_center'] = fol.Keypoint(
        label='image_center',
        points=[
            [0.5, 0.5]
        ])


def add_gaze_vectors_ground_truth(sample: fo.Sample):
    """
    Function to add gaze vectors to fiftyone visualization.
    Use sample.save() to save the changes if looping a Dataset or SampleCollection.
    """

    gt_gaze_dirvec = sample['gt_gaze_dirvec']

    gt_gaze_pitch, gt_gaze_yaw = utils.gaze_dirvec2angles(
        gt_gaze_dirvec)

    sample['gt_gaze_pitch'] = fol.Regression(
        value=gt_gaze_pitch)
    sample['gt_gaze_yaw'] = fol.Regression(
        value=gt_gaze_yaw)

    # Set norm to 0.5 for placing it in the image at the center
    fixed_gt_gaze_proj_x, fixed_gt_gaze_proj_y = gt_gaze_dirvec[:2] / 2

    sample['gt_gaze_line'] = fol.Polyline(
        label='gaze_line',
        points=[[
            (.5, .5),
            # Correct fixed_gt_gaze_proj_x for the composite visualization
            (float(.5 + fixed_gt_gaze_proj_x / 2), float(.5 + fixed_gt_gaze_proj_y))
        ]]
    )


def add_gaze_vectors_prediction(sample: fo.Sample):
    """
    Function to add gaze vectors to fiftyone visualization.
    Use sample.save() to save the changes if looping a Dataset or SampleCollection.
    """

    model_gaze_dirvec = sample['model_gaze_dirvec']
    # normalize vector
    model_gaze_dirvec /= np.linalg.norm(model_gaze_dirvec)

    model_gaze_pitch, model_gaze_yaw = utils.gaze_dirvec2angles(
        model_gaze_dirvec)

    sample['model_gaze_pitch'] = fol.Regression(
        value=model_gaze_pitch)
    sample['model_gaze_yaw'] = fol.Regression(
        value=model_gaze_yaw)

    # Set module to 0.5 for placing it in the image at the center
    fixed_gt_gaze_proj_x, fixed_gt_gaze_proj_y = model_gaze_dirvec[:2] / 2

    sample['model_gaze_line'] = fol.Polyline(
        label='gaze_line',
        points=[[
            (.5, .5),
            # Correct fixed_gt_gaze_proj_x for the composite visualization
            (float(.5 + fixed_gt_gaze_proj_x / 2), float(.5 + fixed_gt_gaze_proj_y))
        ]]
    )


def add_hpe_rot_vector(sample: fo.Sample):
    gt_hpe_rotvec = sample['gt_hpe_rotvec']

    gt_hpe_pitch, gt_hpe_yaw, gt_hpe_roll = utils.hpe_rotvec2angles(
        gt_hpe_rotvec, include_roll=True)

    sample['gt_hpe_pitch'] = fol.Regression(
        value=gt_hpe_pitch)
    sample['gt_hpe_yaw'] = fol.Regression(
        value=gt_hpe_yaw)
    sample['gt_hpe_roll'] = fol.Regression(
        value=gt_hpe_roll)

    gt_gaze_dirvec = utils.hpe_angles2dirvec(gt_hpe_pitch, gt_hpe_yaw)

    fixed_gt_hpe_proj_x, fixed_gt_hpe_proj_y = gt_gaze_dirvec[:2] / 2

    sample['gt_hpe_line'] = fol.Polyline(
        label='hpe_line',
        points=[[
            (.5, .5),
            # Correct fixed_gt_gaze_proj_x for the composite visualization
            (float(.5 + fixed_gt_hpe_proj_x / 2), float(.5 + fixed_gt_hpe_proj_y))
        ]]
    )


def add_hpe_trihedron(sample: fo.Sample):
    gt_hpe_rotvec = sample['gt_hpe_rotvec']

    (
        trihedron_x,
        trihedron_y,
        trihedron_z
    ) = utils.hpe_rotvec2trihedron_projection(gt_hpe_rotvec)

    gt_hpe_pitch, gt_hpe_yaw, gt_hpe_roll = utils.hpe_rotvec2angles(
        gt_hpe_rotvec, include_roll=True)

    sample['gt_hpe_pitch'] = fol.Regression(
        value=gt_hpe_pitch)
    sample['gt_hpe_yaw'] = fol.Regression(
        value=gt_hpe_yaw)

    sample['gt_hpe_trihedron_x_line'] = fol.Polyline(
        label='hpe_trihedron_line',
        points=[[
            (.5, .5),
            # Correct fixed_gt_gaze_proj_x for the composite visualization
            (float(.5 + trihedron_x[0] / 2), float(.5 + trihedron_x[1]))
        ]]
    )

    sample['gt_hpe_trihedron_y_line'] = fol.Polyline(
        label='hpe_trihedron_line',
        points=[[
            (.5, .5),
            # Correct fixed_gt_gaze_proj_x for the composite visualization
            (float(.5 + trihedron_y[0] / 2), float(.5 + trihedron_y[1]))
        ]]
    )

    sample['gt_hpe_trihedron_z_line'] = fol.Polyline(
        label='hpe_trihedron_line',
        points=[[
            (.5, .5),
            # Correct fixed_gt_gaze_proj_x for the composite visualization
            (float(.5 + trihedron_z[0] / 2), float(.5 + trihedron_z[0]))
        ]]
    )


def generate_sample(
    dataset_dir: Path,
    full_img_annotation: dict, eye_patches_annotation: dict,
    full_img_json: Path, eye_patches_json: Path,
    # gaze_output: npt.ArrayLike,
    # embeddings_515: npt.ArrayLike,
    # embeddings_32: npt.ArrayLike,
):
    # Target pixels are screen_pixels × screen zoom # TODO revisar

    eye_path_left_file: Path = (
        eye_patches_json.parent /
        eye_patches_annotation['name']
    ).with_stem(
        Path(eye_patches_annotation['name']).stem + '_l')

    target_image: Path = (
        eye_path_left_file)

    if not target_image.is_file():
        return None

    sample = fo.Sample(filepath=target_image)

    sample['full_img_annotation_json'] = str(full_img_json.relative_to(dataset_dir))
    sample['eye_patches_annotation_json'] = str(eye_patches_json.relative_to(dataset_dir))

    # Process image metadata, to get the width and height of the image
    # fom.compute_sample_metadata(sample)

    # Add other labels to sample
    sample['gt_gaze_pos_x'] = fol.Regression(
        value=full_img_annotation['pos']['x'])
    sample['gt_gaze_pos_y'] = fol.Regression(
        value=full_img_annotation['pos']['y'])
    
    add_gaze_and_hpe_vectors(sample, eye_patches_annotation)

    hpe_tran = eye_patches_annotation['position']

    sample['gt_hpe_tran_x'] = fol.Regression(value=hpe_tran[0])
        # value=full_img_annotation['hpe']['6d'][3])
    sample['gt_hpe_tran_y'] = fol.Regression(value=hpe_tran[1])
    sample['gt_hpe_tran_z'] = fol.Regression(value=hpe_tran[2])

    # sample['model_gaze_dirvec'] = np.asarray(gaze_output)
    # sample['base_model_embeddings_515'] = np.asarray(embeddings_515)
    # sample['base_model_embeddings_32'] = np.asarray(embeddings_32)

    add_user_hash(sample)
    # add_session_name(sample)
    add_image_center(sample)
    add_gaze_vectors_ground_truth(sample)
    # add_gaze_vectors_prediction(sample)
    add_hpe_rot_vector(sample)
    # add_hpe_trihedron(sample) # FIXME terminar implementación
    # add_data_split_tags(sample) # FIXME hay que meter dentro, pero fuera del bucle, necesito la SampleCollection
    # add_mae(sample)
    add_labels_for_V2(sample, eye_patches_annotation)

    sample['screen_orientation'] = fol.Classification(
        label=str(full_img_annotation['screen_orientation']))
        # label=str(eye_patches_annotation['enviroment_variables']['screen_orientation']))

    sample['screen_pixels_x'] = int(eye_patches_annotation['enviroment_variables']['screen_pixels'][0])
    sample['screen_pixels_y'] = int(eye_patches_annotation['enviroment_variables']['screen_pixels'][1])

    sample['image_resolution_x'] = int(eye_patches_annotation['enviroment_variables']['image_resolution'][0])
    sample['image_resolution_y'] = int(eye_patches_annotation['enviroment_variables']['image_resolution'][1])

    sample['device'] = fol.Classification(
        label=full_img_annotation['deviceSpecifications']['model'])

    sample['posCam_mm'] = np.asarray(
        eye_patches_annotation['enviroment_variables']['posCam_mm'])

    sample['look_at_point_x'] = int(
        eye_patches_annotation['lookAtPoint'][0])
    sample['look_at_point_y'] = int(
        eye_patches_annotation['lookAtPoint'][1])

    return sample


def run_onnx_model(
    onnx_session: ort.InferenceSession,
    output_names: list[str],
    eye_patch_left_img: npt.ArrayLike,
    eye_patch_right_img: npt.ArrayLike,
    hpe_rotvec: npt.ArrayLike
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
        )
    }

    outputs = onnx_session.run(output_names, input_dict)

    gaze_output: np.ndarray = outputs[0][0]
    embeddings_515: np.ndarray = outputs[1][0]
    embeddings_32: np.ndarray = outputs[2][0]
    return gaze_output, embeddings_515, embeddings_32


def work_json_and_get_prediction(
    eye_patches_json_containing_dir: Path,
    full_img_json: Path
) -> tuple[bool, dict, dict, Path]: #, np.ndarray, np.ndarray, np.ndarray]:
    # Load image and pose and patches
    has_completed = False
    false_return = has_completed, None, None, None #, None, None, None

    # Check that a matching JSON exists
    try:
        eye_patches_json = next(
            eye_patches_json_containing_dir.rglob(full_img_json.name))
    except StopIteration:
        logging.warning(
            f'JSON {full_img_json} not found in {eye_patches_json_containing_dir}')
        return false_return
    # if not full_img_json.exists():
    #     continue

    with open(str(eye_patches_json)) as jsf:
        eye_patches_annotation: dict = json.load(jsf)

    with open(str(full_img_json)) as jsf:
        full_img_annotation: dict = json.load(jsf)

    if not 'image' in full_img_annotation.keys():
        logging.warning(
            f"'image' key not found in full image json {full_img_json}")
        return false_return

    if not 'name' in eye_patches_annotation.keys():
        logging.warning(
            f"'name' key not found in eye patches json {eye_patches_json}")
        return false_return

    target_img_name = full_img_annotation['image']
    if target_img_name != eye_patches_annotation['name']:
        logging.warning(
            f"'image' and 'name' keys do not match between the full image json and the eye patches json (full image json: {eye_patches_json})")
        return false_return

    full_img_file: Path = full_img_json.parent / target_img_name
    eye_path_left_file: Path = (
        eye_patches_json.parent /
        target_img_name
    ).with_stem(
        Path(target_img_name).stem + '_l')

    eye_path_right_file: Path = (
        eye_patches_json.parent /
        target_img_name
    ).with_stem(
        Path(target_img_name).stem + '_r')

    if not full_img_file.is_file():
        logging.warning(
            f'Full image not found for full image json {full_img_json}')
        return false_return

    if not eye_path_left_file.is_file():
        logging.warning(
            f'Left eye patch not found for eye patch json {eye_patches_json}')
        return false_return

    if not eye_path_right_file.is_file():
        logging.warning(
            f'Right eye patch not found for eye patch json {eye_patches_json}')
        return false_return

    # eye_patch_left_img = cv2.imread(str(eye_path_left_file))
    # eye_patch_right_img = cv2.imread(str(eye_path_right_file))

    # # onnx_session = app_config.set_onnx_model_with_gpu(model_path, None, silent=True)
    # onnx_session = app_config.set_onnx_model_with_gpu(model_path, target_gpu, silent=True)
    # outputs = onnx_session.get_outputs()
    # output_names = [o.name for o in outputs]

    # gaze_output, embeddings_515, embeddings_32 = run_onnx_model(
    #     onnx_session,
    #     output_names,
    #     eye_patch_left_img,
    #     eye_patch_right_img,
    #     full_img_annotation["hpe"]["6d"][0:3])

    has_completed = True

    return (
        has_completed,
        full_img_annotation, eye_patches_annotation,
        eye_patches_json,) # gaze_output, embeddings_515, embeddings_32)


def main():
    # FIXME comprobar que sigue funcionando bien
    # Configure the logging
    logging.basicConfig(
        level=logging.WARNING,  # Set the logging level to WARNING
        filename='warnings.log',  # Specify the file to log to
        filemode='a',  # Append to the file if it exists
        format='%(asctime)s - %(levelname)s - %(message)s'  # Log format
    )

    gaze_estimator_config = app_config.load_config()

    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])
    # model_path = Path(gaze_estimator_config["model_path"])

    target_gpu = int(gaze_estimator_config['gpu_to_use'])

    app_config.set_torch_gpu(target_gpu)
    # onnx_session = app_config.set_onnx_model_with_gpu(model_path, target_gpu)
    # outputs = onnx_session.get_outputs()
    # output_names = [o.name for o in outputs]

    # inputs = session.get_inputs()
    # input_names = [i.name for i in inputs]
    # # ['l_eye_img', 'r_eye_img', 'head_rot']

    # # ['gaze']

    # TODO hacer que se pueda configurar en la config?
    # mamu_original_images_dir = Path(dataset_dir) / 'Mamu_alex'
    # mamu_original_images_dir = Path(dataset_dir) / 'Targets'
    mamu_original_images_dir = Path(dataset_dir) / 'Full_images'

    # Get the list of folders to explore, to enable tqdm progress bar
    # print('Explore items recursively to get subfolders')
    print('Get user folders')
    subfolders = []
    # for dirpath, dirnames, filenames in tqdm(os.walk(str(mamu_original_images_dir))):
    #     subfolders.append(Path(dirpath))
    # subfolders = [d for d in tqdm(
    #     mamu_original_images_dir.rglob('**/'))]
    # There are no subfolders in gazecapture, so no rglob
    subfolders = [d for d in 
        mamu_original_images_dir.iterdir() if d.is_dir()]
    # subfolders = [d for d in tqdm(mamu_original_images_dir.rglob(f'*{os.sep}'))]
    print(
        'Explore subfolders in full images path for sessions with '
        'matching images in the eye patches folder:')
    # Skips any folder that does not contain JSON files
    # Loop until a match of JSONs is found (for the case
    # that the first JSON does not have a match)
    explored_folders = []

    # with ThreadPoolExecutor(max_workers=32) as executor:
    #     explored_folders = [
    #         (capture_session_dir, eye_patches_containing_dir)
    #         for capture_session_dir, eye_patches_containing_dir in tqdm(
    #             executor.map(
    #                 lambda capture_session_dir: (
    #                     capture_session_dir,
    #                     find_matching_eye_patches_folder(
    #                         capture_session_dir, mamu_original_images_dir
    #                     )
    #                 ),
    #                 subfolders
    #             ),
    #             total=len(subfolders)
    #         )
    #         if eye_patches_containing_dir
    #     ]

    for capture_session_dir in tqdm(subfolders):
        (
            eye_patches_containing_dir
        ) = find_matching_eye_patches_folder(
            capture_session_dir,
            mamu_original_images_dir)
        if eye_patches_containing_dir:
            # The folder does contain JSONs, store the paths
            explored_folders.append(
                (capture_session_dir, eye_patches_containing_dir))
    
    explored_folders = sorted(explored_folders)

    # all_json_args = [
    #     (capture_session_dir, eye_patches_containing_dir, full_img_json)
    #     for capture_session_dir, eye_patches_containing_dir in tqdm(explored_folders)
    #     for full_img_json in capture_session_dir.glob('*.json')
    # ]

    # print(len(all_json_args))

    existing_dataset_names = fo.list_datasets()
    while dataset_name in existing_dataset_names:
        dataset_name += '_v2'
    ds = fo.Dataset(dataset_name)
    ds.persistent = True
    print(f'Process samples and update dataset with name "{dataset_name}":')
    # samples = []

    def process_json(args):
        capture_session_dir, eye_patches_containing_dir, full_img_json = args
        (
            is_processed,
            full_img_annotation,
            eye_patches_annotation,
            eye_patches_json,
        ) = work_json_and_get_prediction(
            # model_path, target_gpu,
            eye_patches_containing_dir, full_img_json)
        if not is_processed:
            return None
        sample = generate_sample(
            dataset_dir,
            full_img_annotation, eye_patches_annotation,
            full_img_json, eye_patches_json,
            # gaze_output, embeddings_515, embeddings_32
        )
        if sample is None:
            logging.warning(
                f'Sample image not found for json {full_img_json}')
            return None
        return sample

    CHUNK_SIZE  = 2_000
    MAX_WORKERS = 20

    def chunked_iterable(it, size):
        """Yield successive *lists* of length <= size."""
        it = iter(it)
        while True:
            chunk = list(islice(it, size))
            if not chunk:
                break
            yield chunk

    n_added = 0
    batch = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for capture_session_dir, eye_patches_containing_dir in (
            tqdm(explored_folders, desc="Processing folders", unit="folder")
        ):
            # Genera los (capture_dir, eye_dir, full_img_json) de esta carpeta
            jobs_iter = (
                (capture_session_dir,
                eye_patches_containing_dir,
                full_img_json)
                for full_img_json in Path(capture_session_dir).glob("*.json")
            )

            # Procesa en trozos para limitar RAM
            for chunk in chunked_iterable(jobs_iter, CHUNK_SIZE):
                with tqdm(total=len(chunk)) as pbar:
                    futures = [executor.submit(process_json, args) for args in chunk]
                    for future in as_completed(futures):
                        sample = future.result()
                        if sample is not None:
                            batch.append(sample)
                        pbar.update()

            # Guarda lo procesado de la carpeta y limpia el buffer
            ds.add_samples(batch)
            n_added += len(batch)
            batch.clear()
            print(f'✓ {capture_session_dir.name}')

    if n_added == 0:
        raise FileNotFoundError(
            "No JSONs found in target patch images folder and subfolders.")

    # for capture_session_dir, eye_patches_containing_dir in tqdm(explored_folders):
    #     # Loop the JSONs in the target eye patches folder
    #     for full_img_json in capture_session_dir.glob('*.json'):
    #         (
    #             is_processed,
    #             full_img_annotation,
    #             eye_patches_annotation,
    #             eye_patches_json,
    #             gaze_output,
    #             embeddings_515,
    #             embeddings_32,
    #         ) = work_json_and_get_prediction(
    #             onnx_session, output_names, eye_patches_containing_dir, full_img_json)
    #         if not is_processed:
    #             # Warnings are inside the work_json method
    #             continue

    #         sample = generate_sample(
    #             dataset_dir,
    #             full_img_annotation, eye_patches_annotation,
    #             full_img_json, eye_patches_json,
    #             gaze_output, embeddings_515, embeddings_32,)
    #         if sample is None:
    #             logging.warning(
    #                 f'Sample image not found for json {full_img_json}')
    #             continue

    #         # samples.append(sample)
    #         ds.add_sample(sample)

    if ds.count() == 0:
        # No sample was created, so no JSON file was found
        raise FileNotFoundError(
            'No JSONs found in target patch images folder and subfolders.')
    
    print(f'{ds.name} has been successfully created!')

    # ds.add_samples(samples)


if __name__ == '__main__':
    main()

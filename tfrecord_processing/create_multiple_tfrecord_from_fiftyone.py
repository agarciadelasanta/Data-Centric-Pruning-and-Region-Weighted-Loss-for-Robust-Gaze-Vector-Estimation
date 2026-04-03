# add at the very top, before other imports that may touch DBs
# This prevents 'MongoClient opened before fork' warnings with new threads when
# using the ThreadPoolExecutor
import multiprocessing as mp
mp.set_start_method("spawn", force=True)

from pathlib import Path
import sys
import fiftyone as fo
import fiftyone.core.collections as foc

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
import yaml 
from datetime import datetime
from .tfrecord_manipulation_from_fiftyone import process_from_fiftyone
from .tfrecord_manipulation import process, extract_number_from_string, check_tfrecord
from .. import app_config

import warnings
warnings.filterwarnings(
    "ignore",
    message="The pynvml package is deprecated.*",
    category=FutureWarning,
    module="dvclive.monitor_system",
)

def create_pipeline_link_file(
    output_train_file_path: str,
    n_samples_train: int,
    output_val_file_path: str,
    n_samples_val: int,    
    output_test_file_path: str="",
    n_samples_test: int=-1
):
    tfrecord_creation_output = {}

    tfrecord_creation_output['dataset_datetime'] = str(datetime.now())

    tfrecord_creation_output['train_dataset'] = output_train_file_path
    tfrecord_creation_output['train_n_samples'] = n_samples_train

    # FIXME verificar si es train o val
    tfrecord_creation_output['val_dataset'] = output_val_file_path
    tfrecord_creation_output['val_n_samples'] = n_samples_val

    if output_test_file_path != "" and n_samples_test != -1:
        tfrecord_creation_output['test_dataset'] = output_test_file_path
        tfrecord_creation_output['test_n_samples'] = n_samples_test

    with open('tfrecord_creation_output.yaml', 'w') as f:
        yaml.safe_dump(tfrecord_creation_output, f)

def tfrecords_from_fiftyone_tag(
    samples: foc.SampleCollection,
    tag_name: str | None,
    n_iteration: int,
    filter_out_non_eyes: bool,
    filter_out_mae: bool,
    filter_out_uniqueness: bool,
    filter_out_representativeness: bool,
    config: dict,
    cluster_id: int,
    tf_record_name: str | None,
    reset_tfrecord: bool = False,
):
    # print(f'full_tf_dir: {full_tf_file}')

    # pattern_matches = [f for f in Path(
    #     tf_folder_path).glob(f'{tag_name}_n*.tfrecord')]
    
    # pattern_match = None
    if tf_record_name is None:
        tf_record_name = tag_name
    
    tf_folder_path = f"{config['tf_folder_path']}"

    if filter_out_non_eyes:
        tf_record_name = f"{tf_record_name}_f"
    else:
        tf_record_name = tf_record_name
    
    if filter_out_mae:
        tf_record_name = f"{tf_record_name}_m"

    if filter_out_uniqueness:
        tf_record_name = f"{tf_record_name}_u"
    
    if filter_out_representativeness:
        tf_record_name = f"{tf_record_name}_r"

    
    gaze_estimator_config = app_config.load_config()

    # FIXME cambiar el código para que no cargue nada de FiftyOne si ya hay tfrecords y coinciden y se comprueban
    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    print(f'Number of samples in view before filtering: {samples.count()}')
    if tag_name is None:
        version_view: fo.DatasetView = samples.view()
        tag_name = 'all'
    else:
        version_view: fo.DatasetView = samples.match_tags(tag_name)

    print(f'Number of samples in view after tag filtering: {version_view.count()}')
    n_of_samples = version_view.count()

    if filter_out_non_eyes:
        version_view: fo.DatasetView = version_view.match_tags("eye_selection")
        samples_removed = n_of_samples - version_view.count()
        print(f'Number of samples in view after filter_out_non_eyes: {version_view.count()}, N of samples removed in ths step: {samples_removed}')
        n_of_samples = version_view.count()

    if filter_out_mae:
        version_view: fo.DatasetView = version_view.match_tags(f"mae_inlier_{n_iteration}")
        samples_removed = n_of_samples - version_view.count()
        print(f'Number of samples in view after filter_out_mae: {version_view.count()}, N of samples removed in ths step: {samples_removed}')
        n_of_samples = version_view.count()

    if filter_out_uniqueness:
        version_view: fo.DatasetView = version_view.match_tags(f"uniqueness_inlier_{n_iteration}")
        samples_removed = n_of_samples - version_view.count()
        print(f'Number of samples in view after filter_out_uniqueness: {version_view.count()}, N of samples removed in ths step: {samples_removed}')
        n_of_samples = version_view.count()

    if filter_out_representativeness:
        version_view: fo.DatasetView = version_view.match_tags(f"representativeness_inlier_{n_iteration}")
        samples_removed = n_of_samples - version_view.count()
        print(f'Number of samples in view after filter_out_representativeness: {version_view.count()}, N of samples removed in ths step: {samples_removed}')
        n_of_samples = version_view.count()

    n_of_samples = version_view.count()
    print(f'Final number of samples to be written in tfrecord: {n_of_samples}, with a total removed of {samples.count() - n_of_samples}')
    pattern_match = None

    if not reset_tfrecord:
        for count, pattern_match in enumerate(
            Path(tf_folder_path).glob(f'{tf_record_name if tf_record_name is not None else "all"}_n{n_of_samples}.tfrecord')
        ):
            if count > 0:
                raise RuntimeError(
                    'Multiple tfrecord files found for the given tag name')
        
    if pattern_match is None:
   
        full_tf_file = Path(tf_folder_path) / (tf_record_name + ".tfrecord")

        print(f'Will write tfrecord for tag name: "{tf_record_name}" with n_iteration: {n_iteration} and the number of samples: {len(version_view)}')
        n_of_samples = process_from_fiftyone(
            version_view, dataset_dir, full_tf_file,
            rename_file=True, shuffle=True, cluster_id=cluster_id)
        full_tf_file_with_n_samples = (
            full_tf_file
            .with_stem(f'{full_tf_file.stem}_n{n_of_samples}')
        )
    else:
        full_tf_file_with_n_samples = pattern_match
        print(f'tfrecord file found: "{full_tf_file_with_n_samples}"')
        n_of_samples = extract_number_from_string(
            str(full_tf_file_with_n_samples))

        if n_of_samples is not None:
            valid_tfrecord = check_tfrecord(str(full_tf_file_with_n_samples))

            if not (valid_tfrecord):
                print(
                    "Error writting tf record: "
                    + str(full_tf_file_with_n_samples))

    return str(full_tf_file_with_n_samples.resolve()), n_of_samples


def from_fiftyone_old(version_tag_name: str | None, config: dict):
    import fiftyone as fo
    import fiftyone.core.collections as foc
    from fiftyone import ViewField as F

    from .tfrecord_manipulation_from_fiftyone import process_from_fiftyone


    # config = app_config.load_config()
    # dataset_path = config['dataset_dir']
    tf_folder_path = config['tf_folder_path']

    gaze_estimator_config = app_config.load_config()

    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)

    if version_tag_name is None:
        version_view: fo.DatasetView = ds.view()
    else:
        version_view: fo.DatasetView = ds.match_tags(version_tag_name)

    # FIXME hay que hacer grupos por usuario (si es todo un mismo usuario, entonces de cada sesión)

    target_eye_patch_json_paths = version_view.values('eye_patches_annotation_json')
    # target_eye_patch_json_paths = []
    # for sample in view:
    #     target_eye_patch_json_paths.append(
    #         sample['eye_patches_annotation_json'])

    user_hashes = version_view.values('user_hash.label')
    unique_user_hashes: list[str] = list(set(user_hashes))
    use_sessions_as_users = False
    if len(unique_user_hashes) == 1:
        # Use sessions as users
        use_sessions_as_users = True
        user_hashes = version_view.values('session_name.label')
        unique_user_hashes: list[str] = list(set(user_hashes))
        if len(unique_user_hashes) == 1:
            raise RuntimeError('Only one user and one session found in dataset. Cannot split dataset.')

    eye_patches_jsons_per_user = {}
    for user_hash in unique_user_hashes:
        key = 'session_name.label' if use_sessions_as_users else 'user_hash.label'
        user_view: fo.DatasetView = version_view.match(F(key) == user_hash)
        eye_patches_jsons_per_user[user_hash] = user_view

    # for sample in version_view:
    #     user_hash = sample['user_hash.label']
    #     filepath = sample['filepath']
    #     user['filepath']

    # TODO aquí metemos un filtro leyendo un archivo para comprobar que solamente escogemos los paths de imágenes que hemos
    # decidido con fiftyone

    # for folders in os.walk(dataset_path):
    #     for folder in folders[1]:
    for user_hash in unique_user_hashes:
        user_samples: foc.SampleCollection = eye_patches_jsons_per_user[user_hash]
        # full_dataset_dir = dataset_dir / user_hash
        # print(f'full_dataset_dir: {full_dataset_dir}')
        full_tf_file = Path(tf_folder_path) / (user_hash + ".tfrecord")
        print(f'full_tf_dir: {full_tf_file}')

        if not full_tf_file.exists():
            n_of_samples = process_from_fiftyone(
                user_samples, dataset_dir, full_tf_file,
                rename_file=True, shuffle=True)
        else:
            n_of_samples = extract_number_from_string(str(full_tf_file))

            if n_of_samples != None:
                valid_tfrecord = check_tfrecord(str(full_tf_file))

                if not (valid_tfrecord):
                    print("Error writting tf record: " + str(full_tf_file))
    return


def from_folder():
    config = app_config.load_config()
    dataset_path = config['dataset_dir']
    tf_folder_path = config['tf_folder_path']

    for folders in os.walk(dataset_path):
        for folder in folders[1]:
            full_dataset_path = os.path.join(dataset_path,folder)
            full_tf_path = os.path.join(tf_folder_path, folder + ".tfrecord")
            full_zip_path = os.path.join(dataset_path,folder)
            print(full_dataset_path)
            
            if not os.path.exists(full_tf_path):
                n_of_samples = process(full_dataset_path, full_tf_path, rename_file=True, shuffle=True)
                
                # if not(os.path.exists(full_zip_path + '.tar')):
                #     archived = shutil.make_archive(full_zip_path, 'tar', full_dataset_path)

                #     if os.path.exists(full_zip_path):
                #         print("Created: " + full_zip_path + '.tar')
                #         shutil.rmtree(full_dataset_path, ignore_errors=True)
                #     else: 
                #         print("ZIP file not created")
            else:
                n_of_samples = extract_number_from_string(full_tf_path)

                if n_of_samples != None:
                    valid_tfrecord = check_tfrecord(full_tf_path)
                    
                    if not(valid_tfrecord):
                        print("Error writting tf record: " + full_tf_path)
    return


######### *** USE main_create_tfrecords_from_fiftyone.py instead *** #########

# if __name__ == '__main__':
#     # No noticeable difference for using GPU vs CPU for this script
#     # gpu_to_use = 0
#     config = app_config.load_config()
#     gpu_to_use = config['gpu_to_use']
#     # gpu_to_use = None
#     use_logs = False
#     app_config.select_tf_gpu_to_use(gpu_to_use, use_logs)

#     # version_tag_name = 'DV1.2'
#     version_tag_name = 'training_test'
#     from_fiftyone_tag(version_tag_name, config)

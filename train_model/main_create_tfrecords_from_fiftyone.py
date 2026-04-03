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

import yaml
import fiftyone as fo

from .. import app_config


# from_fiftyone_old as tfrecords_from_fiftyone, \
# from ..tfrecord_processing.join_tfrecord import \
#     main as join_tfrecords
# from ..tfrecord_processing.split_train_test_tfrecord import \
#     main as split_train_test


# def set_new_params_for_training(
#     output_train_file_path: str,
#     n_samples_train: int,
#     output_test_file_path: str,
#     n_samples_test: int
# ):
#     with open('params.yaml') as f:
#         params = yaml.safe_load(f)

#     params['train']['dataset_datetime'] = str(datetime.now())

#     params['train']['train_dataset'] = output_train_file_path
#     params['train']['train_n_samples'] = n_samples_train

#     params['train']['val_dataset'] = output_test_file_path
#     params['train']['val_n_samples'] = n_samples_test

#     with open('params.yaml', 'w') as f:
#         yaml.safe_dump(params, f)





if __name__ == '__main__':
    # No noticeable difference for using GPU vs CPU for this script
    # gpu_to_use = 0
    config = app_config.load_config()
    with open('params.yaml') as f:
        params = yaml.safe_load(f)["data"]

    dataset_dir = Path(config["dataset_dir"]).resolve()
    dataset_name = str(config["dataset_name"])
    fiftyone_json_dir = Path(config["fiftyone_json_dir"]).resolve()
    model_path = Path(config["model_path"]).resolve()

    gpu_to_use = int(config['gpu_to_use'])
    use_logs = False
    # app_config.set_torch_gpu(gpu_to_use)
    app_config.select_tf_gpu_to_use(gpu_to_use, use_logs)

    # Imports tensorflow
    from ..tfrecord_processing.create_multiple_tfrecord_from_fiftyone import \
        tfrecords_from_fiftyone_tag, create_pipeline_link_file

    # FIXME hay que usar la función de tfrecord desde fiftyone, y tomar la tag de train o test en cada una
    # Esas tags ya estarán preparadas en FiftyOne.
    # Hay que documentar la preparación de los splits en FiftyOne.
    # Hay que hacer una función para hacer los splits en fiftyOne. Pero esta función debe ejecutarse desde el notebook.
    n_iteration = config["n_iteration"]
    train_dataset = params["train_dataset_tag"]
    train_dataset_tag = f"{train_dataset}_{n_iteration}"
    val_dataset = params["val_dataset_tag"]
    val_dataset_tag = f"{val_dataset}_{n_iteration}"

    Path(config['tf_folder_path']).mkdir(parents=True, exist_ok=True)
    ds = fo.load_dataset(dataset_name)
    
    filter_out_mae = False
    filter_out_uniqueness = False
    filter_out_representativeness = False
    filter_out_non_eyes = False
    reset_tfrecord = False

    (
        output_train_file_path,
        n_samples_train
    ) = tfrecords_from_fiftyone_tag(ds, 
                            tag_name=train_dataset_tag, 
                            n_iteration=n_iteration,
                            filter_out_mae=filter_out_mae, 
                            filter_out_uniqueness=filter_out_uniqueness, 
                            filter_out_representativeness=filter_out_representativeness,
                            filter_out_non_eyes=filter_out_non_eyes,
                            config=config, 
                            cluster_id=0,
                            tf_record_name=train_dataset_tag,
                            reset_tfrecord=reset_tfrecord)


    (
        output_val_file_path,
        n_samples_val
    ) = tfrecords_from_fiftyone_tag(ds, 
                            tag_name=val_dataset_tag, 
                            n_iteration=n_iteration,
                            filter_out_mae=filter_out_mae, 
                            filter_out_uniqueness=filter_out_uniqueness, 
                            filter_out_representativeness=filter_out_representativeness,
                            filter_out_non_eyes=filter_out_non_eyes,
                            config=config, 
                            cluster_id=1,
                            tf_record_name=val_dataset_tag,
                            reset_tfrecord=reset_tfrecord)

    assert n_samples_val > 0, f"n_samples_val: {n_samples_val}"
    assert n_samples_train > 0, f"n_samples_train: {n_samples_train}"

    create_pipeline_link_file(
        output_train_file_path,
        n_samples_train,
        output_val_file_path,
        n_samples_val)

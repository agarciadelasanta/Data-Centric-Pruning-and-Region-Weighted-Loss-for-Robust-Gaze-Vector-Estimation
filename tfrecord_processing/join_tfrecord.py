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

from .tfrecord_manipulation import join_and_rename_tfrecord
from .. import app_config


def main(config):
    # List of TFRecord files
    tf_folder = Path(config['tf_folder_path']).resolve()

    tfrecord_file_paths = []

    #for folders in os.walk(tf_folder_path):
    # for tfrecord_file in glob(str(tf_folder / '*.tfrecord')):
    for tfrecord_file_path in tf_folder.glob('*.tfrecord'):
        tfrecord_file_paths.append(str(tfrecord_file_path))

    # Define the output TFRecord file
    # name = os.path.basename(os.path.normpath(tf_folder))
    # output_file = tf_folder + "/../" + name + ".tfrecord"
    # name = tf_folder.name
    # output_file_path = str(tf_folder.parent / (name + '.tfrecord'))
    # output_file_path = str(tf_folder) + '.tfrecord'
    full_tfrecord_dir = tf_folder / 'full_tfrecord'
    full_tfrecord_dir.mkdir(parents=False, exist_ok=True)
    output_file_path = str(
        full_tfrecord_dir / (tf_folder.name + '.tfrecord'))
    rename_file = True

    join_and_rename_tfrecord(
        tfrecord_file_paths, output_file_path, rename_file=rename_file)

    # valid_tfrecord = False
    # while not valid_tfrecord:
    #     n_samples = write_tfrecord_from_tfrecods(tfrecord_file_paths, output_file_path)
    #     valid_tfrecord = check_tfrecord(output_file_path)
    #     if not valid_tfrecord:
    #         print("Error writting tf record: " + output_file_path)

    # if rename_file:
    #     rename_tf_record(output_file_path, n_samples)

    # print('Success!')


if __name__ == '__main__':
    # gpu_to_use = 0
    config = app_config.load_config()
    gpu_to_use = config['gpu_to_use']
    app_config.select_tf_gpu_to_use(gpu_to_use)
    main(config)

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

import re
from glob import glob
import os

from .tfrecord_manipulation import write_splited_tfrecord_from_tfrecords
from .. import app_config


def main(config):
    # List of TFRecord files
    tf_folder = Path(config['tf_folder_path']).resolve()

    # tf_folder /= 'full_tfrecord'

    # tfrecord_file_paths = []

    # List of TFRecord files and extracted values
    tfrecord_files = []
    extracted_values = []
    # Get list of TFRecord files
    for tfrecord_file in glob(str(tf_folder) + '/*.tfrecord'):
        # Extract the file name (without path)
        file_name = os.path.basename(tfrecord_file)
        
        # Perform regex operation to extract the value between `_n` and `.tfrecord`
        match = re.search(r'_n(\d+)\.tfrecord$', file_name, re.IGNORECASE)
        if match:
            # Append the extracted value (as an integer) and file name
            extracted_values.append(int(match.group(1)))  # Convert to int for sorting
            tfrecord_files.append(tfrecord_file)

    # Calculate the sum of extracted values
    total_sum = sum(extracted_values)
    print(f"Total sum of extracted values: {total_sum}")

    split = 0.80
    min_numer_of_split = int(total_sum * split)

    # Combine files and values into a single list of tuples
    file_value_pairs = list(zip(extracted_values, tfrecord_files))

    # Sort by the extracted value
    file_value_pairs.sort(key=lambda x: x[0])

    # Separate the sorted TFRecord files and values
    sorted_extracted_values, sorted_tfrecord_files = zip(*file_value_pairs)
    sorted_tfrecord_files = list(sorted_tfrecord_files)

    # Define the output TFRecord file
    # name = os.path.basename(os.path.normpath(tf_folder))
    name = tf_folder.name
    tfrecord_splits_folder = tf_folder / 'splits'
    tfrecord_splits_folder.mkdir(parents=False, exist_ok=True)
    # output_train_file = tf_folder + "/../" + name + "_train.tfrecord"
    # output_test_file = tf_folder + "/../" + name + "_test.tfrecord"
    output_train_file_path = str(tfrecord_splits_folder / (name + "_train.tfrecord"))
    output_test_file_path = str(tfrecord_splits_folder / (name + "_test.tfrecord"))

    (
        final_train_file_path,
        n_samples_train,
        final_test_file_path,
        n_samples_test
    ) = write_splited_tfrecord_from_tfrecords(
        sorted_tfrecord_files, output_train_file_path, output_test_file_path, min_numer_of_split)

    print('Success!')

    return (
        final_train_file_path,
        n_samples_train,
        final_test_file_path,
        n_samples_test)


if __name__ == '__main__':
    # gpu_to_use = 0
    config = app_config.load_config()
    gpu_to_use = config['gpu_to_use']
    app_config.select_tf_gpu_to_use(gpu_to_use)
    main(config)

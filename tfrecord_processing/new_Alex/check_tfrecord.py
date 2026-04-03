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
from tfrecord_manipulation import parse_full_tfrecord
from glob import glob
import pandas as pd
import re


# FIXME arreglar
tf_folder_path = "tfrecords/current"
# tf_folder_path = R"D:\agarcia\irisbond\User_personalization\all\train"
#tf_folder_path = "D:\\Datasets_mamu_all\\Mamu_all_binocular_groupped_LR_tfrecord\\train"

tfrecord_files = []

#for folders in os.walk(tf_folder_path):
for tfrecord_file in glob(tf_folder_path+'/*.tfrecord'):
    tfrecord_files.append(tfrecord_file)

regex = r"n(\d+)"

file_name = "parsed_data.csv"
csv_exists = os.path.exists(file_name)
if csv_exists:
    os.remove(file_name)

for tfrecord_file in tfrecord_files:
    print("tfrecord_file: " + tfrecord_file)
    match = re.search(regex, tfrecord_file)

    if match:
        number_after_n = int(match.group(1))

    number_after_n = int(os.path.basename(tfrecord_file).split(".")[0].split("_n")[1])
    csv_exists = parse_full_tfrecord(tfrecord_file, n_samples=number_after_n, output_csv=file_name)

df = pd.read_csv(file_name)

df = df[["user_id", "session_id", "img_id"]]

# Check for duplicate rows in the entire DataFrame
duplicates = df[df.duplicated()]

# If you want to see the first occurrence of duplicates as well, you can include it
duplicates_all = df[df.duplicated(keep=False)]

#Number of lines
print("Number of lines:")
print(len(df))

# Display the duplicates
print("Duplicate Rows:")
print(duplicates_all)

# To see if there are any duplicate rows, you can simply print the number of duplicates
print("Number of duplicate rows:", duplicates_all.shape[0])



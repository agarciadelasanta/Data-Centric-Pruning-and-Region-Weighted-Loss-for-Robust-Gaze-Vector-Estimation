import os
from tqdm import tqdm
import random
import json
import tensorflow as tf
from pathlib import Path
import imagesize
import re
import pandas as pd


def _bytes_feature(value):
    """Returns a bytes_list from a string / byte."""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))



def _string_feature(value):
    """Returns a bytes_list from a string / byte."""
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value.encode('utf-8')]))


def _float_list_feature(value):
    """Returns a float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))


def _int64_feature(value):
    """Returns an int64 from a bool / enum / int / uint."""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def make_example(l_eye_img_str, r_eye_img_str, head_rot, left_eye_center, right_eye_center, eye_3d_center, eye_gaze, user_id, session_id, cluster_id, img_id):
    # Create a dictionary with features that may be relevant.
    feature = {
        "l_eye_img/encoded": _bytes_feature(l_eye_img_str),
        "r_eye_img/encoded": _bytes_feature(r_eye_img_str),
        "head_rot": _float_list_feature(head_rot),
        "left_eye_center": _float_list_feature(left_eye_center),
        "right_eye_center": _float_list_feature(right_eye_center),
        "eye_3d_center": _float_list_feature(eye_3d_center),
        "eye_gaze": _float_list_feature(eye_gaze), 
        "user_id": _string_feature(user_id),
        "session_id": _string_feature(session_id),
        "cluster_id": _int64_feature(cluster_id),
        "img_id": _string_feature(img_id),
        }

    return tf.train.Example(features=tf.train.Features(feature=feature))


def join_and_rename_tfrecord(tfrecord_files, output_file, rename_file: bool = True):
    valid_tfrecord = False
    while not valid_tfrecord:
        n_samples = write_tfrecord_from_tfrecods(tfrecord_files, output_file)
        valid_tfrecord = check_tfrecord(output_file, n_samples)
        if not valid_tfrecord:
            print("Error writting tf record: " + output_file)

    if rename_file:
        output_file = rename_tf_record(tfrecord_path=output_file, n_samples=n_samples)

    return output_file, n_samples


def store_samples_tfrecord_format(dataset_path, session_list = []):
    samples = []
    print("Reading data list...")
    for path in tqdm(Path(dataset_path).rglob("*.png")):
        l_eye_img_path = str(path.resolve())
        eye_id = l_eye_img_path[len(l_eye_img_path) - 5]
        
        if eye_id == "r":
            continue

        folder, l_eye_filename = os.path.split(l_eye_img_path)
        base_name = l_eye_filename[0 : len(l_eye_filename) - 6]
        r_eye_filename = base_name + "_r.png"
        r_eye_img_path = os.path.join(folder, r_eye_filename)

        json_path = os.path.join(folder, base_name + ".json")
        with open(json_path) as f:
            data = json.load(f)

        session_id = data["session_id"]

        if len(session_list) > 0:
            if not(session_id in session_list):
                continue
        head_rot = [data["rotation"][0],data["rotation"][1], data["rotation"][2]]
        left_eye_center = [data["leftEyeCenter"][0],data["leftEyeCenter"][1], data["leftEyeCenter"][2]]
        right_eye_center = [data["rightEyeCenter"][0],data["rightEyeCenter"][1], data["rightEyeCenter"][2]]
        eye_3d_center = [data["eye3DCenter"][0],data["eye3DCenter"][1], data["eye3DCenter"][2]]
        eye_gaze = data["gaze"]
        user_id = data["user_id"]
        session_id = data["session_id"]
        cluster_id = data["cluster_id"]
        img_id = data["name"]

        if not(os.path.exists(l_eye_img_path)) or not(os.path.exists(r_eye_img_path)):
            continue

        width_l, height_l = imagesize.get(l_eye_img_path)
        width_r, height_r = imagesize.get(r_eye_img_path)

        if (width_r == 0 or width_l == 0 or len(eye_gaze) < 3 or len(head_rot) < 3 or 
            len(left_eye_center) < 3 or len(right_eye_center) < 3 or len(eye_3d_center) < 3 or
            len(user_id) < 1 or len(session_id) < 1 or len(img_id) < 1 or len(img_id) < 1):
            continue
        
        samples.append(
            (
                l_eye_img_path,
                r_eye_img_path,
                head_rot,
                left_eye_center,
                right_eye_center,
                eye_3d_center,
                eye_gaze,
                user_id, 
                session_id, 
                cluster_id,
                img_id, 
            )
        )
    print("Done.")
    return samples


def write_tfrecord_from_samples(tfrecord_path, samples, shuffle):
    print("Writing tfrecord file...")

    if shuffle:
        random.shuffle(samples)

    os.makedirs(os.path.dirname(tfrecord_path), exist_ok=True)
    with tf.io.TFRecordWriter(tfrecord_path) as writer:
        for (
            l_eye_img_path,
            r_eye_img_path,
            head_rot,
            left_eye_center,
            right_eye_center,
            eye_3d_center,
            eye_gaze,
            user_id, 
            session_id, 
            cluster_id,
            img_id, 
        ) in tqdm(samples):
            # IMPORTANT: LEFT AND RIGHT FLIPPED HERE (PHYSICAL VS IMAGE SIDES)
            with open(l_eye_img_path, "rb") as f:
                l_eye_img_str = f.read()
            with open(r_eye_img_path, "rb") as f:
                r_eye_img_str = f.read()
            tf_example = make_example(
                l_eye_img_str=l_eye_img_str,
                r_eye_img_str=r_eye_img_str,
                head_rot=head_rot,
                left_eye_center=left_eye_center,
                right_eye_center=right_eye_center,
                eye_3d_center=eye_3d_center,
                eye_gaze=eye_gaze,
                user_id=user_id,
                session_id=session_id,
                cluster_id=cluster_id,
                img_id=img_id,
            )
            writer.write(tf_example.SerializeToString())
    print("Done.")


def rename_tf_record_with_group(tfrecord_file, group, n_samples):
    if isinstance(tfrecord_file, str):
        tfrecord_file = Path(tfrecord_file)

    new_tfrecord_file: Path = tfrecord_file.with_stem(
        f'{tfrecord_file.stem}_g{group}_n{n_samples}')

    if not new_tfrecord_file.exists():
        tfrecord_file.rename(new_tfrecord_file)

    new_filename_tfrecord = new_tfrecord_file.name
    print(f'File renamed to: {new_filename_tfrecord}')
    return new_filename_tfrecord


# def rename_tf_record_with_group(tfrecord_path, group, n_samples):
#     filename, file_extension = os.path.splitext(tfrecord_path)
#     filename_tfrecord = filename + "_g" + str(group)+ "_n" + str(n_samples) + '.tfrecord'
#     if not(os.path.exists(filename_tfrecord)):
#         os.rename(tfrecord_path, filename_tfrecord)

#     print("File renamed to: " + filename_tfrecord)
#     return filename_tfrecord


def rename_tf_record(tfrecord_file: Path | str, n_samples: int):
    if isinstance(tfrecord_file, str):
        tfrecord_file = Path(tfrecord_file)

    new_tfrecord_file: Path = tfrecord_file.with_stem(
        f'{tfrecord_file.stem}_n{n_samples}')

    if not new_tfrecord_file.exists():
        tfrecord_file.rename(new_tfrecord_file)

    new_filename_tfrecord = new_tfrecord_file.name
    print(f'File renamed to: {new_filename_tfrecord}')
    return new_filename_tfrecord


# def rename_tf_record(tfrecord_path, n_samples):
#     filename, file_extension = os.path.splitext(tfrecord_path)
#     filename_tfrecord = filename + "_n" + str(n_samples) + '.tfrecord'
#     if not(os.path.exists(filename_tfrecord)):
#         os.rename(tfrecord_path, filename_tfrecord)

#     print("File renamed to: " + filename_tfrecord)
#     return filename_tfrecord


def _parse_tfrecord():
    def parse_tfrecord(tfrecord):
        features = {
            "l_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
            "r_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
            "head_rot": tf.io.FixedLenFeature([3], tf.float32),
            "left_eye_center": tf.io.FixedLenFeature([3], tf.float32),
            "right_eye_center": tf.io.FixedLenFeature([3], tf.float32),
            "eye_3d_center": tf.io.FixedLenFeature([3], tf.float32),
            "eye_gaze": tf.io.FixedLenFeature([3], tf.float32),
            "user_id": tf.io.FixedLenFeature([], tf.string),
            "session_id": tf.io.FixedLenFeature([], tf.string),
            "cluster_id": tf.io.FixedLenFeature([], tf.int64), #, default_value=0),
            "img_id": tf.io.FixedLenFeature([], tf.string),
        }

        parsed_record = tf.io.parse_single_example(tfrecord, features)

        x1 = tf.image.decode_jpeg(parsed_record["l_eye_img/encoded"], channels=3)
        x2 = tf.image.decode_jpeg(parsed_record["r_eye_img/encoded"], channels=3)
        x3 = tf.cast(parsed_record["head_rot"], tf.float32)
        x4 = tf.cast(parsed_record["left_eye_center"], tf.float32)
        x5 = tf.cast(parsed_record["right_eye_center"], tf.float32)
        x6 = tf.cast(parsed_record["eye_3d_center"], tf.float32)
        x7 = tf.cast(parsed_record["user_id"], tf.string)
        x8 = tf.cast(parsed_record["session_id"], tf.string)
        x9 = tf.cast(parsed_record["cluster_id"], tf.int64)
        x10 = tf.cast(parsed_record["img_id"], tf.string)
        
        y = tf.cast(parsed_record["eye_gaze"], tf.float32)
        return (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), y

    return parse_tfrecord


def load_tfrecord_dataset(tfrecord_name, batch_size, shuffle=False, buffer_size=10240):
    """load dataset from tfrecord"""
    feature_description = {
        "l_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
        "r_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
        "head_rot": tf.io.FixedLenFeature([3], tf.float32),
        "left_eye_center": tf.io.FixedLenFeature([3], tf.float32),
        "right_eye_center": tf.io.FixedLenFeature([3], tf.float32),
        "eye_3d_center": tf.io.FixedLenFeature([3], tf.float32),
        "eye_gaze": tf.io.FixedLenFeature([3], tf.float32),
        "user_id": tf.io.FixedLenFeature([], tf.string),
        "session_id": tf.io.FixedLenFeature([], tf.string),
        "cluster_id": tf.io.FixedLenFeature([], tf.int64),
        "img_id": tf.io.FixedLenFeature([], tf.string),
    }

    # Parse function
    def _parse_function(example_proto):
        return tf.io.parse_single_example(example_proto, feature_description)
    dataset = tf.data.TFRecordDataset(tfrecord_name)
    dataset = dataset.repeat()
    if shuffle:
        dataset = dataset.shuffle(buffer_size=buffer_size)
    dataset = dataset.map(
        _parse_tfrecord(),
        num_parallel_calls=tf.data.experimental.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

    return dataset


def check_tfrecord(tfrecord_path, n_samples=10):
    valid_tfrecord = True

    # FIXME revisar si hay que hacer unbatch.
    dataset = load_tfrecord_dataset(tfrecord_path, batch_size=8)
    for idx, parsed_record in tqdm(enumerate(dataset.take(n_samples)), total=n_samples):
        (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), y1 = parsed_record

        if (x1.shape[3] < 3 or x2.shape[3] < 3 or x3.shape[1] < 3 or x4.shape[1] < 3 or x5.shape[1] < 3 or x6.shape[1] < 3 or len(x7) < 1 or len(x8) < 1 or len(x10) < 1
            or y1.shape[1] < 3
        ):
            print("ERROR")
            print(
                "idx: {} x1: {}, x2: {}, x3: {}, x4: {}, x5: {}, x6: {}, x7: {}, x8: {}, x9: {}, x10: {}, y1: {}".format(
                    idx,
                    x1.shape,
                    x2.shape,
                    x3.shape,
                    x4.shape,
                    x5.shape,
                    x6.shape,
                    x7.shape,
                    x8.shape,
                    x9.shape,
                    x10.shape,
                    y1.shape,
                )
            )
            return False
    
    print("TFRecord is valid: ")
    return valid_tfrecord


def parse_full_tfrecord(tfrecord_path, n_samples=10, output_csv="parsed_data.csv"):
    valid_tfrecord = True
    data = []  # List to collect the parsed data for CSV
    
    dataset = load_tfrecord_dataset(tfrecord_path, batch_size=1, shuffle=False)
    
    # Iterate over the dataset
    for idx, parsed_record in tqdm(enumerate(dataset.take(n_samples))):
        (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), y1 = parsed_record
        
        # Check if the shapes are valid
        if x1.shape[3] < 3 or x2.shape[3] < 3 or x3.shape[1] < 3 or x4.shape[1] < 3 or x5.shape[1] < 3 or x6.shape[1] < 3 or len(x7) < 1 or len(x8) < 1 or len(x10) < 1 or y1.shape[1] < 3:
            print("ERROR")
            print(
                f"idx: {idx} x1: {x1.shape}, x2: {x2.shape}, x3: {x3.shape}, x4: {x4.shape}, "
                f"x5: {x5.shape}, x6: {x6.shape}, x7: {x7.shape}, x8: {x8.shape}, x9: {x9.shape}, "
                f"x10: {x10.shape}, y1: {y1.shape}"
            )
            return False
        file_name = os.path.basename(tfrecord_path)

        # Prepare data for CSV (skip x1 and x2, which are images)
        record = {
            "tf_record": file_name,
            "head_rot": x3.numpy(),
            "left_eye_center": x4.numpy(),
            "right_eye_center": x5.numpy(),
            "eye_3d_center": x6.numpy(),
            "user_id": x7.numpy(),
            "session_id": x8.numpy(),
            "cluster_id": x9.numpy(),
            "img_id": x10.numpy(),
            "eye_gaze": y1.numpy()
        }
        
        # Append to the list
        data.append(record)
    
    # Convert list to DataFrame and save as CSV
    df = pd.DataFrame(data)
    csv_exists = os.path.exists(output_csv)
    
    if not csv_exists:
        # If the file is created and does not exist, add the header when writing
        df.to_csv(output_csv, mode='w', header=True, index=False)
    else:
        df.to_csv(output_csv, mode='a', header=False, index=False)

    print(f"TFRecord is valid. Data saved to {output_csv}")

    return valid_tfrecord


def process(dataset_path, tfrecord_path, group, subfolders, rename_file, shuffle):

    samples = store_samples_tfrecord_format(dataset_path, subfolders)

    valid_tfrecord = False
    while not valid_tfrecord:
        write_tfrecord_from_samples(tfrecord_path, samples, shuffle)
        n_samples = len(samples)
        valid_tfrecord = check_tfrecord(tfrecord_path, n_samples)
        if not valid_tfrecord:
            print("Error writting tf record: " + tfrecord_path)
    
    #rename
    if rename_file:
        rename_tf_record_with_group(tfrecord_path, group, n_samples)

    return n_samples


def extract_number_from_string(input_string):
    pattern = r"_n(\d+).tfrecord"
    match = re.search(pattern, input_string)
    
    if match:
        return int(match.group(1))
    else:
        return None


def write_tfrecord_from_tfrecods(tfrecord_files, output_file):
    n_of_samples = 0
    # Create a TFRecord writer
    with tf.io.TFRecordWriter(output_file) as writer:
        # Iterate through each input TFRecord file
        for tfrecord_file in tqdm(tfrecord_files):
            print("Procesing the following tfrecord: " + tfrecord_file)
            # Create a dataset from the current TFRecord file
            dataset = tf.data.TFRecordDataset([tfrecord_file])
            n_of_samples += extract_number_from_string(tfrecord_file)
            # Iterate through the records in the current dataset
            for record in dataset:
                # Write the record to the output TFRecord file
                writer.write(record.numpy())
    return n_of_samples


def write_splited_tfrecord_from_tfrecords(
    tfrecord_files,
    output_train_file,
    output_test_file,
    min_numer_of_split
):
    n_of_samples_train = 0
    n_of_samples = 0

    print("First split")

    # Create a TFRecord writer
    with tf.io.TFRecordWriter(output_train_file) as writer:
        # Iterate through each input TFRecord file
        for tfrecord_file in tfrecord_files:
            n_of_samples_ind = extract_number_from_string(tfrecord_file)
            n_of_samples = n_of_samples + n_of_samples_ind

            if n_of_samples < min_numer_of_split:
                print("Procesing the following tfrecord: " + tfrecord_file)

                n_of_samples_train = n_of_samples_train + n_of_samples_ind

                # Create a dataset from the current TFRecord file
                dataset = tf.data.TFRecordDataset([tfrecord_file])

                # Iterate through the records in the current dataset
                for record in dataset:
                    # Write the record to the output TFRecord file
                    writer.write(record.numpy())
    
    valid_tfrecord_train = check_tfrecord(output_train_file)

    if not(valid_tfrecord_train):
        print("Error writting tf record: " + output_train_file)
        return 0, 0
    
    rename_tf_record(output_train_file, n_of_samples_train)

    print("First split ended: " + str(n_of_samples_train))

    n_of_samples_test = 0
    n_of_samples = 0
    print("Second split")

    with tf.io.TFRecordWriter(output_test_file) as writer:
        # Iterate through each input TFRecord file
        for tfrecord_file in tfrecord_files:
            n_of_samples_ind = extract_number_from_string(tfrecord_file)
            n_of_samples = n_of_samples + n_of_samples_ind

            if n_of_samples >= min_numer_of_split:
                print("Procesing the following tfrecord: " + tfrecord_file)

                n_of_samples_test = n_of_samples_test + n_of_samples_ind

                # Create a dataset from the current TFRecord file
                dataset = tf.data.TFRecordDataset([tfrecord_file])
                
                # Iterate through the records in the current dataset
                for record in dataset:
                    # Write the record to the output TFRecord file
                    writer.write(record.numpy())
    
    valid_tfrecord_test = check_tfrecord(output_test_file)

    if not(valid_tfrecord_test):
        print("Error writting tf record: " + output_test_file)
        return 0, 0
    
    rename_tf_record(output_test_file, n_of_samples_test)
    print("Second split ended: " + str(n_of_samples_test))

    return n_of_samples_train, n_of_samples_test

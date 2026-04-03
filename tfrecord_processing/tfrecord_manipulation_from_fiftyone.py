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

from concurrent.futures import ThreadPoolExecutor
import tensorflow as tf
from tqdm import tqdm
import imagesize
import fiftyone.core.sample as fos
import fiftyone.core.collections as foc
import random
from typing import Collection

from .tfrecord_manipulation import make_example, check_tfrecord, rename_tf_record


def store_samples_tfrecord_format_from_fiftyone(
    user_samples: foc.SampleCollection | Collection[fos.Sample],
    dataset_dir: Path | str,
    cluster_id: int
):
    if isinstance(dataset_dir, str):
        dataset_dir = Path(dataset_dir)

    out_samples = []
    print("Reading data list...")

    def sample_to_tuple(sample, userid_as_session: bool):
        head_rot = sample['gt_hpe_rotvec']
        left_eye_center = sample['left_eye_center']
        right_eye_center = sample['right_eye_center']
        eye_3d_center = sample['eye_3d_center']
        eye_gaze = sample['gt_gaze_dirvec']

        eye_patches_json_file = Path(sample['eye_patches_annotation_json'])
        image_path_base = eye_patches_json_file.with_suffix('.png')

        l_eye_img_file = dataset_dir / (
            image_path_base.with_stem(image_path_base.stem + '_l')
        )
        if not l_eye_img_file.exists():
            return None

        r_eye_img_file = dataset_dir / (
            image_path_base.with_stem(image_path_base.stem + '_r')
        )
        if not r_eye_img_file.exists():
            return None

        l_eye_img_path = str(l_eye_img_file)
        r_eye_img_path = str(r_eye_img_file)

        width_l, height_l = imagesize.get(l_eye_img_path)
        width_r, height_r = imagesize.get(r_eye_img_path)

        if (width_r == 0 or width_l == 0
            or len(eye_gaze) < 3 or len(head_rot) < 3
            or len(left_eye_center) < 3 or len(right_eye_center) < 3
            or len(eye_3d_center) < 3):
            return None

        user_id = sample['user_hash.label']
        session_id = sample['session_name.label'] if not userid_as_session else user_id
        img_id = Path(sample['full_img_annotation_json']).with_suffix('.png').name
        return (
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

    # Utiliza map_samples si user_samples es una SampleCollection con FiftyOne>=1.5.0, si no, usa un bucle normal
    use_userid_as_session = 'session_name' not in user_samples.first().to_dict()

    if hasattr(user_samples, 'map_samples'):
        results = user_samples.map_samples(
            lambda sample: sample_to_tuple(sample, use_userid_as_session),
            num_workers=32,  # Ajusta según tu CPU si es necesario
            progress=True) 
        for sample_id, output in results:
            if output is not None:
                out_samples.append(output)
    else:
        for sample in tqdm(user_samples):
            output = sample_to_tuple(sample, use_userid_as_session)
            if output is not None:
                out_samples.append(output)
    # FIXME output asegurar que es compatible con la nueva
    return out_samples


def write_tfrecord_from_samples_from_fiftyone(full_tf_file: Path | str, sample_data, shuffle):
    if isinstance(full_tf_file, str):
        full_tf_file = Path(full_tf_file)
    print("Writing tfrecord file...")
    if shuffle:
        random.shuffle(sample_data)
    full_tf_file.parent.mkdir(parents=True, exist_ok=True)

    def process_sample(args):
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
        ) = args
        with open(l_eye_img_path, "rb") as f:
            l_eye_img_str = f.read()
        with open(r_eye_img_path, "rb") as f:
            r_eye_img_str = f.read()
        return make_example(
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

    with tf.io.TFRecordWriter(str(full_tf_file)) as writer:
        with ThreadPoolExecutor(max_workers=32) as executor:  # Ajusta según tu CPU
            for tf_example in tqdm(executor.map(process_sample, sample_data), total=len(sample_data)):
                # tf_examples are written sequentially in the same order as sample_data
                # This ensures the same order as the original samples
                writer.write(tf_example.SerializeToString())
    print("Done.")


def process_from_fiftyone(
    user_samples: foc.SampleCollection | Collection[fos.Sample],
    dataset_dir: Path | str,
    full_tf_file: Path | str,
    rename_file: bool,
    shuffle: bool,
    cluster_id: int
):
    if isinstance(dataset_dir, str):
        dataset_dir = Path(dataset_dir)
    if isinstance(full_tf_file, str):
        full_tf_file = Path(full_tf_file)
    
    # FIXME hacer que no sea cargar todo en memoria, por si el dataset es muy grande
    # Debería hacerse un bucle por usuario e ir escribiendo en
    # un único tfrecord todos los usuarios de forma secuencial
    out_sample_data = store_samples_tfrecord_format_from_fiftyone(
        user_samples, dataset_dir, cluster_id)
    
    assert len(out_sample_data) > 0, f'No samples to write to tfrecord'

    valid_tfrecord = False
    while not valid_tfrecord:
        write_tfrecord_from_samples_from_fiftyone(
            full_tf_file, out_sample_data, shuffle)
        n_samples = len(out_sample_data)
        valid_tfrecord = check_tfrecord(str(full_tf_file), n_samples)
        if not valid_tfrecord:
            # TODO comprobar que es correcto
            print(f"Error writting tf record: {full_tf_file}")

    if rename_file:
        rename_tf_record(str(full_tf_file), n_samples)

    return n_samples

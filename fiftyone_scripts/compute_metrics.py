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
from .. import app_config
gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "torch"

import fiftyone as fo
import fiftyone.brain as fob
import fiftyone.core.collections as foc
import numpy as np
from tqdm import tqdm
import numpy as np
from tqdm import tqdm
from fiftyone import ViewField as F

NUM_WORKERS = 20
MODEL = "clip-vit-base32-torch"

def embeddings_visualization(samples: foc.SampleCollection, embeddings_fields: list[str] | str, tag_names: list[str] | str=""):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    if isinstance(tag_names, str):
        tag_names = (tag_names,)

    name_tag_extra = ""
    if tag_names[0] == "":
        filtered_view = samples
    else:
        filtered_view = samples.match_tags(tag_names, all=False)
        print(f"Computing embeddings visualization for tags: {tag_names}")

        for tag in tag_names:
            name_tag_extra = name_tag_extra + f"_{tag}"

    print(f"Number of samples in filtered view: {len(filtered_view)}")
    print(f"Using embeddings fields: {embeddings_fields}")

    for field in embeddings_fields:
        brain_key_aux = f'{field}{name_tag_extra}_visualizer'
        print(f"Computing embeddings visualization for field: {field} with brain key: {brain_key_aux}")
        fob.compute_visualization(
            filtered_view,
            embeddings=field,
            brain_key=brain_key_aux,
            num_workers=NUM_WORKERS,)

def compute_near_duplicates_clip(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)
        
        # Find near-duplicate images using CLIP embeddings
    # This will create a field "near_duplicates" in each sample
    for field in embeddings_fields:
        index = fob.compute_near_duplicates(
            samples,
            threshold=0.01, # 0.03
            # similarity_index="similarity_clip_model",
            embeddings=field,
            num_workers=NUM_WORKERS,
        )

        _ = index.duplicates_view(
            type_field="dup_type",
            id_field="dup_id",
            dist_field="dup_dist",
            # reverse=False,
    )

def reset_field_if_exists(samples: foc.SampleCollection, embeddings_fields: str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)
    for field in embeddings_fields:
        if samples._dataset.has_sample_field(field):
            print(f"Deleting existing field: {field}")
            samples._dataset.delete_sample_field(field)

def uniqueness(samples: foc.SampleCollection, embeddings_fields: list[str] | str, tag_names: list[str] | str=""):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    if isinstance(tag_names, str):
        tag_names = (tag_names,)

    name_tag_extra = ""
    # build filtered view and name suffix based on tags (same behaviour as
    # embeddings_visualization)
    if tag_names[0] == "":
        filtered_view = samples
    else:
        filtered_view = samples.match_tags(tag_names, all=False)
        print(f"Computing embeddings uniqueness for tags: {tag_names}")

        for tag in tag_names:
            name_tag_extra = name_tag_extra + f"_{tag}"

    print(f"Number of samples in filtered view: {len(filtered_view)}")
    print(f"Using embeddings fields: {embeddings_fields}")

    for field in embeddings_fields:
        field_1 = field[:-2]
        field_2 = field[-2:]
        uniqueness_field = f'uniqueness_{field_1}{name_tag_extra}{field_2}'
        print(f"Computing embeddings uniqueness for field: {field} with brain key: {uniqueness_field}")
        reset_field_if_exists(samples, uniqueness_field)

        fob.compute_uniqueness(
            filtered_view,
            num_workers = NUM_WORKERS,
            embeddings=field,
            uniqueness_field=uniqueness_field)

def representativeness(samples: foc.SampleCollection, embeddings_fields: list[str] | str, tag_names: list[str] | str=""):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    if isinstance(tag_names, str):
        tag_names = (tag_names,)

    name_tag_extra = ""
    # build filtered view and name suffix based on tags (same behaviour as
    # embeddings_visualization)
    if tag_names[0] == "":
        filtered_view = samples
    else:
        filtered_view = samples.match_tags(tag_names, all=False)
        print(f"Computing embeddings representativeness for tags: {tag_names}")

        for tag in tag_names:
            name_tag_extra = name_tag_extra + f"_{tag}"

    print(f"Number of samples in filtered view: {len(filtered_view)}")
    print(f"Using embeddings fields: {embeddings_fields}")

    for field in embeddings_fields:
        field_1 = field[:-2]
        field_2 = field[-2:]
        representativeness_field = f'representativeness_{field_1}{name_tag_extra}{field_2}'
        print(f"Computing embeddings representativeness for field: {field} with brain key: {representativeness_field}")
        reset_field_if_exists(samples, representativeness_field)

        fob.compute_representativeness(
            filtered_view,
            num_workers = NUM_WORKERS,
            embeddings=field,
            representativeness_field=representativeness_field)
        
def near_duplicates(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    for field in embeddings_fields:
        brain_key = f"near_duplicates_{field}"

        print(f"Computing near-duplicates using embeddings: {field}")
        fob.compute_similarity(
            samples,
            embeddings=field,
            brain_key=brain_key,
            metric="cosine",  # Default is cosine
            k=100,            # Optional: number of neighbors to retrieve
            num_workers=NUM_WORKERS,
            progress=True,
        )

def compute_clip_similarity(
    samples: foc.SampleCollection,
    source_dataset: fo.Dataset,
    compute_embeddings: bool = True,
    embeddings_field_name='embeddings_clip_model',
    delete_existing_run=False,
    delete_existing_embeddings=False
):
    # Index images by similarity by CLIP model for natural language
    # If the embeddings field exists, the function will do nothing.

    if delete_existing_run:
        print('Deleting brain run if existent: similarity_clip_model')
        try:
            source_dataset.delete_brain_run('similarity_clip_model')
        except ValueError:
            pass

    if delete_existing_embeddings:
        try:
            print('Deleting embeddings field if existent: similarity_clip_model')
            source_dataset.delete_sample_field(embeddings_field_name)
        except AttributeError:
            pass

    print('Compute similarity')
    image_index = fob.compute_similarity(
        samples,
        model=MODEL if compute_embeddings else None,
        embeddings=embeddings_field_name,
        brain_key="similarity_clip_model",
        num_workers=NUM_WORKERS,
        progress=True,
    )
    return


def compute_clip_similarity_eye_side(
    samples: foc.SampleCollection,
    source_dataset: fo.Dataset,
    side: str = "left",  # "left" or "right"
    compute_embeddings: bool = True,
    delete_existing_run=False,
    delete_existing_embeddings=False,
    embeddings_field_name='embeddings_clip_model',
):
    assert side in ("left", "right")
    embeddings_field_name = f'{embeddings_field_name}_{side}'
    brain_key = f'{embeddings_field_name}_{side}'

    view: fo.DatasetView = samples.match(F(f"filepath_{side}").exists())
    # temporarily replace filepath with filepath_left in the view
    side_paths_view = view.set_field("filepath", F(f"filepath_{side}"))

    # field_mapping = {"filepath": f"filepath_{side}"}

    if delete_existing_run:
        print(f'Deleting brain run if existent: {brain_key}')
        try:
            source_dataset.delete_brain_run(brain_key)
        except ValueError:
            pass

    if delete_existing_embeddings:
        try:
            print(f'Deleting embeddings field if existent: {embeddings_field_name}')
            source_dataset.delete_sample_field(embeddings_field_name)
        except AttributeError:
            pass

    print('Compute similarity')
    image_index = fob.compute_similarity(
        side_paths_view,
        model=MODEL if compute_embeddings else None,
        embeddings=embeddings_field_name,
        brain_key=brain_key,
        num_workers=NUM_WORKERS,
        progress=True,
        # field_mapping=field_mapping,
    )
    return


def compute_base_model_similarity(samples: foc.SampleCollection):
    # Index images by similarity by the base model model for natural language
    image_index = fob.compute_similarity(
        samples,
        brain_key="similarity_base_model_32",
        embeddings="base_model_embeddings_32"
    )

def compute_grid_classification(samples: foc.SampleCollection, params: dict):
    # Definir los límites y el tamaño de la cuadrícula
    grid_height = params["grid_height"]
    grid_width = params["grid_width"]
    grid_pitch_limits = (
        params["grid_pitch_limit_below_deg"],
        params["grid_pitch_limit_over_deg"]
    )
    grid_yaw_limits = (
        params["grid_yaw_limit_below_deg"],
        params["grid_yaw_limit_over_deg"]
    )

    # grid_height = 5
    # grid_width = 5
    # grid_pitch_limits = (-33, 10)
    # grid_yaw_limits = (-33, 33)

    pitch_step = (grid_pitch_limits[1] - grid_pitch_limits[0]) / grid_height
    yaw_step = (grid_yaw_limits[1] - grid_yaw_limits[0]) / grid_width

    # Función para asignar una etiqueta basada en la posición en la cuadrícula

    # FIXME revisar que esté bien
    def get_grid_label(pitch, yaw):
        pitch_idx = (pitch - grid_pitch_limits[0]) / pitch_step
        if pitch_idx <= 0:
            pitch_label = 'below'
        elif pitch_idx > grid_height:
                pitch_label = 'over'
        else:
            pitch_label = int(pitch_idx)
            if pitch_label == grid_height:
                pitch_label = 'over'

        yaw_idx = (yaw - grid_yaw_limits[0]) / yaw_step
        if yaw_idx <= 0:
            yaw_label = 'below'
        elif yaw_idx > grid_width:
            yaw_label = 'over'
        else:
            yaw_label = int(yaw_idx)
            if yaw_label == grid_width:
                yaw_label = 'over'

        return f"grid_{pitch_label}_{yaw_label}"

    # Suponiendo que tienes las posiciones de pitch y yaw en tus muestras
    # Aquí se usa un ejemplo ficticio
    for sample in tqdm(samples):
        pitch = sample['gt_gaze_pitch.value']
        yaw = sample['gt_gaze_yaw.value']
        grid_label = get_grid_label(pitch, yaw)
        sample["grid_label"] = fo.Classification(label=grid_label)
        sample.save()

def combine_left_right_embeddings(
    dataset: fo.Dataset,
    left_field: str = "embeddings_clip_model_left",
    right_field: str = "embeddings_clip_model_right",
    combined_field: str = "embeddings_clip_model_combined",
):
    print(f"Combining embeddings: {left_field} + {right_field} -> {combined_field}")
    for sample in dataset.iter_samples(progress=True):
        if left_field not in sample or right_field not in sample:
            continue  # Skip samples that are missing either field

        left = sample[left_field]
        right = sample[right_field]

        if left is None or right is None:
            continue

        combined = np.concatenate([left, right])
        sample[combined_field] = combined
        sample.save()


if __name__ == '__main__':
    # Define embedding field names as individual variables

    embeddings_field = 'embeddings_clip_model'
    embeddings_field_left = f'{embeddings_field}_left'
    embeddings_field_right = f'{embeddings_field}_right'
    embeddings_field_combined = f'{embeddings_field}_combined'


    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)

    fields_to_load = []
    if ds.has_sample_field(embeddings_field):
        fields_to_load.append(embeddings_field)

    view: fo.DatasetView = (
        ds.select_fields(fields_to_load)
    )

    delete_existing_run = True
    delete_existing_embeddings = True

    # FIXME usar una view con los fields justos para acelerar el proceso

    compute_clip_similarity(
        samples=ds,
        source_dataset=ds,
        compute_embeddings=True,
        embeddings_field_name='embeddings_clip_model_composite',
        delete_existing_run=delete_existing_run,
        delete_existing_embeddings=delete_existing_embeddings
    )
    
    compute_clip_similarity_eye_side(
        samples=ds,
        source_dataset=ds,
        side="left",
        compute_embeddings=True,
        delete_existing_run=delete_existing_run,
        delete_existing_embeddings=delete_existing_embeddings
    )

    compute_clip_similarity_eye_side(
        samples=ds,
        source_dataset=ds,
        side="right",
        compute_embeddings=True,
        delete_existing_run=delete_existing_run,
        delete_existing_embeddings=delete_existing_embeddings
    )

    sorted_composite = ds.sort_by_similarity(
        query="eyes",
        k=None,
        reverse=True,
        brain_key="similarity_clip_model",
        dist_field="similarity_clip_score_composite",  # store similarity value here
    )

    # Example: sort by similarity for left eye
    sorted_left = ds.sort_by_similarity(
        query="eye",
        k=None,
        reverse=True,
        brain_key="similarity_clip_model_left",
        dist_field="similarity_clip_score_left",  # store similarity value here
    )

    # Example: sort by similarity for right eye
    sorted_right = ds.sort_by_similarity(
        query="eye",
        k=None,
        reverse=True,
        brain_key="similarity_clip_model_right",
        dist_field="similarity_clip_score_right",  # store similarity value here
    )

    for sample in ds.iter_samples(progress=True):
        left = sample["similarity_clip_score_left"]
        right = sample["similarity_clip_score_right"]
        if left is not None and right is not None:
            sample["similarity_clip_score"] = max(left, right)
            sample.save()
    

    # Now `sorted_left` and `sorted_right` are views sorted by similarity for left and right eyes, respectively.
    # ...existing code...


    combine_left_right_embeddings(ds,
                                  left_field=embeddings_field_left, 
                                  right_field=embeddings_field_right, 
                                  combined_field=embeddings_field_combined)
    
    embeddings_visualization(ds, embeddings_fields=[embeddings_field_combined, embeddings_field_left, embeddings_field_right, embeddings_field])

    uniqueness(ds, embeddings_fields=[embeddings_field_combined, embeddings_field])
    representativeness(ds, embeddings_fields=[embeddings_field_combined, embeddings_field])





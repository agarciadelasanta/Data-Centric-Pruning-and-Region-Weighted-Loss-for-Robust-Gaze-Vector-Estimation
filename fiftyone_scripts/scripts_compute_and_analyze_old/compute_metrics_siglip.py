from pathlib import Path
import sys


# HACK to import from higher level folders without package configuration
if not __package__:
    # Project dir will be top parent package
    levels_to_project_dir = 2
    current_file_path = Path(__file__).resolve()
    top_package_containing_folder = current_file_path.parents[levels_to_project_dir + 1]
    sys.path.insert(0, str(top_package_containing_folder))
    package_name_parts = current_file_path.parts[-2 - levels_to_project_dir:-1]
    __package__ = '.'.join(package_name_parts)

import os
from ... import app_config
gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "torch"

import fiftyone as fo
import torch

import fiftyone.zoo as foz
import fiftyone.brain as fob
import fiftyone.core.collections as foc
from fiftyone import ViewField as F

from typing import Iterable
import numpy as np
from tqdm import tqdm
import numpy as np
from tqdm import tqdm


NUM_WORKERS = 16 # 32
MODEL = "siglip-base-patch16-224-torch"

def embeddings_visualization(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    for field in embeddings_fields:
        fob.compute_visualization(
            samples,
            embeddings=field,
            brain_key=f'embeddings_visualization_{field}',
            num_workers=NUM_WORKERS,)
    # embeddings_results = ds.load_brain_results('embeddings_visualization_resnet')
    # embeddings_plot = embeddings_results.visualize(labels='MAE_resnet_degrees')

    # embeddings_plot.show(height=720, width=1024)
    # session.plots.attach(
    #     embeddings_plot,
    #     name='Embeddings colored by MAE (degrees)')

def uniqueness(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    for field in embeddings_fields:
        fob.compute_uniqueness(
            samples,
            num_workers = NUM_WORKERS,
            embeddings=field,
            uniqueness_field=f'uniqueness_{field}')

# def quality(dataset: fo.Dataset):
#     # Compute quality scores for all images in the dataset
#     fob.compute_quality(
#         dataset,
#         brain_key="my_quality_analysis",   # Optional custom name
#         quality_field="quality_scores",    # Field to store results
#         num_workers=4,
#         batch_size=8,
#         force_square=True                  # If input model expects square images
#     )

def representativeness(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    for field in embeddings_fields:
        fob.compute_representativeness(
            samples,
            num_workers = NUM_WORKERS,
            embeddings=field,
            representativeness_field=f'representativeness_{field}'
        )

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

def filter_fields_to_view(samples: foc.SampleCollection, target_fields: Iterable[str] | str = None):
    if target_fields is None:
        if isinstance(target_fields, str):
            target_fields = (target_fields,)

    fields_to_load = []
    for field in target_fields:
        if samples.has_sample_field(field):
            fields_to_load.append(field)

    filtered_fields_view: fo.DatasetView = samples.select_fields(fields_to_load)

    return filtered_fields_view

def compute_siglip_similarity(
    samples: foc.SampleCollection,
    # source_dataset: fo.Dataset,
    explicit_embeddings: bool = True,
    embeddings_field_name='embeddings_siglip_model_composite',
    similarity_brain_key='similarity_siglip_model_composite',
    delete_existing_run=False,
    delete_existing_embeddings=False
):
    """
    If explicit is true, will compute embeddings if not present,
    or will assume that the embeddings in the 'embeddings_field_name'
    have been precomputed using the specified model.
    """
    # Index images by similarity by Siglip model for natural language
    # If the embeddings field exists, the function will do nothing.

    source_dataset: fo.Dataset = samples._dataset

    if delete_existing_run:
        print(f'Deleting brain run if existent: {similarity_brain_key}')
        try:
            source_dataset.delete_brain_run(similarity_brain_key)
        except ValueError:
            pass

    if delete_existing_embeddings:
        try:
            print(f'Deleting embeddings field if existent: {embeddings_field_name}')
            source_dataset.delete_sample_field(embeddings_field_name)
        except AttributeError:
            pass

    view_filtered = filter_fields_to_view(samples, embeddings_field_name)

    print('Compute similarity')
    image_index = fob.compute_similarity(
        view_filtered,
        model=MODEL if explicit_embeddings else None,
        embeddings=embeddings_field_name,
        brain_key=similarity_brain_key,
        num_workers=NUM_WORKERS,
        progress=True,
    )
    return

def compute_siglip_similarity_eye_side(
    samples: foc.SampleCollection,
    # source_dataset: fo.Dataset,
    side: str = "left",  # "left" or "right"
    explicit_embeddings: bool = True,
    delete_existing_run=False,
    delete_existing_embeddings=False,
    embeddings_field_name_base='embeddings_siglip_model',
    similarity_brain_key_base='similarity_siglip_model',
):
    """
    If explicit is true, will compute embeddings if not present,
    or will assume that the embeddings in the 'embeddings_field_name'
    have been precomputed using the specified model.
    """
    assert side in ("left", "right")
    assert ds.has_sample_field(f'filepath_{side}')

    side_embeddings_field = f'{embeddings_field_name_base}_{side}'
    side_brain_key = f'{similarity_brain_key_base}_{side}'

    source_dataset: fo.Dataset = samples._dataset

    samples_with_side_filepaths_view: fo.DatasetView = samples.match(F(f"filepath_{side}").exists())
    # temporarily replace filepath with filepath_left in the view
    replaced_paths_view = samples_with_side_filepaths_view.set_field("filepath", F(f"filepath_{side}"))

    replaced_paths_view_filtered = filter_fields_to_view(replaced_paths_view, side_embeddings_field)

    if delete_existing_run:
        print(f'Deleting brain run if existent: {side_brain_key}')
        try:
            source_dataset.delete_brain_run(side_brain_key)
        except ValueError:
            pass

    if delete_existing_embeddings:
        try:
            print(f'Deleting embeddings field if existent: {side_embeddings_field}')
            source_dataset.delete_sample_field(side_embeddings_field)
        except AttributeError:
            pass

    print('Compute similarity')
    image_index = fob.compute_similarity(
        replaced_paths_view_filtered,
        model=MODEL if explicit_embeddings else None,
        embeddings=side_embeddings_field,
        brain_key=side_brain_key,
        num_workers=NUM_WORKERS,
        progress=True,
    )
    return


def compute_base_model_similarity(samples: foc.SampleCollection):
    # Index images by similarity by the base model model for natural language
    image_index = fob.compute_similarity(
        samples,
        brain_key="similarity_base_model_32",
        embeddings="base_model_embeddings_32"
    )


# def test_compute_siglip_similarity_no_save_embeddings(samples: foc.SampleCollection):
#         # Index images by similarity by Siglip model for natural language
#     image_index = fob.compute_similarity(
#         samples,
#         model=MODEL,
#     )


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
    left_field: str = "embeddings_siglip_model_left",
    right_field: str = "embeddings_siglip_model_right",
    combined_field: str = "embeddings_siglip_model_combined",
):
    print(f"Combining embeddings: {left_field} + {right_field} -> {combined_field}")
    # for sample in dataset.iter_samples(progress=True):
    #     if left_field not in sample or right_field not in sample:
    #         continue  # Skip samples that are missing either field

    #     left = sample[left_field]
    #     right = sample[right_field]

    #     if left is None or right is None:
    #         continue

    #     combined = np.concatenate([left, right])
    #     sample[combined_field] = combined
    #     sample.save()

    def create_combined_field(sample):
        if left_field not in sample or right_field not in sample:
            return  # Skip samples that are missing either field

        left = sample[left_field]
        right = sample[right_field]

        if left is None or right is None:
            return

        combined = np.concatenate([left, right])
        sample[combined_field] = combined

    ds.update_samples(
        create_combined_field,
        num_workers=NUM_WORKERS,
        progress=True,
    )


if __name__ == '__main__':
    delete_existing_run = True
    delete_existing_embeddings = True
    label_model_base_name = 'siglip_model'
    embeddings_field_base = f'embeddings_{label_model_base_name}'


    # Define embedding field names as individual variables
    embeddings_field_left = f'{embeddings_field_base}_left'
    embeddings_field_right = f'{embeddings_field_base}_right'
    embeddings_field_combined = f'{embeddings_field_base}_combined'

    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)

    for side in 'left', 'right':
        if not ds.has_sample_field(f'filepath_{side}'):
            raise ValueError(f"Dataset must have field: filepath_{side}")

    # FIXME usar una view con los fields justos para acelerar el proceso

    ##############################################

    compute_siglip_similarity(
        samples=ds,
        # source_dataset=ds,
        explicit_embeddings=True,
        delete_existing_run=delete_existing_run,
        delete_existing_embeddings=delete_existing_embeddings
    )

    # for side in ('right',):
    for side in 'left', 'right':
        if not ds.has_sample_field(f'filepath_{side}'):
            raise ValueError(f"Dataset must have field: filepath_{side}")

        compute_siglip_similarity_eye_side(
            samples=ds,
            # source_dataset=ds,
            side=side,
            explicit_embeddings=True,
            delete_existing_run=delete_existing_run,
            delete_existing_embeddings=delete_existing_embeddings
        )

    ############################################

    sorted_composite = ds.sort_by_similarity(
        query="eyes",
        k=None,
        reverse=True,
        brain_key="similarity_siglip_model_composite",
        dist_field="similarity_siglip_score_composite",  # store similarity value here
    )

    # Example: sort by similarity for left eye
    sorted_left = ds.sort_by_similarity(
        query="eye",
        k=None,
        reverse=True,
        brain_key="similarity_siglip_model_left",
        dist_field="similarity_siglip_score_left",  # store similarity value here
    )

    # Example: sort by similarity for right eye
    sorted_right = ds.sort_by_similarity(
        query="eye",
        k=None,
        reverse=True,
        brain_key="similarity_siglip_model_right",
        dist_field="similarity_siglip_score_right",  # store similarity value here
    )

    # for sample in ds.iter_samples(progress=True):
    #     left = sample["similarity_siglip_score_left"]
    #     right = sample["similarity_siglip_score_right"]
    #     if left is not None and right is not None:
    #         sample["similarity_siglip_score"] = max(left, right)
    #         sample.save()

    def create_max_similarity_field(sample):
        left = sample["similarity_siglip_score_left"]
        right = sample["similarity_siglip_score_right"]
        if left is not None and right is not None:
            sample["similarity_siglip_score"] = max(left, right)
        return

    ds.update_samples(
        create_max_similarity_field,
        num_workers=NUM_WORKERS,
        progress=True,
    )

    # Now `sorted_left` and `sorted_right` are views sorted by similarity for left and right eyes, respectively.
    # ...existing code...


    combine_left_right_embeddings(ds,
                                  left_field=embeddings_field_left, 
                                  right_field=embeddings_field_right, 
                                  combined_field=embeddings_field_combined)
    
    embeddings_visualization(ds, embeddings_fields=[embeddings_field_combined, embeddings_field_left, embeddings_field_right, embeddings_field_base])

    uniqueness(ds, embeddings_fields=[embeddings_field_combined, embeddings_field_base])
    representativeness(ds, embeddings_fields=[embeddings_field_combined, embeddings_field_base])

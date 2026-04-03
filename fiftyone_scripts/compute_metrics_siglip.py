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
import fiftyone.zoo as foz
import fiftyone.brain as fob
import fiftyone.core.collections as foc
import numpy as np
import yaml
from tqdm import tqdm
import torch

from PIL import Image
import numpy as np
from tqdm import tqdm
from fiftyone import ViewField as F

NUM_WORKERS = 20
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


def representativeness(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    for field in embeddings_fields:
        fob.compute_representativeness(
            samples,
            num_workers = NUM_WORKERS,
            embeddings=field,
            representativeness_field=f'representativeness_{field}')


def compute_siglip_similarity(
    samples: foc.SampleCollection,
    source_dataset: fo.Dataset,
    compute_embeddings: bool = True,
    embeddings_field_name='embeddings_siglip_model',
    delete_existing_run=False,
    delete_existing_embeddings=False,
    brain_key: str = 'embeddings_siglip_model'
):
    # Index images by similarity by SigLIP model for natural language
    # If the embeddings field exists, the function will do nothing.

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
        samples,
        model=MODEL if compute_embeddings else None,
        embeddings=embeddings_field_name,
        brain_key=brain_key,
        num_workers=NUM_WORKERS,
        progress=True,
    )
    return

def compute_siglip_similarity_eye_side(
    samples: foc.SampleCollection,
    source_dataset: fo.Dataset,
    side: str = "left",  # "left" or "right"
    compute_embeddings: bool = True,
    delete_existing_run=False,
    delete_existing_embeddings=False,
    embeddings_field_name='embeddings_siglip_model',
    brain_key: str = 'embeddings_siglip_model'
):
    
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


# def test_compute_clip_similarity_no_save_embeddings(samples: foc.SampleCollection):
#         # Index images by similarity by CLIP model for natural language
#     image_index = fob.compute_similarity(
#         samples,
#         model="clip-vit-base32-torch",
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
    n_iteration = int(gaze_estimator_config["n_iteration"])
    model_abreviation = "siglip"
    embeddings_field_base = f'embeddings_{model_abreviation}_model'
    embeddings_field = f'{embeddings_field_base}_{n_iteration}'
    embeddings_field_left = f'{embeddings_field_base}_{n_iteration}_left'
    embeddings_field_right = f'{embeddings_field_base}_{n_iteration}_right'
    embeddings_field_combined = f'{embeddings_field_base}_{n_iteration}_combined'
    brain_key = f'similarity_{model_abreviation}_model_{n_iteration}'

    similarity_siglip_score = f"similarity_{model_abreviation}_score_{n_iteration}"
    similarity_siglip_score_left = f"similarity_{model_abreviation}_score_{n_iteration}_left"
    similarity_siglip_score_right = f"similarity_{model_abreviation}_score_{n_iteration}_right"
    similarity_siglip_score_composite = f"similarity_{model_abreviation}_score_{n_iteration}_composite"

    similarity_siglip_model = f'similarity_{model_abreviation}_model_{n_iteration}'
    similarity_siglip_model_left = f'similarity_{model_abreviation}_model_{n_iteration}_left'
    similarity_siglip_model_right = f'similarity_{model_abreviation}_model_{n_iteration}_right'
    similarity_siglip_model_composite = f'similarity_{model_abreviation}_model_{n_iteration}_composite'

    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)

    if n_iteration > 0:
        # Select only samples tagged with "selection_0"
        selected_view = ds.match_tags(f"selected_{n_iteration - 1}")
        print(f"✅ Loaded {selected_view.count()} samples with tag selection_{n_iteration - 1}")
    else:
        selected_view = ds
        print(f"✅ Loaded all {selected_view.count()} samples")

    fields_to_load = []
    if selected_view.has_sample_field(embeddings_field):
        fields_to_load.append(embeddings_field)

    view: fo.DatasetView = (
        selected_view.select_fields(fields_to_load)
    )

    delete_existing_run = True
    delete_existing_embeddings = True

    # FIXME usar una view con los fields justos para acelerar el proceso

    compute_siglip_similarity(
        samples=selected_view,
        source_dataset=selected_view,
        compute_embeddings=True,
        embeddings_field_name=embeddings_field,
        delete_existing_run=delete_existing_run,
        delete_existing_embeddings=delete_existing_embeddings,
        brain_key=similarity_siglip_model
    )

    compute_siglip_similarity_eye_side(
        samples=selected_view,
        source_dataset=selected_view,
        side="left",
        compute_embeddings=True,
        delete_existing_run=delete_existing_run,
        delete_existing_embeddings=delete_existing_embeddings,
        embeddings_field_name=embeddings_field_left,
        brain_key=similarity_siglip_model_left
    )

    compute_siglip_similarity_eye_side(
        samples=selected_view,
        source_dataset=selected_view,
        side="right",
        compute_embeddings=True,
        delete_existing_run=delete_existing_run,
        delete_existing_embeddings=delete_existing_embeddings,
        embeddings_field_name=embeddings_field_right,
        brain_key=similarity_siglip_model_right
    )


    # combine_left_right_embeddings(selected_view,
    #                               left_field=embeddings_field_left, 
    #                               right_field=embeddings_field_right, 
    #                               combined_field=embeddings_field_combined)

    sorted_composite = selected_view.sort_by_similarity(
        query="eyes",
        k=None,
        reverse=True,
        brain_key=similarity_siglip_model,
        dist_field=similarity_siglip_score_composite,  # store similarity value here
    )

    # Example: sort by similarity for left eye
    sorted_left = selected_view.sort_by_similarity(
        query="eye",
        k=None,
        reverse=True,
        brain_key=similarity_siglip_model_left,
        dist_field=similarity_siglip_score_left,  # store similarity value here
    )

    # Example: sort by similarity for right eye
    sorted_right = selected_view.sort_by_similarity(
        query="eye",
        k=None,
        reverse=True,
        brain_key=similarity_siglip_model_right,
        dist_field=similarity_siglip_score_right,  # store similarity value here
    )

    updates = {}

    for sample in selected_view.iter_samples(progress=True):
        if sample.has_field(similarity_siglip_score_left) and sample.has_field(similarity_siglip_score_right):
            left = sample[similarity_siglip_score_left]
            right = sample[similarity_siglip_score_right]
            if left is not None and right is not None:
                updates[sample.id] = max(left, right)

    selected_view.set_values(similarity_siglip_score, updates, key_field="id")

    
    # Now `sorted_left` and `sorted_right` are views sorted by similarity for left and right eyes, respectively.
    # ...existing code...

    embeddings_visualization(selected_view, embeddings_fields=[ embeddings_field_left, embeddings_field_right, embeddings_field])
    
    # uniqueness(selected_view, embeddings_fields=[embeddings_field])
    # representativeness(selected_view, embeddings_fields=[embeddings_field])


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
from tqdm import tqdm
import os
from .. import app_config
gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "torch"

import fiftyone as fo  # noqa: E402
# import fiftyone.zoo as foz # noqa: E402
import fiftyone.brain as fob # noqa: E402
import fiftyone.core.collections as foc # noqa: E402


def embeddings_visualization(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    for field in embeddings_fields:
        fob.compute_visualization(
            samples,
            embeddings=field,
            brain_key=f'embeddings_visualization_{field}',
            num_workers=32,)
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
        uniqueness_field = f"uniqueness_{field}"

        # fields_to_load = [uniqueness_field]
        # if samples.has_sample_field("embeddings_clip_model"):
        #     fields_to_load.append("embeddings_clip_model")

        # view: fo.DatasetView = ds.select_fields(fields_to_load)

        fob.compute_uniqueness(
            samples,
            embeddings=field,
            uniqueness_field=uniqueness_field,
            progress=True,
            num_workers=32,
        )


def representativeness(samples: foc.SampleCollection, embeddings_fields: list[str] | str):
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    for field in embeddings_fields:
        fob.compute_representativeness(
            samples,
            embeddings=field,
            representativeness_field=f"representativeness_{field}",
            num_workers=32,
        )


# def compute_clip_embeddings_and_visualization(samples: foc.SampleCollection):
#     model = "clip-vit-base32-torch"
#     embeddings_field_to_save = 'embeddings_clip_model'
#     fob.compute_visualization(
#         samples,
#         model=model,
#         embeddings=embeddings_field_to_save,
#         brain_key=f'embeddings_visualization_clip')


def compute_clip_similarity_2(samples: foc.SampleCollection):
    # Index images by similarity by CLIP model for natural language
    image_index = fob.compute_similarity(
        samples,
        model="clip-vit-base32-torch",
        embeddings="embeddings_clip_model_2",
        brain_key="similarity_clip_model_2",
    )
    return


def compute_clip_similarity(
    samples: foc.SampleCollection,
    source_dataset: fo.Dataset,
    compute_embeddings: bool = True,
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
            source_dataset.delete_sample_field('embeddings_clip_model')
        except AttributeError:
            pass

    print('Compute similarity')
    image_index = fob.compute_similarity(
        samples,
        model="clip-vit-base32-torch" if compute_embeddings else None,
        embeddings="embeddings_clip_model",
        brain_key="similarity_clip_model",
        num_workers=32,
        progress=True,
    )
    return


def compute_openclip_similarity(
    samples: foc.SampleCollection,
    compute_embeddings: bool = True,
    delete_existing_run = False,
    delete_existing_embeddings=False
):
    # Index images by similarity by CLIP model for natural language
    # If the embeddings field exists, the function will do nothing.

    if delete_existing_run:
        try:
            ds.delete_brain_run("similarity_openclip_model")
        except ValueError:
            pass

    if delete_existing_embeddings:
        try:
            ds.delete_sample_field('embeddings_openclip_model')
        except AttributeError:
            pass
    
    # model = foz.load_zoo_model("open-clip-torch") if compute_embeddings else None
    # model = foz.load_zoo_model("clip-vit-base32-torch") if compute_embeddings else None

    image_index = fob.compute_similarity(
        samples,
        # model=model,
        model="open-clip-torch" if compute_embeddings else None,
        embeddings="embeddings_openclip_model",
        brain_key="similarity_openclip_model",
        num_workers=32,
    )
    return


def compute_base_model_similarity(samples: foc.SampleCollection):
    # Index images by similarity by the base model model for natural language
    image_index = fob.compute_similarity(
        samples,
        brain_key="similarity_base_model_32",
        embeddings="base_model_embeddings_32"
    )


def test_compute_clip_similarity_no_save_embeddings(samples: foc.SampleCollection):
        # Index images by similarity by CLIP model for natural language
    image_index = fob.compute_similarity(
        samples,
        model="clip-vit-base32-torch",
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


def compute_near_duplicates_clip(samples: foc.SampleCollection):
    # Find near-duplicate images using CLIP embeddings
    # This will create a field "near_duplicates" in each sample
    index = fob.compute_near_duplicates(
        samples,
        threshold=0.01, # 0.03
        # similarity_index="similarity_clip_model",
        embeddings="embeddings_clip_model",
        num_workers=32,
    )

    _ = index.duplicates_view(
        type_field="dup_type",
        id_field="dup_id",
        dist_field="dup_dist",
        # reverse=False,
    )

if __name__ == '__main__':
    embeddings_fields = 'embeddings_clip_model' #, 'base_model_embeddings_32'

    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]

    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds: fo.Dataset = fo.load_dataset(dataset_name)

    # fields_to_load = []
    # if ds.has_sample_field('embeddings_clip_model'):
    #     fields_to_load.append('embeddings_clip_model')

    # view: fo.DatasetView = (
    #     ds.select_fields(fields_to_load)
    # )

    view: fo.DatasetView = ds.match_tags("gc_test_users", bool=False)

    # compute_openclip_similarity(
    # compute_clip_similarity(
    #     # ds,
    #     view,
    #     source_dataset=ds,
    #     compute_embeddings=True,
    #     delete_existing_run=delete_existing_run,
    #     delete_existing_embeddings=delete_existing_embeddings
    # )

    # embeddings_visualization(ds, embeddings_fields=embeddings_fields)

    view.sort_by_similarity(
        "eye",
        k=None, # sort entire collection
        reverse=True,
        dist_field="non_eye_classification_metric",
        brain_key="similarity_clip_model",
    )

    view.sort_by_similarity(
        "eye",
        k=None, # sort entire collection
        reverse=True,
        dist_field="non_eye_classification_metric_left",
        brain_key="similarity_clip_model_left",
    )

    view.sort_by_similarity(
        "eye",
        k=None, # sort entire collection
        reverse=True,
        dist_field="non_eye_classification_metric_right",
        brain_key="similarity_clip_model_right",
    )

    compute_near_duplicates_clip(view)

    uniqueness(view, embeddings_fields=embeddings_fields)
    representativeness(view, embeddings_fields=embeddings_fields)

    # compute_base_model_similarity(ds)
    # app_config.set_torch_gpu(0)
    # compute_clip_embeddings_and_visualization(ds)
    # app_config.set_torch_gpu(0)
    # test_compute_clip_similarity_no_save_embeddings(ds)
    # compute_grid_classification(ds, params)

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

import yaml
from tqdm import tqdm
import os
import numpy as np
from ... import app_config
gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "torch"

import fiftyone as fo  # noqa: E402
# import fiftyone.zoo as foz # noqa: E402
import fiftyone.brain as fob # noqa: E402
import fiftyone.core.collections as foc # noqa: E402
from fiftyone import ViewField as F # noqa: E402



def main(input_samples: foc.SampleCollection):
    # view.sort_by_similarity(
    #     "eye",
    #     k=None, # sort entire collection
    #     reverse=True,
    #     dist_field="non_eye_classification_metric",
    #     brain_key="similarity_clip_model",
    # )

    metric_field = 'similarity_siglip_score'
    # metric_field = 'non_eye_classification_metric'

    percentile = 0.02

    removed_by_non_eye_automatic_sample_removal = 'removed_by_non_eye_automatic_sample_removal'
    removed_by_similarity_to_non_eye_samples = 'removed_by_similarity_to_non_eye_samples'

    dist_field = "similarity_to_non_eye_image"

    max_dist_value = 0.2

    max_percent_samples_to_remove = 0.05

    #####################

    has_val_view: fo.DatasetView = input_samples.match(
        F(metric_field).exists() & ~F(metric_field).is_null()
    )

    n = has_val_view.count()

    k = max(1, int(np.ceil(percentile * n)))  # at least 1 sample

    max_remove = int(np.floor(max_percent_samples_to_remove * n))
    removed_so_far = input_samples.match(
        F("tags").contains(removed_by_non_eye_automatic_sample_removal)
    ).count()

    percentile_view: fo.DatasetView = (
        has_val_view.sort_by(metric_field, reverse=True)
        .limit(k)
        .select_fields(["id", "tags", metric_field])
    )
    percentile_view.tag_samples(removed_by_non_eye_automatic_sample_removal)

    for sample in percentile_view.iter_samples(progress=True, autosave=True):
        if removed_so_far >= max_remove:
            break
        if removed_by_similarity_to_non_eye_samples in sample['tags']:
            continue

        # untagged_samples: fo.DatasetView = input_samples.match(
        #     ~F("tags").contains(
        #         [
        #             removed_by_non_eye_automatic_sample_removal,
        #             removed_by_similarity_to_non_eye_samples,
        #         ]
        #     )
        # )

        res_view: fo.DatasetView = input_samples.sort_by_similarity(
            sample["id"],
            k=3,
            reverse=False,
            dist_field=dist_field,
            brain_key="similarity_clip_model",
        )
        res_view = res_view.match(
            (
                ~F("tags").contains(
                    [
                        removed_by_non_eye_automatic_sample_removal,
                        removed_by_similarity_to_non_eye_samples,
                    ]
                )
            )
            & F(dist_field).exists()
            & ~F(dist_field).is_nan()
            & (F(dist_field) <= max_dist_value)
        )
        add_count = res_view.count()
        if add_count == 0:
            continue

        remaining = max_remove - removed_so_far
        if remaining <= 0:
            break
        if add_count > remaining:
            res_view = res_view.limit(remaining)
        res_view.tag_samples(removed_by_similarity_to_non_eye_samples)

        removed_so_far += min(add_count, remaining)

            # TODO comprobar que no es None en el res_view
    # TODO Almacenar el valor de la métrica (la distancia) final con la que hemos descartado imágenes
    # TODO multithreading??

    # TODO ver para calzarnos la primera parte
    # percentile_view.tag_samples("removed_by_non_eye_automatic_sample_removal")


    # percentile_view.update_samples(
    #         lambda sample: create_and_add_composite_image(sample, dataset_dir),
    #         num_workers=256, #128, #64, # If not set, it finds a good number of workers automatically.In the server, 64 workers did 130-150 samples/s.
    #         progress=True,
    #     )



if __name__ == '__main__':
    embeddings_fields = 'embeddings_clip_model' #, 'base_model_embeddings_32'

    # with open("params.yaml") as f:
    #     params = yaml.safe_load(f)["train"]

    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds: fo.Dataset = fo.load_dataset(dataset_name)

    view_train_and_val: fo.DatasetView = ds.match_tags("gc_test_users", bool=False)

    main(view_train_and_val)

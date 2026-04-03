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
# os.environ["FIFTYONE_DB_ARGS"] = "--wiredTigerCacheSizeGB 0.25"
# os.environ["FIFTYONE_DB_PORT"] = "27100"
import fiftyone as fo
from fiftyone import ViewField as F
from fiftyone.core.collections import SampleCollection
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class eye_cue_method:
    @staticmethod
    def quantile_bounds(data, lower_q=0.01, upper_q=0.99):
        return np.quantile(data, lower_q), np.quantile(data, upper_q)

    @staticmethod
    def zscore_bounds(data, z=3):
        mean = np.mean(data)
        std = np.std(data)
        return mean - z * std, mean + z * std

    @staticmethod
    def iqr_bounds(data, k=1.5):
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - k * iqr
        upper_bound = q3 + k * iqr
        return lower_bound, upper_bound

    @staticmethod
    def random_view(ds):
        # Generate a reproducible random order
        np.random.seed(42)
        random_scores = np.random.permutation(len(ds))

        # Assign to field in dataset
        ds.set_values(
            "random_index",
            dict(zip(ds.values("id"), random_scores)),
            key_field="id"  # 👈 this fixes the error
        )

        random_view = ds.sort_by("random_index")
        return random_view

    @staticmethod
    def apply_uniqueness_filtering(
        samples: SampleCollection,
        uniqueness_field: str,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        z_value: int = 3,
        iteration: int = 0,
    ):
        """
        Tags samples with low and high uniqueness based on quantile and z-score thresholds,
        excluding samples already tagged as 'similarity_low_0'.
        """
        assert 0 <= lower_quantile <= 1, "lower_quantile must be between 0 and 1"
        assert 0 <= upper_quantile <= 1, "upper_quantile must be between 0 and 1"

        #uniqueness_exclude_tag = f"{uniqueness_exclude_tag}_{iteration}"
        if uniqueness_field not in samples.get_field_schema():
            print(f"Field '{uniqueness_field}' does NOT exist.")
            return

        # Only include samples with uniqueness_field and NOT tagged as similarity_low_0
        valid_view = samples.match(
            F(uniqueness_field).exists()# & ~F("tags").contains(uniqueness_exclude_tag)
        )

        count = valid_view.count()
        if count == 0:
            print("[Uniqueness] No valid samples .")
            return

        print(f"[Uniqueness] Processing {count} valid samples...")

        # Compute bounds
        values = np.array(valid_view.values(uniqueness_field))
        lower_bound, upper_bound = eye_cue_method.quantile_bounds(values, lower_quantile, upper_quantile)
        # lower_bound_z, upper_bound_z = eye_cue_method.zscore_bounds(values, z=z_value)

        # lower_bound = max(lower_bound_q, lower_bound_z)
        # upper_bound = max(upper_bound_q, upper_bound_z)

        # # Log used bounds
        # if lower_bound == lower_bound_q and upper_bound == upper_bound_q:
        #     print(f"[Bounds] Used quantile bounds: [{lower_bound_q:.4f}, {upper_bound_q:.4f}]")
        # elif lower_bound == lower_bound_z and upper_bound == upper_bound_z:
        #     print(f"[Bounds] Used z-score bounds: [{lower_bound_z:.4f}, {upper_bound_z:.4f}]")
        # else:
        #     print("[Bounds] Mixed bounds used:")
        #     print(f"         Lower: {'quantile' if lower_bound == lower_bound_q else 'z-score'} ({lower_bound:.4f})")
        #     print(f"         Upper: {'quantile' if upper_bound == upper_bound_q else 'z-score'} ({upper_bound:.4f})")

        tag_low = f"uniqueness_low_{iteration}"
        tag_high = f"uniqueness_high_{iteration}"

        # Clear old tags
        samples.match_tags([tag_low, tag_high]).untag_samples([tag_low, tag_high])

        # Tag least unique
        if lower_quantile > 0:
            low_view = valid_view.match(F(uniqueness_field) <= lower_bound)
            low_view.tag_samples(tag_low)
            print(f"[Uniqueness] Tagged {low_view.count()} samples as '{tag_low}'")

        # Tag most unique
        if upper_quantile < 1:
            high_view = valid_view.match(F(uniqueness_field) >= upper_bound)
            high_view.tag_samples(tag_high)
            print(f"[Uniqueness] Tagged {high_view.count()} samples as '{tag_high}'")

    @staticmethod
    def apply_representativeness_filtering(
        samples: SampleCollection,
        representativeness_field: str,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        z_value: int = 3,
        iteration: int = 0,
    ):
        """
        Tags samples with low and high representativeness based on quantile thresholds,
        excluding samples already tagged as 'similarity_low_0'.
        """
        assert 0 <= lower_quantile <= 1, "lower_quantile must be between 0 and 1"
        assert 0 <= upper_quantile <= 1, "upper_quantile must be between 0 and 1"
        
        #representativeness_exclude_tag = f"{representativeness_exclude_tag}_{iteration}"

        if representativeness_field not in samples.get_field_schema():
            print(f"Field '{representativeness_field}' does NOT exist.")
            return

        valid_view = samples.match(
            F(representativeness_field).exists() #& ~F("tags").contains(representativeness_exclude_tag)  # Exclude similar outliers
        )

        count = valid_view.count()
        if count == 0:
            print("[Representativeness] No valid samples.")
            return

        print(f"[Representativeness] Processing {count} valid samples...")

        values = np.array(valid_view.values(representativeness_field))
        lower_bound, upper_bound = eye_cue_method.quantile_bounds(values, lower_quantile, upper_quantile)
        # lower_bound_z, upper_bound_z = eye_cue_method.zscore_bounds(values, z=z_value)

        # lower_bound = max(lower_bound_q, lower_bound_z)
        # upper_bound = max(upper_bound_q, upper_bound_z)

        # # Logging which bounds were used
        # if lower_bound == lower_bound_q and upper_bound == upper_bound_q:
        #     print(f"[Bounds] Used quantile bounds: [{lower_bound_q:.4f}, {upper_bound_q:.4f}]")
        # elif lower_bound == lower_bound_z and upper_bound == upper_bound_z:
        #     print(f"[Bounds] Used z-score bounds: [{lower_bound_z:.4f}, {upper_bound_z:.4f}]")
        # else:
        #     print("[Bounds] Mixed bounds used:")
        #     print(f"         Lower: {'quantile' if lower_bound == lower_bound_q else 'z-score'} ({lower_bound:.4f})")
        #     print(f"         Upper: {'quantile' if upper_bound == upper_bound_q else 'z-score'} ({upper_bound:.4f})")

        tag_low = f"representativeness_low_{iteration}"
        tag_high = f"representativeness_high_{iteration}"

        samples.match_tags([tag_low, tag_high]).untag_samples([tag_low, tag_high])

        if lower_quantile > 0:
            low_view = valid_view.match(F(representativeness_field) <= lower_bound)
            low_view.tag_samples(tag_low)
            print(f"[Representativeness] Tagged {low_view.count()} samples as '{tag_low}'")

        if upper_quantile < 1:
            high_view = valid_view.match(F(representativeness_field) >= upper_bound)
            high_view.tag_samples(tag_high)
            print(f"[Representativeness] Tagged {high_view.count()} samples as '{tag_high}'")


    #Solo fiftyOne 1.8
    # import fiftyone.brain.internal.distances as fbd

    # def tag_near_duplicates(
    #     samples: SampleCollection,
    #     embeddings_field: str,
    #     threshold: float = 0.05,
    #     tag: str = "near_duplicate",
    #     sort_by_size: bool = True,
    #     include_singletons: bool = False,
    #     verbose: bool = True,
    # ):
    #     """
    #     Finds and tags near-duplicate images using precomputed embeddings.

    #     Parameters:
    #         samples (SampleCollection): the dataset or view
    #         embeddings_field (str): field containing embeddings
    #         threshold (float): distance threshold for considering samples duplicates
    #         tag (str): the tag to apply to identified duplicates
    #         sort_by_size (bool): sort groups by number of duplicates
    #         include_singletons (bool): if True, include samples without duplicates
    #         verbose (bool): whether to print summary info
    #     """
    #     # Compute duplicates (no brain_key required)
    #     results = fbd.compute_near_duplicates(samples, embeddings=embeddings_field)

    #     # Find duplicate groups
    #     duplicate_groups = results.find_duplicates(threshold=threshold)

    #     if sort_by_size:
    #         duplicate_groups = sorted(duplicate_groups, key=len, reverse=True)

    #     # Flatten all duplicate sample IDs
    #     tagged_ids = set()
    #     for group in duplicate_groups:
    #         if len(group) > 1 or include_singletons:
    #             tagged_ids.update(group)

    #     if not tagged_ids:
    #         if verbose:
    #             print("No duplicates found.")
    #         return

    #     # Apply tag to all found duplicates
    #     samples.select(tagged_ids).tag_samples(tag)
        
    #     if verbose:
    #         print(f"Tagged {len(tagged_ids)} samples as '{tag}' from {len(duplicate_groups)} groups.")

    @staticmethod
    def apply_similarity_filtering_2(
        samples: SampleCollection,
        similarity_field: str,
        lower_quantile: float = 0.05,
        upper_quantile: float = 0.97,
        iteration: int = 0,
        propagate_from_least_similar: bool = False,
        max_similarity_distance: float = 0.2,
        max_additional_samples: int = 100,
        brain_key: str = "similarity_clip_model",
        k_similar: int = 4,
    ):
        """
        Tags samples with low and high similarity based on quantile thresholds.
        Optionally propagates from least similar anchors using existing similarity distances.

        Parameters:
            samples (SampleCollection): Dataset or view to operate on
            similarity_field (str): Field where similarity distances are stored
            lower_quantile (float): Threshold for "most similar" (e.g. 0.01)
            upper_quantile (float): Threshold for "least similar" (e.g. 0.99)
            iteration (int): Iteration index for tag naming
            propagate_from_least_similar (bool): Whether to propagate from outliers
            max_similarity_distance (float): Maximum similarity to propagate
            max_additional_samples (int): Limit on propagated samples
            brain_key (str): Brain key for similarity index
            k_similar (int): How many neighbors to consider during propagation
        """
        assert 0 <= lower_quantile <= 1, "lower_quantile must be between 0 and 1"
        assert 0 <= upper_quantile <= 1, "upper_quantile must be between 0 and 1"

        if similarity_field not in samples.get_field_schema():
            print(f"Field '{similarity_field}' does NOT exist.")
            return

        # Filter valid samples
        valid_view = samples.match(
            F(similarity_field).exists()
        )
        count = valid_view.count()
        if count == 0:
            print(f"[Similarity] No valid samples for '{similarity_field}'")
            return

        print(f"[Similarity] Processing {count} valid samples...")

        # Compute quantile thresholds
        values = np.array(valid_view.values(similarity_field))
        lower_bound, upper_bound = eye_cue_method.quantile_bounds(values, lower_quantile, upper_quantile)
        print(f"[Similarity] Quantiles → lower: {lower_bound:.4f}, upper: {upper_bound:.4f}")

        # Define tags
        tag_low = f"similarity_low_{iteration}"
        tag_high = f"similarity_high_{iteration}"
        tag_propagated = f"similarity_propagated_{iteration}"
        custom_dist_field = f"similarity_siglip_score_propagated_{iteration}_aux"
        propagated_score_field = f"{tag_propagated}_score"
        propagated_id_field = f"{tag_propagated}_id"

        # Clear old tags
        samples.match_tags([tag_low, tag_high, tag_propagated]).untag_samples(
            [tag_low, tag_high, tag_propagated]
        )
         
        if samples._dataset.has_sample_field(propagated_score_field):
            samples._dataset.delete_sample_field(propagated_score_field)
            
        if samples._dataset.has_sample_field(propagated_id_field):
            samples._dataset.delete_sample_field(propagated_id_field)

        # Reset propagated fields for all samples
        print(f"[Reset] Removing fields '{propagated_score_field}' and '{propagated_id_field}' from all samples...")

        # Tag most similar samples
        if lower_quantile > 0:
            most_similar_view = valid_view.match(F(similarity_field) <= lower_bound)
            most_similar_view.tag_samples(tag_low)
            print(f"[Similarity] Tagged {most_similar_view.count()} samples as '{tag_low}'")

        # Tag least similar samples (anchors)
        least_similar_view = valid_view.match(F(similarity_field) >= upper_bound)
        least_similar_view.tag_samples(tag_high)
        print(f"[Similarity] Tagged {least_similar_view.count()} samples as '{tag_high}'")

        # Propagate from least similar samples
        if propagate_from_least_similar:
            print("[Similarity] Propagating from least similar anchors...")
            added = 0
            schema = samples._dataset.get_field_schema()
            if propagated_id_field not in schema:
                samples._dataset.add_sample_field(propagated_id_field, fo.StringField)

            for anchor in least_similar_view.iter_samples(progress=True):
                if added >= max_additional_samples:
                    break

                right_score = getattr(anchor, "similarity_siglip_score_0_right", None)
                left_score = getattr(anchor, "similarity_siglip_score_0_left", None)
                # user_hash_label = getattr(anchor, "user_hash.label", None)

                if right_score > left_score:
                    brain_key_aux = brain_key + "_right"
                else:
                    brain_key_aux = brain_key + "_left"

                # user_samples_view = samples.match(F("user_hash.label") == user_hash_label)

                # similar_view = user_samples_view.sort_by_similarity(
                similar_view = samples.sort_by_similarity(
                    anchor.id,
                    k=k_similar,
                    brain_key=brain_key_aux,
                    dist_field=custom_dist_field,
                    reverse=False,
                ).match(
                    ~F("tags").contains([tag_low, tag_high, tag_propagated]) &
                    F(custom_dist_field).exists() &
                    (F(custom_dist_field) <= max_similarity_distance)
                )

                count_to_add = similar_view.count()
                if count_to_add == 0:
                    continue

                remaining = max_additional_samples - added
                if count_to_add > remaining:
                    similar_view = similar_view.limit(remaining)

                # Move .values() calls BEFORE tagging
                propagated_ids = similar_view.values("random_index")
                propagated_scores = similar_view.values(custom_dist_field)
                anchor_id = getattr(anchor, "random_index", None)
                # Store anchor file path for each propagated sample
                propagated_id_map = {pid: anchor_id for pid in propagated_ids}

                # Store only the similarity score for samples tagged with tag_propagated
                propagated_score_map = {pid: score for pid, score in zip(propagated_ids, propagated_scores)}
                propagated_score_map[anchor_id] = -1.0

                #print(f"[DEBUG] anchor.id={anchor.id}, anchor.filepath={anchor_filepath}, count_to_add={count_to_add}, propagated_ids={propagated_ids}, propagated_scores={propagated_scores}")
                #print(f"[DEBUG] propagated_score_map len={len(propagated_score_map)}, propagated_filepath_map len={len(propagated_filepath_map)}")

                similar_view.tag_samples(tag_propagated)
                added += min(count_to_add, remaining)

                if propagated_score_map:
                    # user_samples_view.set_values(
                    samples.set_values(
                        propagated_score_field,
                        propagated_score_map,
                        key_field="random_index"
                    )
                if propagated_id_map:
                    # user_samples_view.set_values(
                    samples.set_values(
                        propagated_id_field,
                        propagated_id_map,
                        key_field="random_index"
                    )
            # if user_samples_view._dataset.has_sample_field(custom_dist_field):
            if samples._dataset.has_sample_field(custom_dist_field):
                # user_samples_view._dataset.delete_sample_field(custom_dist_field)
                samples._dataset.delete_sample_field(custom_dist_field)
            # print(f"[Similarity] Propagated tag '{tag_propagated}' to {added} additional samples from user '{user_hash_label}'")
            print(f"[Similarity] Propagated tag '{tag_propagated}' to {added} additional samples.")

    @staticmethod
    def apply_mae_filtering(
        all_samples: SampleCollection,
        filtered_samples: SampleCollection,
        mae_field: str,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        z_value: int = 3,  # Optional
        iqr_k: float = 1.6,
        iteration: int = 0,
        mae_exclude_tag: str = "mae_out",
        splits: list = ["train", "val"],  # define your splits here
    ):
        """
        Tags samples with low and high MAE based on IQR or quantile thresholds,
        computed independently for each data split (e.g., 'train', 'val'),
        skipping samples already tagged for exclusion.
        """
        assert 0 <= lower_quantile <= 1, "lower_quantile must be between 0 and 1"
        assert 0 <= upper_quantile <= 1, "upper_quantile must be between 0 and 1"

        if mae_field not in all_samples.get_field_schema():
            print(f"[MAE] Field '{mae_field}' does NOT exist in sample schema.")
            return

        exclude_tag = f"{mae_exclude_tag}_{iteration}"

        # Remove previous tags for this iteration
        all_samples.untag_samples([f"{mae_exclude_tag}_low_*_{iteration}", f"{mae_exclude_tag}_high_*_{iteration}"])

        tag_low = f"{mae_exclude_tag}_low_{iteration}"
        tag_high = f"{mae_exclude_tag}_high_{iteration}"
        all_samples.untag_samples([tag_low,tag_high])

        for split in splits:
            print(f"\n[MAE:] Processing split: '{split}'")

            # --- Filter view for this split ---
            split_view = all_samples.match(
                F("tags").contains(split)
                & F(mae_field).exists()
                & ~F("tags").contains(exclude_tag)
            )
            count = split_view.count()
            if count == 0:
                print(f"[MAE:] No samples found for split '{split}'. Skipping.")
                continue

            mae_values = np.array(split_view.values(mae_field))

            # --- Compute thresholds ---
            if iqr_k == 0:
                lower_bound, upper_bound = eye_cue_method.quantile_bounds(mae_values, lower_quantile, upper_quantile)
                method = f"Quantiles ({lower_quantile:.2f}-{upper_quantile:.2f})"
            else:
                lower_bound, upper_bound = eye_cue_method.iqr_bounds(mae_values, k=iqr_k)
                method = f"IQR (k={iqr_k})"

            print(f"[MAE:] {split}: Using {method} → Bounds: [{lower_bound:.4f}, {upper_bound:.4f}]")

            split_filtered_view = filtered_samples.match(
                F("tags").contains(split)
                & F(mae_field).exists()
                & ~F("tags").contains(exclude_tag)
            )

            low_view_split = split_filtered_view.match(F(mae_field) <= lower_bound)
            high_view_split = split_filtered_view.match(F(mae_field) >= upper_bound)

            low_count = low_view_split.count()
            high_count = high_view_split.count()
            
            low_view_split.tag_samples(tag_low)
            high_view_split.tag_samples(tag_high)


            print(f"[MAE:] {split} - Tagged {low_count} low-error samples → '{tag_low}'")
            print(f"[MAE:] {split} - Tagged {high_count} high-error samples → '{tag_high}'")


        print("\n[MAE:] Done filtering all splits.")

def main():
    # --- FLEXIBLE MODEL/ITERATION ---
    model_type = "siglip"  # or "clip"
    custom_model_name = "custom_model_embedding_524_eye_selection" #uniqueness_custom_model_embedding_32_0_eye_selection
    gaze_estimator_config = app_config.load_config()
    dataset_name = str(gaze_estimator_config["dataset_name"])
    print(f"✅ Loaded dataset name from config: {dataset_name}")
    n_iteration = int(gaze_estimator_config["n_iteration"])

    ds: fo.Dataset = fo.load_dataset(dataset_name)
    print(f"✅ Loaded dataset '{dataset_name}' with {ds.count()} samples.")
    view_train_and_val: fo.DatasetView  = ds.match_tags("gc_test_users", bool=False)

    if n_iteration > 0:
        # Select only samples tagged with "selection_0"
        selected_view = ds.match_tags(f"selected_{n_iteration - 1}")
        print(f"✅ Loaded {selected_view.count()} samples with tag selection_{n_iteration - 1}")
    else:
        selected_view = ds
        print(f"✅ Loaded all {selected_view.count()} samples, iteration 0")
        
    # Step 3: Shuffle the filtered view
    #view_train_and_val = eye_cue_method.random_view(selected_view)

    # --- Dynamic field/tag names ---
    similarity_field = f"similarity_{model_type}_score_{n_iteration}"
    uniqueness_field = f"uniqueness_k10_{custom_model_name}_{n_iteration}"#uniqueness_custom_model_embedding_32_0
    representativeness_field = f"representativeness_{custom_model_name}_{n_iteration}"
    non_eye_tag = "non_eye_selection"
    eye_tag = "eye_selection"
    brain_key = f"similarity_{model_type}_model_{n_iteration}"
    mae_field = f"MAE_model_{n_iteration}"
    mae_field_x = f"MAE_model_{n_iteration}_x"
    mae_field_y = f"MAE_model_{n_iteration}_y"

    plot_jaccard = False
    similarity_filtering = False
    mae_filtering = True
    representativeness_filtering = False
    uniqueness_filtering = False 
    
    if similarity_filtering:
        # --- Filtering ---
        
        eye_cue_method.apply_similarity_filtering_2(
            samples=ds,
            similarity_field=similarity_field,
            lower_quantile=0.1,
            upper_quantile=0.97,
            iteration=n_iteration,
            propagate_from_least_similar=False,
            max_similarity_distance=0.04,
            max_additional_samples=float('inf'),
            brain_key=brain_key,
            k_similar=8,
        )

        ds.match_tags([eye_tag, non_eye_tag]).untag_samples([eye_tag, non_eye_tag])

        tags = [
            f"similarity_high_{n_iteration}",
            f"similarity_propagated_{n_iteration}"
        ]

        combined_view = selected_view.match_tags(tags)
        combined_view.tag_samples(non_eye_tag)
        print(f"✅ Tagged {combined_view.count()} samples as '{non_eye_tag}'")

        similarity_view = selected_view.match_tags(tags[0])
        propagated_view = selected_view.match_tags(tags[1])
        print(f"✅ Tagged {similarity_view.count()} samples as '{tags[0]}'")
        print(f"✅ Tagged {propagated_view.count()} samples as '{tags[1]}'")

        unselected_view = selected_view.match_tags(tags, bool=False)
        unselected_view.tag_samples(eye_tag)
        print(f"✅ Similarity: Tagged {unselected_view.count()} samples as '{eye_tag}'")

    if mae_filtering:
        upper_quantile = 0.9999
        iqr_k = 1.5
        selected_view = ds.match_tags(eye_tag)
        splits: list = [f"train_{n_iteration}", f"val_{n_iteration}"]

        eye_cue_method.apply_mae_filtering(
            all_samples=ds,
            filtered_samples=selected_view,
            mae_field=mae_field,
            lower_quantile=0.01,
            upper_quantile=upper_quantile,
            z_value=3,
            iqr_k=iqr_k,
            iteration=n_iteration,
            mae_exclude_tag="mae_out",
            splits = splits,
        )

        eye_cue_method.apply_mae_filtering(
            all_samples=ds,
            filtered_samples=selected_view,
            mae_field=mae_field_x,
            lower_quantile=0.01,
            upper_quantile=upper_quantile,
            z_value=3,
            iqr_k=iqr_k,
            iteration=n_iteration,
            mae_exclude_tag="mae_out_x",
            splits = splits,
        )

        eye_cue_method.apply_mae_filtering(
            all_samples=ds,
            filtered_samples=selected_view,
            mae_field=mae_field_y,
            lower_quantile=0.01,
            upper_quantile=upper_quantile,
            z_value=3,
            iqr_k=iqr_k,
            iteration=n_iteration,
            mae_exclude_tag="mae_out_y",
            splits = splits,
        )

        # --- Tags de outliers que quieres excluir ---
        tags_to_exclude = [
            f"mae_out_high_{n_iteration}",
            f"mae_out_x_high_{n_iteration}",
            f"mae_out_y_high_{n_iteration}",
            f"mae_out_x_low_{n_iteration}",
            f"mae_out_y_low_{n_iteration}",
        ]

        # --- Tag para muestras con error aceptable ---
        good_mae_tag = f"mae_inlier_{n_iteration}"
        bad_mae_tag = f"mae_outlier_{n_iteration}"
        ds.match_tags([good_mae_tag]).untag_samples([good_mae_tag])
        ds.match_tags([bad_mae_tag]).untag_samples([bad_mae_tag])

        # --- Filtrar vista sin outliers y etiquetar ---
        inlier_view = selected_view.match(
            ~(F("tags").contains(tags_to_exclude, all=False))
        )
        outlier_view = selected_view.match(
            (F("tags").contains(tags_to_exclude, all=False))
        )
        
        inlier_view.tag_samples(good_mae_tag)
        print(f"✅ MAE: Tagged {inlier_view.count()} samples as '{good_mae_tag}' and {outlier_view.count()} samples as '{bad_mae_tag}'")

    if uniqueness_filtering:
        eye_cue_method.apply_uniqueness_filtering(
            view_train_and_val,
            uniqueness_field=uniqueness_field,
            lower_quantile=0.02,
            upper_quantile=1,
            z_value=3,
            iteration=n_iteration,
        )

        # --- Tags de outliers que quieres excluir ---
        tags_to_exclude = [
            f"uniqueness_low_{n_iteration}",
            f"uniqueness_high_{n_iteration}",
        ]

        # --- Tag para muestras con error aceptable ---
        good_uniqueness_tag = f"uniqueness_inlier_{n_iteration}"
        ds.match_tags([good_uniqueness_tag]).untag_samples([good_uniqueness_tag])
    
        # --- Filtrar vista sin outliers y etiquetar ---
        inlier_view = selected_view.match(~(F("tags").contains(tags_to_exclude[0])))

        inlier_view.tag_samples(good_uniqueness_tag)
        print(f"✅ Tagged {inlier_view.count()} samples as '{good_uniqueness_tag}'")

    if representativeness_filtering:
        eye_cue_method.apply_representativeness_filtering(
            view_train_and_val,
            representativeness_field=representativeness_field,
            lower_quantile=0.02,
            upper_quantile=1,
            z_value=3,
            iteration=n_iteration,
        )

        # --- Tags de outliers que quieres excluir ---
        tags_to_exclude = [
            f"representativeness_low_{n_iteration}",
            f"representativeness_high_{n_iteration}",
        ]

        # --- Tag para muestras con error aceptable ---
        good_representativeness_tag = f"representativeness_inlier_{n_iteration}"
        ds.match_tags([good_representativeness_tag]).untag_samples([good_representativeness_tag])
    
        # --- Filtrar vista sin outliers y etiquetar ---
        inlier_view = selected_view.match(~(F("tags").contains(tags_to_exclude[0])))

        inlier_view.tag_samples(good_representativeness_tag)
        print(f"✅ Tagged {inlier_view.count()} samples as '{good_representativeness_tag}'")

    # --- Tag lists ---
    tags = [
        f"uniqueness_low_{n_iteration}",
        f"uniqueness_high_{n_iteration}",
        f"representativeness_low_{n_iteration}",
        f"representativeness_high_{n_iteration}",
        f"similarity_low_{n_iteration}",
        f"similarity_high_{n_iteration}",
        f"similarity_propagated_{n_iteration}",
        #f"mae_out_low_{n_iteration}",
        f"mae_out_high_{n_iteration}",
        f"mae_out_x_low_{n_iteration}",
        f"mae_out_x_high_{n_iteration}",
        f"mae_out_y_low_{n_iteration}",
        f"mae_out_y_high_{n_iteration}",
    ]

    tag_to_ids = {
        tag: set(ds.match_tags(tag).values("id"))
        for tag in tags
    }

    # Create a matrix to store overlaps
    overlap_matrix = pd.DataFrame(index=tags, columns=tags)

    for tag1 in tags:
        for tag2 in tags:
            intersection = tag_to_ids[tag1] & tag_to_ids[tag2]
            union = tag_to_ids[tag1] | tag_to_ids[tag2]
            if union:
                score = len(intersection) / len(union)
            else:
                score = 0.0
            overlap_matrix.loc[tag1, tag2] = round(score, 3)

    overlap_float = overlap_matrix.astype(float)

    if plot_jaccard:
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(overlap_float, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(tags)):
            for j in range(len(tags)):
                value = overlap_float.iloc[i, j]
                try:
                    num_value = pd.to_numeric(value, errors='coerce')
                    color = "white" if num_value > 0.5 else "black"
                except Exception:
                    color = "black"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)
        ax.set_xticks(np.arange(len(tags)))
        ax.set_yticks(np.arange(len(tags)))
        ax.set_xticklabels(tags, rotation=45, ha="right")
        ax.set_yticklabels(tags)
        ax.set_title("Tag Overlap Matrix (Jaccard Index)")
        fig.colorbar(im, ax=ax, label="Jaccard Index")
        plt.tight_layout()
        plt.show()

    tags = [
        f"uniqueness_low_{n_iteration}",
        f"uniqueness_high_{n_iteration}",
        f"representativeness_low_{n_iteration}",
        f"representativeness_high_{n_iteration}",
        #f"similarity_low_{n_iteration}",
        f"similarity_high_{n_iteration}",
        f"similarity_propagated_{n_iteration}",
        f"mae_out_high_{n_iteration}",
        f"mae_out_x_low_{n_iteration}",
        f"mae_out_x_high_{n_iteration}",
        f"mae_out_y_low_{n_iteration}",
        f"mae_out_y_high_{n_iteration}",
    ]

    for tag in tags:
        print(f"{tag}: {ds.match_tags(tag).count()} samples")

    # unselected_tag = f"unselection_{n_iteration}"
    # selection_tag = f"selected_{n_iteration}"

    # if n_iteration > 0:
    #     # Select only samples tagged with "selection_0"
    #     selected_view = ds.match_tags(f"selected_{n_iteration - 1}")
    #     print(f"✅ Loaded {selected_view.count()} samples with tag selection_{n_iteration - 1}")
    # else:
    #     selected_view = ds
    #     print(f"✅ Loaded all {selected_view.count()} samples")

    # ds.match_tags([selection_tag, unselected_tag]).untag_samples([selection_tag, unselected_tag])

    # combined_view = selected_view.match_tags(tags)
    # combined_view.tag_samples(unselected_tag)
    # print(f"✅ Tagged {combined_view.count()} samples as '{unselected_tag}'")

    # unselected_view = selected_view.match_tags(tags, bool=False)
    # unselected_view.tag_samples(selection_tag)
    # print(f"✅ Tagged {unselected_view.count()} samples as '{selection_tag}'")

if __name__ == '__main__':
    main()

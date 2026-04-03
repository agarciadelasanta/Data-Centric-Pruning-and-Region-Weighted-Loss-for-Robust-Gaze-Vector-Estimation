from pathlib import Path
import sys

# HACK to import from higher level folders without package configuration (same as automatic_sample_removal.py)
if not __package__:
    levels_to_project_dir = 2
    current_file_path = Path(__file__).resolve()
    top_package_containing_folder = current_file_path.parents[levels_to_project_dir + 1]
    sys.path.insert(0, str(top_package_containing_folder))
    package_name_parts = current_file_path.parts[-2 - levels_to_project_dir : -1]
    __package__ = ".".join(package_name_parts)

import os
from ... import app_config

gaze_estimator_config = app_config.load_config()
os.environ["CUDA_VISIBLE_DEVICES"] = str(gaze_estimator_config["gpu_to_use"])
os.environ["FIFTYONE_DEFAULT_ML_BACKEND"] = "tensorflow"  # "torch"

import fiftyone as fo
from fiftyone import ViewField as F
# from fiftyone.brain.similarity import SimilarityIndex
# from fiftyone.brain.internal.core.sklearn import SklearnSimilarityIndex

import numpy as np
from tqdm.auto import tqdm
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .automatic_sample_removal import eye_cue_method

# number of worker threads
MAX_WORKERS = 6 # 3 # Use 3 for full GazeCapture


def ensure_random_index(ds: fo.Dataset):
    """
    Ensures that a stable 'random_index' field exists for all samples.
    If it already exists, nothing is changed.
    """
    schema = ds.get_field_schema()
    if "random_index" in schema:
        print("[Init] 'random_index' field already exists, reusing it")
        return

    print("[Init] Creating 'random_index' field...")
    eye_cue_method.random_view(ds)  # this sets 'random_index' on the dataset
    print("[Init] 'random_index' created")


class Counter:
    def __init__(self):
        self.value = 0


def _progress_monitor(total_anchors, progress_counter: Counter,  progress_lock: threading.Lock, refresh_interval=0.5):
    """
    Runs in a background thread and updates a tqdm progress bar based on
    `progress_counter.value` until it reaches `total_anchors`.
    """
    pbar = tqdm(total=total_anchors, desc="Anchors", unit="anchor")
    last = 0

    while True:
        with progress_lock:
            current = progress_counter.value

        delta = current - last
        if delta > 0:
            pbar.update(delta)
            last = current

        if current >= total_anchors:
            break

        time.sleep(refresh_interval)

    pbar.close()


def _propagate_for_user(args):
    (
        ds,
        n_iteration,
        brain_key_base,
        brain_indices,
        max_similarity_distance,
        max_additional_samples_per_user,
        k_similar,
        user_hash_label,
        progress_counter,
        progress_lock,
    ) = args

    try:

        tag_low = f"similarity_low_{n_iteration}"
        tag_high = f"similarity_high_{n_iteration}"
        tag_propagated = f"similarity_propagated_{n_iteration}"


        # Samples belonging to this user
        user_samples_view: fo.DatasetView = ds.match(
            F("user_hash.label") == user_hash_label
        )
        least_similar_view: fo.DatasetView = user_samples_view.match_tags([tag_high])

        # Accumulators for this user (keyed by random_index)
        local_score_map = {}
        local_id_map = {}
        added = 0

        for anchor in least_similar_view.iter_samples(progress=False):
            if added >= max_additional_samples_per_user:
                break

            # update global progress
            with progress_lock:
                progress_counter.value += 1

            right_score = getattr(anchor, "similarity_siglip_score_0_right", None)
            left_score = getattr(anchor, "similarity_siglip_score_0_left", None)

            # Choose which side's brain key to use
            if right_score is None and left_score is None:
                continue

            if left_score is None or (right_score is not None and right_score > left_score):
                brain_key_aux = brain_key_base + "_right"
            else:
                brain_key_aux = brain_key_base + "_left"

            similarity_index = brain_indices.get(brain_key_aux)
            if similarity_index is None:
                # brain run missing or failed to load
                continue

            # IMPORTANT: no use_view here, we share the index across threads
            query = anchor["id"]
            kwargs = dict(
                query=similarity_index._parse_query(query),
                k=k_similar,
                reverse=False,
                aggregation="mean",
                return_dists=True,
            )
            sample_ids, label_ids, dists = similarity_index._kneighbors(**kwargs)

            id_to_dist = dict(zip(sample_ids, dists))

            # Filter out already-tagged or low/high/propagated samples
            # view: fo.DatasetView = user_samples_view.select(sample_ids).match(
            view: fo.DatasetView = ds.select(sample_ids).match(
                ~F("tags").contains([tag_low, tag_high, tag_propagated])
            )
            filtered_ids: list[str] = view.values("id")
            if not filtered_ids:
                continue

            filtered_dists = [id_to_dist[sid] for sid in filtered_ids]

            d = np.asarray(filtered_dists)
            mask = d <= max_similarity_distance
            if not mask.any():
                continue

            selected_ids = np.asarray(filtered_ids)[mask].tolist()
            selected_dists = d[mask].tolist()

            # respect per-user cap
            remaining = max_additional_samples_per_user - added
            if remaining <= 0:
                break

            if len(selected_ids) > remaining:
                selected_ids = selected_ids[:remaining]
                selected_dists = selected_dists[:remaining]

            similar_view: fo.DatasetView = ds.select(selected_ids)
            count_to_add = similar_view.count()
            if count_to_add == 0:
                continue

            added += count_to_add

            propagated_ids = similar_view.values("random_index")
            anchor_idx = getattr(anchor, "random_index", None)

            # accumulate per-user maps
            for pid, score in zip(propagated_ids, selected_dists):
                local_id_map[pid] = anchor_idx
                local_score_map[pid] = float(score)

            if anchor_idx is not None:
                # mark anchor itself with score -1 (not tagged as neighbor later)
                local_score_map[anchor_idx] = -1.0
                # ensure id_map has this key so merge does not crash
                local_id_map[anchor_idx] = anchor_idx  # or None if you prefer

        # Return what the caller asked for: tag + maps
        return local_score_map, local_id_map
    except Exception as e:
        print(f"[User {user_hash_label}] ERROR during propagation: {e}")
        return {}, {}


def main():
    dataset_name = str(gaze_estimator_config["dataset_name"])
    n_iteration = int(gaze_estimator_config["n_iteration"])

    # Keep in sync with automatic_sample_removal.py
    model_type = "siglip"
    brain_key_base = f"similarity_{model_type}_model_{n_iteration}"

    ds: fo.Dataset = fo.load_dataset(dataset_name)

    # Preload brain indices ONCE in the main thread
    brain_indices = {}

    for suffix in ("_right", "_left"):
        key = brain_key_base + suffix
        try:
            print(f"[Init] Loading brain results '{key}'...")
            brain_indices[key] = ds.load_brain_results(key) #SklearnSimilarityIndex
            print(f"[Init] Loaded brain results '{key}'")
        except Exception as e:
            brain_indices[key] = None
            print(f"[Init] WARNING: could not load brain results '{key}': {e}")

    # FIXME remove
    ds.delete_sample_field("random_index")  # force recreation

    # Make sure random_index exists
    ensure_random_index(ds)

    # tag_low = f"similarity_low_{n_iteration}"
    tag_high = f"similarity_high_{n_iteration}"
    tag_propagated = f"similarity_propagated_{n_iteration}"

    propagated_score_field = f"{tag_propagated}_score"
    propagated_id_field = f"{tag_propagated}_id"

    # Reset previous propagation info (if any)
    print("[Init] Clearing previous propagation info (if any)...")
    print("[Init] Untagging previous propagated samples...")
    ds.match_tags([tag_propagated]).untag_samples([tag_propagated])

    print("[Init] Deleting previous propagated score fields (if any)...")
    if ds._dataset.has_sample_field(propagated_score_field):
        ds._dataset.delete_sample_field(propagated_score_field)
    print("[Init] Deleting previous propagated id fields (if any)...")
    if ds._dataset.has_sample_field(propagated_id_field):
        ds._dataset.delete_sample_field(propagated_id_field)
    # Do NOT delete custom_dist_field here; workers will use it

    print("[Global] Finding all users that have least-similar anchors...")
    anchors_view = ds.match_tags([tag_high])
    total_anchors = anchors_view.count()
    if total_anchors == 0:
        print(f"No samples found with tag '{tag_high}'. Nothing to propagate.")
        return

    user_labels = anchors_view.values("user_hash.label")
    unique_users = sorted({u for u in user_labels if u is not None})
    print(f"[Global] Found {len(unique_users)} user(s) with anchors")
    print(f"[Global] Total anchors to process: {total_anchors}")

    # Parallel parameters
    max_additional_samples_per_user = float("inf")
    k_similar = 8
    max_similarity_distance = 0.04

    # Shared counter for progress (threads, so a simple object + lock is enough)
    progress_counter = Counter()
    progress_lock = threading.Lock()

    args_list = [
        (
            ds,
            n_iteration,
            brain_key_base,
            brain_indices,
            max_similarity_distance,
            max_additional_samples_per_user,
            k_similar,
            user_hash_label,
            progress_counter,
            progress_lock,
        )
        for user_hash_label in unique_users
    ]

    num_workers = min(len(unique_users), MAX_WORKERS or 1)

    # Global accumulators across all users
    global_score_map = {}
    global_id_map = {}

    if num_workers <= 1:
        print("[Global] Running propagation in a single thread")
        monitor = threading.Thread(
            target=_progress_monitor,
            args=(total_anchors, progress_counter, progress_lock),
            daemon=True,
        )
        monitor.start()

        for args in args_list:
            score_map, id_map = _propagate_for_user(args)
            # global_score_map.update(score_map)
            # global_id_map.update(id_map)
            for rid, score in score_map.items():
                anchor_idx = id_map.get(rid, None)
                if anchor_idx is None:
                    # Should not happen, but don't crash a 30h run for it
                    print(f"[WARN] Missing id_map entry for random_index={rid}, skipping")
                    continue
                if (rid not in global_score_map) or (score < global_score_map[rid]):
                    global_score_map[rid] = score
                    global_id_map[rid] = id_map[rid]

        monitor.join()
    else:
        print(f"[Global] Running propagation in parallel with {num_workers} threads")

        monitor = threading.Thread(
            target=_progress_monitor,
            args=(total_anchors, progress_counter, progress_lock),
            daemon=True,
        )
        monitor.start()

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_propagate_for_user, args) for args in args_list]
            for fut in futures:
                score_map, id_map = fut.result()
                # global_score_map.update(score_map)
                # global_id_map.update(id_map)
                for rid, score in score_map.items():
                    anchor_idx = id_map.get(rid, None)
                    if anchor_idx is None:
                        # Should not happen, but don't crash a 30h run for it
                        print(f"[WARN] Missing id_map entry for random_index={rid}, skipping")
                        continue
                    if (rid not in global_score_map) or (score < global_score_map[rid]):
                        global_score_map[rid] = score
                        global_id_map[rid] = id_map[rid]

        monitor.join()

    # ------------------------------------------------------------------
    # Apply writes ONCE, in main thread, using the aggregated maps
    # ------------------------------------------------------------------

    # Store info for all samples (keyed by random_index)
    if global_score_map:
        ds.set_values(
            propagated_score_field,
            global_score_map,
            key_field="random_index",
        )

    if global_id_map:
        ds.set_values(
            propagated_id_field,
            global_id_map,
            key_field="random_index",
        )

    # Tag neighbors: all samples that got a propagated score != -1.0
    neighbor_random_indices = [
        rid for rid, score in global_score_map.items() if score != -1.0
    ]
    if neighbor_random_indices:
        ds.match(F("random_index").is_in(neighbor_random_indices)).tag_samples(
            tag_propagated
        )

    print(f"[Global] Propagation completed. Total samples tagged as '{tag_propagated}': {ds.match_tags([tag_propagated]).count()}")

    # ------------------------------------------------------------------
    # Recompute eye/non-eye tags based on similarity_high + propagated
    # ------------------------------------------------------------------
    non_eye_tag = "non_eye_selection"
    eye_tag = "eye_selection"

    ds.match_tags([eye_tag, non_eye_tag]).untag_samples([eye_tag, non_eye_tag])

    if n_iteration > 0:
        selected_view = ds.match_tags(f"selected_{n_iteration - 1}")
        print(
            f"[Global] Loaded {selected_view.count()} samples with tag selected_{n_iteration - 1}"
        )
    else:
        selected_view = ds
        print(f"[Global] Loaded all {selected_view.count()} samples for iteration 0")

    similarity_tags_for_eye = [
        f"similarity_high_{n_iteration}",
        f"similarity_propagated_{n_iteration}",
    ]

    combined_view = selected_view.match_tags(similarity_tags_for_eye)
    combined_view.tag_samples(non_eye_tag)
    print(f"[Global] Tagged {combined_view.count()} samples as '{non_eye_tag}'")

    unselected_view = selected_view.match_tags(similarity_tags_for_eye, bool=False)
    unselected_view.tag_samples(eye_tag)
    print(f"[Global] Tagged {unselected_view.count()} samples as '{eye_tag}'")

    # ------------------------------------------------------------------
    # Recompute final selected_{n} / unselection_{n} tags including propagation
    # ------------------------------------------------------------------
    tags_for_selection = [
        f"uniqueness_low_{n_iteration}",
        f"uniqueness_high_{n_iteration}",
        f"representativeness_low_{n_iteration}",
        f"representativeness_high_{n_iteration}",
        f"similarity_low_{n_iteration}",
        f"similarity_high_{n_iteration}",
        f"similarity_propagated_{n_iteration}",
        f"mae_out_high_{n_iteration}",
        f"mae_out_x_low_{n_iteration}",
        f"mae_out_x_high_{n_iteration}",
        f"mae_out_y_low_{n_iteration}",
        f"mae_out_y_high_{n_iteration}",
    ]

    unselected_tag = f"unselection_{n_iteration}"
    selection_tag = f"selected_{n_iteration}"

    ds.match_tags([selection_tag, unselected_tag]).untag_samples(
        [selection_tag, unselected_tag]
    )

    if n_iteration > 0:
        selected_view = ds.match_tags(f"selected_{n_iteration - 1}")
    else:
        selected_view = ds

    combined_view = selected_view.match_tags(tags_for_selection)
    combined_view.tag_samples(unselected_tag)
    print(f"[Global] Tagged {combined_view.count()} samples as '{unselected_tag}'")

    unselected_view = selected_view.match_tags(tags_for_selection, bool=False)
    unselected_view.tag_samples(selection_tag)
    print(f"[Global] Tagged {unselected_view.count()} samples as '{selection_tag}'")


if __name__ == "__main__":
    main()

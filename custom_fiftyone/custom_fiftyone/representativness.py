import fiftyone.core.collections as foc
import numpy as np
from typing import Sequence, Union

from .utils import normalize_with_iqr, reset_field_if_exists

def calc_single_gaze_dirvec2angles_numpy(normalized_direction_vector_batch: np.ndarray):
    """
    Normalized direction vector to 2D angles (pitch, yaw).
    """

    batch_x = normalized_direction_vector_batch[:, 0]
    batch_y = normalized_direction_vector_batch[:, 1]
    batch_z = normalized_direction_vector_batch[:, 2]

    batch_pitch = np.arcsin(-batch_y)
    batch_yaw = np.arctan2(-batch_x, -batch_z)
    batch_yaw *= -1

    return batch_pitch, batch_yaw

def representativeness(
    samples: foc.SampleCollection,
    embeddings_fields: Union[str, Sequence[str]],
    tag_names: Union[str, Sequence[str]] = "",
    grid_width: int = 5,
    grid_height: int = 5,
    pitch_limits: tuple[float, float] = (-1.0, 1.0),
    yaw_limits: tuple[float, float] = (-1.0, 1.0),
    pitch_field: str = "gt_gaze_pitch.value",
    yaw_field: str = "gt_gaze_yaw.value",
    metric: str = "euclidean",
) -> None:
    """
    High-level convenience wrapper to compute *zonified* representativeness
    for one or more embedding fields, optionally on a subset of samples
    selected by tags.

    - Clusters are defined in pitch/yaw space (fixed grid).
    - Representativeness inside each cluster is computed in embedding space.
    """
    # normalize inputs
    if isinstance(embeddings_fields, str):
        embeddings_fields = (embeddings_fields,)

    if isinstance(tag_names, str):
        tag_names = (tag_names,)

    name_tag_extra = ""

    # Build filtered view and name suffix based on tags
    if not tag_names or tag_names == ("",):
        filtered_view = samples
    else:
        filtered_view = samples.match_tags(tag_names, all=False)
        print(f"Computing zonified representativeness for tags: {tag_names}")

        for tag in tag_names:
            name_tag_extra += f"_{tag}"

    print(f"Number of samples in filtered view: {len(filtered_view)}")
    print(f"Using embeddings fields: {embeddings_fields}")
    print(
        f"Using grid_width={grid_width}, grid_height={grid_height} "
        f"for zonified representativeness"
    )

    for field in embeddings_fields:
        print(f"Processing embeddings field: {field}")
        # same split logic as uniqueness()
        if len(field) >= 2:
            field_1, field_2 = field[:-2], field[-2:]
        else:
            field_1, field_2 = field, ""

        rep_field = (
            f"representativeness_zonified_{field_1}{name_tag_extra}{field_2}"
        )
        print(
            f"Computing zonified representativeness for field: {field} "
            f"with field name: {rep_field}"
        )

        reset_field_if_exists(samples, rep_field)

        compute_representativeness_zonified(
            filtered_view,
            embeddings_field=field,
            pitch_field=pitch_field,
            yaw_field=yaw_field,
            representativeness_field=rep_field,
            grid_width=grid_width,
            grid_height=grid_height,
            pitch_limits=pitch_limits,
            yaw_limits=yaw_limits,
            metric=metric,
        )

def compute_representativeness_zonified(
    samples: foc.SampleCollection,
    embeddings_field: str,
    pitch_field: str,
    yaw_field: str,
    representativeness_field: str,
    grid_width: int = 5,
    grid_height: int = 5,
    pitch_limits: tuple[float, float] = (-1.0, 1.0),
    yaw_limits: tuple[float, float] = (-1.0, 1.0),
    metric: str = "euclidean",
) -> np.ndarray:
    """
    Compute zonified representativeness for a single embeddings field.

    Steps:
      1) Use pitch_field & yaw_field to assign each sample to a grid bin
         in pitch/yaw space  -> cluster ID
      2) For each bin:
           - compute centroid of embeddings in that bin
           - compute distance of each embedding to centroid
           - map distances in that bin to [0, 1]:
                * closest to centroid -> 1.0
                * farthest           -> 0.0

    The representativeness scores are written into `representativeness_field`
    on the provided `samples` collection (dataset or view).
    """
    # --- gather data ---
    pitch_raw = samples.values(pitch_field)
    yaw_raw = samples.values(yaw_field)
    emb_list = samples.values(embeddings_field)

    try:
        pitch = np.asarray(pitch_raw, dtype=np.float32)
        yaw   = np.asarray(yaw_raw,   dtype=np.float32)
    except Exception as e:
        raise ValueError(
            f"Could not convert pitch/yaw values to float.\n"
            f"field pitch_field='{pitch_field}' example values: {pitch_raw[:3]}\n"
            f"field yaw_field='{yaw_field}'   example values: {yaw_raw[:3]}"
        ) from e

    if len(emb_list) == 0:
        raise ValueError(f"No embeddings found in field '{embeddings_field}'")

    embeddings = np.stack(emb_list, axis=0).astype(np.float32)

    N = embeddings.shape[0]
    if pitch.shape[0] != N or yaw.shape[0] != N:
        raise ValueError(
            f"Pitch/yaw and embeddings must have same N, got "
            f"{pitch.shape[0]}, {yaw.shape[0]}, {N}"
        )

    # --- define grid in pitch/yaw ---
    pitch_min, pitch_max = pitch_limits
    yaw_min, yaw_max = yaw_limits

    pitch_step = (pitch_max - pitch_min) / grid_height
    yaw_step = (yaw_max - yaw_min) / grid_width

    # --- assign bins (cluster IDs) ---
    raw_pitch_bin = np.floor((pitch - pitch_min) / pitch_step)
    pitch_bin = np.clip(raw_pitch_bin, 0, grid_height - 1).astype(int)

    raw_yaw_bin = np.floor((yaw - yaw_min) / yaw_step)
    yaw_bin = np.clip(raw_yaw_bin, 0, grid_width - 1).astype(int)

    flat_bin_idx = pitch_bin * grid_width + yaw_bin
    total_bins = grid_height * grid_width

    # --- per-bin centroid in embedding space ---
    representativeness = np.zeros(N, dtype=np.float32)

    for b in range(total_bins):
        print(f"\rProcessing bin {b+1}/{total_bins}...", end="", flush=True)

        idxs = np.where(flat_bin_idx == b)[0]
        if idxs.size == 0:
            continue

        emb_bin = embeddings[idxs]  # (M, D)
        center = emb_bin.mean(axis=0)

        # distances in embedding space
        if metric == "euclidean":
            d_bin = np.linalg.norm(emb_bin - center, axis=1)
        elif metric == "cosine":
            center_norm = center / (np.linalg.norm(center) + 1e-8)
            emb_norm = emb_bin / (
                np.linalg.norm(emb_bin, axis=1, keepdims=True) + 1e-8
            )
            d_bin = 1.0 - np.clip(emb_norm @ center_norm, -1.0, 1.0)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        if idxs.size == 1:
            # single sample in bin -> perfectly representative
            representativeness[idxs] = 1.0
        else:
            d_min = d_bin.min()
            d_max = d_bin.max()
            if d_max > d_min:
                # closer to centroid -> higher representativeness
                rep_bin = 1.0 - (d_bin - d_min) / (d_max - d_min)
                representativeness[idxs] = rep_bin.astype(np.float32)
            else:
                # all distances identical in this bin
                representativeness[idxs] = 1.0
  
    # --- global normalization over representativeness scores ---

    scores = representativeness.astype(np.float64)

    # 1) IQR-based clipping / scaling
    scores = normalize_with_iqr(scores, factor=5.0)

    # 2) Final min–max to fully span [0, 1]
    min_val = scores.min()
    max_val = scores.max()

    if max_val > min_val:
        scores = (scores - min_val) / (max_val - min_val)
    else:
        scores = np.zeros_like(scores)

    representativeness = scores.astype(np.float32)

    # --- write scores back into collection ---
    # order of representativeness matches order of `samples`
    print(f"Writing representativeness scores to field '{representativeness_field}'")
    samples.set_values(
        representativeness_field,
        representativeness.tolist(),
    )
    samples.save()

    return representativeness

# project_root/custom_fiftyone/uniqueness.py

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
from sklearn.neighbors import NearestNeighbors

import fiftyone as fo

from .utils import normalize_with_iqr, reset_field_if_exists
import fiftyone.core.collections as foc


def compute_uniqueness_k(
    samples: foc.SampleCollection,
    embeddings_field: str,
    uniqueness_field: str = "uniqueness",
    k: int = 3,
    metric: str = "euclidean",  # match your similarity index metric
) -> np.ndarray:
    """
    Very close to FiftyOne's internal _compute_uniqueness, but with a configurable k.
    """
    sample_ids = samples.values("id")
    embeddings_list = samples.values(embeddings_field)

    if len(embeddings_list) == 0:
        raise ValueError(f"No embeddings found in field '{embeddings_field}'")

    embeddings = np.stack(embeddings_list, axis=0).astype(np.float32)
    n = len(embeddings)

    if n <= k:
        scores = np.ones(n, dtype=float)
    else:
        # build a sklearn index, like the default similarity backend
        nn = NearestNeighbors(
            n_neighbors=min(k + 1, n),
            metric=metric,
        )
        nn.fit(embeddings)

        dists, _ = nn.kneighbors(embeddings, return_distance=True)
        neighbors = dists[:, 1:]  # drop self

        if k == 3:
            # mimic your [0.6, 0.3, 0.1] scheme
            weights = np.array([0.6, 0.3, 0.1], dtype=float)
            scores = np.mean(neighbors[:, :3] * weights, axis=1)
        else:
            # generic scheme for other k
            weights = np.linspace(1.0, 0.1, neighbors.shape[1])
            weights /= weights.sum()
            scores = np.average(neighbors, axis=1, weights=weights)

    scores = normalize_with_iqr(scores, factor=3)
    min_val = scores.min()
    max_val = scores.max()

    # Avoid division by zero if all scores are identical
    if max_val > min_val:
        scores = (scores - min_val) / (max_val - min_val)
    else:
        scores = np.zeros_like(scores)

    scores = scores.astype(float)
    samples.set_values(
        uniqueness_field,
        dict(zip(sample_ids, scores)),
        key_field="id",
    )
    samples.save()

    return scores


def uniqueness(
    samples: foc.SampleCollection,
    embeddings_fields: Union[str, Sequence[str]],
    tag_names: Union[str, Sequence[str]] = "",
    k: int = 3,
) -> None:
    """
    High-level convenience wrapper to compute uniqueness for one or more
    embedding fields, optionally on a subset of samples selected by tags.

    This replaces the previous fob.compute_uniqueness(...) call with your
    custom k-NN uniqueness implementation.

    Args:
        samples: Dataset or view
        embeddings_fields: a field name or list of field names containing embeddings
        tag_names: tag or list of tags to filter the samples; "" = all samples
        k: number of neighbors to use in the uniqueness computation
    """
    # Normalize inputs to sequences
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
        print(f"Computing embeddings uniqueness for tags: {tag_names}")

        for tag in tag_names:
            name_tag_extra += f"_{tag}"

    print(f"Number of samples in filtered view: {len(filtered_view)}")
    print(f"Using embeddings fields: {embeddings_fields}")
    print(f"Using k = {k} for uniqueness computation")

    for field in embeddings_fields:
        # Preserve your original naming convention:
        # split field into "body" and last two chars
        if len(field) >= 2:
            field_1, field_2 = field[:-2], field[-2:]
        else:
            field_1, field_2 = field, ""

        uniqueness_field = f"uniqueness_k{k}_{field_1}{name_tag_extra}{field_2}"
        print(
            f"Computing embeddings uniqueness for field: {field} "
            f"with field name: {uniqueness_field}"
        )

        reset_field_if_exists(samples, uniqueness_field)

        compute_uniqueness_k(
            filtered_view,
            embeddings_field=field,
            uniqueness_field=uniqueness_field,
            k=k,
        )

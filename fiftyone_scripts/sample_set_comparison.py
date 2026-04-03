import fiftyone as fo


def jaccard_by_tags(dataset: fo.Dataset, tag_a: str, tag_b: str) -> float:
    """
    Computes the Jaccard index |A ∩ B| / |A ∪ B| for two sample tags.
    """
    # samples having *either* tag → union
    # default all=False
    union_count = len(dataset.match_tags((tag_a, tag_b), all=False))

    # samples having *both* tags → intersection
    # require both tags
    intersection_count = len(dataset.match_tags((tag_a, tag_b), all=True))

    return intersection_count / union_count if union_count else 0.0



# # ----------------- HOW TO USE -----------------------------------------
# # Load or create your dataset as usual
# ds = fo.load_dataset("my_dataset")

# # Compute Jaccard index between, say, the "train" and "val" samples
# score = jaccard_by_tags(ds, "train", "val")
# print(f"Jaccard(train, val) = {score:.4f}")

import numpy as np
import fiftyone.core.collections as foc


def reset_field_if_exists(
    samples: foc.SampleCollection,
    field_name: str,
) -> None:
    """
    Clears `field_name` on the samples if it already exists.
    """
    schema = samples.get_field_schema()
    if field_name in schema:
        print(f"Clearing existing field '{field_name}'")
        # For a Dataset or DatasetView this clears the sample field
        samples.clear_sample_field(field_name)



def normalize_with_iqr(
    scores: np.ndarray,
    factor: float = 1.5,
    max_clip_frac: float = 0.01,
) -> np.ndarray:
    """
    Normalize scores to [0, 1] using IQR fences combined with percentile caps.

    - Compute Q1, Q3, IQR = Q3 - Q1
    - IQR fences:
        lower_iqr = Q1 - factor * IQR
        upper_iqr = Q3 + factor * IQR
    - Percentile fences:
        lower_p = max_clip_frac percentile
        upper_p = (1 - max_clip_frac) percentile
      These guarantee at most ~max_clip_frac of points will be clipped
      on each side if used alone.
    - Final fences:
        lower = min(lower_iqr, lower_p)   # less restrictive on lower side
        upper = max(upper_iqr, upper_p)   # less restrictive on upper side

      This ensures:
        * you never clip more than ~max_clip_frac on each side
        * if IQR is less restrictive than the percentile fence, you keep IQR.
    - Map [lower, upper] linearly to [0, 1] and clip outside.
    """
    scores = np.asarray(scores, dtype=float)

    if scores.size == 0:
        return scores

    # IQR stats
    q1, q3 = np.quantile(scores, [0.25, 0.75])
    iqr = q3 - q1

    # Percentile caps for max_clip_frac (p1)
    if 0.0 < max_clip_frac < 0.5:
        lower_p = np.quantile(scores, max_clip_frac)
        upper_p = np.quantile(scores, 1.0 - max_clip_frac)
    else:
        # Degenerate / disabled: fall back to full range
        lower_p = scores.min()
        upper_p = scores.max()

    if iqr <= 0:
        # No spread; just use percentile fences
        lower = lower_p
        upper = upper_p
    else:
        lower_iqr = q1 - factor * iqr
        upper_iqr = q3 + factor * iqr

        # choose less-restrictive fences:
        # - lower: smaller threshold clips fewer points
        # - upper: larger threshold clips fewer points
        lower = min(lower_iqr, lower_p)
        upper = max(upper_iqr, upper_p)

    if upper <= lower:
        return np.zeros_like(scores)

    scores_norm = (scores - lower) / (upper - lower)
    scores_norm = np.clip(scores_norm, 0.0, 1.0)

    return scores_norm

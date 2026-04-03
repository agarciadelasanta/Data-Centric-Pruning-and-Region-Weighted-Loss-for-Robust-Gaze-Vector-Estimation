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

import fiftyone as fo
from fiftyone import ViewField as F


def get_fold_views(ds: fo.Dataset, k: int = 5, kfold_field: str = "kfold"):
    """
    Generator that yields (train_view, val_view, fold_idx) tuples.
    
    Each train/val view is created using the 'kfold' field.

    Args:
        ds (fo.Dataset): The dataset with a kfold field assigned.
        k (int): Number of folds.
        kfold_field (str): The name of the field storing the fold index.
    """
    for val_fold in range(k):
        val_view = ds.match(F(kfold_field) == val_fold)
        train_view = ds.match(F(kfold_field) != val_fold)

        yield train_view, val_view, val_fold

def get_fold_views_with_test(
    ds: fo.Dataset,
    k: int,
    kfold_field: str = "kfold",
    val_offset: int = 1,
    verbose: bool = True,
):
    """
    Like before, but logs which k-fold indices are present in each split.
    If a split is empty (because that fold was filtered out upstream),
    you'll see an empty list [] for that split.

    Yields: (train_view, val_view, test_view, iteration_index)
    """
    if k <= 1:
        raise ValueError("k must be >= 2 for test/val rotation")

    def folds_in(view):
        vals = view.distinct(kfold_field)
        # Keep it readable even if the field has mixed types (str/int)
        try:
            return sorted(vals)
        except TypeError:
            return sorted(vals, key=lambda x: str(x))

    for i in range(k):
        test_fold = i
        val_fold = (i + val_offset) % k

        test_view = ds.match(F(kfold_field) == test_fold)
        val_view  = ds.match(F(kfold_field) == val_fold)
        train_view = ds.match((F(kfold_field) >= 0) & (F(kfold_field) != test_fold) & (F(kfold_field) != val_fold))

        if verbose:
            print(
                f"[iter {i}] "
                f"TEST={folds_in(test_view)}  (n: {test_view.count()}) "
                f"| VAL={folds_in(val_view)}  (n: {val_view.count()}) "
                f"| TRAIN={folds_in(train_view)} (n: {train_view.count()})"
            )

        yield train_view, val_view, test_view, i
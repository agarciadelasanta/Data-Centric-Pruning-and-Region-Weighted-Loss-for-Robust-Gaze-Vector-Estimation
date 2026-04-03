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

import fiftyone as fo
import cv2
import numpy as np
from tqdm import tqdm

from .. import app_config

def create_and_add_composite_image(sample: fo.Sample, dataset_dir: Path):
    """
    Function to insert in a dataset loop for each sample.
    Use sample.save() to save the changes if looping a Dataset or SampleCollection.
    """
    base_dir = dataset_dir

    eye_patches_json = Path(sample['eye_patches_annotation_json'])

    image_path_base = eye_patches_json.with_suffix('.png')
    image_file_right = base_dir / (
        image_path_base
        .with_stem(image_path_base.stem + '_r')
    )
    image_file_left = base_dir / (
        image_path_base
        .with_stem(image_path_base.stem + '_l')
    )

    if (not image_file_right.exists()
        or not image_file_left.exists()
    ):
        return

    # Load your images using OpenCV
    image_right = cv2.imread(str(image_file_right))
    image_left = cv2.imread(str(image_file_left))

    # # Ensure both images have the same height
    # if image1.shape[0] != image2.shape[0]:
    #     height = min(image1.shape[0], image2.shape[0])
    #     image1 = cv2.resize(image1, (image1.shape[1], height))
    #     image2 = cv2.resize(image2, (image2.shape[1], height))

    # Create a composite image (side by side)
    composite = np.hstack((image_right, image_left))

    # Convert the composite image to a format that FiftyOne can display
    composite_image_file = base_dir / 'patches_composite'
    composite_image_file = composite_image_file / (
        image_file_left
        .relative_to(base_dir)
        .with_stem(image_file_left.stem.rstrip('_l') + '_comp')
    )
    composite_image_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(composite_image_file), composite)

    sample['filepath'] = str(composite_image_file.resolve())


# 55598/55598 [1:10:31<00:00, 13.14it/s]
def main():
    gaze_estimator_config = app_config.load_config()
    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    # TODO optimizar seleccionando sólo los fields necesarios con el método select_fields
    view: fo.DatasetView = (
        fo.load_dataset(dataset_name)
        .select_fields('eye_patches_annotation_json')
        # 'filepath' is already kept after select_fields
    )

    view.update_samples(
        lambda sample: create_and_add_composite_image(sample, dataset_dir),
        # num_workers=64, # If not set, it finds a good number of workers automatically.In the server, 64 workers did 130-150 samples/s.
        progress=True,
    )

    for sample in tqdm(view):
        create_and_add_composite_image(sample, dataset_dir)
        sample.save()

if __name__ == '__main__':
    main()

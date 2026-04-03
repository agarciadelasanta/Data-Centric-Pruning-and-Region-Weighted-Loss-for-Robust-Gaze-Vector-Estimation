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
from tqdm import tqdm

from .. import app_config


def main(json_folder, relative_dir=True, use_composite_paths=False, delete_existing=True):
    gaze_estimator_config = app_config.load_config()

    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    if delete_existing:
        try:
            # Delete any existing dataset with the chosen name
            fo.delete_dataset(dataset_name)
        except fo.DatasetNotFoundError:
            pass


    # If a name of a existing dataset is chosen, an extra "_hash" will be appended to the name of the new dataset
    # ds = fo.Dataset.from_json(
    #     str(fiftyone_json_dir / f"{dataset_name}.json"), name=dataset_name)
    ds = fo.Dataset.from_dir(
        dataset_dir=json_folder,
        dataset_type=fo.types.FiftyOneDataset,
        name=dataset_name,
        rel_dir=str(dataset_dir)
    )
    # ds = fo.Dataset.from_dir(
    #     dataset_dir='exported_labels',
    #     dataset_type=fo.types.CVATImageDataset,
    #     name=dataset_name,
    #     rel_dir=str(dataset_dir)
    # )
    ds.persistent = True

    if not relative_dir:
        for sample in tqdm(ds):
            if use_composite_paths:
                eye_patches_json = Path(sample['eye_patches_annotation_json'])
                image_path_base = eye_patches_json.with_suffix('.png')
                image_file_left = dataset_dir / (
                    image_path_base
                    .with_stem(image_path_base.stem + '_l')
                )
                composite_image_file = dataset_dir / 'patches_composite'
                composite_image_file = composite_image_file / (
                    image_file_left
                    .relative_to(dataset_dir)
                    .with_stem(image_file_left.stem.rstrip('_l') + '_comp')
                )
                sample['filepath'] = str(composite_image_file.resolve())
            else:
                full_img_json = Path(sample['full_img_annotation_json'])
                sample['filepath'] = str(
                    (dataset_dir / full_img_json.name + '_l.png').resolve())

            sample.save()


if __name__ == '__main__':
    json_folder = 'dataset_jsons'
    relative_dir = True
    use_composite_paths = False

    main(json_folder, relative_dir, use_composite_paths)

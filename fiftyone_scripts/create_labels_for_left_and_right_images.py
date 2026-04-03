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

from .. import app_config

def add_left_and_right_filepath_labels(sample: fo.Sample, dataset_dir: Path):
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

    if not image_file_right.exists() or not image_file_left.exists():
        return

    sample['filepath_left'] = str(image_file_left.resolve())
    sample['filepath_right'] = str(image_file_right.resolve())


def main():
    gaze_estimator_config = app_config.load_config()
    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds: fo.Dataset = fo.load_dataset(dataset_name)

    fields_to_load = ['filepath', 'eye_patches_annotation_json']

    if ds.has_sample_field('filepath_left'):
        fields_to_load.append('filepath_left')

    if ds.has_sample_field('filepath_right'):
        fields_to_load.append('filepath_right')

    view: fo.DatasetView = (
        fo.load_dataset(dataset_name)
        .select_fields(fields_to_load)
    )

    if view.count() == 0:
        print('No samples to process!')
    else:
        view.update_samples(
            lambda sample: add_left_and_right_filepath_labels(sample, dataset_dir),
            num_workers=256, #128, #64
            progress=True,
        )


if __name__ == '__main__':
    main()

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


def main():
    gaze_estimator_config = app_config.load_config()

    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)

    try:
        fo.delete_dataset(f'{dataset_name}FullImages')
    except fo.DatasetNotFoundError:
        pass

    full_image_ds = ds.clone(name=f'{dataset_name}FullImages')

    full_image_ds.persistent = True

    # TODO actualizar con paralelismo con view.update_samples(my_func)
    for sample in tqdm(full_image_ds):
        full_img_json = Path(sample['full_img_annotation_json'])
        sample['filepath'] = str((dataset_dir / full_img_json.with_suffix('.png')).resolve())
        sample.metadata = None
        sample.save()


if __name__ == '__main__':
    main()

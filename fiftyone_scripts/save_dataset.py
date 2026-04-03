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

def main(suffix=None):
    if suffix is None:
        suffix = ''

    gaze_estimator_config = app_config.load_config()

    dataset_dir = Path(gaze_estimator_config["dataset_dir"]).resolve()
    dataset_name = str(gaze_estimator_config["dataset_name"])

    ds = fo.load_dataset(dataset_name)
    ds.write_json(
        str(fiftyone_json_dir / f"{dataset_name}{suffix}.json"),
        rel_dir=str(dataset_dir))


if __name__ == '__main__':
    main(suffix=None)
    # main(suffix='FullImages')

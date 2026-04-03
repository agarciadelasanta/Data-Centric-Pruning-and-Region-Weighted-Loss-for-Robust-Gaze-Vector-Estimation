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

    # ds.write_json(
    #     str(fiftyone_json_dir / f"{dataset_name}{suffix}.json"),
    #     rel_dir=str(dataset_dir))
    # Export only the labels (no media files)

    # For full list of parameters: https://docs.voxel51.com/api/fiftyone.utils.data.exporters.html#fiftyone.utils.data.exporters.FiftyOneDatasetExporter
        # export_dir="exported_labels",
    ds.export(
        export_dir="dataset_jsons",
        dataset_type=fo.types.FiftyOneDataset,
        export_media=False,  # Exclude the media files
        rel_dir=str(dataset_dir),
        export_saved_views=False, # Not tested
        export_runs=True, # brain runs tested, annotation runs or others not tested
        export_workspaces=False, # Not tested
    )
    # # For full list of parameters: https://docs.voxel51.com/api/fiftyone.utils.coco.html#fiftyone.utils.coco.COCODetectionDatasetExporter
    # ds.export(
    #     export_dir="exported_labels",
    #     dataset_type=fo.types.COCODetectionDataset,
    #     export_media=False,  # Exclude the media files
    #     rel_dir=str(dataset_dir),
    # )
    # # For full list of parameters: https://docs.voxel51.com/api/fiftyone.utils.cvat.html#fiftyone.utils.cvat.CVATImageDatasetExporter
    # ds.export(
    #     export_dir="exported_labels",
    #     dataset_type=fo.types.CVATImageDataset,
    #     export_media=False,  # Exclude the media files
    #     rel_dir=str(dataset_dir),
    # )


if __name__ == '__main__':
    main(suffix=None)
    # main(suffix='FullImages')

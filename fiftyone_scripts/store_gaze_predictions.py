import os
import cv2
import numpy as np
import fiftyone as fo
from fiftyone import ViewField as F
import onnxruntime as ort
from pathlib import Path
import yaml

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

DATASET_NAME = "GazeCapture_split_v3"

# -----------------------------------------------------------------------------
# Load ONNX model
# -----------------------------------------------------------------------------

def load_onnx_session(model_path: str) -> ort.InferenceSession:
    print(f"Loading ONNX model from {model_path}")
    return ort.InferenceSession(model_path)

# -----------------------------------------------------------------------------
# Run inference on one sample
# -----------------------------------------------------------------------------

def run_gaze_inference(
    session: ort.InferenceSession,
    l_img_path: str,
    r_img_path: str,
    head_rot: np.ndarray,
    left_eye_center: np.ndarray,
    right_eye_center: np.ndarray,
    eye_3d_center: np.ndarray,
) -> np.ndarray:
    # Load and resize images
    l_eye_img = cv2.imread(l_img_path)
    r_eye_img = cv2.imread(r_img_path)

    if l_eye_img is None or r_eye_img is None:
        raise ValueError("Could not read one or both eye images")

    l_eye_img = cv2.resize(l_eye_img, (224, 224)).astype(np.float32)
    r_eye_img = cv2.resize(r_eye_img, (224, 224)).astype(np.float32)

    # Add batch dimension
    l_eye_img = np.expand_dims(l_eye_img, axis=0)
    r_eye_img = np.expand_dims(r_eye_img, axis=0)

    # Reshape vectors
    head_rot = np.expand_dims(np.asarray(head_rot, dtype=np.float32), axis=0)
    left_eye_center = np.expand_dims(np.asarray(left_eye_center, dtype=np.float32), axis=0)
    right_eye_center = np.expand_dims(np.asarray(right_eye_center, dtype=np.float32), axis=0)
    eye_3d_center = np.expand_dims(np.asarray(eye_3d_center, dtype=np.float32), axis=0)

    # Prepare input
    input_data = {
        'r_eye_img': r_eye_img,
        'l_eye_img': l_eye_img,
        'head_rot': head_rot,
        'left_eye_center': left_eye_center,
        'right_eye_center': right_eye_center,
        'eye_3d_center': eye_3d_center,
    }

    # Run inference
    output = session.run(None, input_data)[0]  # shape: (1, 3)
    return output[0]  # shape: (3,)

# -----------------------------------------------------------------------------
# Apply model to dataset
# -----------------------------------------------------------------------------

def annotate_with_gaze_model(dataset: fo.Dataset, session: ort.InferenceSession, n_iteration: int):
    print("Annotating dataset with model gaze vectors...")
    
    model_gaze_dirvec = f"model_gaze_dirvec_{n_iteration}"

    for sample in dataset.iter_samples(progress=True, autosave=True):
        try:
            # Skip if already annotated
            if sample.has_field(model_gaze_dirvec) and sample[model_gaze_dirvec] is not None:
                continue

            # Get input fields
            l_img_path = sample["filepath_left"]
            r_img_path = sample["filepath_right"]
            head_rot = sample["gt_hpe_rotvec"]
            left_eye_center = sample["left_eye_center"]
            right_eye_center = sample["right_eye_center"]
            eye_3d_center = sample["eye_3d_center"]

            # Run inference
            pred_gaze = run_gaze_inference(
                session,
                l_img_path,
                r_img_path,
                head_rot,
                left_eye_center,
                right_eye_center,
                eye_3d_center,
            )

            # Store output
            sample[model_gaze_dirvec] = pred_gaze.tolist()

        except Exception as e:
            print(f"[Warning] Skipping sample {sample.id} due to error: {e}")

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Load FiftyOne dataset
    print(f"Loading dataset: {DATASET_NAME}")
    ds = fo.load_dataset(DATASET_NAME)

    n_iteration = 1

    if n_iteration > 0:
        # Select only samples tagged with "selection_0"
        selected_view = ds.match_tags(f"selected_{n_iteration - 1}")
        print(f"✅ Loaded {selected_view.count()} samples with tag selection_{n_iteration - 1}")
    else:
        selected_view = ds
        print(f"✅ Loaded all {selected_view.count()} samples")

    params = yaml.safe_load(open(R"params.yaml"))["train"]
    #os.environ["CUDA_VISIBLE_DEVICES"] = str(params["gpu"])

    model_name = params["model_name"]  # Same used for evaluation

    model_onnx_filename = os.path.join("dvcassets", "models_onnx", model_name + ".onnx")

    # Load model
    session = load_onnx_session(model_onnx_filename)

    # Annotate
    annotate_with_gaze_model(selected_view, session, n_iteration)

    print("✅ Finished annotating dataset with model gaze vectors.")

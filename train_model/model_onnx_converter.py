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

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "" # Use CPU for conversion

# from tensorflow.python.keras.models import load_model
import tensorflow as tf
import onnxruntime

import yaml
import tf2onnx
import onnx
import numpy as np
import cv2
#from eye_inference import EyeGazeInfer

from .evaluate import plot_eye_gaze_binocular
from .utils import init_model, calc_vec_and_xy_angles_error
from .. import app_config

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    # Resize image to match your model's input size
    image = cv2.resize(image, (224, 224))
    # Convert from BGR to RGB
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Normalize pixel values to the range [0, 1]
    image_array = image.astype(np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)

def main():
    size = 224
    channels = 3
    input_signature = [
        tf.TensorSpec([None, size, size, channels], tf.float32, name='l_eye_img'),
        tf.TensorSpec([None, size, size, channels], tf.float32, name='r_eye_img'),
        tf.TensorSpec([None, 3], tf.float32, name='head_rot'),
        tf.TensorSpec([None, 3], tf.float32, name='left_eye_center'),
        tf.TensorSpec([None, 3], tf.float32, name='right_eye_center'),
        tf.TensorSpec([None, 3], tf.float32, name='eye_3d_center')
    ]

    
    # Load Model
    with open(R"params.yaml") as f:
        params = yaml.safe_load(f)["train"]
    gaze_estimator_config = app_config.load_config()
    #os.environ["CUDA_VISIBLE_DEVICES"] = str(params["gpu"])

    model_name = params["model_name"]+ "_" + str(gaze_estimator_config["n_iteration"])  # Same used for evaluation
    keras_model, _, _ = init_model(model_name=model_name, params=params, training=False)
    model_filename_in = os.path.join("dvcassets", "models", model_name + ".weights.h5")
    keras_model.load_weights(model_filename_in)
    keras_model.trainable = False

    # Convert and write model .keras
    # model_dot_keras_filename = os.path.join("dvcassets", "models_keras", model_name + ".keras")
    # keras_model.save(model_dot_keras_filename)

    # Convert and write to ONNX
    model_onnx_filename = os.path.join("dvcassets", "models_onnx", model_name + ".onnx")

    model_proto, _ = tf2onnx.convert.from_keras(
        keras_model,
        input_signature=input_signature,
        opset=13,
        output_path=model_onnx_filename,
        target=["onnxruntime"]
    )

    #Load onnx model
    loaded_onnx_model = onnx.load(model_onnx_filename)

    # Check the model
    try:
        onnx.checker.check_model(loaded_onnx_model)
        print("checkmodel")
    except onnx.checker.ValidationError as e:
        print(f"The model is invalid: {e}")
    else:
        print("The model is valid!")

    proveedores = ['CPUExecutionProvider']

    # Load the dot Keras
    #dot_keras_model = tf.keras.models.load_model(model_dot_keras_filename)

    # Crea la sesión de inferencia con los proveedores especificados
    session = onnxruntime.InferenceSession(model_onnx_filename, providers=proveedores)

    # Inference data loading
    realData = False  
    l_img_path = "MamupyAPI/MamuTesting/patch_l.png"
    r_img_path = "MamupyAPI/MamuTesting/patch_r.png"

    if realData == True:
        l_eye_img_data = preprocess_image(l_img_path)
        r_eye_img_data = preprocess_image(r_img_path)

        head_rot_data = np.expand_dims(np.array([
            -0.08947099981760363,
            -0.04268268762121225,
            -0.06438893043855544
        ]).astype(np.float32), axis=0)

        gt_gaze = np.array([
            -0.12921060236131257,
            0.12425801359030302,
            -0.9838010806540206
        ]).astype(np.float32)

        left_eye_center = np.expand_dims(np.array([
            -2.59796,
            -2.81326,
            0.42804000000000003
        ]).astype(np.float32), axis=0)

        right_eye_center = np.expand_dims(np.array([
            2.7499700000000002,
            -2.737,
            0.39742
        ]).astype(np.float32), axis=0)

        eye_3d_center = np.expand_dims(np.array([
            2.22376,
            2.92108,
            30.71461
        ]).astype(np.float32), axis=0)
    else:
        ref = (0.0, 0.0, 1.0)
        l_eye_img_data = np.zeros((224, 224, 3), dtype=np.float32)
        l_eye_img_data[:, :] = ref
        l_eye_img_data = np.expand_dims(l_eye_img_data, axis=0)
        r_eye_img_data = np.zeros((224, 224, 3), dtype=np.float32)
        r_eye_img_data[:, :] = ref
        r_eye_img_data = np.expand_dims(r_eye_img_data, axis=0)
        head_rot_data = np.expand_dims(np.array([
            0.01,
            0.02,
            0.03
        ]).astype(np.float32), axis=0)

        left_eye_center = np.expand_dims(np.array([
            0.01,
            0.02,
            0.03
        ]).astype(np.float32), axis=0)

        right_eye_center = np.expand_dims(np.array([
            0.01,
            0.02,
            0.03
        ]).astype(np.float32), axis=0)

        eye_3d_center = np.expand_dims(np.array([
            0.01,
            0.02,
            0.03
        ]).astype(np.float32), axis=0)

    # Perform inference
    input_data = {
        'r_eye_img': r_eye_img_data,
        'l_eye_img': l_eye_img_data,
        'head_rot': head_rot_data,
        'left_eye_center': left_eye_center,
        'right_eye_center': right_eye_center,
        'eye_3d_center': eye_3d_center
    }

    l_eye_img = cv2.imread(l_img_path)
    r_eye_img = cv2.imread(r_img_path)

    #Keras
    pred_gaze_keras = keras_model.predict(input_data)[0]

    #Onnxruntime
    # pred_gaze_onnxruntime = np.squeeze(eye_gaze_infer.sess.run([eye_gaze_infer.output_name], \
    #                            {eye_gaze_infer.left_img_input_name: l_eye_img_data, \
    #                             eye_gaze_infer.right_img_input_name: r_eye_img_data, \
    #                             eye_gaze_infer.head_angles_name: head_rot_data, \
    #                             eye_gaze_infer.left_eye_center_name: left_eye_center, \
    #                             eye_gaze_infer.right_eye_center_name: right_eye_center, \
    #                             eye_gaze_infer.eye_3d_center_name: eye_3d_center
    #                             })[0])

    #dot Keras
    #pred_gaze_dot_keras = dot_keras_model.predict(input_data)[0]
    
    #Onnx
    pred_gaze_onnx = session.run(None, input_data)[0][0]

    print("Onnx model output:        " + str(pred_gaze_onnx))
    #print("Onnxruntime model output: " + str(pred_gaze_onnxruntime))
    print("Keras model output:       " + str(pred_gaze_keras))
    #print("dotKeras model output:    " + str(pred_gaze_dot_keras))
    
    if realData == True:
        print("          Model GT: " + str(gt_gaze))

        #Keras
        vec_rot, x_rot, y_rot = calc_vec_and_xy_angles_error(gt_gaze, pred_gaze_keras, error_per_component=True)
        print(
            "gt_gaze: {}, pred_gaze_keras:       {}, vec_rot: {:.2f}, x_rot: {:.2f}, y_rot: {:.2f}".format(
                gt_gaze, pred_gaze_keras, vec_rot, x_rot, y_rot
            )
        )
        
        #dotKeras
        # vec_rot, x_rot, y_rot = calc_vec_and_xy_angles_error(gt_gaze, pred_gaze_dot_keras, error_per_component=True)
        # print(
        #     "gt_gaze: {}, pred_gaze_dot_keras:   {}, vec_rot: {:.2f}, x_rot: {:.2f}, y_rot: {:.2f}".format(
        #         gt_gaze, pred_gaze_dot_keras, vec_rot, x_rot, y_rot
        #     )
        # )

        # # Onnxruntime
        # vec_rot, x_rot, y_rot = calc_vec_and_xy_angles_error(gt_gaze, pred_gaze_onnxruntime, error_per_component=True)
        # print(
        #     "gt_gaze: {}, pred_gaze_onnxruntime: {}, vec_rot: {:.2f}, x_rot: {:.2f}, y_rot: {:.2f}".format(
        #         gt_gaze, pred_gaze_onnxruntime, vec_rot, x_rot, y_rot
        #     )
        # )
        
        #Onnx
        vec_rot, x_rot, y_rot = calc_vec_and_xy_angles_error(gt_gaze, pred_gaze_onnx, error_per_component=True)
        print(
            "gt_gaze: {}, pred_gaze_onnx:        {}, vec_rot: {:.2f}, x_rot: {:.2f}, y_rot: {:.2f}".format(
                gt_gaze, pred_gaze_onnx, vec_rot, x_rot, y_rot
            )
        )
        combo_image_onnx = plot_eye_gaze_binocular(l_eye_img, r_eye_img, head_rot_data.squeeze(), gt_gaze.squeeze(), pred_gaze_onnx)
        cv2.imshow('image',combo_image_onnx)
        cv2.waitKey(0)  

if __name__ == "__main__":
    main()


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

from keras.layers import (
    Dense,
    Dropout,
    Input,
    Concatenate,
    BatchNormalization,
    GlobalAveragePooling2D,
    Activation,
)
from keras.applications import MobileNetV2, ResNet50, EfficientNetV2B0
# from keras_tuner.engine.hyperparameters import Int
# from tensorflow.keras import Model
from keras import Model
from keras.src.models import Functional

import os
import yaml

# from ..finetune.keras_conv_layer_with_padding_channels_last import PromptConv2D, PromptDepthwiseConv2D #, add_prompt_layers
# from ..finetune.prompt_mobilenetv2_100_224 import MobileNetV2_with_prompts


def BinocularGazeModel(
    model_name="BinocularGazeModel",
    size=224,
    channels=3,
    backbone_type="MobileNetV2",
    use_pretrain="imagenet",
    dropout_rate=0.5,
    fc1_layer=512,
    fc2_layer=31,
    prompt_layers_for_few_shot_meta_training=True
) -> tuple[Model, Functional]:
    filename, file_extension = os.path.splitext(use_pretrain)

    if file_extension == ".h5":
        with open(filename + ".yaml") as f:
            params = yaml.safe_load(f)

        model, backbone = BinocularGazeModel(
            # model_name=params["model_name"],
            model_name=model_name,
            size=params["size"],
            channels=params["channels"],
            backbone_type=params["backbone_type"],
            use_pretrain="imagenet",
            dropout_rate=params["dropout_rate"],
            fc1_layer=params["fc1_layer"],
            fc2_layer=params["fc2_layer"],)
        #model.summary()
        model.load_weights(use_pretrain, by_name=True, skip_mismatch=True)


        return (
            model,
            backbone,
        )
    else:
        if fc1_layer == 0 or fc1_layer is None:
            fc1_layer = 512

        if fc2_layer == 0 or fc2_layer is None:
            fc2_layer = 32
            
        l_eye_img = Input([size, size, channels], name="l_eye_img")
        r_eye_img = Input([size, size, channels], name="r_eye_img")
        head_rot_data = Input(shape=[3], name="head_rot")
        left_eye_center_data = Input(shape=[3], name="left_eye_center")
        right_eye_center_data = Input(shape=[3], name="right_eye_center")
        eye_3d_center_data = Input(shape=[3], name="eye_3d_center")

        eye_position = Concatenate()([left_eye_center_data, right_eye_center_data, eye_3d_center_data])
        fc_eye_position_f1 = Dense(units=100, activation="relu", name="fc_eye_position_f1")(eye_position)
        fc_eye_position_f1 = BatchNormalization()(fc_eye_position_f1)
        if dropout_rate > 0:
            fc_eye_position_f1 = Dropout(dropout_rate, name="eye_position_dropout_out_1")(fc_eye_position_f1)
        

        fc_eye_position_f2 = Dense(units=16, activation="relu", name="fc_eye_position_f2")(fc_eye_position_f1)
        fc_eye_position_f2 = BatchNormalization()(fc_eye_position_f2)
        if dropout_rate > 0:
            fc_eye_position_f2 = Dropout(dropout_rate, name="eye_position_dropout_out_2")(fc_eye_position_f2)
        
        fc_eye_position_f3 = Dense(units=16, activation="relu", name="fc_eye_position_f3")(fc_eye_position_f2)
        fc_eye_position_f3 = BatchNormalization()(fc_eye_position_f3)
        if dropout_rate > 0:
            fc_eye_position_f3 = Dropout(dropout_rate, name="eye_position_dropout_out_3")(fc_eye_position_f3)
        
        if use_pretrain == "":
            weights = None
        else:
            weights = use_pretrain

        if prompt_layers_for_few_shot_meta_training:
            assert backbone_type == "MobileNetV2"

        if backbone_type == "ResNet50":
            backbone: Functional = ResNet50(
                input_shape=l_eye_img.shape[1:], include_top=False, weights=weights
            )
        elif backbone_type == "MobileNetV2":
            backbone: Functional = MobileNetV2(
            # backbone: Functional = MobileNetV2_with_prompts(
                input_shape=l_eye_img.shape[1:], include_top=False, weights=weights
            )
        else:
            backbone: Functional = EfficientNetV2B0(
                input_shape=l_eye_img.shape[1:], include_top=False, weights=weights
            )

        # if prompt_layers_for_few_shot_meta_training:
            # backbone = add_prompt_layers(backbone, n_layers=8, pad=1)

        backbone.trainable = False
        # Keep backbone frozen except for prompt layers
        # backbone.trainable = True
        # for lyr in backbone.layers:
        #     if isinstance(lyr, (PromptConv2D, PromptDepthwiseConv2D)):
        #         lyr.freeze_kernel()  # Freeze the kernel of prompt layers
        #     else:
        #         lyr.trainable = False

        # if prompt_layers_for_few_shot_meta_training:
        #     for lyr in backbone.layers: # turn prompts back on, to let the move with the head
        #         if isinstance(lyr, (PromptConv2D, PromptDepthwiseConv2D)):
        #             lyr.trainable = True

        # FIXME en el caso de las prompts, esto sigue asegurando los shared weights entre las 
        # ramas paralelas de backbone que se mencionaban en la arquitectura que vi de Alex?
        conv_base_l_eye = backbone(l_eye_img)
        conv_base_r_eye = backbone(r_eye_img)

        # Rebuild top
        x_l_eye = GlobalAveragePooling2D(name="gap_1")(conv_base_l_eye)
        x_l_eye = BatchNormalization()(x_l_eye)
        if dropout_rate > 0:
            x_l_eye = Dropout(dropout_rate, name="dropout_out_1")(x_l_eye)

        x_r_eye = GlobalAveragePooling2D(name="gap_2")(conv_base_r_eye)
        x_r_eye = BatchNormalization()(x_r_eye)
        if dropout_rate > 0:
            x_r_eye = Dropout(dropout_rate, name="dropout_out_2")(x_r_eye)

        # Combine features
        x_eyes = Concatenate(name="concat_eyes")([x_l_eye, x_r_eye])

        fc_eyes = Dense(units=fc1_layer, activation="relu", name="fc_eyes")(x_eyes)
        fc_eyes = BatchNormalization()(fc_eyes)
        
        if dropout_rate > 0:
            fc_eyes = Dropout(dropout_rate, name="dropout_out_3")(fc_eyes)

        # Apply learnable weight to head rotation data
        head_rot_weight = Dense(1, use_bias=False, name="head_rot_weight")(head_rot_data)
        head_rot_weight = Activation('sigmoid')(head_rot_weight)  # Ensure the weight is between 0 and 1
        weighted_head_rot = head_rot_data * head_rot_weight

        x = Concatenate(name="concat_eyes_and_hpe")([fc_eyes, fc_eye_position_f3, weighted_head_rot])
        fc_gaze = Dense(units=fc2_layer, activation="relu", name="fc_gaze")(x)
        fc_gaze = BatchNormalization()(fc_gaze)
        gaze = Dense(3, name="gaze")(fc_gaze)

        return (
            Model(
                inputs=(l_eye_img, r_eye_img, head_rot_data, left_eye_center_data, right_eye_center_data, eye_3d_center_data),
                outputs=gaze,
                name=model_name,
            ),
            backbone,
        )

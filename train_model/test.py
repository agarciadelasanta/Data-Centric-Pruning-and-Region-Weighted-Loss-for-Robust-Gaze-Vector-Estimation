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

import numpy as np
import yaml
import tensorflow as tf
# FIXME poner en eager=False
# tf.config.run_functions_eagerly(False)
# tf.compat.v1.disable_eager_execution()
# # Might be needed for debugging some functions: # tf.data.experimental.enable_debug_mode()
print(f'Executing eagerly: {tf.executing_eagerly()}')

from .utils import \
    calc_rad_error_new_grid_2, custom_zonified_mse_loss_to_create, \
    custom_zonified_angular_loss_to_create, custom_zonified_angular_loss_to_create_unoptimized
from .. import app_config

class Test():
    def __init__(self, grid_height, grid_width, grid_pitch_limits, grid_yaw_limits):
        self.grid_height = grid_height
        self.grid_width = grid_width
        self.grid_pitch_limits = grid_pitch_limits
        self.grid_yaw_limits = grid_yaw_limits

    # FIXME hay que crear una función que cree y devuelva la custom_zonified_mse_loss con parámetros y_true, y_pred
    # y que además ponga los parámetros de los límites de pitchy yaw y el número de bins en x e y
    # que tenga esos inputs y la output sea la función que va a utilizar.

    def custom_zonified_mse_loss_to_create(self, y_true, y_pred):
        """
        Custom MSE loss that divides the 2D direction space into regions and
        calculates MSE within each region, applying weighted average.
        """

        # # Calculate the boundaries for the bins
        # # FIXME corregir los límites de las bins
        # bin_boundaries_x = np.linspace(0, 1, num_bins_x + 1)  # assuming the range is [0, 1]
        # bin_boundaries_y = np.linspace(0, 1, num_bins_y + 1)  # assuming the range is [0, 1]

        # weights = tf.Variable(
        #     # tf.fill([num_bins], 1., dtype=tf.float32),
        #     tf.ones([grid_width * grid_height], dtype=tf.float32),
        #     trainable=False,
        #     dtype=tf.float32)

        losses = tf.Variable(
            # tf.fill([num_bins], 1., dtype=tf.float32),
            tf.zeros([self.grid_width * self.grid_height],
                        dtype=tf.float32),
            trainable=False,
            dtype=tf.float32)

        # Initialize the loss to 0
        total_mean_loss = 0.0

        batch_pitch, batch_yaw = calc_single_gaze_dirvec2angles(y_true)

        pitch_min, pitch_max = self.grid_pitch_limits
        yaw_min, yaw_max = self.grid_yaw_limits

        pitch_step = (pitch_max - pitch_min) / self.grid_height
        yaw_step = (yaw_max - yaw_min) / self.grid_width

        # metrics = []

        current_bin = 0
        # # Incluir las zonas por debajo del umbral más bajo y por encima del umbral más alto
        # FIXME debería la métrica incluir las zonas por encima y por debajo de los límites de pitch y yaw??
        # for i in range(-1, grid_height + 1):
        #     for j in range(-1, grid_width + 1):
        for i in range(0, self.grid_height):
            for j in range(0, self.grid_width):
                # Define the ranges for this bin
                # yaw_below, yaw_over = bin_boundaries[i], bin_boundaries[i + 1]
                # pitch_below, pitch_over = bin_boundaries[j], bin_boundaries[j + 1]
                pitch_below = pitch_min + i * pitch_step
                pitch_over = pitch_below + pitch_step
                yaw_below = yaw_min + j * yaw_step
                yaw_over = yaw_below + yaw_step

                # grid_thresholds = {
                #     'pitch_below': pitch_below,
                #     'pitch_over': pitch_over,
                #     'yaw_below': yaw_below,
                #     'yaw_over': yaw_over,
                # }

                # Find the mask for the true and predicted values that lie in the current bin
                mask = tf.logical_and(
                    tf.logical_and(batch_yaw > yaw_below,
                                    batch_yaw <= yaw_over),
                    tf.logical_and(batch_pitch > pitch_below,
                                    batch_pitch <= pitch_over)
                )

                # Calculate MSE for the current bin
                # bin_loss = tf.reduce_mean(tf.square(y_true[mask] - y_pred[mask])) if tf.reduce_sum(mask) > 0 else 0
                bin_loss = tf.cond(
                    tf.reduce_any(mask),
                    lambda: tf.reduce_mean(
                        tf.square(y_true[mask] - y_pred[mask])),
                    lambda: tf.constant(0, dtype=tf.float32)
                )

                # weights[i * num_bins + j].assign(tf.reduce_sum(tf.cast(mask, tf.float32)))
                losses[current_bin].assign(bin_loss)

                # Optionally, apply a weight to the bins based on their frequency or importance
                # Here we're using uniform weights for simplicity
                # FIXME vemos si hacer que las weights sean proporcionales al número de muestras en cada zona de la grid???
                #   Por ejemplo, hacer que sea número de muestras en la grid dividido entre número de muestras en
                # weight = 1.0  # Could modify this to give more weight to certain sectors if needed

                # Accumulate the loss from this bin
                # FIXME el weight habría que aplicarlo como operación de tensorflow
                # [ ] Hay que mirar si hay una función para hacer weighted reduce_mean o algo así
                # total_mean_loss += weight * bin_loss

                current_bin += 1

        # FIXME quitar
        # losses[0].assign(2.)

        # FIXME por ahora hacemos la reduce mean normal para hacerla con el parámetro 1
        total_mean_loss = tf.reduce_mean(losses)

        return total_mean_loss

# my_class = Test(grid_height, grid_width,
#                 grid_pitch_limits, grid_yaw_limits)


def main():
    vector1 = tf.constant([
        [-0.14, -0.0145, 0.645],
        [-0.14, -0.0145, 0.645],
        [-0.14, -0.0145, 0.645],
        [-0.134, -0.5145, 0.145],
        [0.89, 0.51, 0.37],
        [0.67, 0.95, 0.52]
    ])
    vector2 = tf.constant([
        [-0.134, -0.5145, 0.145],
        [-0.134, -0.5145, 0.145],
        [-0.134, -0.5145, 0.145],
        [-0.14, -0.0145, 0.645],
        [2.3, 4.5, 1.2],
        [0.44, 0.95, 0.15]
    ])


    # result: tf.Tensor = custom_zonified_mse_loss(vector1, vector2)

    # Load parameters
    with open('params.yaml') as f:
        params = yaml.safe_load(f)["train"]

    grid_height = params["grid_height"]
    grid_width = params["grid_width"]
    pitch_limits = (
        np.deg2rad(params["grid_pitch_limit_below_deg"]),
        np.deg2rad(params["grid_pitch_limit_over_deg"])
    )
    yaw_limits = (
        np.deg2rad(params["grid_yaw_limit_below_deg"]),
        np.deg2rad(params["grid_yaw_limit_over_deg"])
    )

    weights = tf.Variable(
        tf.fill(
            [tf.shape(vector1)[0]],
            # tf.constant(float('nan'), tf.float32)
            np.nan
        ),
        trainable=False,
        dtype=tf.float32)

    def custom_loss(y_true, y_pred):
        return custom_zonified_angular_loss_to_create(y_true, y_pred, grid_width, grid_height, pitch_limits, yaw_limits)
        # return custom_zonified_mse_loss_to_create(y_true, y_pred, weights, grid_height, grid_width, grid_pitch_limits, grid_yaw_limits)

    def custom_loss_2(y_true, y_pred):
        return custom_zonified_angular_loss_to_create_unoptimized(y_true, y_pred, weights, grid_width, grid_height, pitch_limits, yaw_limits)

    result = custom_loss(vector1, vector2)
    print(f'Loss: {result}')

    result_2 = custom_loss_2(vector1, vector2)
    print(f'Loss: {result_2}')
    # print(f'Loss: {result.numpy()}')

    print(f'Are equal: {result == result_2}')


def main_2():
    vector1 = tf.constant([
        [-0.14, -0.0145, 0.645],
        [-0.134, -0.5145, 0.145],
    ])
    vector2 = tf.constant([
        [-0.134, -0.5145, 0.145],
        [-0.14, -0.0145, 0.645],
    ])

    moving_averages = []
    functions = []
    grid_thresholds = [
        {
            'pitch_below': -10,
            'pitch_over': 10,
            'yaw_below': -10,
            'yaw_over': 10,
        },
    ]
    # for current_idx in range(10):
    for i in [0]:
        moving_averages.append(
            {
                'pitch': tf.Variable(np.inf, trainable=False, dtype=tf.float32),
                'yaw': tf.Variable(np.inf, trainable=False, dtype=tf.float32),
            })

        for val_type in 'pitch', 'yaw':
            result = calc_rad_error_new_grid_2(
                vector1,
                vector2,
                val_type,
                moving_averages,
                moving_average_idx=i,
                pitch_below_threshold=grid_thresholds[i]['pitch_below'],
                pitch_over_threshold=grid_thresholds[i]['pitch_over'],
                yaw_below_threshold=grid_thresholds[i]['yaw_below'],
                yaw_over_threshold=grid_thresholds[i]['yaw_over'])
            print(f'{val_type}: {result}')

        pass


if __name__ == '__main__':
    config = app_config.load_config()
    gpu_to_use = int(config['gpu_to_use'])
    app_config.select_tf_gpu_to_use(gpu_to_use)
    main()


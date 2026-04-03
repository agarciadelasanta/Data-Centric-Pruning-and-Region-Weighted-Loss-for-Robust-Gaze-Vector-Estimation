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

import os
import keras
from keras import optimizers
from keras.utils import register_keras_serializable
import keras_tuner as kt
import collections.abc
import numpy as np

# import tensorflow as tf
from typing import Tuple, Any

from .models import BinocularGazeModel


class CustomRadErrorLoss(keras.losses.Loss):
# class CustomRadErrorLoss(tf.keras.losses.LossFunctionWrapper):
    def __init__(self, name="custom_rad_error_loss"):
        super().__init__(name=name)

    def call(self, y_true, y_pred):
        # Calcula el error radial
        rad_error = calc_rad_error(y_true, y_pred)
        
        # Los sample weights??
        # Reduction is applied by the class tf.keras.losses.Loss
        return rad_error


class ZonifiedMAEMetric(keras.metrics.Metric):
    def __init__(self, name="zonified_mae_metric", grid_thresholds=None, num_batches_per_epoch=1, **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_batches_per_epoch = num_batches_per_epoch
        # Usar Variable para el step y batch_mae_values, pero sin indexación directa
        self.current_epoch_step = self.add_variable(
            shape=(),
            name="current_epoch_step",
            initializer="zeros",
            dtype="int64",
        )

        self.current_moving_average = self.add_variable(
            shape=(),
            name="current_moving_average",
            initializer=keras.initializers.Constant(np.inf),
            dtype="int64",
        )

        # Initialize with correct size
        # TODO cambiamos el código de np.inf a np.nan para el array??
        self.batch_mae_values = self.add_variable(
            shape=(num_batches_per_epoch,),
            name="batch_mae_values",
            initializer=keras.initializers.Constant(np.inf),
            dtype="float32",
        )
        if grid_thresholds is not None:
            self.grid_thresholds = grid_thresholds
        else:
            self.grid_thresholds = {
                'pitch_below': -1,
                'pitch_over': 1,
                'yaw_below': -1,
                'yaw_over': 1,
            }

    def reset_state(self):
        self.current_epoch_step.assign(0)
        # self.batch_mae_values.assign(tf.fill([self.num_batches_per_epoch], np.inf))
        self.batch_mae_values.assign(
            keras.ops.full([self.num_batches_per_epoch], np.inf, dtype="float32")
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Calcular el nuevo MAE zonal
        new_moving_average = calc_rad_error_new_grid(
            y_true,
            y_pred,
            current_moving_average=tf.constant(np.inf, dtype=tf.float32),
            pitch_below_threshold=self.grid_thresholds['pitch_below'],
            pitch_over_threshold=self.grid_thresholds['pitch_over'],
            yaw_below_threshold=self.grid_thresholds['yaw_below'],
            yaw_over_threshold=self.grid_thresholds['yaw_over'])

        
        self.current_moving_average.assign(new_moving_average)
        

        # Actualizar batch_mae_values de forma funcional
        # step = keras.ops.cast(self.current_epoch_step, tf.int64)

        # def update_values():
        #     # indices = tf.reshape(step, [1, 1])
        #     indices = tf.reshape(self.current_epoch_step, [1, 1])
        #     updates = tf.reshape(new_moving_average, [1])
        #     updated = tf.tensor_scatter_nd_update(self.batch_mae_values, indices, updates)
        #     self.batch_mae_values.assign(updated)
        #     self.current_epoch_step.assign_add(1)

        # Solo actualizar si no hemos llegado al límite
        # tf.cond(
        #     # step < self.num_batches_per_epoch,
        #     self.current_epoch_step < self.num_batches_per_epoch,
        #     update_values,
        #     lambda: None
        # )

    def result(self):
        mask = tf.math.logical_not(tf.math.is_inf(self.batch_mae_values))
        non_inf_values_tensor = tf.boolean_mask(self.batch_mae_values, mask)
        return tf.reduce_mean(non_inf_values_tensor)

    def update_batch_mae_values(self, new_moving_average):
        self.batch_mae_values[self.current_epoch_step].assign(
            new_moving_average)
        self.current_epoch_step.assign_add(1)
        return


def compute_zonified_sample_weights(
        y_true,
        grid_width=5,
        grid_height=5,
        pitch_limits=(-1, 1),
        yaw_limits=(-1, 1),
    ) -> np.ndarray:
    """
    Calcula los sample_weights para todo el dataset, de modo que cada muestra tenga un peso inverso a la frecuencia de su celda (zona).
    Devuelve pesos inversos a la frecuencia de la celda de pitch-yaw.
    Incluye dos celdas extra por eje:
        -1  → ángulos menores que el mínimo
        grid → ángulos ≥ máximo
    La suma de los pesos finales = N (tamaño del lote).
    ## Ejemplo de uso:
    sample_weights = compute_zonified_sample_weights(y_true_train, grid_width=5, grid_height=5, pitch_limits=(-1,1), yaw_limits=(-1,1))
    ### Luego, al entrenar:
    model.fit(X_train, y_train, sample_weight=sample_weights, ...)
    Args:
        y_true: np.ndarray de shape (N, 3) o tensor equivalente, vectores de dirección normalizados.
        grid_width, grid_height: número de bins en yaw y pitch.
        pitch_limits, yaw_limits: límites de pitch/yaw.
    Returns:
        sample_weights: np.ndarray de shape (N,)
    """
    # Si es tensor, convertir a numpy
    if hasattr(y_true, 'numpy'):
        y_true = y_true.numpy()
    else:
        y_true = np.asarray(y_true)

    # Calcular ángulos
    batch_pitch, batch_yaw = calc_single_gaze_dirvec2angles_numpy(y_true)

    pitch_min, pitch_max = pitch_limits
    yaw_min, yaw_max = yaw_limits
    pitch_step = (pitch_max - pitch_min) / grid_height
    yaw_step = (yaw_max - yaw_min) / grid_width

    raw_pitch_bin = np.floor((batch_pitch - pitch_min) / pitch_step)
    pitch_bin = np.clip(raw_pitch_bin, 0, grid_height - 1).astype(int)  # [-1, grid_height]
    raw_yaw_bin = np.floor((batch_yaw - yaw_min) / yaw_step)
    yaw_bin = np.clip(raw_yaw_bin, 0, grid_width - 1).astype(int)  # [-1, grid_width]
    flat_bin_idx = pitch_bin * grid_width + yaw_bin
    total_bins = grid_height * grid_width
    
    # Use np.float64 to avoid overflow and underflow issues in weights calculation
    counts = np.bincount(flat_bin_idx, minlength=total_bins).astype(np.float64)

    # Peso inverso; no hay división por cero porque solo indexamos celdas usadas
    N = y_true.shape[0]
    sample_weights: np.ndarray = N / counts[flat_bin_idx]
    sample_weights *= N / sample_weights.sum(dtype=np.float64)

    return sample_weights.astype(np.float32)


def _calculate_new_mae_moving_average(
    current_moving_average,
    full_angle_condition_idxs,
    vector_true,
    vector_pred
):
    # mae_batch = calc_rad_error(vector_true, vector_pred)
    # target_mae_batch = mae_batch[full_angle_condition_idxs]
    target_vector_true = vector_true[full_angle_condition_idxs]
    target_vector_pred = vector_pred[full_angle_condition_idxs]
    target_mae_batch = calc_rad_error(target_vector_true, target_vector_pred)
    mae_average = tf.reduce_mean(target_mae_batch)

    # FIXME revisar condición potencialmente innecesaria,
    # ahora que ya no reemplazamos las medias
    new_mae_moving_average = tf.cond(
        tf.math.is_inf(current_moving_average),
        # tf.equal(current_moving_average, 0.),
        lambda: mae_average,
        # lambda: tf.constant(10.),
        lambda: tf.reduce_mean(tf.stack([
            mae_average,
            current_moving_average
        ]))
    )

    # lambda: tf.reduce_mean(
    #     tf.concat(
    #         [
    #             current_moving_average,
    #             tensor_average
    #         ], axis=0))
    # )

    return new_mae_moving_average


def _calculate_new_moving_average_2(target_batch, current_moving_average):
    tensor_average = tf.reduce_mean(target_batch)

    new_moving_average = tf.cond(
        tf.math.is_inf(current_moving_average),
        lambda: tensor_average,
        lambda: tf.reduce_mean(
            tf.stack([
                tensor_average,
                current_moving_average
            ])
        )
    )

    # lambda: tf.reduce_mean(
    #     tf.concat(
    #         [
    #             current_moving_average,
    #             tensor_average
    #         ], axis=0))
    # )

    return new_moving_average


def setup_grid_eval_functions():
    # FIXME terminar o quitar
    moving_averages = []
    functions = []
    grid_thresholds = [
        {
            'pitch_below': -1,
            'pitch_over': 1,
            'yaw_below': -1,
            'yaw_over': 1,
        },
    ]
    # for current_idx in range(10):
    for i in [0]:
        moving_averages.append(
            {
                'pitch': tf.Variable(np.inf, dtype=tf.float32),
                'yaw': tf.Variable(np.inf, dtype=tf.float32),
            })
        

        def myfunc(vector1, vector2):
            # print(f'vector1: {vector1}')
            # print(f'vector2: {vector2}')
            # print(f'moving_averages: {moving_averages}')
            # print(f'i: {i}')
            # print('pitch_below:' + str(grid_thresholds[i]['pitch_below']))
            # print('pitch_over:' + str(grid_thresholds[i]['pitch_over']))
            # print('yaw_below:' + str(grid_thresholds[i]['yaw_below']))
            # print('yaw_over:' + str(grid_thresholds[i]['yaw_over']))
            # print(f'Executing eagerly: {tf.executing_eagerly()}')
            print('')
            return calc_rad_error_new_grid_2(
                vector1,
                vector2,
                val_type='pitch',
                moving_averages=moving_averages,
                moving_average_idx=i,
                pitch_below_threshold=grid_thresholds[i]['pitch_below'],
                pitch_over_threshold=grid_thresholds[i]['pitch_over'],
                yaw_below_threshold=grid_thresholds[i]['yaw_below'],
                yaw_over_threshold=grid_thresholds[i]['yaw_over'])
        functions.append(myfunc)
        functions[i].__name__ = f'moving_average_grid_{i}'

    return moving_averages, functions, grid_thresholds

def intersect_gaze(gaze, P0 = np.array([0.0, 0.0, 40.0])):
    V0 = np.array([0,0,0])
    n = np.array([0,0,1])

    gaze = gaze.flatten()
    s1 = n.dot(V0-P0) / n.dot(gaze)
    Ps1 = P0 + s1*gaze
    
    pog_intersect = Ps1*np.array([1,-1,1])
    return pog_intersect

def compontent_error_calc(vector1, vector2):
    point_orig = np.array([0.0, 0.0, 40.0])
    pog_intersect_1 = intersect_gaze(vector1, point_orig)
    pog_intersect_2 = intersect_gaze(vector2, point_orig)

    yaw_x = np.degrees(np.arctan((pog_intersect_2[0]-pog_intersect_1[0])/point_orig[2]))
    pitch_y = np.degrees(np.arctan((pog_intersect_2[1]-pog_intersect_1[1])/point_orig[2]))

    return yaw_x, pitch_y


def unit_vector_to_euler(u):
    """
    Converts a unit vector (u_x, u_y, u_z) into yaw (ψ) and pitch (θ) Euler angles.
    
    Parameters:
        u (tuple or list): A unit vector (u_x, u_y, u_z) in 3D space.

    Returns:
        tuple: (yaw, pitch) in degrees.
    """
    u_x, u_y, u_z = u

    # Compute Yaw (ψ): Rotation around the Z-axis
    yaw = np.arctan2(u_y, u_x)

    # Compute Pitch (θ): Rotation around the Y-axis
    pitch = np.arcsin(-u_z)

    # Convert from radians to degrees
    yaw_deg = np.degrees(yaw).item()
    pitch_deg = np.degrees(pitch).item()

    return yaw_deg, pitch_deg

def intersect_gaze(gaze, P0 = np.array([0.0, 0.0, 40.0])):
    V0 = np.array([0,0,0])
    n = np.array([0,0,1])

    gaze = gaze.flatten()
    s1 = n.dot(V0-P0) / n.dot(gaze)
    Ps1 = P0 + s1*gaze
    
    pog_intersect = Ps1*np.array([1,-1,1])
    return pog_intersect

def compontent_error_calc(vector1, vector2):
    point_orig = np.array([0.0, 0.0, 40.0])
    pog_intersect_1 = intersect_gaze(vector1, point_orig)
    pog_intersect_2 = intersect_gaze(vector2, point_orig)

    yaw_x = np.degrees(np.arctan((pog_intersect_2[0]-pog_intersect_1[0])/point_orig[2]))
    pitch_y = np.degrees(np.arctan((pog_intersect_2[1]-pog_intersect_1[1])/point_orig[2]))

    return yaw_x, pitch_y


def calc_vec_and_xy_angles_error(vector1, vector2, error_per_component=False, abs = True):
    vector1_norm = vector1 / np.linalg.norm(vector1)
    vector2_norm = vector2 / np.linalg.norm(vector2)
    dot_product = np.clip(np.dot(vector1_norm, vector2_norm), -1.0, 1.0)
    vec_rot = np.degrees(np.arccos(dot_product)).item()

    if error_per_component:
        x_rot, y_rot = compontent_error_calc(vector1_norm, vector2_norm)
        x_abs_rot = np.abs(x_rot)
        y_abs_rot = np.abs(y_rot)

        if abs:
            return vec_rot, x_abs_rot, y_abs_rot
        else:
            return vec_rot, x_abs_rot, y_abs_rot, x_rot, y_rot 
    else:
        return vec_rot

def calc_vec_and_xy_angles_errorV2(vector1, vector2, error_per_component=False, abs = True):
    vector1_norm = vector1 / np.linalg.norm(vector1)
    vector2_norm = vector2 / np.linalg.norm(vector2)
    dot_product = np.clip(np.dot(vector1_norm, vector2_norm), -1.0, 1.0)
    vec_rot = np.degrees(np.arccos(dot_product)).item()

    if error_per_component:
        yaw_x_1, pitch_y_1 = unit_vector_to_euler(vector1)
        yaw_x_2, pitch_y_2 = unit_vector_to_euler(vector2)

        x_rot = yaw_x_2 - yaw_x_1
        y_rot = pitch_y_2 - pitch_y_1

        x_abs_rot = np.abs(x_rot)
        y_abs_rot = np.abs(y_rot)

        if abs:
            return vec_rot, x_abs_rot, y_abs_rot
        else:
            return vec_rot, x_abs_rot, y_abs_rot, x_rot, y_rot 
    else:
        return vec_rot

def calc_rad_error(vector_batch1, vector_batch2):
    vector_batch1 = (
        keras.ops.divide(vector_batch1, keras.ops.norm(vector_batch1, axis=-1, keepdims=True)))
    vector_batch2 = (
        keras.ops.divide(vector_batch2, keras.ops.norm(vector_batch2, axis=-1, keepdims=True)))

    dot_product_batch = keras.ops.sum(vector_batch1 * vector_batch2, axis=-1)

    # TODO ver si es necesario
    # Limit dot product to range [-1, 1] to avoid problems with tf.acos (too big or nan values)
    dot_product_batch = keras.ops.clip(dot_product_batch, -1.0, 1.0)

    vec_rot_batch = keras.ops.abs(keras.ops.arccos(dot_product_batch))

    return vec_rot_batch


@register_keras_serializable()
def calc_rad_error_mean(vector_batch1, vector_batch2):
    vec_rot_batch_mean = keras.ops.mean(
        calc_rad_error(vector_batch1, vector_batch2))
    return vec_rot_batch_mean


def calc_single_gaze_dirvec2angles_tf(normalized_direction_vector_tensor_batch):
    """
    Normalized direction vector to 2D angles (pitch, yaw).
    """

    batch_x = normalized_direction_vector_tensor_batch[:, 0]
    batch_y = normalized_direction_vector_tensor_batch[:, 1]
    batch_z = normalized_direction_vector_tensor_batch[:, 2]

    batch_pitch = tf.asin(-batch_y)
    batch_yaw = tf.atan2(-batch_x, -batch_z)
    batch_yaw *= -1

    return batch_pitch, batch_yaw

def calc_single_gaze_dirvec2angles_numpy(normalized_direction_vector_batch: np.ndarray):
    """
    Normalized direction vector to 2D angles (pitch, yaw).
    """

    batch_x = normalized_direction_vector_batch[:, 0]
    batch_y = normalized_direction_vector_batch[:, 1]
    batch_z = normalized_direction_vector_batch[:, 2]

    batch_pitch = np.arcsin(-batch_y)
    batch_yaw = np.arctan2(-batch_x, -batch_z)
    batch_yaw *= -1

    return batch_pitch, batch_yaw


def calc_rad_error_new_grid(
    vector_true,
    vector_pred,
    current_moving_average,
    # val_type,
    pitch_below_threshold, pitch_over_threshold,
    yaw_below_threshold, yaw_over_threshold
):
    # if val_type not in ('pitch', 'yaw'):
    #     raise ValueError(
    #         "Input parameter 'val_type' must be one of ['pitch', 'yaw'].")

    batch_pitch, batch_yaw = calc_single_gaze_dirvec2angles_tf(vector_true)

    full_pitch_condition_idxs = (
        (batch_pitch > pitch_below_threshold)
        & (batch_pitch <= pitch_over_threshold))

    full_yaw_condition_idxs = (
        (batch_yaw > yaw_below_threshold)
        & (batch_yaw <= yaw_over_threshold))

    full_grid_cell_condition_idxs = (
        full_pitch_condition_idxs
        & full_yaw_condition_idxs
    )

    # if val_type == 'pitch':
    #     target_batch = batch_pitch[full_grid_cell_condition_idxs]
    # elif val_type == 'yaw':
    #     target_batch = batch_yaw[full_grid_cell_condition_idxs]

    # full_grid_cell_condition_idxs = tf.constant(
    #     [False] * full_grid_cell_condition_idxs.shape[0])

    # print(f'Is any: {tf.equal(tf.reduce_any(full_grid_cell_condition_idxs), True)}')

    new_moving_average = tf.cond(
        tf.equal(tf.reduce_any(full_grid_cell_condition_idxs), False),
        # tf.equal(tf.reduce_any(full_grid_cell_condition_idxs), False),
        # tf.equal(tf.size(target_batch), 0),
        lambda: current_moving_average,
        lambda: _calculate_new_mae_moving_average(
            current_moving_average,
            full_grid_cell_condition_idxs,
            vector_true,
            vector_pred,)
    )

    return new_moving_average


def calc_rad_error_new_grid_2(
    vector1,
    vector2,
    val_type,
    moving_averages,
    moving_average_idx,
    pitch_below_threshold, pitch_over_threshold,
    yaw_below_threshold, yaw_over_threshold
):
    if val_type not in ('pitch', 'yaw'):
        raise ValueError("Input parameter 'val_type' must be one of ['pitch', 'yaw'].")

    current_moving_average: tf.Variable = moving_averages[moving_average_idx][val_type]
    # print(f'current moving average: {current_moving_average}')
    # tf.print(current_moving_average)

    batch_pitch, batch_yaw = calc_single_gaze_dirvec2angles_tf(vector1)

    # FIXME la idea es que no overfittee. Es decir, tengo que calcular el MAE para esa parte de la grid.
    # Sigo necesitando el código de la MAE. Lo tengo que implementar.
    # FIXME implementar el código del MAE.
    full_pitch_condition_idxs = (
        (batch_pitch > pitch_below_threshold)
        & (batch_pitch <= pitch_over_threshold))

    full_yaw_condition_idxs = (
        (batch_yaw > yaw_below_threshold)
        & (batch_yaw <= yaw_over_threshold))

    # combined_condition_idxs = (
    #     full_pitch_condition_idxs
    #     & full_yaw_condition_idxs)

    # is_any = tf.reduce_any(combined_condition_idxs)

    # FIXME eliminar
    # full_pitch_condition_idxs = tf.constant([False])
    # full_yaw_condition_idxs = tf.constant([False])
    # test = batch_pitch[combined_condition_idxs]

    if val_type == 'pitch':
        target_batch = batch_pitch[full_pitch_condition_idxs]
    elif val_type == 'yaw':
        target_batch = batch_yaw[full_yaw_condition_idxs]

    new_moving_average = tf.cond(
        tf.equal(tf.size(target_batch), 0),
        lambda: current_moving_average,
        lambda: _calculate_new_moving_average_2(
            batch_pitch[full_pitch_condition_idxs],
            current_moving_average)
    )

    moving_averages[moving_average_idx][val_type].assign(new_moving_average)
    # print(f'New moving average: {current_moving_average}')

    # tf.config.run_functions_eagerly(True)
    # # new_moving_average = tf.keras.backend.get_value(new_moving_average)
    # new_moving_average = tf.keras.backend.eval(new_moving_average)
    # # new_moving_average = tf.keras.backend.eval(new_moving_average)
    # tf.config.run_functions_eagerly(False)

    # new_moving_average = tf.print(new_moving_average)

    # moving_averages[moving_average_idx][val_type] = new_moving_average


    # FIXME terminar, falta definir la grid, y ver cómo guardar y cómo printear las moving averages finales
    # FIXME falta ver si este código funciona correctamente también cuando eager=False
    # FIXME cómo representamos la nueva update? no podemos hacerprints si
    # no estamos en debug con eager=True
    # time.sleep(1000)

    # print(
    #     f'Is new moving average for grid cell {moving_average_idx} for current batch: {is_any}')

    # tf.concat([new_pitch_moving_average, new_yaw_moving_average], axis=0)
    # FIXME dividir en dos funciones para sacar los valores y las gráficas
    return current_moving_average


def create_zonified_mae_metrics(grid_height, grid_width, pitch_limits, yaw_limits, steps_per_epoch):
    # FIXME añadir el nombre de la grid correspondiente
    # Por ahora hacerlo fijo,
    # ya se mirará para hacerlo más tarde dinámico desde el centro hacia los extremos y con las letras.
    pitch_min, pitch_max = pitch_limits
    yaw_min, yaw_max = yaw_limits

    pitch_step = (pitch_max - pitch_min) / grid_height
    yaw_step = (yaw_max - yaw_min) / grid_width

    metrics = []

    # Incluir las zonas por debajo del umbral más bajo y por encima del umbral más alto
    for i in range(-1, grid_height + 1):
        for j in range(-1, grid_width + 1):
            if i == -1:
                horiz_name = 'below'
                pitch_below = -np.inf
                pitch_over = pitch_min
            elif i == grid_height:
                horiz_name = 'over'
                pitch_below = pitch_max
                pitch_over = np.inf
            else:
                horiz_name = str(i)
                pitch_below = pitch_min + i * pitch_step
                pitch_over = pitch_below + pitch_step

            if j == -1:
                vert_name = 'below'
                yaw_below = -np.inf
                yaw_over = yaw_min
            elif j == grid_width:
                vert_name = 'over'
                yaw_below = yaw_max
                yaw_over = np.inf
            else:
                vert_name = str(j)
                yaw_below = yaw_min + j * yaw_step
                yaw_over = yaw_below + yaw_step

            grid_thresholds = {
                'pitch_below': pitch_below,
                'pitch_over': pitch_over,
                'yaw_below': yaw_below,
                'yaw_over': yaw_over,
            }

            metric = ZonifiedMAEMetric(
                name=f'zonified_mae_metric_{horiz_name}_{vert_name}',
                grid_thresholds=grid_thresholds,
                num_batches_per_epoch=steps_per_epoch)
            metrics.append(metric)

    return metrics


def get_ckpt_inf(ckpt_path):
    """get ckpt information"""
    split_list = ckpt_path.split("-e")[-1].split(".")
    init_epoch = int(split_list[0])

    return init_epoch


def init_model(model_name, params, training=True):
    model, backbone = BinocularGazeModel(
        model_name=model_name,
        size=params["img_size"],
        backbone_type=params["backbone_type"] if "backbone_type" in params else "MobileNetV2",
        use_pretrain=params["use_pretrain"],
        dropout_rate=params["dropout_rate"],
        fc1_layer=params["fc1_layer"] if "fc1_layer" in params else 0,
        fc2_layer=params["fc2_layer"] if "fc2_layer"in params else 0,  
    )

    init_epoch = 0
    if training:
        # ckpt_path = tf.train.latest_checkpoint(os.path.join("checkpoints"))
        checkpoints_dir_path = os.path.join("checkpoints")
        Path(checkpoints_dir_path).mkdir(parents=True, exist_ok=True)
        # Buscar el último checkpoint guardado por Keras
        # checkpoint_files = [f for f in os.listdir(checkpoints_dir) if f.endswith(".ckpt.index")]
        # # Buscar el último checkpoint guardado por Keras (.weights.h5)
        checkpoint_files = [f.name for f in os.scandir(checkpoints_dir_path) if f.name.endswith(".weights.h5")]
        # if checkpoint_files and params.get("use_ckpt", False):
        # params["use_ckpt"] = True
        if checkpoint_files and params["use_ckpt"]:
            # Obtener el checkpoint con mayor número de época
            # checkpoint_epochs = [(f, int(f.split("-e")[-1].split(".ckpt")[0])) for f in checkpoint_files if "-e" in f]
            checkpoint_epochs = [(f, int(f.split("-e")[-1].split(".weights.h5")[0])) for f in checkpoint_files if "-e" in f]
            if checkpoint_epochs:
                last_ckpt_file, last_epoch = max(checkpoint_epochs, key=lambda x: x[1])
                # ckpt_path = os.path.join(checkpoints_dir, last_ckpt_file.replace(".index", ""))
                # print(f"[*] load ckpt from {ckpt_path}")
                ckpt_path = os.path.join(checkpoints_dir_path, last_ckpt_file)
                print(f"[*] load weights from {ckpt_path}")
                model.load_weights(ckpt_path, skip_mismatch=True)
                init_epoch = last_epoch
            else:
                print("[*] training from scratch.")
        else:
            print("[*] training from scratch.")

    return model, backbone, init_epoch


def compile_model(
    model: keras.Model,
    model_name,
    stage_name,
    params,
    # tfrecord_creation_output,
    train_dataset,
    val_dataset,
    es_callback,
    steps_per_epoch,
    validation_steps,
) -> Tuple[keras.Model, Any, Any, Any]:
    # steps_per_epoch = (
    #     tfrecord_creation_output["train_n_samples"] // params["batch_size"]
    # )
    

    if stage_name == "frozen":
        if "lr_frozen" in params:
            lr = params["lr_frozen"]
        else:
            lr = params["keras_tuner"]["lr_frozen_kt"]
    elif stage_name == "unfrozen":
        if "lr_unfrozen" in params:
            lr = params["lr_unfrozen"]
        else:
            lr = params["keras_tuner"]["lr_unfrozen_kt"]
    else:
        lr = 0.001
        
    if "fc1_layer" in params:
        fc1_layer = params["fc1_layer"]
    else:
        if "fc1_layer_kt" in params["keras_tuner"]:
            fc1_layer = params["keras_tuner"]["fc1_layer_kt"]
        else:
            fc1_layer = None

    if "fc2_layer" in params:
        fc2_layer = params["fc2_layer"]
    else:
        if "fc2_layer_kt" in params["keras_tuner"]:
            fc2_layer = params["keras_tuner"]["fc2_layer_kt"]
        else:
            fc2_layer = None


    # Check to use Keras tuner
    if (isinstance(lr, collections.abc.Sequence) or 
        (isinstance(fc1_layer, collections.abc.Sequence)) or 
        (isinstance(fc2_layer, collections.abc.Sequence))):
        # Choose optimal learning rate
        def model_builder(hp):          
            # Accessing the layers
            if isinstance(fc1_layer, collections.abc.Sequence):
                fc_eyes_layer = model.get_layer("fc_eyes")

                # Modify the sizes
                final_fc1_layer = hp.Choice('units_fc1', values=fc1_layer)

                # Modify the fully connected layers
                fc_eyes_layer.units = final_fc1_layer

            if isinstance(fc2_layer, collections.abc.Sequence):
                fc_gaze_layer = model.get_layer("fc_gaze")

                # Modify the sizes
                final_fc2_layer = hp.Choice('units_fc2', values=fc2_layer)

                # Modify the fully connected layers
                fc_gaze_layer.units = final_fc2_layer

            if isinstance(lr, collections.abc.Sequence):
                lr_aux = hp.Choice("learning_rate", values=lr)
            else:
                lr_aux = lr

            # optimizer = optimizers.legacy.Adam(learning_rate=lr_aux)
            # TODO Revisar: Legacy Adam used epsilon=1e-7; the new one uses 1e-8 (closer to the original paper). Set it explicitly if you need identical numerics.
            optimizer = optimizers.Adam(learning_rate=lr_aux)
            
            if not(isinstance(lr, collections.abc.Sequence)) and params["lr_decay"] < 1 :
                decay_rate = params["lr_decay"]
                # steps_per_epoch = (
                #     params["train_n_samples"] // params["batch_size"]
                # )
                
                first_decay_steps = params["patience"] * steps_per_epoch / 2
                t_mul = params["t_mul"]
                
                learning_rate_schedule = optimizers.schedules.ExponentialDecay( initial_learning_rate=lr, decay_steps=steps_per_epoch, decay_rate=decay_rate, staircase=True ) 

                # # Define CosineDecayRestarts schedule
                # learning_rate_schedule = optimizers.schedules.CosineDecayRestarts(
                #     initial_learning_rate=lr,               # Start learning rate
                #     first_decay_steps=first_decay_steps,    # Steps in the first cycle
                #     t_mul=t_mul,                            # Factor to increase cycle length after each restart
                #     m_mul=decay_rate,                       # Factor to decrease the peak learning rate after each restart
                #     alpha=lr/20                             # minimum learning rate as a fraction of the initial learning rate
                # )                                           # Set the optimizer's learning rate to the learning rate schedule 


                # Set the optimizer's learning rate to the learning rate schedule 
                optimizer.learning_rate = learning_rate_schedule

            #raise NotImplementedError("Missing sample weights parameters in model.compile")

            model.compile(
                optimizer=optimizer,
                loss="mean_squared_error",
                metrics=[calc_rad_error],
                jit_compile=True,
            )

            return model

        tuner = kt.Hyperband(
            model_builder,
            # TODO preguntar a Alex
            objective=kt.Objective("val_calc_rad_error", direction="min"),
            max_epochs=params["keras_tuner"]["max_epochs_kt"],
            directory="hp_tuning",
            project_name="opt_" + model_name + "_" + stage_name,
        )

        tuner.search(
            train_dataset,
            validation_data=val_dataset,
            epochs=params["keras_tuner"]["epochs_kt_search"],
            #callbacks=[es_callback],
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            verbose=1,
        )
        num_trials = 1 #params["n_of_trials_kt"]
        best_hps = tuner.get_best_hyperparameters()[0]

        model: keras.Model = tuner.hypermodel.build(best_hps)
        print(f""" The hyperparameter search is complete. )""")

        if isinstance(lr, collections.abc.Sequence):
            lr = best_hps.get('learning_rate')
            print(f""" The optimal learning rate for the optimizer is {lr}.""")
            
        if isinstance(fc1_layer, collections.abc.Sequence):
            fc1_layer = best_hps.get('units_fc1')
            print(f""" The optimal units_fc1 for the optimizer is {fc1_layer}.""")
            
        if isinstance(fc2_layer, collections.abc.Sequence):
            fc2_layer = best_hps.get('units_fc2')
            print(f""" The optimal units_fc2 for the optimizer is {fc2_layer}.""")

    else:      
        # Define the optimizer 
        # TODO hemos quitado el ajuste clipnorm??
        optimizer = optimizers.Adam(learning_rate=lr) #, clipnorm=1.0)
        # optimizer = optimizers.Adam(learning_rate=lr)

        if params["lr_decay"] < 1:
            decay_rate = params["lr_decay"]
            # steps_per_epoch = (
            #     params["train_n_samples"] // params["batch_size"]
            # )
            
            # Define the learning rate schedule 
            first_decay_steps = params["patience"] * steps_per_epoch / 2
            t_mul = params["t_mul"]
            
            learning_rate_schedule = optimizers.schedules.ExponentialDecay( initial_learning_rate=lr, decay_steps=steps_per_epoch, decay_rate=decay_rate, staircase=True ) 
            
            # # Define CosineDecayRestarts schedule
            # learning_rate_schedule = optimizers.schedules.CosineDecayRestarts(
            #     initial_learning_rate=lr,               # Start learning rate
            #     first_decay_steps=first_decay_steps,    # Steps in the first cycle
            #     t_mul=t_mul,                            # Factor to increase cycle length after each restart
            #     m_mul=decay_rate,                       # Factor to decrease the peak learning rate after each restart
            #     alpha=lr/20                             # minimum learning rate as a fraction of the initial learning rate
            # )                                           # Set the optimizer's learning rate to the learning rate schedule 

            optimizer.learning_rate = learning_rate_schedule

        # FIXME quitar
        # print(f'Executing eagerly: {tf.executing_eagerly()}')
        # FIXME terminar o quitar (en principio reemplazado por create_zonified_mae_metrics más abajo)
        # (
        #     moving_averages, functions, grid_thresholds
        # ) = setup_grid_eval_functions()

        # FIXME falta el print al final que muestre todas las moving averages por zonas

        # functions.append(
        #     lambda vector1, vector2: 
        #     calc_rad_error_new_grid(vector1, vector2, -1, 1, -1, 1))
        # functions[1].__name__ = 'myfunc1'

        # FIXME añadir los límites y el tamaño de la grid a la config.yaml
        # Example of use
        # grid_height = params["grid_height"]
        # grid_width = params["grid_width"]
        # grid_pitch_limits = (
        #     np.deg2rad(params["grid_pitch_limit_below_deg"]),
        #     np.deg2rad(params["grid_pitch_limit_over_deg"])
        # )
        # grid_yaw_limits = (
        #     np.deg2rad(params["grid_yaw_limit_below_deg"]),
        #     np.deg2rad(params["grid_yaw_limit_over_deg"])
        # )

        # zonified_mae_metrics = create_zonified_mae_metrics(
        #     grid_height, grid_width, grid_pitch_limits, grid_yaw_limits, steps_per_epoch)

        metrics = [calc_rad_error_mean] # + zonified_mae_metrics

        # weights = tf.Variable(
        #     tf.fill(
        #         [params["batch_size"]],
        #         # tf.constant(float('nan'), tf.float32)
        #         np.inf # 1.e5 # np.nan
        #     ),
        #     trainable=False,
        #     dtype=tf.float32)

        # weights = tf.Variable(
        #     tf.zeros(
        #         [params["batch_size"]],
        #         dtype=tf.float32
        #     ),
        #     dtype=tf.float32)

        # def custom_loss(y_true, y_pred):
        #     # FIXME decidir con cuál nos quedamos
        #     # return custom_zonified_angular_loss_to_create(y_true, y_pred, grid_height, grid_width, grid_pitch_limits, grid_yaw_limits)
        #     # return custom_zonified_angular_loss_to_create(y_true, y_pred, weights, grid_height, grid_width, grid_pitch_limits, grid_yaw_limits)
        #     return custom_zonified_mse_loss_to_create(y_true, y_pred, weights, grid_height, grid_width, grid_pitch_limits, grid_yaw_limits)

        # custom_loss = custom_zonified_mse_loss_to_create_2(
        #     grid_height, grid_width, grid_pitch_limits, grid_yaw_limits)

        model.compile(
            optimizer=optimizer,
            # loss=custom_loss,
            loss="mean_squared_error",
            metrics=metrics,
            # jit_compile=True, # Leave it in auto, True is worse for this code on pytorch
        )
        print(
            f"""
            The learning rate is {lr}.
            The FC1 is {fc1_layer},
            The FC2 is {fc2_layer}
            """
        )
    return model, lr, fc1_layer, fc2_layer

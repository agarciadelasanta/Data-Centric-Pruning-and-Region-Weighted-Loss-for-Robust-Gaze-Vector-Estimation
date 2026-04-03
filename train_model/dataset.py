import tensorflow as tf


def _transform_images(img_size, img_margin, augment):
    def transform_images(x_data):
        if augment:
            x_data = tf.image.resize(
                x_data, (img_size + 2 * img_margin, img_size + 2 * img_margin)
            )
            x_data = tf.image.random_crop(x_data, (img_size, img_size, 3))
            x_data = tf.image.random_hue(x_data, 0.1)
            x_data = tf.image.random_saturation(x_data, 0.6, 1.4)
            x_data = tf.image.random_brightness(x_data, 0.4)
        else:
            x_data = tf.image.resize(x_data, (img_size, img_size))
        x_data = x_data / 255
        return x_data

    return transform_images


def _parse_tfrecord(img_size, img_margin):
    def parse_tfrecord(tfrecord):
        features = {
            "l_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
            "r_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
            "head_rot": tf.io.FixedLenFeature([3], tf.float32),
            "left_eye_center": tf.io.FixedLenFeature([3], tf.float32),
            "right_eye_center": tf.io.FixedLenFeature([3], tf.float32),
            "eye_3d_center": tf.io.FixedLenFeature([3], tf.float32),
            "eye_gaze": tf.io.FixedLenFeature([3], tf.float32),
            "user_id": tf.io.FixedLenFeature([], tf.string),
            "session_id": tf.io.FixedLenFeature([], tf.string),
            "cluster_id": tf.io.FixedLenFeature([], tf.int64),
            "img_id": tf.io.FixedLenFeature([], tf.string),
        }

        parsed_record = tf.io.parse_single_example(tfrecord, features)

        x1 = tf.image.decode_jpeg(parsed_record["l_eye_img/encoded"], channels=3)
        x2 = tf.image.decode_jpeg(parsed_record["r_eye_img/encoded"], channels=3)
        x3 = tf.cast(parsed_record["head_rot"], tf.float32)
        x4 = tf.cast(parsed_record["left_eye_center"], tf.float32)
        x5 = tf.cast(parsed_record["right_eye_center"], tf.float32)
        x6 = tf.cast(parsed_record["eye_3d_center"], tf.float32)
        x7 = tf.cast(parsed_record["user_id"], tf.string)
        x8 = tf.cast(parsed_record["session_id"], tf.string)
        x9 = tf.cast(parsed_record["cluster_id"], tf.int64)
        x10 = tf.cast(parsed_record["img_id"], tf.string)

        y = tf.cast(parsed_record["eye_gaze"], tf.float32)

        transform_images = _transform_images(img_size, img_margin, False)
        x1 = transform_images(x1)
        x2 = transform_images(x2)

        return (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), y

    return parse_tfrecord


def _parse_train_tfrecord(img_size, img_margin, augment):
    def parse_train_tfrecord(tfrecord):
        features = {
            "l_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
            "r_eye_img/encoded": tf.io.FixedLenFeature([], tf.string),
            "head_rot": tf.io.FixedLenFeature([3], tf.float32),
            "left_eye_center": tf.io.FixedLenFeature([3], tf.float32),
            "right_eye_center": tf.io.FixedLenFeature([3], tf.float32),
            "eye_3d_center": tf.io.FixedLenFeature([3], tf.float32),
            "eye_gaze": tf.io.FixedLenFeature([3], tf.float32),
        }

        parsed_record = tf.io.parse_single_example(tfrecord, features)

        x1 = tf.image.decode_jpeg(parsed_record["l_eye_img/encoded"], channels=3)
        x2 = tf.image.decode_jpeg(parsed_record["r_eye_img/encoded"], channels=3)
        x3 = tf.cast(parsed_record["head_rot"], tf.float32)
        x4 = tf.cast(parsed_record["left_eye_center"], tf.float32)
        x5 = tf.cast(parsed_record["right_eye_center"], tf.float32)
        x6 = tf.cast(parsed_record["eye_3d_center"], tf.float32)

        y = tf.cast(parsed_record["eye_gaze"], tf.float32)

        transform_images = _transform_images(img_size, img_margin, augment)
        x1 = transform_images(x1)
        x2 = transform_images(x2)

        return (x1, x2, x3, x4, x5, x6), y

    return parse_train_tfrecord


def load_cluster_tfrecord_dataset(
    tfrecord_name,
    img_size,
    train_clusters,
    val_clusters,
    train_type=False,
    img_margin=0,
    batch_size=32,
    augment=True,
    shuffle=True,
    buffer_size=10240,
):
    """
    Loads and processes the TFRecord dataset, dividing it into training and validation datasets.
    """

    if train_type:
        # Parse function for training and validation
        train_parse_fn = _parse_train_tfrecord(img_size, img_margin, augment)
        val_parse_fn = _parse_train_tfrecord(img_size, img_margin, augment=False)
    else:
        # Parse function for training and validation
        train_parse_fn = _parse_tfrecord(img_size, img_margin, augment)
        val_parse_fn = _parse_tfrecord(img_size, img_margin, augment=False)

    # Create datasets
    dataset = tf.data.TFRecordDataset(tfrecord_name)

    val_dataset = dataset.filter(
        lambda x: tf.reduce_any(
            tf.equal(
                tf.io.parse_single_example(
                    x, {"cluster_id": tf.io.FixedLenFeature([], tf.int64)}
                )["cluster_id"],
                tf.constant(val_clusters),
            )
        )
    )

    # Filter clusters for train/val split
    train_dataset = dataset.filter(
        lambda x: tf.reduce_any(
            tf.equal(
                tf.io.parse_single_example(
                    x, {"cluster_id": tf.io.FixedLenFeature([], tf.int64)}
                )["cluster_id"],
                tf.constant(train_clusters),
            )
        )
    )

    # Apply parsing, shuffling, batching, and prefetching
    if shuffle:
        train_dataset = train_dataset.shuffle(buffer_size=buffer_size)

    train_dataset = (
        train_dataset.map(
            train_parse_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE
        )
        .batch(batch_size)
        .prefetch(tf.data.experimental.AUTOTUNE)
    )

    val_dataset = (
        val_dataset.map(val_parse_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.experimental.AUTOTUNE)
    )

    return train_dataset, val_dataset


def load_tfrecord_dataset(
    tfrecord_name,
    img_size,
    img_margin,
    batch_size,
    augment,
    shuffle,
    extra_info=False,
    buffer_size=10240,
    repeat=True,
    num_parallel_calls=None,
    sample_weights=None,  # Nuevo parámetro opcional
):
    """load dataset from tfrecord
    sample_weights: np.ndarray o tf.Tensor opcional, para añadir como tercer elemento en cada batch
    """
    print(f"Loading TFRecord dataset from: {tfrecord_name}")
    if num_parallel_calls is None:
        num_parallel_calls = tf.data.experimental.AUTOTUNE

    dataset = tf.data.TFRecordDataset(tfrecord_name)

    # Log which parsing function is being used
    if extra_info:
        print("Using _parse_tfrecord for dataset parsing.")
        parse_fn = _parse_tfrecord(img_size, img_margin)
    else:
        print("Using _parse_train_tfrecord for dataset parsing.")
        parse_fn = _parse_train_tfrecord(img_size, img_margin, augment)
    
    dataset = dataset.map(
        parse_fn,
        num_parallel_calls=num_parallel_calls,
    )

    # Log normalization consistency
    print("Normalization applied: Pixel values divided by 255.")

    # If sample weights are provided, zip them with the dataset BEFORE shuffling
    if sample_weights is not None:
        sample_weights_ds = tf.data.Dataset.from_tensor_slices(sample_weights)
        dataset = tf.data.Dataset.zip((dataset, sample_weights_ds))

        # Now dataset elements are ((x,y), weight). We need to flatten this to (x, y, weight) for model.fit
        def flatten_with_weights(data, weight):
            x, y = data
            return x, y, weight
        dataset = dataset.map(flatten_with_weights, num_parallel_calls=tf.data.experimental.AUTOTUNE)

    if repeat:
        dataset = dataset.repeat()

    if shuffle:
        # Shuffle after zipping with weights to maintain correspondence
        dataset = dataset.shuffle(buffer_size=buffer_size)

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

    return dataset

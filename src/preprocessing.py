import tensorflow as tf
from tensorflow.keras import layers


# ============================================================
# DeepFER - Dataset Preprocessing
# ============================================================

IMG_SIZE = (48, 48)
BATCH_SIZE = 64

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


def load_datasets(train_dir, test_dir):
    """
    Load training and testing datasets from directory structure.
    """

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        color_mode="grayscale",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42
    )

    test_dataset = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        color_mode="grayscale",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_dataset, test_dataset


# ============================================================
# Data augmentation
# ============================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.10),
    layers.RandomFlip("horizontal")
], name="data_augmentation")


# ============================================================
# Normalization
# ============================================================

normalization = layers.Rescaling(
    1.0 / 255.0,
    name="normalization"
)


def preprocess_training_dataset(dataset):
    """
    Apply augmentation and normalization to training data.
    """

    dataset = dataset.map(
        lambda images, labels: (
            normalization(data_augmentation(images, training=True)),
            labels
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


def preprocess_test_dataset(dataset):
    """
    Apply normalization to validation/test data.
    No augmentation is applied here.
    """

    dataset = dataset.map(
        lambda images, labels: (
            normalization(images),
            labels
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.prefetch(tf.data.AUTOTUNE)
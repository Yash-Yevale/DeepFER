import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


# ============================================================
# DeepFER - Facial Emotion Recognition Model
# ============================================================

IMG_HEIGHT = 48
IMG_WIDTH = 48
NUM_CLASSES = 7

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


def build_model():
    """
    Build DeepFER using MobileNetV2 transfer learning.
    """

    inputs = layers.Input(
        shape=(IMG_HEIGHT, IMG_WIDTH, 1),
        name="face_input"
    )

    # --------------------------------------------------------
    # Convert grayscale image to RGB
    # --------------------------------------------------------

    x = layers.Concatenate(name="grayscale_to_rgb")(
        [inputs, inputs, inputs]
    )

    # --------------------------------------------------------
    # MobileNetV2 preprocessing
    # --------------------------------------------------------

    x = layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_scaling"
    )(x)

    # --------------------------------------------------------
    # Transfer learning backbone
    # --------------------------------------------------------

    base_model = MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers during initial training
    base_model.trainable = False

    x = base_model(
        x,
        training=False
    )

    # --------------------------------------------------------
    # Classification head
    # --------------------------------------------------------

    x = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = layers.Dropout(
        0.30,
        name="dropout"
    )(x)

    x = layers.Dense(
        128,
        activation="relu",
        name="dense_features"
    )(x)

    x = layers.Dropout(
        0.30,
        name="classification_dropout"
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="emotion_output"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="DeepFER_MobileNetV2"
    )

    return model


def compile_model(model):
    """
    Compile the DeepFER model.
    """

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy"
        ]
    )

    return model


if __name__ == "__main__":

    model = build_model()
    model = compile_model(model)

    model.summary()
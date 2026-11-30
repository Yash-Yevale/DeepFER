import cv2
import numpy as np
import tensorflow as tf


# ============================================================
# DeepFER - Real-Time Facial Emotion Recognition
# ============================================================

MODEL_PATH = "../models/deepfer_best.keras"

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]


# ============================================================
# Load trained model
# ============================================================

print("Loading DeepFER model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# Load OpenCV face detector
# ============================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# ============================================================
# Start webcam
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError(
        "Could not open webcam. "
        "Check your camera permissions."
    )


print("\n" + "=" * 60)
print("DeepFER Real-Time Emotion Detection")
print("=" * 60)
print("Press Q to quit.")
print("=" * 60)


while True:

    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    # --------------------------------------------------------
    # Convert webcam frame to grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # --------------------------------------------------------
    # Detect faces
    # --------------------------------------------------------

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(40, 40)
    )

    # --------------------------------------------------------
    # Process every detected face
    # --------------------------------------------------------

    for (x, y, w, h) in faces:

        face = gray[
            y:y + h,
            x:x + w
        ]

        # Resize to model input size
        face = cv2.resize(
            face,
            (48, 48)
        )

        # Normalize
        face = face.astype(
            "float32"
        ) / 255.0

        # Add batch + channel dimensions
        face = np.expand_dims(
            face,
            axis=0
        )

        face = np.expand_dims(
            face,
            axis=-1
        )

        # ----------------------------------------------------
        # Predict emotion
        # ----------------------------------------------------

        predictions = model.predict(
            face,
            verbose=0
        )[0]

        emotion_index = np.argmax(
            predictions
        )

        emotion = EMOTIONS[
            emotion_index
        ]

        confidence = predictions[
            emotion_index
        ] * 100

        # ----------------------------------------------------
        # Draw face rectangle
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Display emotion
        # ----------------------------------------------------

        label = (
            f"{emotion} "
            f"{confidence:.1f}%"
        )

        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    # --------------------------------------------------------
    # Display application title
    # --------------------------------------------------------

    cv2.putText(
        frame,
        "DeepFER - Real-Time Emotion Recognition",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # Show webcam
    # --------------------------------------------------------

    cv2.imshow(
        "DeepFER",
        frame
    )

    # --------------------------------------------------------
    # Quit with Q
    # --------------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# Cleanup
# ============================================================

camera.release()
cv2.destroyAllWindows()

print("\nDeepFER stopped.")
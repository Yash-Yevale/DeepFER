import os
import cv2
import numpy as np
import tensorflow as tf
import streamlit as st


# ============================================================
# DeepFER - Facial Emotion Recognition Application
# ============================================================

MODEL_PATH = "models/deepfer_best.keras"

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
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="DeepFER",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# Custom Styling
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .emotion-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        border: 1px solid rgba(128,128,128,0.25);
        margin-top: 10px;
    }

    .emotion-name {
        font-size: 30px;
        font-weight: 700;
    }

    .confidence {
        font-size: 20px;
        margin-top: 5px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Header
# ============================================================

st.markdown(
    '<div class="main-title">🧠 DeepFER</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Facial Emotion Recognition Using Deep Learning'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# Load Model
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model not found: {MODEL_PATH}"
        )
        st.stop()

    return tf.keras.models.load_model(
        MODEL_PATH
    )


model = load_model()


# ============================================================
# Load Face Detector
# ============================================================

@st.cache_resource
def load_face_detector():

    cascade_path = cv2.data.haarcascades + (
        "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(
        cascade_path
    )

    if detector.empty():
        st.error(
            "Could not load OpenCV face detector."
        )
        st.stop()

    return detector


face_detector = load_face_detector()


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.header("⚙️ DeepFER Controls")

    st.write(
        "Use the controls below to run "
        "real-time facial emotion recognition."
    )

    start_camera = st.checkbox(
        "📷 Start Camera"
    )

    st.divider()

    st.subheader("Emotion Classes")

    for emotion in EMOTIONS:
        st.write(f"• {emotion}")

    st.divider()

    st.caption(
        "DeepFER uses a MobileNetV2 "
        "transfer-learning model."
    )


# ============================================================
# Main Application
# ============================================================

if not start_camera:

    st.info(
        "📷 Enable **Start Camera** from the "
        "sidebar to begin real-time detection."
    )

    st.markdown(
        """
        ### How DeepFER works

        **1. Face Detection**  
        Detects faces from the webcam frame.

        **2. Preprocessing**  
        Converts the detected face to grayscale
        and resizes it to 48 × 48 pixels.

        **3. Deep Learning**  
        The trained DeepFER model predicts
        one of seven facial emotions.

        **4. Confidence**  
        Displays the model's confidence for
        the predicted emotion.
        """
    )

else:

    # --------------------------------------------------------
    # Layout
    # --------------------------------------------------------

    camera_column, result_column = st.columns(
        [2, 1]
    )

    with camera_column:

        st.subheader("📷 Live Camera")

        camera_placeholder = st.empty()

    with result_column:

        st.subheader("🧠 Prediction")

        emotion_placeholder = st.empty()

        confidence_placeholder = st.empty()

        chart_placeholder = st.empty()


    # --------------------------------------------------------
    # Start Webcam
    # --------------------------------------------------------

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        st.error(
            "Unable to access webcam. "
            "Please check camera permissions."
        )

        st.stop()


    # --------------------------------------------------------
    # Real-Time Detection Loop
    # --------------------------------------------------------

    stop_button = st.button(
        "⏹️ Stop Camera"
    )

    while camera.isOpened() and not stop_button:

        success, frame = camera.read()

        if not success:
            st.error(
                "Unable to read webcam frame."
            )
            break


        # ----------------------------------------------------
        # Convert frame to grayscale
        # ----------------------------------------------------

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )


        # ----------------------------------------------------
        # Detect faces
        # ----------------------------------------------------

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(40, 40)
        )


        # Default prediction
        best_emotion = "No Face"
        best_confidence = 0.0
        best_predictions = np.zeros(
            len(EMOTIONS)
        )


        # ----------------------------------------------------
        # Process detected faces
        # ----------------------------------------------------

        for (x, y, w, h) in faces:

            face = gray[
                y:y + h,
                x:x + w
            ]

            face = cv2.resize(
                face,
                (48, 48)
            )

            face = face.astype(
                "float32"
            ) / 255.0

            face = np.expand_dims(
                face,
                axis=0
            )

            face = np.expand_dims(
                face,
                axis=-1
            )


            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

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

            confidence = (
                predictions[emotion_index] * 100
            )


            # ------------------------------------------------
            # Store strongest prediction
            # ------------------------------------------------

            if confidence > best_confidence:

                best_emotion = emotion
                best_confidence = confidence
                best_predictions = predictions


            # ------------------------------------------------
            # Draw face rectangle
            # ------------------------------------------------

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )


            # ------------------------------------------------
            # Draw prediction
            # ------------------------------------------------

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


        # ----------------------------------------------------
        # Display Camera Frame
        # ----------------------------------------------------

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        camera_placeholder.image(
            frame_rgb,
            channels="RGB",
            use_container_width=True
        )


        # ----------------------------------------------------
        # Display Prediction
        # ----------------------------------------------------

        if best_emotion != "No Face":

            emotion_placeholder.markdown(
                f"""
                <div class="emotion-card">

                <div class="emotion-name">
                {best_emotion}
                </div>

                <div class="confidence">
                Confidence: {best_confidence:.1f}%
                </div>

                </div>
                """,
                unsafe_allow_html=True
            )


            confidence_placeholder.progress(
                int(best_confidence)
            )


            # ------------------------------------------------
            # Probability Chart
            # ------------------------------------------------

            probability_data = {
                emotion: float(
                    best_predictions[i]
                )
                for i, emotion in enumerate(EMOTIONS)
            }

            chart_placeholder.bar_chart(
                probability_data
            )

        else:

            emotion_placeholder.info(
                "No face detected"
            )

            confidence_placeholder.empty()

            chart_placeholder.empty()


    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    camera.release()

    cv2.destroyAllWindows()
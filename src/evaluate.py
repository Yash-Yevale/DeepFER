import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from preprocessing import (
    load_datasets,
    preprocess_test_dataset,
    CLASS_NAMES
)


# ============================================================
# DeepFER - Model Evaluation
# ============================================================

TEST_DIR = "../dataset/test"
MODEL_PATH = "../models/deepfer_best.keras"


# ============================================================
# 1. Load Test Dataset
# ============================================================

print("\n" + "=" * 60)
print("DeepFER - Model Evaluation")
print("=" * 60)

_, test_dataset = load_datasets(
    "../dataset/train",
    TEST_DIR
)

test_dataset = preprocess_test_dataset(test_dataset)


# ============================================================
# 2. Load Best Trained Model
# ============================================================

print("\nLoading best trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# 3. Generate Predictions
# ============================================================

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    true_classes = np.argmax(
        labels.numpy(),
        axis=1
    )

    y_true.extend(true_classes)
    y_pred.extend(predicted_classes)


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ============================================================
# 4. Accuracy
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n" + "=" * 60)
print("OVERALL ACCURACY")
print("=" * 60)

print(f"Accuracy: {accuracy:.4f}")
print(f"Accuracy: {accuracy * 100:.2f}%")


# ============================================================
# 5. Classification Report
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print(report)


# ============================================================
# 6. Confusion Matrix
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n             " + "  ".join(
    f"{name[:5]:>5}"
    for name in CLASS_NAMES
))

for i, row in enumerate(cm):

    print(
        f"{CLASS_NAMES[i][:5]:>10} "
        + "  ".join(
            f"{value:5d}"
            for value in row
        )
    )


# ============================================================
# 7. Per-Class Accuracy
# ============================================================

print("\n" + "=" * 60)
print("PER-CLASS ACCURACY")
print("=" * 60)

for i, emotion in enumerate(CLASS_NAMES):

    class_total = np.sum(y_true == i)
    class_correct = np.sum(
        (y_true == i) & (y_pred == i)
    )

    if class_total > 0:
        class_accuracy = (
            class_correct / class_total
        ) * 100
    else:
        class_accuracy = 0

    print(
        f"{emotion.capitalize():10s}: "
        f"{class_accuracy:.2f}%"
    )


# ============================================================
# 8. Evaluation Complete
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)
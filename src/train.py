import os
import tensorflow as tf

from preprocessing import (
    load_datasets,
    preprocess_training_dataset,
    preprocess_test_dataset
)

from emotion_detector import build_model, compile_model


# ============================================================
# DeepFER - Model Training
# ============================================================

TRAIN_DIR = "../dataset/train"
TEST_DIR = "../dataset/test"

MODEL_DIR = "../models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 1. Load Dataset
# ============================================================

print("\n" + "=" * 60)
print("DeepFER - Loading Dataset")
print("=" * 60)

train_dataset, test_dataset = load_datasets(
    TRAIN_DIR,
    TEST_DIR
)


# ============================================================
# 2. Create Validation Split
# ============================================================

print("\nCreating validation split...")

validation_batches = 0.15

total_batches = tf.data.experimental.cardinality(
    train_dataset
).numpy()

val_batches = max(
    1,
    int(total_batches * validation_batches)
)

validation_dataset = train_dataset.take(val_batches)
training_dataset = train_dataset.skip(val_batches)


print(f"Total batches      : {total_batches}")
print(f"Training batches   : {total_batches - val_batches}")
print(f"Validation batches : {val_batches}")


# ============================================================
# 3. Preprocess Datasets
# ============================================================

print("\nApplying preprocessing and augmentation...")

training_dataset = preprocess_training_dataset(
    training_dataset
)

validation_dataset = preprocess_test_dataset(
    validation_dataset
)

test_dataset = preprocess_test_dataset(
    test_dataset
)


# ============================================================
# 4. Build Model
# ============================================================

print("\n" + "=" * 60)
print("Building DeepFER Model")
print("=" * 60)

model = build_model()

model = compile_model(model)

model.summary()


# ============================================================
# 5. Training Callbacks
# ============================================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "deepfer_best.keras"
)


checkpoint = tf.keras.callbacks.ModelCheckpoint(
    checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)


reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-7,
    verbose=1
)


# ============================================================
# 6. Train Model
# ============================================================

print("\n" + "=" * 60)
print("Starting DeepFER Training")
print("=" * 60)

history = model.fit(
    training_dataset,
    validation_data=validation_dataset,
    epochs=15,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)


# ============================================================
# 7. Save Final Model
# ============================================================

final_model_path = os.path.join(
    MODEL_DIR,
    "deepfer_final.keras"
)

model.save(final_model_path)


# ============================================================
# 8. Evaluate on Test Dataset
# ============================================================

print("\n" + "=" * 60)
print("Evaluating DeepFER on Test Dataset")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)


print("\nTest Loss     :", test_loss)
print("Test Accuracy :", test_accuracy)


# ============================================================
# 9. Training Complete
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print("Best model  :", checkpoint_path)
print("Final model :", final_model_path)
print("=" * 60)
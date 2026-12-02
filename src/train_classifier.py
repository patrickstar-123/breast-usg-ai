import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight
from src.data_loader import load_busi_dataset, IMG_SIZE, CLASSES

def build_classifier():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    model = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(len(CLASSES), activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    os.makedirs("saved_models", exist_ok=True)
    X_train, X_val, _, _, y_train, y_val = load_busi_dataset()

    weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = dict(enumerate(weights))

    model = build_classifier()
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        "saved_models/busi_classifier.keras",
        save_best_only=True,
        monitor="val_accuracy",
        mode="max"
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=16,
        class_weight=class_weights,
        callbacks=[checkpoint]
    )
    print("Model klasifikasi tersimpan di saved_models/busi_classifier.keras")

if _name_ == "_main_":
    main()
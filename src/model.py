"""One temporal convolutional network for every modality."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers


def enable_gpu_memory_growth() -> None:
    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            return


def build_temporal_cnn(n_channels: int, n_classes: int = 6, seed: int = 42) -> Model:
    """Conv1D over time. Channel count is the only thing that changes between modalities."""
    tf.keras.utils.set_random_seed(seed)
    inputs = layers.Input(shape=(128, n_channels))
    x = layers.Conv1D(32, 7, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=False,
    )
    return model


def fit_temporal(
    model: Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weight: dict[int, float],
    epochs: int,
    batch_size: int,
    patience: int,
) -> Model:
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-5,
        ),
    ]
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=0,
    )
    return model


def predict(model: Model, X: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    proba = model.predict(X, batch_size=batch_size, verbose=0).astype(np.float32)
    return proba.argmax(axis=1).astype(np.int32), proba

"""Optional experiments (Section 10 of CNN_MNIST_Assignment.md).

Compares against the baseline 6-Conv2D / 4-MaxPool2D CNN:
1. Fewer filters: (16, 32, 64) instead of (32, 64, 128)
2. No Dropout: dropout_rate=0.0 instead of 0.5
3. SGD optimizer (lr=0.01) instead of Adam (lr=0.001)
4. Removing one MaxPooling2D layer (3 pooling layers instead of 4)
"""

import json
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist

OUTPUT_DIR = "outputs"
EPOCHS = 10
BATCH_SIZE = 64
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_preprocessed_mnist():
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = np.expand_dims(X_train.astype("float32") / 255.0, axis=-1)
    X_test = np.expand_dims(X_test.astype("float32") / 255.0, axis=-1)
    return (X_train, y_train), (X_test, y_test)


def build_variant(
    filters=(32, 64, 128),
    dropout_rate=0.5,
    include_fourth_pool=True,
    name="variant",
):
    f1, f2, f3 = filters
    layer_list = [
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(f1, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(f1, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(f2, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(f2, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(f3, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(f3, (3, 3), padding="same", activation="relu"),
    ]
    if include_fourth_pool:
        layer_list.append(layers.MaxPooling2D(pool_size=(2, 2)))
    layer_list.extend(
        [
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(dropout_rate),
            layers.Dense(10, activation="softmax"),
        ]
    )
    return keras.Sequential(layer_list, name=name)


def run_variant(X_train, y_train, X_test, y_test, name, model, optimizer):
    tf.keras.utils.set_random_seed(SEED)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=2,
    )
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"[{name}] params={model.count_params()}, test_acc={test_acc:.4f}, test_loss={test_loss:.4f}")
    return {
        "params": int(model.count_params()),
        "test_acc": float(test_acc),
        "test_loss": float(test_loss),
        "final_train_acc": float(history.history["accuracy"][-1]),
        "final_val_acc": float(history.history["val_accuracy"][-1]),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
        "history": {k: [float(x) for x in v] for k, v in history.history.items()},
    }


def main():
    (X_train, y_train), (X_test, y_test) = load_preprocessed_mnist()

    configs = [
        (
            "smaller_filters_16_32_64",
            build_variant(filters=(16, 32, 64), name="smaller_filters"),
            keras.optimizers.Adam(learning_rate=0.001),
        ),
        (
            "no_dropout",
            build_variant(dropout_rate=0.0, name="no_dropout"),
            keras.optimizers.Adam(learning_rate=0.001),
        ),
        (
            "sgd_lr0.01",
            build_variant(name="sgd_optimizer"),
            keras.optimizers.SGD(learning_rate=0.01),
        ),
        (
            "three_pooling_layers",
            build_variant(include_fourth_pool=False, name="three_pools"),
            keras.optimizers.Adam(learning_rate=0.001),
        ),
    ]

    results = {}
    for name, model, optimizer in configs:
        results[name] = run_variant(
            X_train, y_train, X_test, y_test, name, model, optimizer
        )

    out_path = os.path.join(OUTPUT_DIR, "optional_experiments.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved optional experiment results to", out_path)


if __name__ == "__main__":
    main()

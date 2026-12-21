from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


LAB_DIR = Path(__file__).resolve().parent
MODEL_PATH = LAB_DIR / "lab6_mnist.keras"
HISTORY_PATH = LAB_DIR / "lab6_history.csv"
SEED = 19
BATCH_SIZE = 128
EPOCHS = 5


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1), dtype="uint8"),
        layers.Rescaling(1 / 255),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(10, activation="softmax"),
    ], name="mnist_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def main():
    parser = ArgumentParser(description="Обучение свёрточной сети на MNIST.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Число эпох.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть не меньше 1")

    keras.utils.set_random_seed(SEED)
    (images, labels), _ = keras.datasets.mnist.load_data()
    indices = np.random.default_rng(SEED).permutation(len(images))
    train, val = indices[6000:], indices[:6000]

    model = build_model()
    model.summary()
    model.fit(
        images[train, ..., None], labels[train],
        validation_data=(images[val, ..., None], labels[val]),
        epochs=args.epochs,
        batch_size=BATCH_SIZE,
        verbose=2,
        callbacks=[
            keras.callbacks.CSVLogger(str(HISTORY_PATH)),
            keras.callbacks.ModelCheckpoint(
                MODEL_PATH, monitor="val_loss", mode="min", save_best_only=True
            ),
        ],
    )
    print(f"Модель: {MODEL_PATH.name} (лучшая эпоха по val_loss)")
    print(f"История обучения: {HISTORY_PATH.name}")


if __name__ == "__main__":
    main()

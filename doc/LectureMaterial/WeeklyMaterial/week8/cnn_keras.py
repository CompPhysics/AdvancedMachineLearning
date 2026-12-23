"""Week 8: the convolutional network in Keras with TensorFlow.

The same two networks as in cnn_pytorch.py.  Here a model is a list of
layers; compile() attaches the cost and the optimiser, and fit() is the
training loop.  Images are (N, 28, 28, 1): channels last.

Run:  python3 cnn_keras.py          (about five minutes on two cores)
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from mnist_data import load_mnist


def small_cnn(K1=8, K2=16):
    return keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(K1, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(K2, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(10)])                     # logits


def lecture_cnn(p_drop=0.5):
    return keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(1024, activation="relu"),
        layers.Dropout(p_drop),
        layers.Dense(10)])


def summary(model):
    """model.summary() prints the same table, in a wider format."""
    for layer in model.layers:
        shape = str(tuple(layer.output.shape[1:]))
        name = type(layer).__name__
        print(f"    {name:18s}{shape:16s}{layer.count_params():9d}")
    print(f"    {'total':34s}{model.count_params():9d}")


class Report(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        print(f"    epoch {epoch + 1}: cost {logs['loss']:.4f}   "
              f"{time.time() - self.t0:.0f} s   test accuracy "
              f"{logs['val_accuracy']:.4f}", flush=True)


def train(model, train_set, test_set, epochs, batch=32, gamma=1e-3):
    cost = keras.losses.SparseCategoricalCrossentropy(
        from_logits=True)                # the softmax is in the cost
    optimizer = keras.optimizers.Adam(learning_rate=gamma)
    model.compile(optimizer=optimizer, loss=cost,
                  metrics=["accuracy"])
    hist = model.fit(*train_set, epochs=epochs, batch_size=batch,
                     validation_data=test_set, verbose=0,
                     callbacks=[Report()])
    return hist.history


NETWORKS = {"small_cnn": (small_cnn, 3), "lecture_cnn": (lecture_cnn, 2)}


def load_data():
    """MNIST as arrays (N, 28, 28, 1), single precision."""
    (xtr, ytr), (xte, yte) = load_mnist(normalise="standard")
    return (xtr[..., None], ytr), (xte[..., None], yte)


def run(name, data, seed=0):
    """Build, show and train one of the two networks."""
    train_set, test_set = data
    make, epochs = NETWORKS[name]
    keras.utils.set_random_seed(seed)
    model = make()
    print(f"=== {name} ===")
    summary(model)
    h = train(model, train_set, test_set, epochs)
    errors = int(round((1 - h["val_accuracy"][-1]) * len(test_set[1])))
    print(f"    {errors} errors on the {len(test_set[1])} test images")
    return model, np.array([h["loss"], h["val_accuracy"]])


def main():
    print(f"Keras {keras.__version__} with {keras.backend.backend()}, "
          f"single precision")
    data, out = load_data(), {}
    for name in NETWORKS:
        print()
        model, out[name] = run(name, data)
    np.savez("cnn_keras.npz", **out)


if __name__ == "__main__":
    main()

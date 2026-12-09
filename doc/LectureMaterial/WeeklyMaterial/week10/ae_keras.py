"""Week 10: autoencoders in Keras with TensorFlow.

The same two networks as in ae_pytorch.py and ae_layers.py.  An
autoencoder is two models, an encoder and a decoder, and a third which
chains them; fit(x, x) is the training loop, with the input as its own
target.  Images are (N, 28, 28, 1): channels last.

  dense_ae   784 - 256 - p - 256 - 784
  conv_ae    two strided convolutions down, two Conv2DTranspose up

A denoising autoencoder is fit(x_noisy, x); here the noise is drawn
afresh for every batch by a GaussianNoise layer in front of the encoder,
which is active in training only.

Run:  python3 ae_keras.py          (about three minutes on two cores)
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import keras
from keras import layers

from mnist_data import load_mnist


def dense_ae(p=32, hidden=256):
    encoder = keras.Sequential([
        keras.Input(shape=(28, 28, 1)), layers.Flatten(),
        layers.Dense(hidden, activation="relu"), layers.Dense(p)])
    decoder = keras.Sequential([
        keras.Input(shape=(p,)), layers.Dense(hidden, activation="relu"),
        layers.Dense(784), layers.Reshape((28, 28, 1))])      # logits
    return encoder, decoder


def conv_ae(p=32, K1=8, K2=16):
    """padding='same' with a 4 x 4 kernel and stride 2 is
    the padding 1 of our own code and of PyTorch:
    28 -> 14 -> 7 and back."""
    step = dict(strides=2, padding="same", activation="relu")
    encoder = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(K1, 4, **step),             # 14 x 14
        layers.Conv2D(K2, 4, **step),             # 7 x 7
        layers.Flatten(), layers.Dense(p)])
    decoder = keras.Sequential([
        keras.Input(shape=(p,)),
        layers.Dense(7 * 7 * K2, activation="relu"),
        layers.Reshape((7, 7, K2)),
        layers.Conv2DTranspose(K1, 4, **step),
        layers.Conv2DTranspose(1, 4, strides=2,
                               padding="same")])
    return encoder, decoder                       # logits


def bce_per_image(x, logits):
    """Eq. (12.3) on the logits, summed over the pixels of an image."""
    b = keras.ops.binary_crossentropy(x, logits, from_logits=True)
    return keras.ops.sum(b, axis=(1, 2, 3))


def autoencoder(encoder, decoder, noise=0.0):
    """The chain; with noise > 0 the encoder sees a noisy
    input during training, and the target stays clean:
    Eq. (12.17)."""
    front = [layers.GaussianNoise(noise)] if noise > 0 else []
    inputs = keras.Input(shape=(28, 28, 1))
    return keras.Sequential([inputs, *front, encoder, decoder])


def train(model, x, epochs, batch=128, gamma=1e-3):
    adam = keras.optimizers.Adam(learning_rate=gamma)
    model.compile(optimizer=adam, loss=bce_per_image)
    model.fit(x, x, epochs=epochs, batch_size=batch, verbose=0)
    return model                       # the input is the target


def reconstruct(model, x):
    logits = model.predict(x, batch_size=1000, verbose=0)
    return 1.0 / (1.0 + np.exp(-logits))


def test_error(model, x, x_in=None):
    r = reconstruct(model, x if x_in is None else x_in)
    return float(np.sum((r - x) ** 2) / len(x))


def load_data():
    """MNIST as arrays (N, 28, 28, 1) in [0, 1], single precision."""
    (xtr, _), (xte, yte) = load_mnist(flat=False, normalise=False)
    return (xtr[..., None].astype("float32"),
            xte[..., None].astype("float32"), yte)


def part_1(data):
    xtr, xte, _ = data
    print("=== 1. Keras: the two networks of ae_layers.py, p = 32 ===")
    print("    model                     param.  ep.   error   /pixel"
          "   time")
    out = {}
    for name, make, epochs, batch in (
            ("dense 784-256-32-256-784", dense_ae, 8, 128),
            ("convolutional, 8 and 16", conv_ae, 3, 64)):
        keras.utils.set_random_seed(0)
        model, t0 = autoencoder(*make(32)), time.time()
        train(model, xtr, epochs, batch)
        e = test_error(model, xte)
        print(f"    {name:26s}{model.count_params():7d}{epochs:4d}{e:8.3f}"
              f"{e / 784:9.5f}{time.time() - t0:5.0f} s", flush=True)
        out[name.split()[0]] = model
    return out


def part_2(data):
    xtr, xte, _ = data
    sigma = 0.5
    print(f"=== 2. Keras: denoising, sigma = {sigma}, convolutional, "
          "p = 64 ===")
    noisy = xte + sigma * np.random.default_rng(3).normal(
        size=xte.shape).astype("float32")
    keras.utils.set_random_seed(0)
    model, t0 = autoencoder(*conv_ae(64), noise=sigma), time.time()
    train(model, xtr, 3, 64)
    print("  error per image against the clean test images")
    print(f"    the noisy images themselves   "
          f"{np.sum((noisy - xte) ** 2) / len(xte):9.2f}")
    print(f"    denoising autoencoder         "
          f"{test_error(model, xte, noisy):9.2f}   "
          f"({time.time() - t0:.0f} s)")
    print(f"    the same network, clean input "
          f"{test_error(model, xte):9.2f}")
    return model


def main():
    print(f"Keras {keras.__version__} with {keras.backend.backend()}, "
          "single precision")
    data = load_data()
    part_1(data)
    print()
    part_2(data)


if __name__ == "__main__":
    main()

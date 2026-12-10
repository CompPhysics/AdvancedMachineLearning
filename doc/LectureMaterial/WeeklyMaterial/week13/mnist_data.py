"""MNIST from a local file mnist.npz (60000 + 10000 images of 28 x 28
bytes), so that the programs run without a download.

The file is looked for in the environment variable MNIST_NPZ, next to
this module, in the folder of week 8, and in the programs of Chapters
10, 12 and 15 of the lecture notes.  If it is not found,
keras.datasets.mnist.load_data() is called, which downloads the same
arrays.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.join(HERE, "..", "..", "..", "BookPrograms")
PLACES = (os.environ.get("MNIST_NPZ", ""),
          os.path.join(HERE, "mnist.npz"),
          os.path.join(HERE, "..", "week8", "mnist.npz"),
          os.path.join(BOOK, "chapter10_convolutional_networks", "mnist.npz"),
          os.path.join(BOOK, "chapter12_autoencoders", "mnist.npz"),
          os.path.join(BOOK, "chapter15_boltzmann", "mnist.npz"))


def load_mnist(flat=False, normalise="unit"):
    """Returns (x_train, y_train), (x_test, y_test), x in float32.

    normalise: "unit" maps the bytes to [0, 1]; "standard" subtracts the
    mean 0.1307 and divides by the standard deviation 0.3081 of the
    training set; None leaves the bytes as they are.
    """
    found = [p for p in PLACES if p and os.path.exists(p)]
    if found:
        d = np.load(found[0])
    else:                      # no local file: let Keras download it
        from keras.datasets import mnist
        (a, b), (c, e) = mnist.load_data()
        d = {"x_train": a, "y_train": b, "x_test": c, "y_test": e}
    xtr = d["x_train"].astype("float32")
    xte = d["x_test"].astype("float32")
    if normalise is not None:
        xtr, xte = xtr / 255.0, xte / 255.0
    if normalise == "standard":
        xtr = (xtr - 0.1307) / 0.3081
        xte = (xte - 0.1307) / 0.3081
    if flat:
        xtr, xte = xtr.reshape(len(xtr), -1), xte.reshape(len(xte), -1)
    return ((xtr, d["y_train"].astype("int64")),
            (xte, d["y_test"].astype("int64")))

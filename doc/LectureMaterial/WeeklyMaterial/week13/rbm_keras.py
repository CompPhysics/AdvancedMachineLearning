"""Week 13: the restricted Boltzmann machine in Keras with TensorFlow.

Keras has no Boltzmann machine either.  We subclass keras.Model, hold
W, a and b as weights, and replace the training step: fit() then does
the shuffling, the minibatches and the epochs, and the optimiser the
update.  Inside train_step the Gibbs chain is run first, outside the
gradient tape, and tf.stop_gradient keeps the tape from following it.

1. MNIST with CD-1, CD-10 and persistent CD

Run:  python3 rbm_keras.py          (about two minutes on two cores)
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from rbm_own import binarised_mnist, pseudo_likelihood


class RBM(keras.Model):
    """Binary-binary restricted Boltzmann machine,
    Eq. (15.15)."""

    def __init__(self, M=784, N=128, k=1, persistent=False,
                 batch=64, seed=0, **kwargs):
        super().__init__(**kwargs)
        init = keras.initializers.RandomNormal(
            stddev=0.01, seed=seed)
        self.W = self.add_weight(shape=(M, N), initializer=init)
        self.a = self.add_weight(shape=(M,), initializer="zeros")
        self.b = self.add_weight(shape=(N,), initializer="zeros")
        self.k, self.persistent = k, persistent
        self.rng = tf.random.Generator.from_seed(seed + 1)
        rng = np.random.default_rng(seed)
        start = (rng.random((batch, M)) < 0.5).astype("float32")
        self.chain = self.add_weight(
            shape=(batch, M), trainable=False,
            initializer=keras.initializers.Constant(start))

    def free_energy(self, x):                # Eq. (15.18)
        z = x @ self.W + self.b
        return (-tf.linalg.matvec(x, self.a)
                - tf.reduce_sum(tf.math.softplus(z), axis=-1))

    def sample(self, p):
        u = self.rng.uniform(tf.shape(p), dtype=p.dtype)
        return tf.cast(u < p, p.dtype)

    def gibbs(self, x):                      # Eq. (15.19)
        h = self.sample(tf.sigmoid(x @ self.W + self.b))
        return self.sample(
            tf.sigmoid(h @ tf.transpose(self.W) + self.a))

    def train_step(self, x):
        if isinstance(x, (tuple, list)):
            x = x[0]
        v = self.chain if self.persistent else x
        for _ in range(self.k):              # outside the tape
            v = self.gibbs(v)
        if self.persistent:
            self.chain.assign(v)
        v = tf.stop_gradient(v)
        with tf.GradientTape() as tape:      # Eq. (15.23)
            loss = (tf.reduce_mean(self.free_energy(x))
                    - tf.reduce_mean(self.free_energy(v)))
        params = [self.W, self.a, self.b]
        grads = tape.gradient(loss, params)
        self.optimizer.apply_gradients(zip(grads, params))
        return {"surrogate": loss}


def log_pl(model, X):
    """Mean of log PL(x), Eq. (15.25) summed over all pixels, with
    the function of our own code."""
    W, a, b = (np.asarray(p).astype(float)
               for p in (model.W, model.a, model.b))
    return float(pseudo_likelihood(W, a, b, X).mean())


def load_data():
    (Xtr, _), (Xte, _) = binarised_mnist()
    return Xtr, Xte


def part_1(data, epochs=5):
    print("=== 1. MNIST with Keras: CD-1, CD-10 and persistent CD ===")
    Xtr, Xte = data
    Xtr = Xtr[:len(Xtr) // 64 * 64]         # whole minibatches only
    print("  M = 784, N = 128, minibatches of 64, SGD with gamma = 0.05"
          " and")
    print(f"  momentum 0.5, {epochs} epochs; log PL on 1000 test images")
    print("    signal   log PL per epoch"
          "                          s/epoch")
    out = {}
    for name, k, pers in (("CD-1", 1, False), ("CD-10", 10, False),
                          ("PCD-1", 1, True)):
        tf.random.set_seed(0)
        model = RBM(k=k, persistent=pers)
        model.compile(optimizer=keras.optimizers.SGD(
            learning_rate=0.05, momentum=0.5))
        hist, sec = [], 0.0
        for _ in range(epochs):
            t0 = time.time()
            model.fit(Xtr, batch_size=64, epochs=1, shuffle=True,
                      verbose=0)
            sec += (time.time() - t0) / epochs
            hist.append(log_pl(model, Xte[:1000]))
        print(f"    {name:6s} " + " ".join(f"{h:7.2f}" for h in hist)
              + f"   {sec:5.1f}")
        out[f"keras_pl_{name}"] = np.array(hist)
    return out


def main():
    t0 = time.time()
    arrays = part_1(load_data())
    print()
    np.savez("rbm_keras.npz", **arrays)
    print(f"total time {time.time() - t0:.0f} s")
    return arrays


if __name__ == "__main__":
    main()

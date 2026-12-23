"""Week 14: the variational autoencoder in Keras (TensorFlow).

The same model as in vae_own.py and vae_pytorch.py.  A Keras model
with its own train_step: the cost is not a function of a prediction
and a target, so we write the step ourselves, with a gradient tape.
The program trains d_h = 2 and d_h = 20 on MNIST and prints the two
terms of the bound after each epoch (about half a minute).
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from vae_own import binarised_mnist

EPOCHS, BATCH = 5, 128


class VAE(keras.Model):
    """Eqs. (16.1)-(16.3) with a Bernoulli decoder."""

    def __init__(self, dh, d=784, hidden=256, beta=1.0,
                 seed=0):
        super().__init__()
        self.dh, self.beta = dh, beta
        self.enc = keras.Sequential(
            [layers.Dense(hidden, activation="relu"),
             layers.Dense(2 * dh)])
        self.dec = keras.Sequential(
            [layers.Dense(hidden, activation="relu"),
             layers.Dense(d)])
        self.noise = tf.random.Generator.from_seed(seed)
        self.enc.build((None, d))
        self.dec.build((None, dh))

    def encode(self, x):
        out = self.enc(x)
        return out[:, :self.dh], out[:, self.dh:]

    def terms(self, x, eps=None):
        """log p(x | h) for one draw of h, and the divergence
        of Eq. (16.8) for every latent coordinate."""
        mu, logvar = self.encode(x)
        if eps is None:
            eps = self.noise.normal(tf.shape(mu), dtype=mu.dtype)
        h = mu + tf.exp(0.5 * logvar) * eps   # (16.9)
        rec = -tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
            labels=x, logits=self.dec(h)), axis=1)
        kl = 0.5 * (mu ** 2 + tf.exp(logvar) - logvar - 1.0)
        return rec, kl

    def train_step(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        with tf.GradientTape() as tape:
            rec, kl = self.terms(x)
            cost = tf.reduce_mean(
                self.beta * tf.reduce_sum(kl, axis=1) - rec)
        grads = tape.gradient(cost,
                              self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_variables))
        return {"cost": cost}


def evaluate(model, X, batch=2000):
    rec, kl = [], []
    for i in range(0, len(X), batch):
        r, k = model.terms(X[i:i + batch])
        rec.append(r.numpy())
        kl.append(k.numpy())
    rec, kl = np.concatenate(rec), np.concatenate(kl)
    return float(rec.mean()), float(kl.sum(1).mean()), kl.mean(0)


class Report(keras.callbacks.Callback):
    """The two terms on the test set after each epoch; the time
    spent here is not counted."""

    def __init__(self, X):
        super().__init__()
        self.X, self.hist, self.lost = X, [], 0.0

    def on_epoch_end(self, epoch, logs=None):
        t0 = time.time()
        self.hist.append(evaluate(self.model, self.X)[:2])
        self.lost += time.time() - t0


def main():
    (Xtr, _), (Xte, _) = binarised_mnist()
    print("=== 1. MNIST with Keras ===")
    print(f"  784 - 256 - 2 d_h, ReLU, Adam 0.001, batch {BATCH},"
          f" {EPOCHS} epochs;")
    print("  test set after each epoch, nats per image")
    out = {}
    for dh in (2, 20):
        tf.random.set_seed(0)
        np.random.seed(0)
        m = VAE(dh)
        m.compile(optimizer=keras.optimizers.Adam(1e-3))
        rep = Report(Xte)
        t0 = time.time()
        m.fit(Xtr, epochs=EPOCHS, batch_size=BATCH, shuffle=True,
              verbose=0, callbacks=[rep])
        sec = (time.time() - t0 - rep.lost) / EPOCHS
        rec, kl, klj = evaluate(m, Xte)
        print(f"    d_h = {dh}                                 "
              f"  {sec:4.1f} s/epoch")
        for name, j in (("reconstruction", 0), ("divergence", 1)):
            print(f"      {name:15s}"
                  + " ".join(f"{h[j]:8.2f}" for h in rep.hist))
        print("      ELBO           "
              + " ".join(f"{h[0] - h[1]:8.2f}" for h in rep.hist))
        print(f"      active coordinates (KL_j > 0.01):"
              f" {int((klj > 0.01).sum())} of {dh}")
        out[f"hist_{dh}"] = np.array(rep.hist)
    print()
    np.savez("vae_keras.npz", **out)


if __name__ == "__main__":
    main()

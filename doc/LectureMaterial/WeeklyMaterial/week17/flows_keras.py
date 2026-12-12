"""Week 17: the coupling flow in Keras.

The flow of flows_own.py and flows_pytorch.py as a Keras model with
its own training step (the cost is minus the mean of log p, there are
no targets), trained on the ring of eight Gaussians (about one
minute).
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
import keras
from keras import layers, ops

from diffusion_own import energy_distance, ring_mixture

LOG2PI = float(np.log(2 * np.pi))


class Coupling(layers.Layer):
    """One affine coupling layer; the mask is a constant."""

    def __init__(self, mask, hidden, s_max=2.0):
        super().__init__()
        self.d, self.s_max = len(mask), s_max
        self.mask = ops.convert_to_tensor(mask, dtype=keras.backend.floatx())
        self.net = keras.Sequential([
            layers.Dense(hidden, activation="tanh"),
            layers.Dense(hidden, activation="tanh"),
            layers.Dense(2 * self.d, kernel_initializer="zeros")])

    def scale_and_shift(self, a):
        out = self.net(a * self.mask)
        free = 1 - self.mask
        return (self.s_max * ops.tanh(out[:, :self.d]) * free,
                out[:, self.d:] * free)

    def call(self, x):
        s, t = self.scale_and_shift(x)
        return (x - t) * ops.exp(-s), -ops.sum(s, axis=1)

    def inverse(self, z):
        s, t = self.scale_and_shift(z)
        return z * ops.exp(s) + t


class Flow(keras.Model):
    def __init__(self, d, n_layers=8, hidden=64):
        super().__init__()
        self.d = d
        self.couplings = [Coupling(((np.arange(d) + k) % 2), hidden)
                          for k in range(n_layers)]
        self.tracker = keras.metrics.Mean(name="cost")

    def call(self, x):
        logdet = 0.0
        for c in self.couplings:
            x, ld = c(x)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, z):
        for c in reversed(self.couplings):
            z = c.inverse(z)
        return z

    def log_prob(self, x):
        z, logdet = self(x)
        return (-0.5 * ops.sum(z ** 2, axis=1) - 0.5 * self.d * LOG2PI
                + logdet)

    @property
    def metrics(self):
        return [self.tracker]

    def train_step(self, x):
        with tf.GradientTape() as tape:
            cost = -ops.mean(self.log_prob(x))
        grads = tape.gradient(cost, self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_variables))
        self.tracker.update_state(cost)
        return {"cost": self.tracker.result()}


def main():
    mix = ring_mixture()
    test = mix.sample(4000, np.random.default_rng(4))
    A = mix.sample(2000, np.random.default_rng(10))
    X = mix.sample(256 * 400, np.random.default_rng(1)).astype("float32")
    keras.utils.set_random_seed(0)
    flow = Flow(2)
    plan = keras.optimizers.schedules.CosineDecay(2e-3, 4000)
    flow.compile(optimizer=keras.optimizers.Adam(plan))
    hist = flow.fit(X, epochs=10, batch_size=256, shuffle=True, verbose=0)
    lp = ops.convert_to_numpy(flow.log_prob(test.astype("float32")))
    z = np.random.default_rng(5).standard_normal((2000, 2))
    xs = ops.convert_to_numpy(flow.inverse(z.astype("float32"))).astype(float)
    k = np.argmin(((xs[:, None] - mix.m[None]) ** 2).sum(2), 1)
    near = np.mean(np.sqrt(((xs - mix.m[k]) ** 2).sum(1)) < 3 * mix.s)
    print("=== 1. the coupling flow in Keras ===")
    print("  the ring, 8 layers of 64 units, 4000 updates of 256 points")
    print(f"    cost, first and last epoch          "
          f" {hist.history['cost'][0]:.4f}  {hist.history['cost'][-1]:.4f}")
    print(f"    mean log p of 4000 test points      "
          f" {lp.mean():.4f}  (data density: {mix.logp(test).mean():.4f})")
    print(f"    KL(data || model)                   "
          f" {np.mean(mix.logp(test) - lp):.4f}")
    print(f"    energy distance of 2000 samples     "
          f" {energy_distance(xs, A):.5f}")
    print(f"    within 3 sigma of a centre          "
          f" {near:.3f}")
    print()


if __name__ == "__main__":
    main()

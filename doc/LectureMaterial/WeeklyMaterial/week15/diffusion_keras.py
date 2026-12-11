"""Week 15: the diffusion model in Keras (TensorFlow).

The same network and objective as in diffusion_own.py and
diffusion_pytorch.py, as a Keras model with its own train_step: a
step draws the noise level and the noise, so the only data are the
points x_0.  The program trains on the ring of eight Gaussians and
samples (about one minute).
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
import keras
from keras import layers, ops

from diffusion_own import (energy_distance, error_by_level,
                           linear_schedule, ring_mixture)


class EpsNet(keras.Model):
    """eps_theta(x_t, t): a dense network on x_t and features of t."""

    def __init__(self, d, sch, hidden=128, depth=3, n_freq=6,
                 seed=0):
        super().__init__()
        self.d, self.T, self.n_freq = d, sch.T, n_freq
        self.abar = ops.convert_to_tensor(sch.abar, self.dtype)
        self.net = keras.Sequential(
            [layers.Dense(hidden, activation="tanh")
             for _ in range(depth)] + [layers.Dense(d)])
        self.net.build((None, d + 2 * n_freq))
        self.noise = keras.random.SeedGenerator(seed)
        self.mean_cost = keras.metrics.Mean(name="cost")

    @property
    def metrics(self):
        return [self.mean_cost]        # reset at every epoch

    def call(self, xt, i):
        s = (ops.cast(i, xt.dtype)[:, None] + 1) / self.T
        freq = 2.0 ** ops.arange(self.n_freq, dtype=xt.dtype)
        ang = 0.5 * np.pi * s * freq
        return self.net(ops.concatenate(
            [xt, ops.sin(ang), ops.cos(ang)], axis=1))

    def cost(self, x0, i, eps):
        """Eq. (17.9) for one batch."""
        a = ops.take(self.abar, i)[:, None]
        xt = ops.sqrt(a) * x0 + ops.sqrt(1 - a) * eps
        return ops.mean(ops.sum((self(xt, i) - eps) ** 2, axis=1))

    def train_step(self, x0):
        n = ops.shape(x0)[0]
        i = keras.random.randint((n,), 0, self.T, seed=self.noise)
        eps = keras.random.normal(ops.shape(x0), seed=self.noise)
        with tf.GradientTape() as tape:
            c = self.cost(x0, i, eps)
        grads = tape.gradient(c, self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_variables))
        self.mean_cost.update_state(c)
        return {"cost": self.mean_cost.result()}


def sample(model, n, sch, rng):
    """Ancestral sampling, Eq. (17.13), with NumPy noise."""
    x = rng.standard_normal((n, model.d)).astype("float32")
    for i in reversed(range(sch.T)):
        e = ops.convert_to_numpy(model(x, np.full(n, i)))
        x = (x - sch.beta[i] / np.sqrt(1 - sch.abar[i]) * e)
        x = x / np.sqrt(sch.alpha[i])
        if i > 0:
            x = x + (np.sqrt(sch.beta_tilde[i])
                     * rng.standard_normal(x.shape))
        x = x.astype("float32")
    return x.astype(float)


def main():
    mix, sch = ring_mixture(), linear_schedule(200)
    A = mix.sample(2000, np.random.default_rng(10))
    X = mix.sample(256 * 800, np.random.default_rng(1))
    print("=== 1. the ring with Keras ===")
    print("  128 hidden units, 30 epochs of 800 batches of 256 (24000"
          " updates),")
    print("  Adam with the learning rate on half a cosine from 0.002"
          " to zero")
    keras.utils.set_random_seed(0)
    model = EpsNet(2, sch)
    plan = keras.optimizers.schedules.CosineDecay(2e-3, 24000)
    model.compile(optimizer=keras.optimizers.Adam(plan))
    t0 = time.time()
    h = model.fit(X.astype("float32"), epochs=30, batch_size=256,
                  shuffle=True, verbose=0)
    sec = time.time() - t0
    cost = h.history["cost"]
    err = error_by_level(
        lambda x, i: ops.convert_to_numpy(
            model(x.astype("float32"), np.full(len(x), i))),
        mix, sch, np.random.default_rng(2), n=5000)
    x = sample(model, 2000, sch, np.random.default_rng(1))
    k = np.argmin(((x[:, None] - mix.m[None]) ** 2).sum(2), 1)
    near = np.mean(np.sqrt(((x - mix.m[k]) ** 2).sum(1)) < 0.3)
    print(f"  cost, mean of the last epoch {cost[-1]:.4f}; squared distance"
          f" to the minimiser {np.mean(err ** 2):.4f}")
    print(f"  energy distance to the data {energy_distance(x, A):.5f};"
          f" within 3 sigma of a centre {near:.3f}")
    print(f"  {sec:.0f} s")
    print()
    np.savez("diffusion_keras.npz", ring_keras=x, ring_err_keras=err)


if __name__ == "__main__":
    main()

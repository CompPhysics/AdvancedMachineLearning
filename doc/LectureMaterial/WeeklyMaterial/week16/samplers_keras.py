"""Week 16: DDIM with the Keras model of week 15.

The network of diffusion_keras.py is trained on the ring of eight
Gaussians and sampled with the deterministic step of Eq. (17.14) on a
subsequence of the noise levels (about one minute).
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import keras
from keras import ops

from diffusion_own import energy_distance, linear_schedule, ring_mixture
from diffusion_keras import EpsNet


def ddim(model, n, sch, steps, rng):
    """Eq. (17.14) with sigma_t = 0 on `steps` of the T levels."""
    levels = np.linspace(sch.T - 1, 0, steps).round().astype(int)
    abar = np.append(sch.abar[levels], 1.0)
    x = rng.standard_normal((n, model.d)).astype("float32")
    for k, i in enumerate(levels):
        a, a_next = abar[k], abar[k + 1]
        e = ops.convert_to_numpy(model(x, np.full(n, i)))
        x0 = (x - np.sqrt(1 - a) * e) / np.sqrt(a)
        x = np.sqrt(a_next) * x0 + np.sqrt(1 - a_next) * e
        x = x.astype("float32")
    return x.astype(float)


def main():
    mix, sch = ring_mixture(), linear_schedule(200)
    A = mix.sample(2000, np.random.default_rng(10))
    X = mix.sample(256 * 800, np.random.default_rng(1))
    keras.utils.set_random_seed(0)
    model = EpsNet(2, sch)
    plan = keras.optimizers.schedules.CosineDecay(2e-3, 24000)
    model.compile(optimizer=keras.optimizers.Adam(plan))
    model.fit(X.astype("float32"), epochs=30, batch_size=256,
              shuffle=True, verbose=0)
    print("=== 1. DDIM with Keras ===")
    print("  the ring, network of week 15 (128 units, 24000 updates),"
          " 2000 samples")
    print("    steps   energy distance   within 3 sigma of a centre")
    for steps in (5, 10, 20, 50, 200):
        x = ddim(model, 2000, sch, steps, np.random.default_rng(1))
        k = np.argmin(((x[:, None] - mix.m[None]) ** 2).sum(2), 1)
        near = np.mean(np.sqrt(((x - mix.m[k]) ** 2).sum(1)) < 0.3)
        print(f"    {steps:5d}   {energy_distance(x, A):15.5f}"
              f"   {near:12.3f}")
    print()


if __name__ == "__main__":
    main()

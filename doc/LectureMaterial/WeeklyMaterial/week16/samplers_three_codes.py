"""Week 16: a deterministic sampler gives the same samples in the
three codes.

DDIM with sigma_t = 0 is a function of the starting noise.  With the
weights of our own network copied into the PyTorch and the Keras
model (double precision) and the same x_T, the samples of the three
codes must agree to rounding.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
import keras

keras.backend.set_floatx("float64")

import diffusion_own as own
import diffusion_pytorch
import diffusion_keras


def ddim_from(x, eps_fn, sch, steps):
    """Eq. (17.14) with sigma_t = 0 from the given x_T."""
    levels = np.linspace(sch.T - 1, 0, steps).round().astype(int)
    for k, i in enumerate(levels):
        a = sch.abar[i]
        a_next = sch.abar[levels[k + 1]] if k + 1 < steps else 1.0
        e = eps_fn(x, i)
        x0 = (x - np.sqrt(1 - a) * e) / np.sqrt(a)
        x = np.sqrt(a_next) * x0 + np.sqrt(1 - a_next) * e
    return x


def main():
    mix, sch = own.ring_mixture(), own.linear_schedule(200)
    net = own.EpsNet(2, hidden=64, seed=0)
    net.fit(mix.sample, sch, np.random.default_rng(1), iters=4000)
    dense = [la for la in net.layers if la.params]

    pt = diffusion_pytorch.EpsNet(2, 64).double()
    linear = [m for m in pt.modules()
              if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for la, m in zip(dense, linear):
            m.weight.copy_(torch.tensor(la.params["W"].T))
            m.bias.copy_(torch.tensor(la.params["b"]))
    ke = diffusion_keras.EpsNet(2, sch, hidden=64)
    for la, m in zip(dense, ke.net.layers):
        m.set_weights([la.params["W"], la.params["b"]])

    def eps_torch(x, i):
        with torch.no_grad():
            return pt(torch.tensor(x), torch.full((len(x),), int(i)),
                      sch.T).numpy()

    def eps_keras(x, i):
        return keras.ops.convert_to_numpy(ke(x, np.full(len(x), i)))

    xT = np.random.default_rng(0).standard_normal((2000, 2))
    A = mix.sample(2000, np.random.default_rng(10))
    print("=== DDIM from the same x_T with the same weights ===")
    print("  the ring, our own network (64 units, 4000 updates), 2000"
          " samples,")
    print("  double precision; largest difference between the samples")
    print("    steps   own - PyTorch   own - Keras   energy distance"
          " (own)")
    for steps in (10, 50):
        xo = ddim_from(xT, net.eps_fn(sch), sch, steps)
        xp = ddim_from(xT, eps_torch, sch, steps)
        xk = ddim_from(xT, eps_keras, sch, steps)
        print(f"    {steps:5d}   {np.abs(xo - xp).max():13.1e}"
              f"   {np.abs(xo - xk).max():11.1e}"
              f"   {own.energy_distance(xo, A):15.5f}")
    print()


if __name__ == "__main__":
    main()

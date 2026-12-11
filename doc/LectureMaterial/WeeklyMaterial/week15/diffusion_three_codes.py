"""Week 15: the three codes compute the same function.

The weights of our own network are copied into the PyTorch and the
Keras model, all in double precision, and the three codes get the
same data points, the same noise levels and the same noise.  The cost
of Eq. (17.9) and its gradients must then agree to rounding.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
import tensorflow as tf
import keras

keras.backend.set_floatx("float64")

import diffusion_own as own
import diffusion_pytorch
import diffusion_keras


def main():
    mix, sch = own.ring_mixture(), own.linear_schedule(200)
    rng = np.random.default_rng(0)
    n, hidden = 64, 32
    x0 = mix.sample(n, rng)
    i = rng.integers(0, sch.T, n)
    eps = rng.standard_normal(x0.shape)

    # ---- our own code
    net = own.EpsNet(2, hidden=hidden, seed=0)
    c_own = net.cost_and_gradients(x0, i, eps, sch)
    dense = [la for la in net.layers if la.params]
    g_own = [la.grads[k].copy() for la in dense for k in ("W", "b")]

    # ---- PyTorch: the weight of nn.Linear is the transpose of ours
    pt = diffusion_pytorch.EpsNet(2, hidden).double()
    linear = [m for m in pt.modules()
              if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for la, m in zip(dense, linear):
            m.weight.copy_(torch.tensor(la.params["W"].T))
            m.bias.copy_(torch.tensor(la.params["b"]))
    c_pt = diffusion_pytorch.cost(pt, torch.tensor(x0), torch.tensor(i),
                                  torch.tensor(eps),
                                  torch.tensor(sch.abar))
    c_pt.backward()
    g_pt = [g for m in linear
            for g in (m.weight.grad.numpy().T, m.bias.grad.numpy())]

    # ---- Keras
    ke = diffusion_keras.EpsNet(2, sch, hidden=hidden)
    for la, m in zip(dense, ke.net.layers):
        m.set_weights([la.params["W"], la.params["b"]])
    with tf.GradientTape() as tape:
        c_ke = ke.cost(tf.constant(x0), tf.constant(i),
                       tf.constant(eps))
    variables = [v for m in ke.net.layers
                 for v in m.trainable_variables]
    g_ke = [g.numpy() for g in tape.gradient(c_ke, variables)]

    print("=== the three codes with the same weights, levels and"
          " noise ===")
    print(f"  {n} points of the ring, 3 hidden layers of {hidden}"
          " units, double precision")
    print("                      cost of Eq. (17.9)")
    for name, c in (("our own code", c_own), ("PyTorch", c_pt.item()),
                    ("Keras", float(c_ke))):
        print(f"    {name:14s} {c:20.15f}")
    print("  largest difference of the gradients to our own code:")
    print("    layer        PyTorch      Keras")
    for j in range(len(dense)):
        for k, name in ((0, "W"), (1, "b")):
            a, b, c = g_own[2 * j + k], g_pt[2 * j + k], g_ke[2 * j + k]
            print(f"    {name}{j + 1}        {np.abs(a - b).max():9.1e}"
                  f"  {np.abs(a - c).max():9.1e}")
    scale = max(np.abs(g).max() for g in g_own)
    print(f"  largest gradient component: {scale:.3f}")
    print()


if __name__ == "__main__":
    main()

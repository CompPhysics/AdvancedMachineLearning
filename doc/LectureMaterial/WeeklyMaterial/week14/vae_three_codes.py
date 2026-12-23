"""Week 14: the three codes compute the same function.

The weights of our own network are copied into the PyTorch and the
Keras model, all three in double precision, and the three codes get
the same batch and the same noise eps.  The two terms of the bound and
the gradients must then agree to rounding: backpropagation through the
sampling step by hand, Eq. (16.10), against two implementations of
automatic differentiation.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
import tensorflow as tf
from tensorflow import keras

keras.backend.set_floatx("float64")

from vae_own import VAE, binarised_mnist
import vae_pytorch
import vae_keras


def main():
    (Xtr, _), _ = binarised_mnist()
    d, dh, hidden, n = 784, 8, 64, 32
    X = Xtr[:n].astype(float)
    eps = np.random.default_rng(0).standard_normal((n, dh))
    own = VAE(d, dh, hidden=hidden, seed=0)
    dense = [la for la in own.layers if la.params]

    # ---- our own code
    cost = own.cost_and_gradients(X, eps)
    rec, kl = own.elbo_terms(X, eps)
    g_own = [la.grads[k].copy() for la in dense for k in ("W", "b")]

    # ---- PyTorch: the weight of nn.Linear is the transpose of ours
    pt = vae_pytorch.VAE(dh, d, hidden).double()
    linear = [m for m in pt.modules()
              if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for la, m in zip(dense, linear):
            m.weight.copy_(torch.tensor(la.params["W"].T))
            m.bias.copy_(torch.tensor(la.params["b"]))
    r, k = pt(torch.tensor(X), torch.tensor(eps))
    c_pt = (k.sum(1) - r).mean()
    c_pt.backward()
    g_pt = [g for m in linear
            for g in (m.weight.grad.numpy().T, m.bias.grad.numpy())]

    # ---- Keras
    ke = vae_keras.VAE(dh, d, hidden)
    kdense = ke.enc.layers + ke.dec.layers
    for la, m in zip(dense, kdense):
        m.set_weights([la.params["W"], la.params["b"]])
    with tf.GradientTape() as tape:
        r2, k2 = ke.terms(tf.constant(X), tf.constant(eps))
        c_ke = tf.reduce_mean(tf.reduce_sum(k2, 1) - r2)
    variables = [v for m in kdense for v in m.trainable_variables]
    g_ke = [g.numpy() for g in tape.gradient(c_ke, variables)]

    print("=== the three codes with the same weights and the same"
          " eps ===")
    print(f"  {n} images, d_h = {dh}, {hidden} hidden units, double"
          " precision")
    print("                      reconstruction        divergence"
          "              cost")
    rows = (("our own code", rec.mean(), kl.mean(), cost),
            ("PyTorch", r.mean().item(), k.sum(1).mean().item(),
             c_pt.item()),
            ("Keras", float(tf.reduce_mean(r2)),
             float(tf.reduce_mean(tf.reduce_sum(k2, 1))),
             float(c_ke)))
    for name, a, b, c in rows:
        print(f"    {name:14s} {a:18.12f} {b:17.12f} {c:17.12f}")
    print("  largest difference of the gradients to our own code:")
    print("    layer                  PyTorch      Keras")
    names = ("encoder W1", "encoder b1", "encoder W2", "encoder b2",
             "decoder W1", "decoder b1", "decoder W2", "decoder b2")
    for name, a, b, c in zip(names, g_own, g_pt, g_ke):
        print(f"    {name:18s}   {np.abs(a - b).max():9.1e}"
              f"  {np.abs(a - c).max():9.1e}")
    for value in (float(c_ke), c_pt.item()):
        np.testing.assert_allclose(value, cost, atol=1e-11, rtol=0)
    for a, b, c in zip(g_own, g_pt, g_ke):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)
        np.testing.assert_allclose(a, c, atol=1e-11, rtol=0)
    scale = max(np.abs(g).max() for g in g_own)
    print(f"  largest gradient component: {scale:.3f}")
    print()


if __name__ == "__main__":
    main()

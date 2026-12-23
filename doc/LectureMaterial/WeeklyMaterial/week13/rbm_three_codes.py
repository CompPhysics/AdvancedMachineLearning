"""Week 13: one machine, four codes.

The same weights are given to our own class (rbm_own.py), to the
PyTorch module (rbm_pytorch.py), to the Keras model (rbm_keras.py) and
to scikit-learn's BernoulliRBM.  Compared, in double precision:

1. the free energy, Eq. (15.18), and p(h | x), Eq. (15.17)
2. one step of contrastive divergence with the same Gibbs samples:
   Eq. (15.20) by hand against the gradients which PyTorch and
   TensorFlow obtain from the surrogate

scikit-learn stores the weights as (N, M), the transpose of ours.

Run:  python3 rbm_three_codes.py          (seconds)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import tensorflow as tf
from tensorflow import keras
from sklearn.neural_network import BernoulliRBM

import rbm_own
import rbm_pytorch
import rbm_keras


def machines(M=9, N=5, seed=1, scale=0.4):
    """The four machines with the same weights (and nonzero biases)."""
    rng = np.random.default_rng(seed)
    own = rbm_own.RBM(M, N, seed=seed, scale=scale)
    own.a[:] = rng.normal(0, 0.3, M)
    own.b[:] = rng.normal(0, 0.3, N)
    torch.set_default_dtype(torch.float64)
    pt = rbm_pytorch.RBM(M, N)
    with torch.no_grad():
        for p, q in zip((pt.W, pt.a, pt.b), own.parameters()):
            p.copy_(torch.tensor(q))
    keras.backend.set_floatx("float64")
    kr = rbm_keras.RBM(M, N)
    for p, q in zip((kr.W, kr.a, kr.b), own.parameters()):
        p.assign(q)
    sk = BernoulliRBM(n_components=N)
    sk.components_ = own.W.T.copy()         # (N, M)
    sk.intercept_hidden_ = own.b.copy()
    sk.intercept_visible_ = own.a.copy()
    return own, pt, kr, sk


def part_1():
    print("=== 1. Free energy and conditionals, identical weights ===")
    own, pt, kr, sk = machines()
    X = (np.random.default_rng(0).random((32, own.M)) < 0.5) * 1.0
    F = own.free_energy(X)
    ph = own.p_h(X)
    print(f"  M = {own.M}, N = {own.N}, 32 random configurations,"
          f" double precision")
    print("                  F(x), Eq. (15.18)   p(h | x), Eq. (15.17)")
    with torch.no_grad():
        dF = np.abs(pt.free_energy(torch.tensor(X)).numpy() - F).max()
        dp = np.abs(pt.p_h(torch.tensor(X)).numpy() - ph).max()
    assert max(dF, dp) < 1e-12
    print(f"    PyTorch          {dF:.1e}             {dp:.1e}")
    dF = np.abs(kr.free_energy(tf.constant(X)).numpy() - F).max()
    dp = np.abs(tf.sigmoid(tf.constant(X) @ kr.W + kr.b).numpy()
                - ph).max()
    assert max(dF, dp) < 1e-12
    print(f"    Keras            {dF:.1e}             {dp:.1e}")
    dF = np.abs(sk._free_energy(X) - F).max()
    dp = np.abs(sk.transform(X) - ph).max()
    assert max(dF, dp) < 1e-12
    print(f"    scikit-learn     {dF:.1e}             {dp:.1e}")
    print(f"  log Z by enumeration: {own.log_Z():.12f};"
          f" mean log-likelihood:"
          f"\n  {own.log_likelihood(X):.12f}")
    return {}


def part_2():
    print("=== 2. One CD-1 step with the same Gibbs samples ===")
    own, pt, kr, sk = machines()
    X = (np.random.default_rng(0).random((32, own.M)) < 0.5) * 1.0
    V = own.gibbs(X, np.random.default_rng(7))      # shared by all
    pos, neg = own.statistics(X), own.statistics(V)
    hand = [n - p for p, n in zip(pos, neg)]        # minus Eq. (15.20)
    pt.zero_grad()
    pt.cd_loss(torch.tensor(X), torch.tensor(V)).backward()
    g_pt = [p.grad.numpy() for p in (pt.W, pt.a, pt.b)]
    x, v = tf.constant(X), tf.constant(V)
    with tf.GradientTape() as tape:
        loss = (tf.reduce_mean(kr.free_energy(x))
                - tf.reduce_mean(kr.free_energy(v)))
    g_kr = [g.numpy() for g in tape.gradient(loss, [kr.W, kr.a, kr.b])]
    print("  largest difference from Eq. (15.20) written by hand:")
    print("    parameter    PyTorch     Keras       size")
    for name, h, a, b in zip("Wab", hand, g_pt, g_kr):
        np.testing.assert_allclose(a, h, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(b, h, atol=1e-12, rtol=1e-12)
        print(f"       {name}         {np.abs(a - h).max():.1e}"
              f"     {np.abs(b - h).max():.1e}"
              f"     {np.abs(h).max():.2f}")
    return {}


def main():
    part_1()
    print()
    part_2()
    torch.set_default_dtype(torch.float32)
    keras.backend.set_floatx("float32")


if __name__ == "__main__":
    main()

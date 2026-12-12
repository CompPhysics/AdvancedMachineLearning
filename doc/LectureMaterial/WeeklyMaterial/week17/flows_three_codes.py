"""Week 17: one flow, three codes.

The weights of our own flow (random, so that every layer does
something) are copied into the PyTorch and the Keras model, in double
precision.  The three codes must then give the same log p(x), the
same samples from the same z, and the same gradient of the cost.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
import tensorflow as tf
import keras

keras.backend.set_floatx("float64")

import flows_own
import flows_pytorch
import flows_keras


def main():
    d, n_layers, hidden = 2, 4, 16
    own = flows_own.Flow(d, n_layers, hidden, seed=3, identity=False)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, d))
    z = rng.standard_normal((64, d))

    pt = flows_pytorch.Flow(d, n_layers, hidden).double()
    ke = flows_keras.Flow(d, n_layers, hidden)
    ke.log_prob(x)                                   # builds the layers
    for c_own, c_pt, c_ke in zip(own.couplings, pt.couplings, ke.couplings):
        dense = [la for la in c_own.layers if la.params]
        linear = [m for m in c_pt.net if isinstance(m, torch.nn.Linear)]
        with torch.no_grad():
            for la, m in zip(dense, linear):
                m.weight.copy_(torch.tensor(la.params["W"].T))
                m.bias.copy_(torch.tensor(la.params["b"]))
        for la, m in zip(dense, c_ke.net.layers):
            m.set_weights([la.params["W"], la.params["b"]])

    lp_own = own.log_prob(x)
    cost_own = own.cost_and_gradients(x)
    xt = torch.tensor(x)
    lp_pt = pt.log_prob(xt)
    cost_pt = -lp_pt.mean()
    cost_pt.backward()
    with tf.GradientTape() as tape:
        lp_ke = ke.log_prob(x)
        cost_ke = -keras.ops.mean(lp_ke)
    grads_ke = tape.gradient(cost_ke, ke.trainable_variables)

    print("=== the three codes with the same weights ===")
    print(f"  d = {d}, {n_layers} layers of {hidden} units, 64 points,"
          " double precision")
    print(f"    cost   own {cost_own:.12f}   PyTorch"
          f" {cost_pt.item():.12f}   Keras {float(cost_ke):.12f}")
    print("    largest difference of log p(x):      own - PyTorch"
          f" {np.abs(lp_own - lp_pt.detach().numpy()).max():.1e}"
          f"   own - Keras {np.abs(lp_own - np.array(lp_ke)).max():.1e}")
    with torch.no_grad():
        s_pt = pt.inverse(torch.tensor(z)).numpy()
    s_ke = np.array(ke.inverse(z))
    s_own = own.inverse(z)
    print("    largest difference of the samples:   own - PyTorch"
          f" {np.abs(s_own - s_pt).max():.1e}"
          f"   own - Keras {np.abs(s_own - s_ke).max():.1e}")
    worst_pt = worst_ke = 0.0
    gk = iter(grads_ke)
    for c_own, c_pt in zip(own.couplings, pt.couplings):
        dense = [la for la in c_own.layers if la.params]
        linear = [m for m in c_pt.net if isinstance(m, torch.nn.Linear)]
        for la, m in zip(dense, linear):
            worst_pt = max(worst_pt,
                           np.abs(la.grads["W"].T - m.weight.grad.numpy()).max(),
                           np.abs(la.grads["b"] - m.bias.grad.numpy()).max())
            worst_ke = max(worst_ke,
                           np.abs(la.grads["W"] - np.array(next(gk))).max(),
                           np.abs(la.grads["b"] - np.array(next(gk))).max())
    print("    largest difference of the gradients: own - PyTorch"
          f" {worst_pt:.1e}   own - Keras {worst_ke:.1e}")
    print()


if __name__ == "__main__":
    main()

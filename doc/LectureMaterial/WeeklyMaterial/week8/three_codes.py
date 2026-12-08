"""Week 8: one network, three codes, the same numbers?

The network of cnn_layers.py is built once.  Its weights are copied into
the same architecture in PyTorch and in Keras/TensorFlow, and we compare

  1. the layouts in which the three codes store the same numbers,
  2. the logits and the gradient of the cost for every array,
  3. training: the cost along 200 steps with identical mini-batches,
     for plain gradient descent and for Adam,
  4. the time per step.

Everything is in double precision, so that differences are rounding
errors or real differences, and nothing in between.

Run:  python3 three_codes.py      (about three minutes)
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn as nn
import keras
from keras import layers

from cnn_layers import lecture_network, softmax_cross_entropy, SGD, Adam
from mnist_data import load_mnist

torch.set_default_dtype(torch.float64)
keras.backend.set_floatx("float64")
K1, K2 = 8, 16


# ------------------------------------------------------- the three models
def torch_model():
    return nn.Sequential(
        nn.Conv2d(1, K1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(K1, K2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(K2 * 7 * 7, 10))


def keras_model():
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(K1, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(K2, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(), layers.Dense(10)])


# ------------------------------------- the same numbers in three layouts
def ours_to_torch(ours, net):
    """Conv: (K, C, F, F) in both.  Dense: ours (n_in, n_out), torch
    (n_out, n_in); the flattening order (C, H, W) is the same."""
    conv1, conv2, dense = (ours.layers[i] for i in (0, 3, 7))
    with torch.no_grad():
        for mine, theirs in ((conv1, net[0]), (conv2, net[3])):
            theirs.weight.copy_(torch.tensor(mine.params["W"]))
            theirs.bias.copy_(torch.tensor(mine.params["b"]))
        net[7].weight.copy_(torch.tensor(dense.params["W"].T))
        net[7].bias.copy_(torch.tensor(dense.params["b"]))


def keras_arrays(ours):
    """Conv: ours (K, C, F, F), Keras (F, F, C, K).  Dense: Keras
    flattens (H, W, C), we flatten (C, H, W): permute the rows."""
    conv1, conv2, dense = (ours.layers[i] for i in (0, 3, 7))
    Wd = dense.params["W"].reshape(K2, 7, 7, 10).transpose(1, 2, 0, 3)
    return [conv1.params["W"].transpose(2, 3, 1, 0), conv1.params["b"],
            conv2.params["W"].transpose(2, 3, 1, 0), conv2.params["b"],
            Wd.reshape(K2 * 49, 10), dense.params["b"]]


def keras_to_ours_layout(arrs):
    """The inverse of keras_arrays, for gradients."""
    W1, b1, W2, b2, Wd, bd = [np.asarray(a) for a in arrs]
    Wd = Wd.reshape(7, 7, K2, 10).transpose(2, 0, 1, 3).reshape(K2 * 49, 10)
    return [W1.transpose(3, 2, 0, 1), b1, W2.transpose(3, 2, 0, 1), b2,
            Wd, bd]


def our_arrays(ours, what="params"):
    out = []
    for i in (0, 3, 7):
        d = getattr(ours.layers[i], what)
        out += [d["W"], d["b"]]
    return out


def torch_arrays(net, grad=False):
    out = []
    for i in (0, 3, 7):
        w = net[i].weight.grad if grad else net[i].weight
        b = net[i].bias.grad if grad else net[i].bias
        w = w.detach().numpy()
        out += [w.T if i == 7 else w, b.detach().numpy()]
    return out


def rel(a, b):
    return np.abs(a - b).max() / np.abs(a).max()


# ----------------------------------------------------------- training
class AdamAsKeras(Adam):
    """Adam as Keras 3.16 computes it: eps is added to the root of the
    uncorrected second moment, and the powers beta^t of the bias
    correction use beta1 and beta2 rounded to single precision."""

    def step(self, layers):
        self.t += 1
        b1 = float(np.float32(self.b1)) ** self.t
        b2 = float(np.float32(self.b2)) ** self.t
        alpha = self.gamma * np.sqrt(1 - b2) / (1 - b1)
        for i, layer in enumerate(layers):
            for k, g in layer.grads.items():
                m = self.m.get((i, k), 0.0)
                v = self.v.get((i, k), 0.0)
                m = m + (g - m) * (1 - self.b1)
                v = v + (g ** 2 - v) * (1 - self.b2)
                self.m[(i, k)], self.v[(i, k)] = m, v
                layer.params[k] -= m * alpha / (np.sqrt(v) + self.eps)


def train_three(x, y, steps, batch, method, gamma, eps=1e-8,
                our_optimizer=None):
    """The same batches through the three codes.  Returns the costs,
    an array (steps, 3), and the seconds per step of each code."""
    import tensorflow as tf
    ours = lecture_network(K1, K2, seed=1)
    net, km = torch_model(), keras_model()
    ours_to_torch(ours, net)
    km.set_weights(keras_arrays(ours))
    if method == "sgd":
        o_opt = SGD(gamma)
        t_opt = torch.optim.SGD(net.parameters(), lr=gamma)
        k_opt = keras.optimizers.SGD(gamma)
    else:
        o_opt = Adam(gamma, eps=eps)
        t_opt = torch.optim.Adam(net.parameters(), lr=gamma, eps=eps)
        k_opt = keras.optimizers.Adam(gamma, epsilon=eps)
    if our_optimizer is not None:
        o_opt = our_optimizer
    lossf = nn.CrossEntropyLoss()
    k_loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def k_step(xb, yb):
        with tf.GradientTape() as tape:
            c = k_loss(yb, km(xb, training=True))
        g = tape.gradient(c, km.trainable_variables)
        k_opt.apply_gradients(zip(g, km.trainable_variables))
        return c

    costs, secs = np.zeros((steps, 3)), np.zeros(3)
    xk = np.transpose(x, (0, 2, 3, 1))
    for s in range(steps):
        sl = slice(s * batch, (s + 1) * batch)
        t0 = time.perf_counter()
        costs[s, 0] = ours.loss_and_gradients(x[sl], y[sl])
        o_opt.step(ours.layers)
        t1 = time.perf_counter()
        t_opt.zero_grad()
        c = lossf(net(torch.tensor(x[sl])), torch.tensor(y[sl]))
        c.backward()
        t_opt.step()
        costs[s, 1] = c.item()
        t2 = time.perf_counter()
        costs[s, 2] = float(k_step(tf.constant(xk[sl]), tf.constant(y[sl])))
        t3 = time.perf_counter()
        if s > 0:                     # the first Keras step compiles
            secs += [t1 - t0, t2 - t1, t3 - t2]
    return costs, secs / (steps - 1)


def main():
    (xtr, ytr), _ = load_mnist(normalise="standard")
    x = xtr[:6400, None].astype("float64")
    y = ytr[:6400]
    print(f"torch {torch.__version__.split('+')[0]}, keras "
          f"{keras.__version__} ({keras.backend.backend()}), "
          f"float64")

    print("\n=== 1. the same numbers in three layouts ===")
    ours = lecture_network(K1, K2, seed=1)
    net, km = torch_model(), keras_model()
    ours_to_torch(ours, net)
    km.set_weights(keras_arrays(ours))
    names = ["conv1 W", "conv1 b", "conv2 W", "conv2 b", "dense W",
             "dense b"]
    print("  array      ours            PyTorch         Keras")
    for nm, a, b, c in zip(names, our_arrays(ours),
                           [p for p in net.parameters()],
                           km.get_weights()):
        print(f"  {nm:9s}  {str(a.shape):15s} {str(tuple(b.shape)):15s} "
              f"{c.shape}")
    print("  images     (N, 1, 28, 28)  (N, 1, 28, 28)  (N, 28, 28, 1)")

    print("\n=== 2. logits and gradients, 16 images ===")
    xb, yb = x[:16], y[:16]
    cost = ours.loss_and_gradients(xb, yb)
    z_o = ours.forward(xb)
    xt = torch.tensor(xb)
    z_t = net(xt)
    c_t = nn.CrossEntropyLoss()(z_t, torch.tensor(yb))
    c_t.backward()
    import tensorflow as tf
    with tf.GradientTape() as tape:
        z_k = km(np.transpose(xb, (0, 2, 3, 1)))
        c_k = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True)(yb, z_k)
    g_k = keras_to_ours_layout(tape.gradient(c_k, km.trainable_variables))
    g_t = torch_arrays(net, grad=True)
    g_o = our_arrays(ours, "grads")
    print(f"  cost: ours {cost:.12f}")
    print(f"        PyTorch {c_t.item():.12f}  Keras {float(c_k):.12f}")
    print(f"  largest |difference| of the logits: PyTorch "
          f"{np.abs(z_o - z_t.detach().numpy()).max():.1e}")
    print(f"  {'':36s}Keras   "
          f"{np.abs(z_o - np.asarray(z_k)).max():.1e}")
    print("  gradients, largest relative difference from ours")
    print("    array        PyTorch    Keras")
    for nm, a, b, c in zip(names, g_o, g_t, g_k):
        print(f"    {nm:9s}    {rel(a, b):.1e}    {rel(a, c):.1e}")

    print("\n=== 3. training with identical mini-batches of 32 ===")
    results = {}
    for label, method, gamma, kw in (
            ("gradient descent, gamma = 0.05", "sgd", 0.05, {}),
            ("Adam, gamma = 0.001, eps = 1e-8", "adam", 1e-3, {}),
            ("Adam, our code following Keras", "adam", 1e-3,
             dict(our_optimizer=AdamAsKeras(1e-3, eps=1e-8)))):
        costs, secs = train_three(x, y, 200, 32, method, gamma, **kw)
        results[label] = costs
        print(f"  {label}")
        print("    step   cost (ours)   ours-PyTorch   ours-Keras")
        for s in (1, 2, 5, 10, 50, 100, 200):
            c = costs[s - 1]
            print(f"    {s:4d}   {c[0]:.6f}      {abs(c[0] - c[1]):.1e}"
                  f"        {abs(c[0] - c[2]):.1e}")
        if method == "sgd":
            timing = secs
    print("\n=== 4. seconds per step (32 images, double precision) ===")
    print(f"  ours {timing[0]:.4f}   PyTorch {timing[1]:.4f}   "
          f"Keras {timing[2]:.4f}")
    np.savez("three_codes.npz",
             **{f"costs{i}": v for i, v in enumerate(results.values())},
             labels=np.array(list(results.keys())))


if __name__ == "__main__":
    main()

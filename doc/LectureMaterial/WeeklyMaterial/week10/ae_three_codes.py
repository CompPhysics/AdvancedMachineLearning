"""Week 10: one convolutional autoencoder, three codes, the same numbers?

The network of ae_layers.py is built once.  Its weights are copied into
the same architecture in PyTorch and in Keras/TensorFlow, and we compare

  1. the layouts in which the three codes store the same numbers,
  2. one transposed convolution, layer against layer,
  3. the reconstruction, the cost and the gradient of every array.

Everything is in double precision, so that differences are rounding
errors or real differences, and nothing in between.

Run:  python3 ae_three_codes.py      (a few seconds)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import keras
import tensorflow as tf

import ae_layers as A
import ae_pytorch as PT
import ae_keras as KR

torch.set_default_dtype(torch.float64)
keras.backend.set_floatx("float64")
P_CODE, K1, K2 = 32, 8, 16
NAMES = ("conv1", "conv2", "dense_e", "dense_d", "convT1", "convT2")


def our_layers(ae):
    return [ae.enc[0], ae.enc[2], ae.enc[5], ae.dec[0], ae.dec[3], ae.dec[5]]


def torch_layers(net):
    return [net.encoder[0], net.encoder[2], net.encoder[5],
            net.decoder[0], net.decoder[3], net.decoder[5]]


def ours_to_torch(ae, net):
    """Conv2d (K, C, F, F) and ConvTranspose2d (K_in, C_out, F, F) as in
    our code; Linear is (n_out, n_in), ours (n_in, n_out)."""
    with torch.no_grad():
        for name, mine, theirs in zip(NAMES, our_layers(ae),
                                      torch_layers(net)):
            W = mine.params["W"]
            theirs.weight.copy_(torch.tensor(W.T if "dense" in name else W))
            theirs.bias.copy_(torch.tensor(mine.params["b"]))


def torch_grads(net):
    out = []
    for name, layer in zip(NAMES, torch_layers(net)):
        w = layer.weight.grad.numpy()
        out += [w.T if "dense" in name else w, layer.bias.grad.numpy()]
    return out


def to_keras(arrays):
    """Our six pairs (W, b) in the layout of Keras.  Kernels of Conv2D
    and of Conv2DTranspose: (F, F, channels of the image side, channels
    of the code side).  Keras flattens (H, W, C) and we flatten
    (C, H, W): permute the rows of the encoder's dense layer and the
    columns (and the bias) of the decoder's."""
    (W1, b1), (W2, b2), (We, be), (Wd, bd), (T1, c1), (T2, c2) = arrays
    We = We.reshape(K2, 7, 7, -1).transpose(1, 2, 0, 3).reshape(K2 * 49, -1)
    Wd = Wd.reshape(-1, K2, 7, 7).transpose(0, 2, 3, 1).reshape(-1, K2 * 49)
    bd = bd.reshape(K2, 7, 7).transpose(1, 2, 0).ravel()
    return [W1.transpose(2, 3, 1, 0), b1, W2.transpose(2, 3, 1, 0), b2,
            We, be, Wd, bd,
            T1.transpose(2, 3, 1, 0), c1, T2.transpose(2, 3, 1, 0), c2]


def from_keras(arrs):
    """The inverse of to_keras, for gradients; a flat list W, b, ..."""
    W1, b1, W2, b2, We, be, Wd, bd, T1, c1, T2, c2 = [np.asarray(a)
                                                      for a in arrs]
    We = We.reshape(7, 7, K2, -1).transpose(2, 0, 1, 3).reshape(K2 * 49, -1)
    Wd = Wd.reshape(-1, 7, 7, K2).transpose(0, 3, 1, 2).reshape(-1, K2 * 49)
    bd = bd.reshape(7, 7, K2).transpose(2, 0, 1).ravel()
    return [W1.transpose(3, 2, 0, 1), b1, W2.transpose(3, 2, 0, 1), b2,
            We, be, Wd, bd,
            T1.transpose(3, 2, 0, 1), c1, T2.transpose(3, 2, 0, 1), c2]


def rel(a, b):
    return np.abs(a - b).max() / np.abs(a).max()


def part_1(ae, net, km):
    print("=== 1. the same numbers in three layouts ===")
    print("  array      ours            PyTorch         Keras")
    kw = km.get_weights()
    for i, (name, mine, theirs) in enumerate(zip(NAMES, our_layers(ae),
                                                 torch_layers(net))):
        print(f"  {name + ' W':11s}{str(mine.params['W'].shape):16s}"
              f"{str(tuple(theirs.weight.shape)):16s}{kw[2 * i].shape}")
    print(f"  {'images':11s}{'(N, 1, 28, 28)':16s}{'(N, 1, 28, 28)':16s}"
          "(N, 28, 28, 1)")


def part_2():
    print("=== 2. one transposed convolution, (16, 7, 7) to (8, 14, 14) ===")
    rng = np.random.default_rng(0)
    mine = A.ConvTranspose2D(K1, 4, stride=2, padding=1)
    mine.build((K2, 7, 7), rng)
    mine.params["b"] = rng.normal(size=K1)
    z = rng.normal(size=(5, K2, 7, 7))
    ours = mine.forward(z)
    t = torch.nn.ConvTranspose2d(K2, K1, 4, stride=2, padding=1)
    with torch.no_grad():
        t.weight.copy_(torch.tensor(mine.params["W"]))
        t.bias.copy_(torch.tensor(mine.params["b"]))
        out_t = t(torch.tensor(z)).numpy()
    k = keras.Sequential([keras.Input((7, 7, K2)), keras.layers.
                          Conv2DTranspose(K1, 4, strides=2, padding="same")])
    k.set_weights([mine.params["W"].transpose(2, 3, 1, 0), mine.params["b"]])
    out_k = np.asarray(k(z.transpose(0, 2, 3, 1))).transpose(0, 3, 1, 2)
    print(f"  largest |difference| from ours: PyTorch "
          f"{np.abs(ours - out_t).max():.1e}, Keras "
          f"{np.abs(ours - out_k).max():.1e}")
    conv = torch.nn.functional.conv2d(
        torch.tensor(ours - mine.params["b"][None, :, None, None]),
        torch.tensor(mine.params["W"]), stride=2, padding=1)
    y = rng.normal(size=ours.shape)
    conv_y = torch.nn.functional.conv2d(
        torch.tensor(y), torch.tensor(mine.params["W"]), stride=2,
        padding=1).numpy()
    lhs = np.sum(conv_y * z)
    rhs = np.sum(y * (ours - mine.params["b"][None, :, None, None]))
    print("  our ConvTranspose2D against the conv2d of PyTorch:")
    print(f"    |<conv y, z> - <y, convT z>| / |<conv y, z>| = "
          f"{abs(lhs - rhs) / abs(lhs):.1e}")
    print(f"    conv(convT z) is not z: |conv(convT z) - z| / |z| = "
          f"{np.linalg.norm(conv.numpy() - z) / np.linalg.norm(z):.1f}")


def part_3(ae, net, km, x):
    print(f"=== 3. reconstruction, cost and gradients, {len(x)} images ===")
    ae.cost_name = "bce"
    cost = ae.cost_and_gradients(x, x)
    logits = ae.decode(ae.encode(x))
    ours = []
    for layer in our_layers(ae):
        ours += [layer.grads["W"], layer.grads["b"]]
    xt = torch.tensor(x)
    out_t = net(xt)
    cost_t = torch.nn.functional.binary_cross_entropy_with_logits(
        out_t, xt, reduction="sum") / len(x)
    net.zero_grad()
    cost_t.backward()
    gt = torch_grads(net)
    xk = tf.constant(x.transpose(0, 2, 3, 1))
    with tf.GradientTape() as tape:
        out_k = km(xk)
        cost_k = tf.reduce_mean(KR.bce_per_image(xk, out_k))
    gk = from_keras(tape.gradient(cost_k, km.trainable_variables))
    print(f"  cost: ours {cost:.10f}")
    print(f"        PyTorch {cost_t.item():.10f}  Keras "
          f"{float(cost_k):.10f}")
    dk = np.abs(logits - np.asarray(out_k).transpose(0, 3, 1, 2)).max()
    print(f"  largest |difference| of the logits: PyTorch "
          f"{np.abs(logits - out_t.detach().numpy()).max():.1e}, "
          f"Keras {dk:.1e}")
    print("  gradients, largest relative difference from ours")
    print("    array        PyTorch    Keras")
    worst = 0.0
    for i, name in enumerate(NAMES):
        for j, kind in enumerate(("W", "b")):
            a, b, c = ours[2 * i + j], gt[2 * i + j], gk[2 * i + j]
            print(f"    {name + ' ' + kind:13s}{rel(a, b):.1e}    "
                  f"{rel(a, c):.1e}")
            worst = max(worst, rel(a, b), rel(a, c))
    print(f"  worst: {worst:.1e}")
    return worst


def main():
    print(f"torch {torch.__version__.split('+')[0]}, keras "
          f"{keras.__version__} ({keras.backend.backend()}), float64")
    print()
    ae = A.conv_autoencoder(P_CODE, K1, K2, seed=1)
    rng = np.random.default_rng(2)
    for layer in our_layers(ae):                 # biases away from zero
        layer.params["b"] = 0.1 * rng.normal(size=layer.params["b"].shape)
    net = PT.ConvAE(P_CODE, K1, K2)
    ours_to_torch(ae, net)
    km = KR.autoencoder(*KR.conv_ae(P_CODE, K1, K2))
    km.set_weights(to_keras([(l.params["W"], l.params["b"])
                             for l in our_layers(ae)]))
    x = A.load_data()[1][:16]
    part_1(ae, net, km)
    print()
    part_2()
    print()
    part_3(ae, net, km, x)


if __name__ == "__main__":
    main()

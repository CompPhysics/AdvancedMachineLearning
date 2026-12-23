"""Week 11: one transformer block, three codes, the same numbers?

The weights of our MultiHeadAttention and of our Block are copied into
nn.MultiheadAttention / our PyTorch Block and into the Keras
MultiHeadAttention, and we compare

  1. the layouts in which the three codes store the same numbers,
  2. the output and the attention matrices of multi-head attention,
  3. the gradient of a cost through the whole block of Eq. (13.14):
     ours is written by hand, PyTorch's comes from autograd.

Everything is in double precision.

Run:  python3 attention_three_codes.py     (a few seconds)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
from tensorflow import keras
import tensorflow as tf

import transformer_layers as T
import transformer_pytorch as TP

torch.set_default_dtype(torch.float64)
keras.backend.set_floatx("float64")
B, N, D, H, D_FF = 3, 7, 16, 4, 32
DK = D // H


def pack(W):
    """Our (H, d, d_k) to the (d, d) block of PyTorch's in_proj_weight:
    the heads side by side, then transposed."""
    return np.concatenate(list(W), axis=1).T


def unpack(W):
    """The inverse of pack, for gradients."""
    return np.stack(np.split(W.T, H, axis=1))


def mha_to_torch(ours, theirs):
    P = ours.params
    with torch.no_grad():
        theirs.in_proj_weight.copy_(torch.tensor(np.concatenate(
            [pack(P["WQ"]), pack(P["WK"]), pack(P["WV"])])))
        theirs.out_proj.weight.copy_(torch.tensor(P["WO"].T))
        if theirs.in_proj_bias is not None:
            theirs.in_proj_bias.zero_()
            theirs.out_proj.bias.zero_()


def mha_to_keras(ours, theirs):
    """Keras keeps the head axis: query, key and value kernels are
    (d, H, d_k), the output kernel is (H, d_k, d)."""
    P = ours.params
    theirs.set_weights([P["WQ"].transpose(1, 0, 2), P["WK"].transpose(1, 0, 2),
                        P["WV"].transpose(1, 0, 2), P["WO"].reshape(H, DK, D)])


def part_1(ours, mha_t, mha_k):
    print("=== 1. the same numbers in three layouts ===")
    print(f"  d = {D}, H = {H}, d_k = {DK}")
    print("  array   ours          PyTorch                 Keras")
    kw = [w.shape for w in mha_k.get_weights()]
    print(f"  W_Q     {str(ours.params['WQ'].shape):14s}"
          f"{'rows 0-15 of ' + str(tuple(mha_t.in_proj_weight.shape)):24s}"
          f"{kw[0]}")
    print(f"  W_K     {str(ours.params['WK'].shape):14s}"
          f"{'rows 16-31':24s}{kw[1]}")
    print(f"  W_V     {str(ours.params['WV'].shape):14s}"
          f"{'rows 32-47':24s}{kw[2]}")
    print(f"  W_O     {str(ours.params['WO'].shape):14s}"
          f"{str(tuple(mha_t.out_proj.weight.shape)) + ', transposed':24s}"
          f"{kw[3]}")
    print("  mask    add -inf      True = forbidden        True = allowed")


def part_2(ours, mha_t, mha_k, X):
    print("=== 2. multi-head attention, Eq. (13.13) ===")
    Y = ours.forward(X)
    Xt = torch.tensor(X)
    Yt, At = mha_t(Xt, Xt, Xt, average_attn_weights=False)
    Yk, Ak = mha_k(X, X, return_attention_scores=True)
    print("  largest |difference| from ours     PyTorch    Keras")
    print(f"    the output                       "
          f"{np.abs(Y - Yt.detach().numpy()).max():.1e}    "
          f"{np.abs(Y - np.asarray(Yk)).max():.1e}")
    print(f"    the attention matrices           "
          f"{np.abs(ours.A - At.detach().numpy()).max():.1e}    "
          f"{np.abs(ours.A - np.asarray(Ak)).max():.1e}")
    mask = T.causal_mask(N)
    ours.mask = mask
    Ym = ours.forward(X)
    ours.mask = None
    Ymt = mha_t(Xt, Xt, Xt, attn_mask=TP.causal_mask(N))[0]
    Ymk = mha_k(X, X, attention_mask=np.tril(np.ones((1, N, N), dtype=bool)))
    for a, b in [(Y, Yt.detach().numpy()), (Y, Yk), (Ym, Ymt.detach().numpy()),
                 (Ym, Ymk), (At.detach().numpy(), Ak)]:
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    print(f"    with the causal mask, Eq. (13.8) "
          f"{np.abs(Ym - Ymt.detach().numpy()).max():.1e}    "
          f"{np.abs(Ym - np.asarray(Ymk)).max():.1e}")


def part_3(X):
    print("=== 3. the gradient through a whole block, Eq. (13.14) ===")
    rng = np.random.default_rng(5)
    ours = T.Block(D, H, D_FF, rng)
    for layer in (ours.ln1, ours.ln2):
        layer.params["g"] = 1.0 + 0.1 * rng.normal(size=D)
        layer.params["b"] = 0.1 * rng.normal(size=D)
    for layer in (ours.lin1, ours.lin2):
        layer.params["b"] = 0.1 * rng.normal(size=layer.params["b"].shape)
    theirs = TP.Block(D, H, D_FF)
    mha_to_torch(ours.attn, theirs.attn)
    with torch.no_grad():
        for mine, ln in ((ours.ln1, theirs.ln1), (ours.ln2, theirs.ln2)):
            ln.weight.copy_(torch.tensor(mine.params["g"]))
            ln.bias.copy_(torch.tensor(mine.params["b"]))
        for mine, lin in ((ours.lin1, theirs.mlp[0]),
                          (ours.lin2, theirs.mlp[2])):
            lin.weight.copy_(torch.tensor(mine.params["W"].T))
            lin.bias.copy_(torch.tensor(mine.params["b"]))
    target = rng.normal(size=X.shape)
    Y = ours.forward(X)
    cost = 0.5 * np.sum((Y - target) ** 2)
    ours.backward(Y - target)
    Yt = theirs(torch.tensor(X))
    cost_t = 0.5 * ((Yt - torch.tensor(target)) ** 2).sum()
    cost_t.backward()
    print(f"  cost: ours {cost:.10f}, PyTorch {cost_t.item():.10f}")
    g = theirs.attn.in_proj_weight.grad.numpy()
    pairs = (("W_Q", ours.attn.grads["WQ"], unpack(g[:D])),
             ("W_K", ours.attn.grads["WK"], unpack(g[D:2 * D])),
             ("W_V", ours.attn.grads["WV"], unpack(g[2 * D:])),
             ("W_O", ours.attn.grads["WO"],
              theirs.attn.out_proj.weight.grad.numpy().T),
             ("W_1", ours.lin1.grads["W"], theirs.mlp[0].weight.grad.numpy().T),
             ("b_1", ours.lin1.grads["b"], theirs.mlp[0].bias.grad.numpy()),
             ("W_2", ours.lin2.grads["W"], theirs.mlp[2].weight.grad.numpy().T),
             ("b_2", ours.lin2.grads["b"], theirs.mlp[2].bias.grad.numpy()),
             ("LN 2 bias", ours.ln2.grads["b"], theirs.ln2.bias.grad.numpy()),
             ("LN 1 gain", ours.ln1.grads["g"], theirs.ln1.weight.grad.numpy()),
             ("LN 1 bias", ours.ln1.grads["b"], theirs.ln1.bias.grad.numpy()),
             ("LN 2 gain", ours.ln2.grads["g"], theirs.ln2.weight.grad.numpy()))
    print("  gradients: ours by hand, PyTorch by autograd")
    print("    array       shape          largest relative difference")
    worst = 0.0
    for name, a, b in pairs:
        r = np.abs(a - b).max() / np.abs(a).max()
        worst = max(worst, r)
        print(f"    {name:12s}{str(a.shape):15s}{r:.1e}")
    print(f"  worst: {worst:.1e}")
    return worst


def main():
    print(f"torch {torch.__version__.split('+')[0]}, keras "
          f"{tf.__version__} ({keras.backend.backend()}), float64")
    print()
    rng = np.random.default_rng(0)
    ours = T.MultiHeadAttention(D, H, rng)
    mha_t = torch.nn.MultiheadAttention(D, H, bias=False, batch_first=True)
    mha_to_torch(ours, mha_t)
    mha_k = keras.layers.MultiHeadAttention(num_heads=H, key_dim=DK,
                                            use_bias=False)
    mha_k(np.zeros((1, N, D)), np.zeros((1, N, D)))
    mha_to_keras(ours, mha_k)
    X = rng.normal(size=(B, N, D))
    part_1(ours, mha_t, mha_k)
    print()
    part_2(ours, mha_t, mha_k, X)
    print()
    worst = part_3(X)
    assert worst < 1e-10


if __name__ == "__main__":
    main()

"""Week 11: the transformer in Keras with TensorFlow.

The block of Eq. (13.14) is a Keras layer built from MultiHeadAttention
and LayerNormalization; the model is assembled with the functional API
and trained with fit().  Note key_dim: it is d_k = d / H, not d.

  1. associative recall with one and with two blocks

Run:  python3 transformer_keras.py       (about two minutes on two cores)
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from transformer_layers import make_batch, positional_encoding, N_SYM


class Block(layers.Layer):
    """Eq. (13.14), pre-norm, written out in full."""

    def __init__(self, d=32, H=2, d_ff=64, **kwargs):
        super().__init__(**kwargs)
        self.ln1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = layers.MultiHeadAttention(
            num_heads=H, key_dim=d // H)   # key_dim is d_k
        self.ln2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = keras.Sequential([
            layers.Dense(d_ff, activation="gelu"),
            layers.Dense(d)])

    def call(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h)     # query, value (= key)
        return x + self.mlp(self.ln2(x))


def build(L, n_blocks=2, d=32, H=2, d_ff=64, gamma=3e-3):
    """Integer symbols -> embedding + Eq. (13.9) -> blocks -> the last
    token -> logits."""
    n = 2 * L + 1
    inputs = keras.Input(shape=(n,), dtype="int32")
    x = layers.Embedding(N_SYM, d)(inputs)
    x = x + positional_encoding(n, d).astype("float32")
    for _ in range(n_blocks):
        x = Block(d, H, d_ff)(x)
    x = layers.LayerNormalization(epsilon=1e-5)(x)
    model = keras.Model(inputs, layers.Dense(N_SYM)(x[:, -1]))
    model.compile(
        optimizer=keras.optimizers.Adam(gamma, global_clipnorm=1.0),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"])
    return model


def data(n, L, seed):
    X, y = make_batch(n, L, np.random.default_rng(seed))
    return X.argmax(axis=2).astype("int32"), y.astype("int32")


def part_1(L=4, updates=3000):
    print("=== 1. Keras: associative recall ===")
    print(f"  L = {L} pairs, {2 * L + 1} tokens; Adam, gamma = 0.003, "
          f"{updates} updates;")
    print("  accuracy on 400 new sequences; chance is 0.125")
    print("  model                      parameters  accuracy, two seeds")
    out = {}
    for n_blocks in (1, 2):
        t0, runs = time.time(), []
        for seed in (0, 1):
            keras.utils.set_random_seed(seed)
            model = build(L, n_blocks)
            X, y = data(64 * updates, L, seed)      # every batch is new
            model.fit(X, y, batch_size=64, epochs=1, shuffle=False, verbose=0)
            Xt, yt = data(400, L, seed + 999)
            runs.append(model.evaluate(Xt, yt, verbose=0)[1])
        name = f"transformer, {n_blocks} block" + ("s" if n_blocks > 1 else "")
        print(f"  {name:27s}{model.count_params():10d}   {np.mean(runs):.3f}"
              f"  ({runs[0]:.3f}, {runs[1]:.3f}) {time.time() - t0:4.0f} s",
              flush=True)
        out[n_blocks] = runs
    return out


def main():
    print(f"TensorFlow {tf.__version__} with Keras")
    part_1()


if __name__ == "__main__":
    main()

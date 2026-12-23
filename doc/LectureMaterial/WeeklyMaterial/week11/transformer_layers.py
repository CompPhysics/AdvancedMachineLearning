"""Week 11: attention and a transformer, in our own code.

Everything is NumPy, and every gradient is written out by hand, in the
style of the layers of weeks 8 and 10 (cnn_layers.py, unchanged, gives
the Layer interface and Adam).  Tokens are arrays (B, n, d): B
sequences, n tokens each, d features per token.

  1. the functions: softmax_rows, attention (Eq. (13.5)) and its
     backward pass, causal_mask (Eq. (13.8)), positional_encoding
     (Eq. (13.9))
  2. the layers: TokenLinear, LayerNorm (Eq. (13.15)), GELU,
     MultiHeadAttention (Eqs. (13.12), (13.13)), Block (Eq. (13.14))
  3. the model: Transformer, a stack of blocks which reads its answer
     from the last token
  4. the task: associative recall, Section 13.6

    model = Transformer(n_sym=8, d=32, H=2, d_ff=64, n_blocks=2,
                        n_ctx=9, seed=0)
    model.fit(L=4, updates=3000, batch=64, gamma=3e-3)
    X, y = make_batch(400, L=4, rng=np.random.default_rng(999))
    accuracy = model.accuracy(X, y)
    A = model.attention_maps()      # one (B, H, n, n) array per block

Run:  python3 transformer_layers.py      (about three minutes)
"""
import time
import numpy as np
from scipy.special import erf
from cnn_layers import Layer, Adam


# --------------------------------------------------------- 1. the functions
def softmax_rows(S):
    """Row-wise softmax, shifted for stability."""
    maximum = np.max(S, axis=-1, keepdims=True)
    if not np.all(np.isfinite(maximum)):
        raise ValueError("Each query needs a finite maximum score")
    S = S - maximum
    E = np.exp(S)
    return E / np.sum(E, axis=-1, keepdims=True)


def attention(Q, K, V, mask=None):
    """Scaled dot-product attention, Eq. (13.5).

    Shapes: Q (..., n, d_k), K (..., m, d_k), V (..., m, d_v);
    the output (..., n, d_v); A (..., n, m), rows sum to 1.
    """
    d_k = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d_k)  # scores
    if mask is not None:
        S = S + mask        # -inf where it is forbidden
    A = softmax_rows(S)
    return A @ V, A


def attention_backward(dY, Q, K, V, A):
    """Gradients of a cost with respect to Q, K and V, given
    its gradient dY with respect to the output Y = A V.

    Y = A V         ->  dV = A^T dY,  dA = dY V^T
    A = softmax(S)  ->  dS = A * (dA - rowsum(A * dA))
    S = Q K^T / c   ->  dQ = dS K / c,  dK = dS^T Q / c,
                        with c = sqrt(d_k)
    """
    d_k = Q.shape[-1]
    dV = np.swapaxes(A, -1, -2) @ dY
    dA = dY @ np.swapaxes(V, -1, -2)
    dS = A * (dA - np.sum(A * dA, axis=-1, keepdims=True))
    dQ = dS @ K / np.sqrt(d_k)
    dK = np.swapaxes(dS, -1, -2) @ Q / np.sqrt(d_k)
    return dQ, dK, dV


def causal_mask(n):
    """Eq. (13.8): 0 on and below the diagonal, -inf above."""
    return np.triu(np.full((n, n), -np.inf), 1)


def positional_encoding(n, d):
    """The sinusoidal encoding of Eq. (13.9), one row per position."""
    pos = np.arange(n)[:, None]
    i = np.arange(d)[None, :]
    ang = pos / np.power(10000.0, 2 * (i // 2) / d)
    return np.where(i % 2 == 0, np.sin(ang), np.cos(ang))


def shift_rotation(k, d):
    """The orthogonal matrix R_k of Eq. (13.10): PE(m + k) = R_k PE(m)."""
    R = np.zeros((d, d))
    for r in range(d // 2):
        w = k / 10000.0 ** (2 * r / d)
        R[2 * r:2 * r + 2, 2 * r:2 * r + 2] = [[np.cos(w), np.sin(w)],
                                               [-np.sin(w), np.cos(w)]]
    return R


# ------------------------------------------------------------ 2. the layers
class TokenLinear(Layer):
    """y = x W + b on the last axis: the same map for every token."""

    def __init__(self, n_in, n_out, rng, bias=True, scale=None):
        super().__init__()
        scale = np.sqrt(1.0 / n_in) if scale is None else scale
        self.params = {"W": rng.normal(0.0, scale, (n_in, n_out))}
        if bias:
            self.params["b"] = np.zeros(n_out)

    def forward(self, X, training=False):
        self.X = X
        Y = X @ self.params["W"]
        return Y + self.params["b"] if "b" in self.params else Y

    def backward(self, dY):
        W = self.params["W"]
        self.grads["W"] = self.X.reshape(-1, W.shape[0]).T @ dY.reshape(
            -1, W.shape[1])
        if "b" in self.params:
            self.grads["b"] = dY.reshape(-1, W.shape[1]).sum(axis=0)
        return dY @ W.T


class LayerNorm(Layer):
    """Eq. (13.15): every token normalised across its d features."""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.params = {"g": np.ones(d), "b": np.zeros(d)}

    def forward(self, Z, training=False):
        mu = Z.mean(axis=-1, keepdims=True)
        self.s = np.sqrt(((Z - mu) ** 2).mean(axis=-1, keepdims=True)
                         + self.eps)
        self.u = (Z - mu) / self.s
        return self.params["g"] * self.u + self.params["b"]

    def backward(self, dY):
        d = dY.shape[-1]
        self.grads["g"] = (dY * self.u).reshape(-1, d).sum(axis=0)
        self.grads["b"] = dY.reshape(-1, d).sum(axis=0)
        du = dY * self.params["g"]
        return (du - du.mean(axis=-1, keepdims=True)
                - self.u * (du * self.u).mean(axis=-1, keepdims=True)) / self.s


class GELU(Layer):
    """gelu(z) = z Phi(z), with Phi the standard normal distribution."""

    def forward(self, Z, training=False):
        self.Z = Z
        self.Phi = 0.5 * (1.0 + erf(Z / np.sqrt(2.0)))
        return Z * self.Phi

    def backward(self, dY):
        phi = np.exp(-0.5 * self.Z ** 2) / np.sqrt(2.0 * np.pi)
        return dY * (self.Phi + self.Z * phi)


class MultiHeadAttention(Layer):
    """Eqs. (13.12) and (13.13): H heads of width d_k = d / H, then a
    mixing matrix.  W_Q, W_K, W_V are (H, d, d_k) and W_O is (H d_k, d);
    the mask is added to the scores of every head."""

    def __init__(self, d, H, rng, mask=None, scaled=True):
        super().__init__()
        if d % H:
            raise ValueError(f"d = {d} is not divisible by H = {H}")
        self.d, self.H, self.dk, self.mask = d, H, d // H, mask
        self.scaled = scaled
        s = np.sqrt(1.0 / d)
        self.params = {"WQ": rng.normal(0, s, (H, d, self.dk)),
                       "WK": rng.normal(0, s, (H, d, self.dk)),
                       "WV": rng.normal(0, s, (H, d, self.dk)),
                       "WO": rng.normal(0, s, (d, d))}

    def forward(self, X, training=False):
        self.X = X
        P = self.params
        self.Q = np.einsum("bnd,hdk->bhnk", X, P["WQ"])
        self.K = np.einsum("bnd,hdk->bhnk", X, P["WK"])
        self.V = np.einsum("bnd,hdk->bhnk", X, P["WV"])
        if not self.scaled:                 # undo the 1/sqrt(d_k) below
            self.Q = self.Q * np.sqrt(self.dk)
        Yh, self.A = attention(self.Q, self.K, self.V, self.mask)
        B, H, n, dk = Yh.shape
        self.Yc = Yh.transpose(0, 2, 1, 3).reshape(B, n, H * dk)
        return self.Yc @ P["WO"]            # Concat(heads) W_O

    def backward(self, dY):
        P = self.params
        B, n, d = dY.shape
        self.grads["WO"] = self.Yc.reshape(-1, d).T @ dY.reshape(-1, d)
        dYh = (dY @ P["WO"].T).reshape(B, n, self.H, self.dk).transpose(
            0, 2, 1, 3)
        dQ, dK, dV = attention_backward(dYh, self.Q, self.K, self.V, self.A)
        if not self.scaled:
            dQ = dQ * np.sqrt(self.dk)
        dX = 0.0
        for name, dZ in (("WQ", dQ), ("WK", dK), ("WV", dV)):
            self.grads[name] = np.einsum("bnd,bhnk->hdk", self.X, dZ)
            dX = dX + np.einsum("bhnk,hdk->bnd", dZ, P[name])
        return dX


class Block:
    """The pre-norm block of Eq. (13.14):
        X <- X + MultiHead(LN(X)),   X <- X + MLP(LN(X))."""

    def __init__(self, d, H, d_ff, rng, mask=None,
                 scaled=True):
        self.ln1 = LayerNorm(d)
        self.attn = MultiHeadAttention(d, H, rng, mask,
                                       scaled)
        self.ln2 = LayerNorm(d)
        self.lin1 = TokenLinear(d, d_ff, rng)
        self.act = GELU()
        self.lin2 = TokenLinear(d_ff, d, rng)
        self.layers = [self.ln1, self.attn, self.ln2,
                       self.lin1, self.lin2]

    def forward(self, X, training=False):
        X = X + self.attn.forward(self.ln1.forward(X))
        Z = self.lin1.forward(self.ln2.forward(X))
        return X + self.lin2.forward(self.act.forward(Z))

    def backward(self, dX):
        d = self.act.backward(self.lin2.backward(dX))
        dX = dX + self.ln2.backward(self.lin1.backward(d))
        d = self.attn.backward(dX)
        return dX + self.ln1.backward(d)


# ------------------------------------------------------------- 3. the model
def cross_entropy(logits, y):
    """The mean softmax cross-entropy and its gradient in the logits."""
    p = softmax_rows(logits)
    n = len(y)
    cost = -np.mean(np.log(p[np.arange(n), y]))
    p[np.arange(n), y] -= 1.0
    return cost, p / n


class Transformer:
    """One-hot symbols -> embedding + positional encoding -> blocks ->
    a linear readout of the last token.  positions='sinusoidal' is
    Eq. (13.9); 'learned' is a trainable array which starts at zero."""

    def __init__(self, n_sym, d, H, d_ff, n_blocks, n_ctx, seed=0,
                 positions="sinusoidal", scaled=True):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.blocks = [Block(d, H, d_ff, rng, scaled=scaled)
                       for _ in range(n_blocks)]
        self.embed = TokenLinear(n_sym, d, rng, bias=False)
        self.readout = TokenLinear(d, n_sym, rng, bias=False)
        self.pos = Layer()
        if positions == "learned":
            self.pos.params = {"P": np.zeros((n_ctx, d))}
            self.PE = self.pos.params["P"]
        else:
            self.PE = positional_encoding(n_ctx, d)
        self.layers = ([self.embed, self.pos, self.readout]
                       + [l for b in self.blocks for l in b.layers])
        self.costs = []

    def n_parameters(self):
        return sum(layer.n_parameters() for layer in self.layers)

    def forward(self, X):
        Z = self.embed.forward(X) + self.PE[:X.shape[1]]
        for block in self.blocks:
            Z = block.forward(Z)
        self.Z = Z
        return self.readout.forward(Z[:, -1])

    def backward(self, dlogits):
        dZ = np.zeros_like(self.Z)
        dZ[:, -1] = self.readout.backward(dlogits)
        for block in reversed(self.blocks):
            dZ = block.backward(dZ)
        if self.pos.params:
            self.pos.grads["P"] = dZ.sum(axis=0)
        self.embed.backward(dZ)

    def cost_and_gradients(self, X, y):
        cost, dlogits = cross_entropy(self.forward(X), y)
        self.backward(dlogits)
        return cost

    def accuracy(self, X, y):
        return float(np.mean(np.argmax(self.forward(X), axis=1) == y))

    def attention_maps(self):
        """The attention matrices of the last forward pass."""
        return [block.attn.A for block in self.blocks]

    def fit(self, L, updates=3000, batch=64, gamma=3e-3):
        """Adam on freshly generated batches of the recall task."""
        adam = Adam(gamma)
        for _ in range(updates):
            X, y = make_batch(batch, L, self.rng)
            self.costs.append(self.cost_and_gradients(X, y))
            adam.step(self.layers)
        return self


# -------------------------------------------------------------- 4. the task
N_SYM = 8


def make_batch(n, L, rng):
    """Associative recall: L key-value pairs k1 v1 ... kL vL and then one
    of the keys again; the target is the value which followed it.
    Returns one-hot sequences (n, 2L + 1, N_SYM), the targets (n,)."""
    T = 2 * L + 1
    X = np.zeros((n, T, N_SYM))
    y = np.zeros(n, dtype=int)
    for b in range(n):
        keys = rng.permutation(N_SYM)[:L]
        vals = rng.integers(0, N_SYM, L)
        X[b, np.arange(0, 2 * L, 2), keys] = 1.0
        X[b, np.arange(1, 2 * L, 2), vals] = 1.0
        q = rng.integers(0, L)
        X[b, 2 * L, keys[q]] = 1.0
        y[b] = vals[q]
    return X, y


def queried_pair(X):
    """For every sequence, the index q of the pair whose key is repeated
    at the end."""
    keys = X[:, 0:-1:2].argmax(axis=2)
    return (keys == X[:, -1].argmax(axis=1)[:, None]).argmax(axis=1)


# ---------------------------------------------------------------- the checks
def gradient_check(model, X, y, h=1e-6, n_probe=12, seed=0):
    """Largest relative difference between the hand-written gradients
    and central differences, for every parameter array."""
    rng = np.random.default_rng(seed)
    model.cost_and_gradients(X, y)
    worst = {}
    for layer in model.layers:
        for k, p in layer.params.items():
            g = layer.grads[k].copy()
            err = 0.0
            for _ in range(min(n_probe, p.size)):
                j = tuple(rng.integers(0, s) for s in p.shape)
                old = p[j]
                p[j] = old + h
                up = cross_entropy(model.forward(X), y)[0]
                p[j] = old - h
                down = cross_entropy(model.forward(X), y)[0]
                p[j] = old
                num = (up - down) / (2 * h)
                err = max(err, abs(num - g[j]) / (abs(num) + abs(g[j])
                                                  + 1e-8))
            name = f"{type(layer).__name__} {k}"
            worst[name] = max(worst.get(name, 0.0), err)
    return worst


# ----------------------------------------------------------------- the parts
def part_1():
    print("=== 1. what attention is: Proposition 13.1, Theorem 13.2 ===")
    rng = np.random.default_rng(0)
    n, d, H = 7, 16, 4
    mha = MultiHeadAttention(d, H, rng)
    X = rng.normal(size=(1, n, d))
    mha.forward(X)
    A, V = mha.A[0], mha.V[0]
    Yh = A @ V
    inside = bool(np.all(Yh <= V.max(axis=1, keepdims=True) + 1e-12)
                  and np.all(Yh >= V.min(axis=1, keepdims=True) - 1e-12))
    print(f"  {H} heads, {n} tokens, d = {d}: A has shape {mha.A.shape[1:]}")
    print(f"  rows of A sum to 1, largest deviation: "
          f"{np.abs(A.sum(-1) - 1).max():.1e};  all A_ij > 0: "
          f"{bool(np.all(A > 0))}")
    print(f"  every head output inside the bounding box of its values: "
          f"{inside}")
    print("  permutation equivariance, max |Att(P X) - P Att(X)|:")
    for trial in range(3):
        perm = rng.permutation(n)
        diff = np.abs(mha.forward(X[:, perm]) - mha.forward(X)[:, perm]).max()
        print(f"    permutation {trial}: {diff:.1e}")
    masked = MultiHeadAttention(d, H, np.random.default_rng(0),
                                mask=causal_mask(n))
    perm = rng.permutation(n)
    diff = np.abs(masked.forward(X[:, perm]) - masked.forward(X)[:, perm])
    print(f"  with the causal mask of Eq. (13.8):      {diff.max():.3f}")
    print(f"    attention above the diagonal: "
          f"{np.triu(masked.A, 1).sum():.1e}")
    PE = positional_encoding(n, d)
    diff = np.abs(mha.forward(X[:, perm] + PE) - mha.forward(X + PE)[:, perm])
    print(f"  with the positional encoding, Eq. (13.9): {diff.max():.3f}")


def part_2():
    print("=== 2. why 1/sqrt(d_k): Proposition 13.4 and the softmax ===")
    rng = np.random.default_rng(1)
    print("   d_k   var(q.k)   var(q.k/sqrt(d_k))   entropy of a row of A")
    print("                                        scaled   unscaled")
    rows = []
    for dk in (4, 16, 64, 256, 1024):
        q = rng.normal(size=(4000, dk))
        k = rng.normal(size=(4000, dk))
        s = np.sum(q * k, axis=1)
        Q, K = rng.normal(size=(64, dk)), rng.normal(size=(64, dk))
        ent = []
        for scale in (np.sqrt(dk), 1.0):
            A = softmax_rows(Q @ K.T / scale)
            ent.append(float(-np.sum(A * np.log(A + 1e-300), axis=1).mean()))
        rows.append((dk, s.var(), (s / np.sqrt(dk)).var(), *ent))
        print(f"  {dk:4d}{rows[-1][1]:11.2f}{rows[-1][2]:15.4f}"
              f"{ent[0]:16.3f}{ent[1]:10.3f}")
    print(f"  a uniform row of 64 has entropy log 64 = {np.log(64):.3f}")
    print("  the softmax Jacobian diag(a) - a a^T for scores N(0, c^2),")
    print("  64 entries, medians over 200 draws")
    print("      c    largest a   entropy   |Jacobian|_F")
    sat = []
    for c in (0.25, 1.0, 4.0, 16.0, 64.0):
        a = softmax_rows(c * rng.normal(size=(200, 64)))
        J = np.einsum("bi,ij->bij", a, np.eye(64)) - a[:, :, None] * a[:, None]
        sat.append((c, np.median(a.max(axis=1)),
                    np.median(-np.sum(a * np.log(a + 1e-300), axis=1)),
                    np.median(np.sqrt((J ** 2).sum(axis=(1, 2))))))
        print(f"  {c:6.2f}{sat[-1][1]:11.4f}{sat[-1][2]:11.4f}"
              f"{sat[-1][3]:14.2e}")
    return {"scaling": np.array(rows), "saturation": np.array(sat)}


def part_3():
    print("=== 3. the sinusoidal encoding is a relative code, Prop. 13.5 ===")
    n, d = 64, 32
    PE = positional_encoding(n, d)
    print(f"  {n} positions, d = {d}")
    print("  shift is a fixed rotation, max |PE(m + k) - R_k PE(m)| over m:")
    for k in (1, 5, 20):
        R = shift_rotation(k, d)
        print(f"    k = {k:2d}: {np.abs(PE[k:] - PE[:-k] @ R.T).max():.1e}"
              f"   |R_k^T R_k - I| = {np.abs(R.T @ R - np.eye(d)).max():.1e}")
    G = PE @ PE.T
    m = np.arange(n)
    exact = sum(np.cos((m[:, None] - m[None]) / 10000.0 ** (2 * r / d))
                for r in range(d // 2))
    print(f"  PE(m).PE(m') = sum_r cos(w_r (m - m')):  "
          f"max difference {np.abs(G - exact).max():.1e}")
    print("  the kernel PE(m).PE(m + k), the same for every m:")
    print("    k        0      1      2      4      8     16     32")
    print("    value" + "".join(f"{G[0, k]:7.2f}" for k in (0, 1, 2, 4, 8, 16,
                                                           32)))
    return {"pe_kernel": G[32], "pe": PE}


def part_4():
    print("=== 4. the gradients, written by hand, against differences ===")
    L = 3
    model = Transformer(N_SYM, d=16, H=4, d_ff=32, n_blocks=2,
                        n_ctx=2 * L + 1, seed=3, positions="learned")
    model.pos.params["P"] += 0.1 * model.rng.normal(
        size=model.pos.params["P"].shape)
    for layer in model.layers:              # away from the starting values
        for k in ("b", "g"):
            if k in layer.params:
                layer.params[k] += 0.1 * model.rng.normal(
                    size=layer.params[k].shape)
    X, y = make_batch(8, L, np.random.default_rng(0))
    worst = gradient_check(model, X, y)
    print(f"  two blocks, d = 16, H = 4, {model.n_parameters()} parameters,"
          " cross-entropy")
    print("  largest relative error per kind of parameter array:")
    for name, err in worst.items():
        print(f"    {name:26s}{err:9.1e}")
    print(f"  worst: {max(worst.values()):.1e}")


def run_recall(L, n_blocks, seed, positions="sinusoidal", updates=3000):
    model = Transformer(N_SYM, d=32, H=2, d_ff=64, n_blocks=n_blocks,
                        n_ctx=2 * L + 1, seed=seed, positions=positions)
    t0 = time.time()
    model.fit(L, updates)
    X, y = make_batch(400, L, np.random.default_rng(seed + 999))
    return model, model.accuracy(X, y), time.time() - t0


def part_5():
    print("=== 5. associative recall with our own code, Table 13.1 ===")
    print("  d = 32, H = 2, d_ff = 64; Adam, gamma = 0.003, 3000 updates of")
    print("  64 fresh sequences; accuracy on 400 new ones; chance is 0.125")
    print("   L   T  model             parameters  accuracy, two seeds")
    keep, curves = None, {}
    for L, n_blocks in ((2, 1), (4, 1), (4, 2)):
        runs = [run_recall(L, n_blocks, seed) for seed in (0, 1)]
        acc = [r[1] for r in runs]
        print(f"   {L}  {2 * L + 1:2d}  {n_blocks} block"
              f"{'s' if n_blocks > 1 else ' '}  {runs[0][0].n_parameters():16d}"
              f"   {np.mean(acc):.3f}  ({acc[0]:.3f}, {acc[1]:.3f})"
              f"  {runs[0][2] + runs[1][2]:4.0f} s", flush=True)
        curves[f"cost_L{L}_b{n_blocks}"] = np.array(runs[0][0].costs)
        if (L, n_blocks) == (4, 2):
            keep = runs[0][0]  # Prespecify the diagnostic run before scoring.
    return keep, curves


def part_6(model):
    L = 4
    X, y = make_batch(2000, L, np.random.default_rng(5))
    acc = model.accuracy(X, y)
    A1, A2 = model.attention_maps()
    q = queried_pair(X)
    b = np.arange(len(X))
    print("=== 6. reading the attention of the trained two-block model ===")
    print(f"  2000 new sequences, accuracy {acc:.3f}; positions 0, 2, 4, 6")
    print("  hold the keys, 1, 3, 5, 7 the values, 8 the repeated key")
    print("  mean attention, the larger of the two heads:")
    rows = (("block 1, a value on the key before it",
             A1[:, :, [1, 3, 5, 7], [0, 2, 4, 6]].mean(axis=(0, 2))),
            ("block 1, the last token on the matching key",
             A1[b, :, 8, 2 * q].mean(axis=0)),
            ("block 2, the last token on the matching key",
             A2[b, :, 8, 2 * q].mean(axis=0)),
            ("block 2, the last token on the wanted value",
             A2[b, :, 8, 2 * q + 1].mean(axis=0)))
    for name, m in rows:
        print(f"    {name:46s}{m.max():6.3f}")
    print("  a uniform row would give 1/9 = 0.111")
    h1 = int(np.argmax(rows[0][1]))
    h2 = int(np.argmax(rows[3][1]))
    return {"A1": A1[:, h1].mean(axis=0), "A2_last": np.array(
        [A2[q == j, h2, 8].mean(axis=0) for j in range(L)]),
        "A1_example": A1[0, h1], "A2_example": A2[0, h2],
        "example_q": q[0]}


def main():
    part_1()
    print()
    saved = part_2()
    print()
    saved.update(part_3())
    print()
    part_4()
    print()
    model, curves = part_5()
    saved.update(curves)
    print()
    saved.update(part_6(model))
    np.savez("transformer_layers.npz", **saved)


if __name__ == "__main__":
    main()

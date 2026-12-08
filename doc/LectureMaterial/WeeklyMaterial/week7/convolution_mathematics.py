"""Week 7: the mathematics of convolutional layers, in numbers.

Every statement of the lecture is evaluated on a small example, in the
order of the slides and of Sections 10.3-10.8 of the lecture notes.
Only NumPy is used, and the two-dimensional layer is written with
explicit loops, so that each line can be compared with the equations:

    corr2d(X, W, b, S, P)        the layer, Eq. (10.16)
    corr2d_backward(d, X, W, S, P)   its gradients, Eqs. (10.29)-(10.31)
    maxpool(X, F), maxpool_backward(d, X, F)

Run:  python3 convolution_mathematics.py     (a few seconds)
"""
import os
import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=70)
HERE = os.path.dirname(os.path.abspath(__file__))
SOBEL = np.array([[-1.0, 0, 1], [-2, 0, 2],
                  [-1, 0, 1]]).reshape(1, 1, 3, 3)


# ------------------------------------------------- the layer, with loops
def corr2d(X, W, b=None, S=1, P=0):
    """Z(k,i,j) = sum_{c,m,n} X(c, Si+m-P, Sj+n-P) W(k,c,m,n) + b(k).
    X: (C, H, W), W: (K, C, F, F)."""
    K, C, F, _ = W.shape
    Xp = np.pad(X, ((0, 0), (P, P), (P, P)))
    H2 = (X.shape[1] - F + 2 * P) // S + 1
    W2 = (X.shape[2] - F + 2 * P) // S + 1
    Z = np.zeros((K, H2, W2))
    for k in range(K):
        for i in range(H2):
            for j in range(W2):
                patch = Xp[:, S * i:S * i + F, S * j:S * j + F]
                Z[k, i, j] = np.sum(patch * W[k])
    if b is not None:
        Z += b[:, None, None]
    return Z


def corr2d_backward(delta, X, W, S=1, P=0):
    """Given delta = dC/dZ, return dC/dW (Eq. 10.29),
    dC/db (Eq. 10.30) and dC/dX (Eq. 10.31)."""
    K, C, F, _ = W.shape
    Xp = np.pad(X, ((0, 0), (P, P), (P, P)))
    dW, dXp = np.zeros_like(W), np.zeros_like(Xp)
    for k in range(K):
        for i in range(delta.shape[1]):
            for j in range(delta.shape[2]):
                sl = (slice(None), slice(S * i, S * i + F),
                      slice(S * j, S * j + F))
                dW[k] += delta[k, i, j] * Xp[sl]
                dXp[sl] += delta[k, i, j] * W[k]
    db = delta.sum(axis=(1, 2))
    H, Wd = X.shape[1:]
    return dW, db, dXp[:, P:P + H, P:P + Wd]


def maxpool(X, F=2):
    """Eq. (10.21) with stride S = F.  X: (C, H, W)."""
    C, H, W = X.shape
    return X[:, :H // F * F, :W // F * F].reshape(
        C, H // F, F, W // F, F).max(axis=(2, 4))


def maxpool_backward(delta, X, F=2):
    """Eq. (10.33): the gradient goes to the element that won."""
    dX = np.zeros_like(X)
    for c in range(X.shape[0]):
        for i in range(delta.shape[1]):
            for j in range(delta.shape[2]):
                win = X[c, F * i:F * i + F, F * j:F * j + F]
                m, n = np.unravel_index(np.argmax(win), win.shape)
                dX[c, F * i + m, F * j + n] += delta[c, i, j]
    return dX


def circulant(c):
    """C_ij = c_{(i-j) mod n}."""
    n = len(c)
    i, j = np.indices((n, n))
    return c[(i - j) % n]


def toeplitz(w, n):
    """The (n+m-1) x n matrix with entries w_{i-j}, Theorem 10.2."""
    m = len(w)
    T = np.zeros((n + m - 1, n))
    for j in range(n):
        T[j:j + m, j] = w
    return T


def receptive_field(layers):
    """Eq. (10.22) for a list of (F, S)."""
    R, jump, out = 1, 1, []
    for F, S in layers:
        R += (F - 1) * jump
        jump *= S
        out.append(R)
    return out


def load_digits(n=1000):
    d = np.load(os.path.join(HERE, "mnist_sample.npz"))
    return d["x"][:n].astype(float) / 255.0, d["y"][:n]


def part_1():
    """Convolution is polynomial multiplication; the Toeplitz matrix."""
    print("=== 1. convolution is polynomial multiplication ===")
    alpha, beta = np.array([1.0, 2, 3]), np.array([4.0, -1, 0.5, 2])
    delta = np.convolve(alpha, beta)
    print("  alpha * beta         :", delta)
    print("  np.polymul (reversed):",
          np.polymul(alpha[::-1], beta[::-1])[::-1])
    T = toeplitz(alpha, len(beta))
    print("  Toeplitz matrix T_alpha, Eq. (10.8):")
    for row in T:
        print("     ", row)
    print("  T_alpha beta         :", T @ beta)
    print("  T_beta alpha         :", toeplitz(beta, 3) @ alpha)


def part_2():
    """The convolution theorem for circulant matrices."""
    rng = np.random.default_rng(2027 + 2)
    print("=== 2. the convolution theorem, n = 8 ===")
    n = 8
    c = np.zeros(n); c[:3] = [1.0, 2, 3]
    x = rng.normal(size=n)
    C = circulant(c)
    chat = np.fft.fft(c)
    Fm = np.fft.fft(np.eye(n)) / np.sqrt(n)           # F_kj = w^(-kj)/sqrt n
    print("  |C - F* diag(c^) F|            :",
          f"{np.abs(C - Fm.conj().T @ np.diag(chat) @ Fm).max():.1e}")
    ev = np.linalg.eigvals(C)
    dist = max(np.abs(ev - z).min() for z in chat)
    print("  eigenvalues of C against FFT(c):", f"{dist:.1e}")
    print("  |FFT(C x) - FFT(c) FFT(x)|     :",
          f"{np.abs(np.fft.fft(C @ x) - chat * np.fft.fft(x)).max():.1e}")
    C2 = circulant(rng.normal(size=n))
    print("  |C1 C2 - C2 C1|, two circulants:",
          f"{np.abs(C @ C2 - C2 @ C).max():.1e}")
    A = rng.normal(size=(n, n))
    print("  |C1 A - A C1|, A a dense matrix:",
          f"{np.abs(C @ A - A @ C).max():.2f}")
    print("  frequency responses |c^_k|, k = 0..4")
    for name, ker in (("mean (1,1,1)/3", [1 / 3, 1 / 3, 1 / 3]),
                      ("difference (-1,0,1)", [-1.0, 0, 1])):
        cc = np.zeros(n); cc[:3] = ker
        print(f"    {name:20s}", np.abs(np.fft.fft(cc))[:5])


def part_3():
    """Padding: valid, same and full."""
    print("=== 3. padding: input of length 7, filter of length 3 ===")
    x7, w3 = np.ones(7), np.ones(3) / 3
    for mode, P in (("valid", 0), ("same", 1), ("full", 2)):
        y = np.convolve(x7, w3, mode=mode)
        print(f"  {mode:5s} P = {P}: length {len(y)}")
        print("     ", " ".join(f"{v:.3f}" for v in y))
    print("  zero padding is visible: the ends of a constant are not 1")


def part_4():
    """Cross-correlation against convolution."""
    print("=== 4. cross-correlation against convolution ===")
    x = np.array([1.0, 2, 4, 7, 11]); w = np.array([1.0, 0, -1])
    corr = np.array([np.dot(w, x[i:i + 3]) for i in range(3)])
    print("  cross-correlation, Eq. (10.13):", corr)
    print("  convolution (valid)           :", np.convolve(x, w, "valid"))
    print("  convolution, flipped filter   :",
          np.convolve(x, w[::-1], "valid"))
    print("  correlate(x, w) = correlate(w, x)?",
          np.allclose(np.correlate(x, w, "full"),
                      np.correlate(w, x, "full")))


def part_5():
    """A 2 x 2 filter on a 3 x 3 input, and the unrolled matrix."""
    print("=== 5. two dimensions and the unrolled matrix ===")
    X = np.arange(1.0, 10).reshape(1, 3, 3)
    W = np.array([[1.0, 2], [3, 4]]).reshape(1, 1, 2, 2)
    print("  Y =", corr2d(X, W)[0].tolist())
    Wp = np.zeros((4, 9))                     # impulse responses, by column
    for q in range(9):
        e = np.zeros(9); e[q] = 1.0
        Wp[:, q] = corr2d(e.reshape(1, 3, 3), W).ravel()
    print("  W' built from nine impulse responses, Eq. (10.19):")
    for row in Wp:
        print("     ", row.astype(int))
    print("  W' X' =", (Wp @ X.ravel()).tolist())
    print(f"  non-zero entries {np.count_nonzero(Wp)} of {Wp.size},",
          f"distinct values {len(np.unique(Wp[Wp != 0]))}")


def part_6():
    """Output sizes, parameter counts and multiplications."""
    print("=== 6. output sizes and parameter counts ===")
    print("    H1   F   S   P    H2   check with corr2d")
    for H1, F, S, P in ((32, 5, 1, 0), (28, 3, 1, 1), (28, 5, 1, 2),
                        (28, 3, 2, 1), (7, 3, 2, 0), (28, 4, 2, 1)):
        H2 = (H1 - F + 2 * P) // S + 1
        Z = corr2d(np.zeros((1, H1, H1)), np.zeros((1, 1, F, F)), S=S, P=P)
        left = (H1 - F + 2 * P) % S
        note = "" if left == 0 else f"   ({left} row(s) never reached)"
        print(f"    {H1:2d}  {F:2d}  {S:2d}  {P:2d}    {H2:2d}   "
              f"{Z.shape[1]:2d}{note}")
    K, Cc, F = 10, 3, 5
    print(f"  Example 10.5: K (C F^2 + 1) = {K * (Cc * F * F + 1)}"
          " parameters")
    print(f"    a dense layer between the same volumes: "
          f"{32 * 32 * 3 * 28 * 28 * 10} weights")
    print("  the network of week 8 on 28 x 28 images:")
    print("    layer                parameters  multiplications")
    rows = (("conv 1 -> 8, F = 3 ", 8 * (1 * 9 + 1), 28 * 28 * 8 * 9),
            ("conv 8 -> 16, F = 3", 16 * (8 * 9 + 1), 14 * 14 * 16 * 72),
            ("dense 784 -> 10    ", 784 * 10 + 10, 784 * 10))
    for name, cnt, mult in rows:
        print(f"    {name}       {cnt:5d}       {mult:7d}")
    npar = sum(r[1] for r in rows)
    nmul = sum(r[2] for r in rows)
    print(f"    total                     {npar:5d}       {nmul:7d}")
    share = 100 * (rows[0][1] + rows[1][1]) / npar
    print(f"    the two convolutions: {share:.1f}"
          f" % of the parameters,")
    print(f"      {100 * (rows[0][2] + rows[1][2]) / nmul:.1f}"
          " % of the multiplications of one forward pass")


def part_7():
    """Equivariance, stride, and the average over the group."""
    rng = np.random.default_rng(2027 + 7)
    print("=== 7. equivariance ===")
    n = 12
    x = rng.normal(size=n); c = np.zeros(n); c[:3] = rng.normal(size=3)
    C = circulant(c)
    print("  periodic signal, n = 12, random filter of length 3")
    for s in (1, 2, 5):
        err = np.abs(C @ np.roll(x, s) - np.roll(C @ x, s)).max()
        print(f"    shift {s}: |C T_s x - T_s C x| = {err:.1e}")
    print("  stride 2 (keep every second output)")
    for s in (1, 2, 3, 4):
        a, b0 = (C @ np.roll(x, s))[::2], (C @ x)[::2]
        best = min(np.abs(a - np.roll(b0, r)).max() for r in range(n // 2))
        print(f"    shift {s}: best match over all output shifts "
              f"{best:.1e}")
    print("  the converse: average a random linear map over the group")
    A6 = rng.normal(size=(6, 6))
    Tm = np.roll(np.eye(6), 1, axis=0)
    Abar = sum(np.linalg.matrix_power(Tm, -s) @ A6
               @ np.linalg.matrix_power(Tm, s) for s in range(6)) / 6
    print(f"    |A T - T A|       = {np.abs(A6 @ Tm - Tm @ A6).max():.2f}")
    print(f"    |Abar T - T Abar| = {np.abs(Abar @ Tm - Tm @ Abar).max():.1e}")
    print(f"    |Abar - circulant(first column)| = "
          f"{np.abs(Abar - circulant(Abar[:, 0])).max():.1e}")
    print("    first column of Abar:")
    print("     ", Abar[:, 0])
    print("    free parameters: 36 -> 6; a filter of length 3: 3")
    return {"A": A6, "Abar": Abar}


def part_8():
    """Max pooling: how much changes when a digit moves one pixel."""
    print("=== 8. max pooling: local invariance on 1000 digits ===")
    xs, _ = load_digits(1000)
    sob = SOBEL
    same_full = same_pool = act_full = act_pool = 0.0
    nf = npool = af = ap = 0
    rel_full, rel_pool = [], []
    for img in xs[:1000]:
        a0 = np.maximum(corr2d(img[None], sob), 0)
        a1 = np.maximum(corr2d(np.roll(img, 1, axis=1)[None], sob), 0)
        p0, p1 = maxpool(a0), maxpool(a1)
        rel_full.append(np.linalg.norm(a1 - a0) / np.linalg.norm(a0))
        rel_pool.append(np.linalg.norm(p1 - p0) / np.linalg.norm(p0))
        for u, v, kind in ((a0, a1, "f"), (p0, p1, "p")):
            eq = np.isclose(u, v)
            act = (u > 0) | (v > 0)
            if kind == "f":
                same_full += eq.sum(); nf += eq.size
                act_full += (eq & act).sum(); af += act.sum()
            else:
                same_pool += eq.sum(); npool += eq.size
                act_pool += (eq & act).sum(); ap += act.sum()
    print("  vertical Sobel filter, ReLU, digit moved one pixel right")
    print("  fraction of values unchanged      all    where active")
    print(f"    feature map 26 x 26          {same_full / nf:.3f}"
          f"      {act_full / af:.3f}")
    print(f"    after 2 x 2 max pooling      {same_pool / npool:.3f}"
          f"      {act_pool / ap:.3f}")
    print("  relative change |a(T x) - a(x)| / |a(x)|, mean over digits")
    print(f"    feature map {np.mean(rel_full):.3f}    "
          f"after max pooling {np.mean(rel_pool):.3f}")
    blur3 = np.ones((1, 1, 3, 3)) / 9
    rel_b = []
    for img in xs[:1000]:
        a0 = corr2d(np.maximum(corr2d(img[None], sob), 0), blur3)
        a1 = corr2d(np.maximum(corr2d(np.roll(img, 1, axis=1)[None], sob),
                               0), blur3)
        rel_b.append(np.linalg.norm(a1 - a0) / np.linalg.norm(a0))
    print(f"    for comparison, a 3 x 3 mean filter (no subsampling) "
          f"{np.mean(rel_b):.3f}")


def part_9():
    """The receptive field: the recursion, and a measurement."""
    rng = np.random.default_rng(2027 + 9)
    print("=== 9. receptive field, Eq. (10.22) ===")
    net = [(3, 1), (2, 2), (3, 1), (2, 2)]
    print("  conv3 - pool2 - conv3 - pool2 :", receptive_field(net))
    vgg = [(3, 1), (3, 1), (2, 2)] * 3
    print("  three blocks conv3-conv3-pool2:")
    print("     ", receptive_field(vgg))
    print("  ten conv3 layers, stride 1    :",
          receptive_field([(3, 1)] * 10)[-1])
    print("  dilated conv3, D = 1, 2, 4, 8 :",
          [1 + sum(2 * 2 ** l for l in range(L)) for L in range(1, 5)])
    # measured: which input pixels change one output of the week-8 network?
    Xi = rng.normal(size=(1, 28, 28))
    W1 = rng.normal(size=(2, 1, 3, 3)); W2 = rng.normal(size=(2, 2, 3, 3))

    def avgpool(X):
        C, H, Wd = X.shape
        return X.reshape(C, H // 2, 2, Wd // 2, 2).mean(axis=(2, 4))

    def features(X, pool):
        a = pool(np.tanh(corr2d(X, W1, P=1)))
        return pool(np.tanh(corr2d(a, W2, P=1)))

    print("  measured: pixels that change output (3,3) of the 7 x 7 map")
    for name, pool in (("average pooling", avgpool), ("max pooling", maxpool)):
        base = features(Xi, pool)[0, 3, 3]
        touched = np.zeros((28, 28), bool)
        for p in range(28):
            for q in range(28):
                Xe = Xi.copy(); Xe[0, p, q] += 1e-3
                touched[p, q] = features(Xe, pool)[0, 3, 3] != base
        rows = np.where(touched.any(axis=1))[0]
        cols = np.where(touched.any(axis=0))[0]
        print(f"    {name:16s} rows {rows[0]}-{rows[-1]}, columns "
              f"{cols[0]}-{cols[-1]}, {touched.sum()} pixels")
        if pool is avgpool:
            touched_avg = touched.copy()
    return {"touched_avg": touched_avg, "touched_max": touched}


def part_10():
    """The gradients of a convolutional layer, and of max pooling."""
    rng = np.random.default_rng(2027 + 10)
    print("=== 10. backpropagation through a convolutional layer ===")
    C_in, K, F, H = 2, 3, 3, 6
    X = rng.normal(size=(C_in, H, H)); W = rng.normal(size=(K, C_in, F, F))
    b = rng.normal(size=K)
    for S, P in ((1, 1), (2, 1), (1, 0)):
        Hp = H if S == 1 else 7                 # exact division for S = 2
        Xs = X if Hp == H else rng.normal(size=(C_in, Hp, Hp))
        Z = corr2d(Xs, W, b, S, P)
        Tt = rng.normal(size=Z.shape)

        def cost(Xa, Wa, ba):
            return 0.5 * np.sum((np.tanh(corr2d(Xa, Wa, ba, S, P)) - Tt) ** 2)

        A = np.tanh(Z)
        d = (A - Tt) * (1 - A ** 2)
        dW, db, dX = corr2d_backward(d, Xs, W, S, P)
        h, worst = 1e-6, []
        for arr, g in ((W, dW), (b, db), (Xs, dX)):
            num = np.zeros_like(arr)
            it = np.nditer(arr, flags=["multi_index"])
            for _ in it:
                j = it.multi_index
                old = arr[j]
                arr[j] = old + h; up = cost(Xs, W, b)
                arr[j] = old - h; dn = cost(Xs, W, b)
                arr[j] = old
                num[j] = (up - dn) / (2 * h)
            worst.append(np.abs(num - g).max() / np.abs(num).max())
        # the adjoint identity <A x, y> = <x, A* y>
        y = rng.normal(size=Z.shape)
        lhs = np.sum(corr2d(Xs, W, None, S, P) * y)
        rhs = np.sum(Xs * corr2d_backward(y, Xs, W, S, P)[2])
        print(f"  S = {S}, P = {P}: input {Hp} -> output {Z.shape[1]}; "
              f"S(H2-1)+F-2P = {S * (Z.shape[1] - 1) + F - 2 * P}")
        print(f"    relative error dW {worst[0]:.1e}  db {worst[1]:.1e}"
              f"  dX {worst[2]:.1e}")
        print(f"    <A x, y> - <x, A* y> = {abs(lhs - rhs):.1e}")
        if S == 1:
            # dX as a correlation of delta with the flipped filter
            Wf = W[:, :, ::-1, ::-1].transpose(1, 0, 2, 3)
            dX2 = corr2d(d, Wf, None, 1, F - 1 - P)
            print(f"    |dX - corr(delta, flipped W), padding {F - 1 - P}| "
                  f"= {np.abs(dX - dX2).max():.1e}")
        else:
            up_d = np.zeros((K, S * (d.shape[1] - 1) + 1,
                             S * (d.shape[2] - 1) + 1))
            up_d[:, ::S, ::S] = d                     # insert S-1 zeros
            Wf = W[:, :, ::-1, ::-1].transpose(1, 0, 2, 3)
            dX2 = corr2d(up_d, Wf, None, 1, F - 1 - P)
            print(f"    |dX - corr(zero-inserted delta, flipped W)| "
                  f"= {np.abs(dX - dX2).max():.1e}")
    Xp = rng.normal(size=(1, 4, 4))
    dp = np.array([[[1.0, 2], [3, 4]]])
    g = maxpool_backward(dp, Xp)
    print("  max pooling, Eq. (10.33): the gradient of a 4 x 4 input")
    for row in g[0]:
        print("     ", row)
    print(f"    non-zero entries {np.count_nonzero(g)}, sum {g.sum():.0f}"
          f" = sum of delta {dp.sum():.0f}")


def part_11():
    """Hand-made filters on a step edge."""
    sob = SOBEL
    print("=== 11. hand-made filters on a step edge ===")
    step = np.zeros((1, 5, 6)); step[0, :, 3:] = 1.0
    hor = sob.transpose(0, 1, 3, 2)
    blur = np.ones((1, 1, 3, 3)) / 9
    print("  image: 0 in columns 0-2, 1 in columns 3-5; middle row of")
    for name, ker in (("vertical Sobel  ", sob), ("horizontal Sobel", hor),
                      ("blur            ", blur)):
        print(f"    {name}", corr2d(step, ker)[0, 1])
    print("  sum of weights: Sobel", int(sob.sum()), " blur",
          f"{blur.sum():.0f}")


def main():
    saved = {"T": toeplitz(np.array([1.0, 2, 3]), 8)}
    for k in range(1, 12):
        if k > 1:
            print()
        res = globals()[f"part_{k}"]()
        if res:
            saved.update(res)
    np.savez(os.path.join(HERE, "convolution_mathematics.npz"), **saved)


if __name__ == "__main__":
    main()

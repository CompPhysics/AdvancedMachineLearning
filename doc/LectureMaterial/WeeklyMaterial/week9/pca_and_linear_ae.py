"""Week 9: principal component analysis and the linear autoencoder.

Every statement of the lecture is evaluated on data, in the order of
the slides and of Sections 12.2-12.4 of the lecture notes.  NumPy
only (scikit-learn is used for one comparison and for the breast-cancer
data of the 2026 lectures, and is optional).

    pca(X, p)                      eigenvalues, loadings U_p, projector
    linear_ae_gradients(X, We, Wd) the cost and its two gradients
    train_linear_ae(X, p, ...)     gradient descent on Eq. (12.8)
    principal_angles(A, B)         angles between two column spaces

Conventions of Chapter 12: the data are the rows of X (N x d), centred;
S = X^T X / N; the code is z = W_e^T x and the reconstruction
xhat = W_d^T z, so that Xhat = X W_e W_d.

Run:  python3 pca_and_linear_ae.py      (about half a minute)
"""
import os

import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=70)
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------- the tools
def pca(X, p):
    """X centred.  Returns all eigenvalues of S = X^T X / N in decreasing
    order, the loadings U_p (d x p) and the projector U_p U_p^T."""
    lam, U = np.linalg.eigh(X.T @ X / len(X))
    lam, U = lam[::-1], U[:, ::-1]
    return lam, U[:, :p], U[:, :p] @ U[:, :p].T


def recon_error(X, A):
    """||X - X A||_F^2 / N, the reconstruction error of Eq. (12.2)."""
    return np.sum((X - X @ A) ** 2) / len(X)


def linear_ae_gradients(X, We, Wd):
    """Cost C = ||X - X We Wd||_F^2 / N and its gradients.
    We: (d, p) encoder, Wd: (p, d) decoder."""
    N = len(X)
    Z = X @ We                          # the codes
    R = Z @ Wd - X                      # Xhat - X
    cost = np.sum(R ** 2) / N
    grad_Wd = 2.0 / N * Z.T @ R
    grad_We = 2.0 / N * X.T @ (R @ Wd.T)
    return cost, grad_We, grad_Wd


def train_linear_ae(X, p, steps, gamma, scale, seed=0):
    """Plain gradient descent from a random start of size `scale`."""
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    We = scale * rng.normal(size=(d, p))
    Wd = scale * rng.normal(size=(p, d))
    costs = np.empty(steps)
    for t in range(steps):
        costs[t], gE, gD = linear_ae_gradients(X, We, Wd)
        We -= gamma * gE
        Wd -= gamma * gD
    return We, Wd, costs


def principal_angles(A, B):
    """Angles (degrees) between the column spaces of A and B."""
    Qa, Qb = np.linalg.qr(A)[0], np.linalg.qr(B)[0]
    s = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), -1, 1)
    return np.degrees(np.arccos(s))


def circulant(c):
    n = len(c)
    i, j = np.indices((n, n))
    return c[(i - j) % n]


# ------------------------------------------------------------ the data
def gaussian_2d(n=10000, seed=2027):
    """The example of the 2026 lectures: mean (-1, 2), covariance
    [[4, 2], [2, 2]]."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal((-1.0, 2.0), [[4.0, 2.0], [2.0, 2.0]], n)


def cancer_data():
    """The Wisconsin breast-cancer data (569 x 30), standardised.
    Returns None without scikit-learn."""
    try:
        from sklearn.datasets import load_breast_cancer
    except ImportError:
        return None
    X = load_breast_cancer().data
    return (X - X.mean(axis=0)) / X.std(axis=0)


def subspace_data(N=600, d=8, seed=9):
    """Points near a three-dimensional subspace of R^8: standard
    deviations 3, 1.7 and 1 along three orthonormal directions, plus
    isotropic noise of standard deviation 0.15.  Centred."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    X = (rng.normal(size=(N, 3)) * [3.0, 1.7, 1.0]) @ Q[:, :3].T
    X += 0.15 * rng.normal(size=(N, d))
    return X - X.mean(axis=0)


def load_digits():
    from mnist_data import load_mnist
    (xtr, _), (xte, _) = load_mnist(flat=True)
    return xtr.astype(float), xte.astype(float)


# ----------------------------------------------------------- the parts
def part_1():
    """PCA by hand on a two-dimensional Gaussian."""
    print("=== 1. PCA by hand: 10000 points of a 2-d Gaussian ===")
    X0 = gaussian_2d()
    mu = X0.mean(axis=0)
    X = X0 - mu
    N = len(X)
    S = X.T @ X / N
    lam, U, _ = pca(X, 2)
    exact = 3 + np.sqrt(5) * np.array([1, -1])
    v1 = np.array([2.0, exact[0] - 4.0])
    v1 /= np.linalg.norm(v1)
    print("  sample mean          ", mu, "  (exact -1, 2)")
    print("  S = X^T X / N        ", S[0], S[1])
    print(f"  np.cov divides by N-1: largest difference "
          f"{np.abs(np.cov(X.T) - S).max():.1e}")
    print("  eigenvalues of S     ", lam)
    print("  of the exact Sigma   ", exact, " (3 +- sqrt 5)")
    ang = np.degrees(np.arccos(abs(U[:, 0] @ v1)))
    print(f"  first direction {U[:, 0]}, {ang:.2f} degrees from exact")
    print(f"  variance along it: {lam[0] / lam.sum():.4f} of the total"
          f"  (exact {exact[0] / 6:.4f})")
    z = X @ U
    print("  covariance of the codes z = U^T x:")
    print("     ", (z.T @ z / N)[0], (z.T @ z / N)[1])
    P1 = U[:, :1] @ U[:, :1].T
    print(f"  error of the rank-one reconstruction {recon_error(X, P1):.6f}"
          f" = lambda_2")
    M2 = X0.T @ X0 / N
    w, V = np.linalg.eigh(M2)
    print("  without centring, X^T X / N is")
    print("     ", M2[0], M2[1])
    print(f"    first direction {V[:, -1]}: not u_1, not the mean")
    print("    (exactly: Sigma + mu mu^T = [[5, 0], [0, 6]])")
    return {"gauss_X": X0[:1500], "gauss_mu": mu, "gauss_U": U,
            "gauss_lam": lam}


def part_2():
    """Three routes to the same PCA; why the SVD is preferred."""
    print("=== 2. three routes to PCA: cancer data, 569 x 30 ===")
    X = cancer_data()
    if X is None:
        print("  scikit-learn is not installed: part skipped")
        return {}
    N = len(X)
    lam, U2, P2 = pca(X, 2)
    Usvd, s, Vt = np.linalg.svd(X, full_matrices=False)
    print(f"  eigenvalues: |lambda_i - sigma_i^2 / N|   "
          f"{np.abs(lam - s ** 2 / N).max():.1e}")
    print(f"  projector, p = 2: |U U^T - V V^T|          "
          f"{np.abs(P2 - Vt[:2].T @ Vt[:2]).max():.1e}")
    from sklearn.decomposition import PCA
    sk = PCA(n_components=2).fit(X)
    Psk = sk.components_.T @ sk.components_
    print(f"  scikit-learn PCA: |projector difference|   "
          f"{np.abs(P2 - Psk).max():.1e}")
    print(f"    its explained_variance_ uses N-1: ratio  "
          f"{sk.explained_variance_[0] / lam[0]:.6f}")
    frac = np.cumsum(lam) / lam.sum()
    print("  variance captured by the first p directions")
    print("    p = 1, 2, 3, 5, 10:",
          " ".join(f"{frac[p - 1]:.3f}" for p in (1, 2, 3, 5, 10)))
    print(f"  condition number of X {s[0] / s[-1]:.1f},"
          f" of X^T X {(s[0] / s[-1]) ** 2:.1f}")
    return {"cancer_lam": lam}


def part_3():
    """Lemma 12.1 (projection is optimal) and Lemma 12.2 (Pythagoras)."""
    print("=== 3. the two lemmas, on the cancer data, p = 2 ===")
    X = cancer_data()
    if X is None:
        print("  scikit-learn is not installed: part skipped")
        return {}
    rng = np.random.default_rng(3)
    N, d = X.shape
    S = X.T @ X / N
    print("  Lemma 12.1: a rank-2 map A against the projector onto")
    print("  its row space          error(A)   error(P)")
    for k in range(4):
        A = rng.normal(size=(d, 2)) @ rng.normal(size=(2, d)) / d
        B = np.linalg.qr(A.T)[0][:, :2]
        print(f"    random A number {k + 1}    {recon_error(X, A):8.3f}"
              f"   {recon_error(X, B @ B.T):8.3f}")
    B = np.linalg.qr(rng.normal(size=(d, 2)))[0]
    lhs = recon_error(X, B @ B.T)
    rhs = np.trace(S) - np.trace(B.T @ S @ B)
    print("  Lemma 12.2 for a random subspace:")
    print(f"    error {lhs:.6f} = Tr S - Tr B^T S B = "
          f"{np.trace(S):.6f} - {np.trace(B.T @ S @ B):.6f}")
    print(f"    difference {abs(lhs - rhs):.1e}")
    lam, U2, P2 = pca(X, 2)
    print(f"  the principal subspace: error {recon_error(X, P2):.6f},"
          f" captured {lam[:2].sum():.6f}")
    return {}


def part_4():
    """Ky Fan: no subspace captures more than the leading eigenvalues."""
    print("=== 4. Ky Fan, Eq. (12.13): 20000 random subspaces, p = 3 ===")
    X = cancer_data()
    if X is None:
        print("  scikit-learn is not installed: part skipped")
        return {}
    rng = np.random.default_rng(4)
    N, d = X.shape
    S = X.T @ X / N
    lam = pca(X, 3)[0]
    vals = np.empty(20000)
    for k in range(len(vals)):
        B = np.linalg.qr(rng.normal(size=(d, 3)))[0]
        vals[k] = np.trace(B.T @ S @ B)
    print(f"  captured variance Tr B^T S B: smallest {vals.min():.3f},")
    print(f"    mean {vals.mean():.3f}, largest {vals.max():.3f}")
    print(f"  the bound lambda_1 + lambda_2 + lambda_3 = "
          f"{lam[:3].sum():.3f} (total {lam.sum():.0f})")
    print(f"  attained by B = U_3: "
          f"{np.trace(pca(X, 3)[1].T @ S @ pca(X, 3)[1]):.3f}")
    return {}


def part_5():
    """Eckart-Young: the truncated SVD, and the same error three ways."""
    print("=== 5. Eckart-Young on the cancer data ===")
    X = cancer_data()
    if X is None:
        print("  scikit-learn is not installed: part skipped")
        return {}
    N = len(X)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    lam = pca(X, 1)[0]
    print("     p   |X - X_p|^2/N   tail of sigma^2/N   tail of lambda")
    for p in (1, 2, 5, 10):
        Xp = (U[:, :p] * s[:p]) @ Vt[:p]
        print(f"    {p:2d}   {np.sum((X - Xp) ** 2) / N:12.6f}   "
              f"{np.sum(s[p:] ** 2) / N:14.6f}   {lam[p:].sum():14.6f}")
    Xp = (U[:, :2] * s[:2]) @ Vt[:2]
    print(f"  X_2 is X projected: |X_2 - X V_2 V_2^T| = "
          f"{np.abs(Xp - X @ Vt[:2].T @ Vt[:2]).max():.1e}")
    return {}


def part_6():
    """A linear autoencoder trained by gradient descent."""
    print("=== 6. a linear autoencoder 8 - 3 - 8, gradient descent ===")
    X = subspace_data()
    N = len(X)
    lam, Up, Pi = pca(X, 3)
    print("  eigenvalues of S:")
    print("     ", " ".join(f"{v:.3f}" for v in lam))
    We, Wd, costs = train_linear_ae(X, 3, steps=20000, gamma=0.02,
                                    scale=0.5, seed=1)
    floor = lam[3:].sum()
    print(f"  cost after 20000 steps    {costs[-1]:.10f}")
    print(f"  PCA error, Eq. (12.14)    {floor:.10f}")
    print(f"  excess over the floor     {costs[-1] - floor:.1e}")
    print("  principal angles to span(U_3), degrees:")
    print("     ", principal_angles(We, Up))
    sv = np.linalg.svd(We @ Wd, compute_uv=False)
    print("  singular values of W_e W_d:")
    print("     ", " ".join(f"{v:.6f}" for v in sv[:3]),
          " then", f"{sv[3]:.1e}")
    print(f"  |W_e W_d - U_3 U_3^T|     {np.abs(We @ Wd - Pi).max():.1e}")
    print(f"  |W_e - U_3|               {np.abs(We - Up).max():.3f}"
          "   (not small)")
    Z = X @ We
    print("  covariance of the autoencoder's codes:")
    for row in Z.T @ Z / N:
        print("     ", row)
    Zp = X @ Up
    print("  covariance of the PCA codes: diagonal",
          np.diag(Zp.T @ Zp / N))
    off = Zp.T @ Zp / N - np.diag(np.diag(Zp.T @ Zp / N))
    print(f"    largest off-diagonal element {np.abs(off).max():.1e}")
    B = np.linalg.qr(We)[0]             # an orthonormal basis of span(W_e)
    mu, V = np.linalg.eigh(B.T @ (X.T @ X / N) @ B)
    print("  the directions, recovered afterwards: diagonalise B^T S B")
    print("  (3 x 3) with B = qr(W_e):", mu[::-1])
    align = np.abs(np.sum((B @ V[:, ::-1]) * Up, axis=0))
    print(f"    |u_i . (B v_i)| = {align}")
    return {"ae_costs": costs, "ae_floor": floor, "ae_lam": lam}


def part_7():
    """The landscape: saddles, and the staircase from a small start."""
    print("=== 7. the landscape of the linear autoencoder ===")
    X = subspace_data()
    lam, _, _ = pca(X, 8)
    U = np.linalg.eigh(X.T @ X / len(X))[1][:, ::-1]
    idx = [0, 1, 3]                        # the wrong set: 1, 2 and 4
    We, Wd = U[:, idx].copy(), U[:, idx].T.copy()
    c, gE, gD = linear_ae_gradients(X, We, Wd)
    print("  at the projector onto eigenvectors 1, 2 and 4:")
    print(f"    cost {c:.6f} = the sum of the other eigenvalues, "
          f"{lam.sum() - lam[idx].sum():.6f}")
    gmax = max(np.abs(gE).max(), np.abs(gD).max())
    print(f"    largest gradient element {gmax:.1e}  (a critical point)")
    print("  rotating eigenvector 4 towards 3 by the angle theta:")
    print("    theta    cost       c - sin^2(theta) (lambda_3 - lambda_4)")
    for th in (0.1, 0.3, np.pi / 2):
        B = U[:, idx].copy()
        B[:, 2] = np.cos(th) * U[:, 3] + np.sin(th) * U[:, 2]
        print(f"    {th:.3f}   {recon_error(X, B @ B.T):.6f}   "
              f"{c - np.sin(th) ** 2 * (lam[2] - lam[3]):.6f}")
    print("  a direction of descent: the point is a saddle")
    print("  gradient descent from a start of size eps = 1e-4,")
    print("  gamma = 0.02; mode i grows by 1 + 2 gamma lambda_i per step:")
    esc = np.log(1e4) / np.log(1 + 2 * 0.02 * lam[:3])
    print("    steps to grow from eps to 1:",
          " ".join(f"{e:.0f}" for e in esc))
    We, Wd, costs = train_linear_ae(X, 3, steps=1400, gamma=0.02,
                                    scale=1e-4, seed=1)
    tails = [lam[k:].sum() for k in range(4)]
    print("    plateaus predicted at the tails sum_{i>k} lambda_i:")
    print("     ", " ".join(f"{t:.4f}" for t in tails))
    print("    step    cost")
    for t in (0, 30, 60, 90, 120, 160, 200, 250, 300, 1399):
        print(f"    {t:4d}   {costs[t]:.4f}")
    return {"stair_costs": costs, "stair_tails": np.array(tails)}


def part_8():
    """PCA of the MNIST digits."""
    print("=== 8. PCA of MNIST: 60000 images, d = 784 ===")
    xtr, xte = load_digits()
    mean = xtr.mean(axis=0)
    X, Xte = xtr - mean, xte - mean
    lam, U, _ = pca(X, 784)
    frac = np.cumsum(lam) / lam.sum()
    print("  directions needed for 80, 90, 95 and 99 % of the variance:")
    print("     ", [int(np.searchsorted(frac, f) + 1)
                   for f in (0.80, 0.90, 0.95, 0.99)])
    print(f"  pixels that never vary: {int(np.sum(X.std(axis=0) == 0))}"
          f"; eigenvalues below 1e-10: {int(np.sum(lam < 1e-10))}")
    print("  mean squared error per pixel of the rank-p reconstruction")
    print("      p    training set (tail / 784)    test set")
    for p in (2, 8, 16, 32, 64, 128):
        Up = U[:, :p]
        te = np.mean((Xte - Xte @ Up @ Up.T) ** 2)
        print(f"    {p:3d}        {lam[p:].sum() / 784:.5f}"
              f"                {te:.5f}")
    img = Xte[:8]
    rec = {p: img @ U[:, :p] @ U[:, :p].T + mean for p in (2, 16, 64)}
    return {"mnist_lam": lam, "mnist_U": U[:, :10], "mnist_mean": mean,
            "mnist_img": img + mean, "mnist_rec2": rec[2],
            "mnist_rec16": rec[16], "mnist_rec64": rec[64]}


def part_9():
    """PCA of a translation-invariant ensemble gives Fourier modes."""
    print("=== 9. PCA and symmetry: all cyclic shifts of 50 signals ===")
    rng = np.random.default_rng(9)
    n, M = 32, 50
    base = np.cumsum(rng.normal(size=(M, n)), axis=1)      # random walks
    base -= base.mean(axis=1, keepdims=True)
    X = np.concatenate([np.roll(base, s, axis=1) for s in range(n)])
    S = X.T @ X / len(X)
    print(f"  {len(X)} samples of length {n}; mean of every column "
          f"{np.abs(X.mean(axis=0)).max():.1e}")
    print(f"  |S - circulant(first column of S)| = "
          f"{np.abs(S - circulant(S[:, 0])).max():.1e}")
    lam, U, _ = pca(X, n)
    power = np.mean(np.abs(np.fft.fft(base, axis=1)) ** 2, axis=0) / n
    print(f"  eigenvalues against the mean power spectrum: "
          f"{np.abs(np.sort(power)[::-1] - lam).max():.1e}")
    k = np.arange(n)
    for j in (0, 2, 4):
        spec = np.abs(np.fft.fft(U[:, j]))
        kk = int(np.argmax(spec[:n // 2 + 1]))
        share = (spec[kk] ** 2 + spec[-kk] ** 2) / np.sum(spec ** 2)
        print(f"  direction {j + 1}: {100 * share:.1f} % of its norm at "
              f"frequency k = {kk}")
    print("  the principal directions are plane waves (week 7)")
    return {"shift_S": S, "shift_U": U[:, :5], "shift_lam": lam,
            "shift_power": power}


def main():
    saved = {}
    for k in range(1, 10):
        if k > 1:
            print()
        saved.update(globals()[f"part_{k}"]())
    np.savez(os.path.join(HERE, "pca_and_linear_ae.npz"), **saved)


if __name__ == "__main__":
    main()

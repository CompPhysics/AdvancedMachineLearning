"""Week 10: what a nonlinear autoencoder does that PCA cannot, and what
the regularisers do.  Small data, our own code (ae_layers.py), NumPy.

  1. a helix in R^3: PCA against a 3-16-p-16-3 autoencoder
     (the experiment of Table 12.1 of the lecture notes)
  2. the local reconstruction operator J_r = J_g J_f, Eq. (12.16):
     a projector onto the tangent, chosen afresh at every point
  3. denoising is contraction, Proposition 12.8 and Eq. (12.21), with the
     expectation over the noise computed by Gauss-Hermite quadrature
  4. a denoising autoencoder learns the score, Eq. (12.18): the linear
     Gaussian case exactly, and a mixture of Gaussians with an
     overcomplete network
  5. probabilistic PCA: the noise variance from the discarded
     eigenvalues, Eq. (12.24), and the code width from the likelihood

Run:  python3 beyond_pca.py      (about one minute)
"""
import numpy as np
from ae_layers import Autoencoder, Dense, Tanh, Adam, dense_autoencoder


# ------------------------------------------------------------------ the data
def spiral(n, noise=0.03, seed=0):
    """Points on a helix of one and a half turns, with isotropic noise;
    t in [0, 1] is the position along the curve."""
    r = np.random.default_rng(seed)
    t = r.uniform(0, 1, n)
    X = np.column_stack([np.cos(3 * np.pi * t), np.sin(3 * np.pi * t),
                         2.0 * t])
    return X + noise * r.normal(size=X.shape), t


def helix_tangent(t):
    T = np.column_stack([-3 * np.pi * np.sin(3 * np.pi * t),
                         3 * np.pi * np.cos(3 * np.pi * t),
                         2.0 * np.ones_like(t)])
    return T / np.linalg.norm(T, axis=1, keepdims=True)


def helix_data():
    X, t = spiral(800)
    Xte, tte = spiral(400, seed=7)
    mu = X.mean(axis=0)
    return X - mu, t, Xte - mu, tte


MIX_MEANS = np.array([[-1.5, 0.0], [1.5, 0.0], [0.0, 2.0]])
MIX_STD = 0.35


def mixture(n, seed=0):
    """Three round Gaussians in the plane, equal weights."""
    r = np.random.default_rng(seed)
    k = r.integers(0, 3, n)
    return MIX_MEANS[k] + MIX_STD * r.normal(size=(n, 2))


def mixture_score(X, sigma):
    """The exact score grad log p_sigma of the mixture smoothed by
    Gaussian noise of standard deviation sigma."""
    s2 = MIX_STD ** 2 + sigma ** 2
    diff = X[:, None, :] - MIX_MEANS[None]              # (n, 3, 2)
    logw = -0.5 * np.sum(diff ** 2, axis=2) / s2
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return -np.sum(w[:, :, None] * diff, axis=1) / s2


def subspace_split(N=1200, d=8, seed=9):
    """The data of week 9 (three directions with standard deviations 3,
    1.7 and 1 in R^8, noise 0.15), split in two halves."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    X = (rng.normal(size=(N, 3)) * [3.0, 1.7, 1.0]) @ Q[:, :3].T
    X += 0.15 * rng.normal(size=(N, d))
    X = X - X[:N // 2].mean(axis=0)
    return X[:N // 2], X[N // 2:]


# ----------------------------------------------------------------- the tools
def pca_projector(X, p):
    lam, U = np.linalg.eigh(X.T @ X / len(X))
    Up = U[:, ::-1][:, :p]
    return Up @ Up.T, lam[::-1], Up


def err(X, Xhat):
    return float(np.sum((X - Xhat) ** 2) / len(X))


def helix_autoencoder(p, seed):
    return dense_autoencoder(3, (16,), p, activation=Tanh, seed=seed)


def train_helix(p, seed, X, epochs=600):
    ae = helix_autoencoder(p, seed)
    ae.fit(X, epochs=epochs, batch=32, optimizer=Adam(5e-3), verbose=False)
    return ae


def laplacian(ae, x, h=1e-3):
    """The Laplacian of every component of r at x, by central
    differences."""
    r0 = ae.reconstruct(x[None])[0]
    lap = np.zeros_like(r0)
    for j in range(x.size):
        e = np.zeros(x.size)
        e[j] = h
        lap += (ae.reconstruct((x + e)[None])[0] - 2 * r0
                + ae.reconstruct((x - e)[None])[0]) / h ** 2
    return lap


def denoising_cost_exact(ae, x, sigma, n=24):
    """E |x - r(x + sigma xi)|^2 over xi ~ N(0, I) in three dimensions,
    by a tensor Gauss-Hermite rule with n^3 points."""
    t, w = np.polynomial.hermite.hermgauss(n)
    t, w = np.sqrt(2.0) * t, w / np.sqrt(np.pi)
    G = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    R = ae.reconstruct(x[None] + sigma * G, batch=len(G))
    return float(W @ np.sum((x[None] - R) ** 2, axis=1))


# ----------------------------------------------------------------- the parts
def part_1():
    X, t, Xte, tte = helix_data()
    print("=== 1. a helix in R^3: PCA against a 3-16-p-16-3 autoencoder ===")
    print(f"  800 training and 400 test points; total variance per "
          f"point {err(X, 0 * X):.4f}")
    print("   p  method                  train    test   test, range")
    keep = {}
    for p in (1, 2):
        Pi = pca_projector(X, p)[0]
        print(f"   {p}  {'PCA':22s}{err(X, X @ Pi):8.4f}"
              f"{err(Xte, Xte @ Pi):8.4f}")
        runs = []
        for seed in range(3):
            ae = train_helix(p, seed, X)
            runs.append((ae.mse(X), ae.mse(Xte)))
            if seed == 0:
                keep[p] = ae
        a = np.array(runs)
        print(f"   {p}  {'autoencoder, 3 seeds':22s}{a[:, 0].mean():8.4f}"
              f"{a[:, 1].mean():8.4f}   {a[:, 1].min():.4f} to "
              f"{a[:, 1].max():.4f}")
    ae = keep[1]
    z = ae.codes(X)[:, 0]
    med = np.array([np.median(z[(t >= a) & (t < a + 0.02)])
                    for a in np.arange(0, 1, 0.02)])
    jumps = int(np.sum(np.abs(np.diff(med)) > 0.3 * np.ptp(z)))
    print("  the code z of the p = 1 autoencoder (seed 0) against the")
    print(f"  position t on the curve: rank correlation "
          f"{abs(spearman(z, t)):.2f}, and {jumps} jumps")
    print("  of more than 0.3 of its range between neighbouring t")
    return {"hx_X": X, "hx_t": t, "hx_rec": ae.reconstruct(X), "hx_z": z,
            "hx_pca": X @ pca_projector(X, 1)[0]}, keep


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def local_operator(ae, Xte, tan, p):
    """For every test point: the largest |eigenvalue| and the largest
    singular value of J_r, and the angles (degrees) between the tangent
    of the helix and the range and the row space of J_r."""
    rows = []
    for x, tv in zip(Xte, tan):
        J = ae.jacobian(x)
        U, s, Vt = np.linalg.svd(J)
        rows.append((np.abs(np.linalg.eigvals(J)).max(), s[0],
                     angle_to(tv, U[:, :p]), angle_to(tv, Vt[:p].T)))
    return np.array(rows)


def angle_to(v, basis):
    """The angle between a unit vector and the span of an orthonormal
    basis."""
    return np.degrees(np.arccos(min(np.linalg.norm(basis.T @ v), 1.0)))


def part_2(models):
    X, t, Xte, tte = helix_data()
    tan = helix_tangent(tte)
    print("=== 2. the local reconstruction operator J_r = J_g J_f ===")
    print("  test error, and medians over the 400 test points of the")
    print("  largest |eigenvalue| and singular value of J_r and of the")
    print("  angles between the tangent of the helix and the range (where")
    print("  J_r sends) and the row space (what J_r listens to) of J_r")
    print("   model                     test  |eig|  s_max  range  "
          "row sp.")
    Up = pca_projector(X, 1)[2]
    ang = np.array([angle_to(tv, Up) for tv in tan])
    Pi = Up @ Up.T
    print(f"   {'PCA, p = 1':24s}{err(Xte, Xte @ Pi):7.3f}{1.0:6.2f}"
          f"{1.0:7.2f}{np.median(ang):7.1f}{np.median(ang):8.1f} deg")
    noisy = helix_autoencoder(1, seed=0)
    noisy.fit(X, epochs=600, batch=32, optimizer=Adam(5e-3), noise=0.1,
              verbose=False)
    out = {}
    for name, ae, p in (("autoencoder, p = 1", models[1], 1),
                        ("  trained with noise 0.1", noisy, 1),
                        ("autoencoder, p = 2", models[2], 2)):
        R = local_operator(ae, Xte, tan, p)
        m = np.median(R, axis=0)
        print(f"   {name:24s}{ae.mse(Xte):7.3f}{m[0]:6.2f}{m[1]:7.2f}"
              f"{m[2]:7.1f}{m[3]:8.1f} deg")
        out[name.strip()] = R
    print("  PCA: one orthogonal projector for all points.  The")
    print("  autoencoder: a rank-p map with eigenvalue 1 at every point,")
    print("  whose range follows the curve.  It is an oblique projector")
    print("  (s_max > 1) until noise makes it listen along the tangent")
    return {"jr_plain": out["autoencoder, p = 1"],
            "jr_noisy": out["trained with noise 0.1"],
            "jr_angpca": ang, "jr_t": tte}


def part_3(models):
    X, t, Xte, tte = helix_data()
    print("=== 3. denoising is contraction: the terms of Eq. (12.21) ===")
    print("  E|x - r(x + s xi)|^2  against  A = |x - r|^2 + s^2 |J_r|_F^2")
    print("  and  B = A - s^2 (x - r) . Laplacian(r), Eq. (12.21)")
    ae, x = helix_autoencoder(2, seed=5), Xte[0]
    r, J = ae.reconstruct(x[None])[0], ae.jacobian(x)
    res2, jf2 = np.sum((x - r) ** 2), np.sum(J ** 2)
    cross = (x - r) @ laplacian(ae, x)
    print("  (a) an untrained 3-16-2-16-3 network, one point x:")
    print(f"      |x - r|^2 = {res2:.4f}, |J_r|_F^2 = {jf2:.4f},")
    print(f"      (x - r).Lap r = {cross:+.4f}")
    print("        s      exact E      exact - A    exact - B")
    for s in (0.2, 0.1, 0.05, 0.025):
        E = denoising_cost_exact(ae, x, s)
        A = res2 + s ** 2 * jf2
        print(f"      {s:5.3f}{E:13.8f}{E - A:13.2e}"
              f"{E - A + s ** 2 * cross:13.2e}")
    print("      halving s divides exact - A by about 4: a term of order")
    print("      s^2 is missing; exact - B by about 16: the rest is s^4")
    ae = models[2]
    R = ae.reconstruct(Xte)
    res2 = np.sum((Xte - R) ** 2, axis=1)
    jf2 = np.array([np.sum(ae.jacobian(x) ** 2) for x in Xte])
    cross = np.array([(x - r) @ laplacian(ae, x) for x, r in zip(Xte, R)])
    print("  (b) the trained p = 2 autoencoder of part 1, means over the")
    print("      400 test points:")
    print(f"      |x - r|^2 = {res2.mean():.5f}, |J_r|_F^2 = "
          f"{jf2.mean():.3f},")
    print(f"      (x - r).Lap r = {cross.mean():+.3f}")
    print("        s     exact E    s^2 |J_r|^2  -s^2 (x-r).Lap r"
          "  exact - B")
    for s in (0.02, 0.01, 0.005):
        E = np.mean([denoising_cost_exact(ae, x, s, n=12) for x in Xte])
        a, b = s ** 2 * jf2.mean(), -s ** 2 * cross.mean()
        print(f"      {s:5.3f}{E:11.6f}{a:13.6f}{b:15.6f}"
              f"{E - res2.mean() - a - b:12.1e}")


def part_4():
    print("=== 4. a denoising autoencoder learns the score, Eq. (12.18) ===")
    # (a) linear and Gaussian: the optimum in closed form
    rng = np.random.default_rng(4)
    Sigma = np.array([[4.0, 2.0], [2.0, 2.0]])
    X = rng.multivariate_normal((0, 0), Sigma, 4000)
    print("  (a) Gaussian data, covariance [[4, 2], [2, 2]], linear 2-2-2")
    print("      network; the optimum is R = Sigma (Sigma + s^2 I)^-1,")
    print("      and (R - I) / s^2 = -(Sigma + s^2 I)^-1 is the score")
    print("      matrix of the smoothed density")
    print("        s    |R_trained - R|   |(R - I)/s^2 + Sigma^-1|")
    for s in (1.0, 0.5, 0.25):
        ae = dense_autoencoder(2, (), 2, seed=0)
        ae.fit(X, epochs=150, batch=100, optimizer=Adam(2e-3), noise=s,
               verbose=False)
        R = ae.jacobian(np.zeros(2))                 # the linear map
        Rex = Sigma @ np.linalg.inv(Sigma + s ** 2 * np.eye(2))
        gap = np.abs((Rex - np.eye(2)) / s ** 2 + np.linalg.inv(Sigma)).max()
        print(f"      {s:5.2f}{np.abs(R - Rex).max():14.3f}{gap:22.3f}")
    print("      in the eigenbasis of Sigma: R shrinks direction i by")
    print("      lam_i / (lam_i + s^2), the Wiener filter")
    # (b) a mixture, an overcomplete nonlinear network
    s = 0.3
    X = mixture(6000, seed=1)
    Xte = mixture(2000, seed=2) + s * np.random.default_rng(3).normal(
        size=(2000, 2))
    exact = mixture_score(Xte, s)
    print("  (b) three Gaussians in the plane, network 2-64-64-2 (the")
    print(f"      code is wider than the data), s = {s}")
    print("        training         |r(x) - x|, mean  "
          "cosine with score")
    out = {}
    for name, noise in (("without noise", 0.0), ("with noise s", s)):
        ae = Autoencoder((2,), seed=0)
        ae.encoder(Dense(64), Tanh(), Dense(64), Tanh()).decoder(Dense(2))
        ae.fit(X, epochs=300, batch=64, optimizer=Adam(1e-3), noise=noise,
               verbose=False)
        disp = ae.reconstruct(Xte) - Xte
        cos = np.sum(disp * exact, axis=1) / (
            np.linalg.norm(disp, axis=1) * np.linalg.norm(exact, axis=1))
        print(f"        {name:17s}{np.linalg.norm(disp, axis=1).mean():12.4f}"
              f"{np.median(cos):17.3f}")
        out[name] = ae
    ae = out["with noise s"]
    disp = ae.reconstruct(Xte) - Xte
    rel = np.linalg.norm(disp / s ** 2 - exact) / np.linalg.norm(exact)
    print("      (r(x) - x) / s^2 against the exact score of the smoothed")
    print(f"      density, relative error over 2000 points: {rel:.3f}")
    g = np.linspace(-3, 3, 19)
    G = np.stack(np.meshgrid(g, g + 1.0), axis=-1).reshape(-1, 2)
    return {"sc_X": X[:1500], "sc_grid": G,
            "sc_learned": (ae.reconstruct(G) - G) / s ** 2,
            "sc_exact": mixture_score(G, s),
            "sc_plain": (out["without noise"].reconstruct(G) - G) / s ** 2}


def part_5():
    X, Xte = subspace_split()
    d = X.shape[1]
    lam, U = np.linalg.eigh(X.T @ X / len(X))
    lam, U = lam[::-1], U[:, ::-1]
    Ste = Xte.T @ Xte / len(Xte)
    print("=== 5. probabilistic PCA on the data of week 9 (d = 8) ===")
    print("  the noise has variance 0.15^2 = 0.0225 in every direction")
    print("   p   sigma^2, Eq. (12.24)   test error   log-likelihood (test)")
    rows = []
    for p in range(0, d):
        s2 = lam[p:].mean()
        W = U[:, :p] * np.sqrt(np.maximum(lam[:p] - s2, 0.0))
        C = W @ W.T + s2 * np.eye(d)
        ll = -0.5 * (d * np.log(2 * np.pi) + np.linalg.slogdet(C)[1]
                     + np.trace(np.linalg.solve(C, Ste)))
        e = np.trace(Ste) - np.trace(U[:, :p].T @ Ste @ U[:, :p])
        rows.append((p, s2, e, ll))
        print(f"   {p}{s2:17.4f}{e:17.4f}{ll:17.4f}")
    best = max(rows, key=lambda r: r[3])[0]
    print("  the reconstruction error falls with every p; the likelihood")
    print(f"  of new data is largest at p = {best}")
    return {"pp_rows": np.array(rows)}


def main():
    saved, models = part_1()
    print()
    saved.update(part_2(models))
    print()
    part_3(models)
    print()
    saved.update(part_4())
    print()
    saved.update(part_5())
    np.savez("beyond_pca.npz", **saved)


if __name__ == "__main__":
    main()

"""The experiments of Section "Operator learning" of Chapter 9.

The problem is the stationary diffusion equation with a variable coefficient,

    -(a(x) u'(x))' = 1  on (0, 1),      u(0) = u(1) = 0,

and the object to be learned is the solution operator  G: a -> u.  The
coefficient is a random field a = exp(g) with g a smooth Gaussian field, and
in one dimension the exact solution is a quadrature, so that training and
test data cost nothing.  Four approximations of G are compared:

  1. POD + linear regression: the snapshots are compressed by the singular
     value decomposition and the coefficients are fitted linearly;
  2. POD + network: the same basis, the coefficients from a dense network;
  3. DeepONet: a branch network for the coefficients and a trunk network for
     a basis that is learned together with them;
  4. a Fourier neural operator.

It then tests what a learned operator has to be tested on: other
resolutions, other input distributions, the dependence on the amount of
data, and the cost.  The last experiment pushes a distribution of
coefficients through the learned operator (used in the section on generative
learning).

Run:  python3 operator_learning.py > operator_learning.txt   (about ten
minutes on two cores; it also writes operator_learning.npz for the figures)
"""
import os
import time
import numpy as np
import jax
import jax.numpy as jnp

from pinn_extensions import init_mlp, train

jax.config.update("jax_enable_x64", True)

K_MODES, DECAY = 8, 1.5          # the random field g
SIGMA = 0.5                      # its amplitude in the training distribution
U_SCALE = 8.0                    # u is of size 1/8: train on 8 u
XFINE = np.linspace(0.0, 1.0, 4097)


# ----------------------------------------------------------------------
# Data: random coefficients and the exact solution operator
# ----------------------------------------------------------------------
def sample_g(n, rng, sigma=SIGMA):
    """Coefficients of n smooth Gaussian random fields
    g(x) = sigma sum_k (alpha_k cos 2 pi k x + beta_k sin 2 pi k x) / k^1.5."""
    k = np.arange(1, K_MODES + 1)
    return sigma * rng.standard_normal((n, 2, K_MODES)) / k ** DECAY


def evaluate_g(coef, x):
    k = np.arange(1, K_MODES + 1)
    arg = 2 * np.pi * np.outer(x, k)                       # (m, K)
    return coef[:, 0] @ np.cos(arg).T + coef[:, 1] @ np.sin(arg).T


def solve_exact(coef):
    """u on the fine grid for every field: a u' = c - x, u(0) = u(1) = 0, so
    u(x) = int_0^x (c - s)/a(s) ds with c fixed by u(1) = 0."""
    a = np.exp(evaluate_g(coef, XFINE))
    h = XFINE[1] - XFINE[0]

    def cumtrapz(y):
        out = np.zeros_like(y)
        out[:, 1:] = np.cumsum(0.5 * (y[:, 1:] + y[:, :-1]) * h, axis=1)
        return out

    I0, I1 = cumtrapz(1 / a), cumtrapz(XFINE / a)
    c = I1[:, -1:] / I0[:, -1:]
    return c * I0 - I1


def grid(m):
    """m cell centres of [0, 1]; the same rule at every resolution."""
    return (np.arange(m) + 0.5) / m


def make_data(n, seed, m=64, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    coef = sample_g(n, rng, sigma)
    x = grid(m)
    G = evaluate_g(coef, x)                                # log a, (n, m)
    Uf = solve_exact(coef)
    U = np.stack([np.interp(x, XFINE, u) for u in Uf])
    return coef, G, U_SCALE * U


def rel_l2(pred, true):
    """Mean over the test functions of the relative L2 error."""
    return float(np.mean(np.linalg.norm(pred - true, axis=1)
                         / np.linalg.norm(true, axis=1)))


# ----------------------------------------------------------------------
# 1 and 2: proper orthogonal decomposition
# ----------------------------------------------------------------------
def pod(U, r):
    mean = U.mean(axis=0)
    _, s, Vt = np.linalg.svd(U - mean, full_matrices=False)
    return mean, Vt[:r].T, s                               # basis (m, r)


def pod_linear(Gtr, Utr, Gte, Ute, r=16, ridge=1e-6):
    mean, W, s = pod(Utr, r)
    C = (Utr - mean) @ W
    A = np.hstack([Gtr, np.ones((len(Gtr), 1))])
    B = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ C)
    pred = np.hstack([Gte, np.ones((len(Gte), 1))]) @ B @ W.T + mean
    proj = (Ute - mean) @ W @ W.T + mean                   # best in the basis
    return rel_l2(pred, Ute), rel_l2(proj, Ute), s


def dense(params, x, act=jnp.tanh):
    """A dense network with a vector output (the mlp of pinn_extensions
    returns a scalar)."""
    a = x
    for W, b in params[:-1]:
        a = act(a @ W + b)
    W, b = params[-1]
    return a @ W + b


def minibatch(key0, i, n, size):
    return jax.random.choice(jax.random.fold_in(key0, i), n, (size,),
                             replace=False)


def pod_network(Gtr, Utr, Gte, Ute, r=16, steps=10000, seed=1, width=128):
    mean, W, _ = pod(Utr, r)
    mean, W = jnp.asarray(mean), jnp.asarray(W)
    Gj, Uj = jnp.asarray(Gtr), jnp.asarray(Utr)
    params = init_mlp([Gtr.shape[1], width, width, r], seed)
    key0 = jax.random.PRNGKey(seed)
    model = lambda p, G: dense(p, G) @ W.T + mean

    def loss(p, i):
        idx = minibatch(key0, i, len(Gj), 100)
        return jnp.mean((model(p, Gj[idx]) - Uj[idx]) ** 2)

    p = train(loss, params, steps)
    return rel_l2(np.asarray(model(p, jnp.asarray(Gte))), Ute)


# ----------------------------------------------------------------------
# 3: DeepONet
# ----------------------------------------------------------------------
N_FOURIER = 4                    # Fourier features of x in the trunk


def trunk_features(x, fourier=True):
    """What the trunk network sees: x itself, or x together with
    sin(2 pi k x) and cos(2 pi k x), k = 1..4 (Section 9.13.1)."""
    if not fourier:
        return (2 * x - 1)[:, None]
    arg = 2 * jnp.pi * jnp.outer(x, jnp.arange(1, N_FOURIER + 1))
    return jnp.concatenate([(2 * x - 1)[:, None], jnp.sin(arg),
                            jnp.cos(arg)], 1)


def deeponet_init(m, r=32, width=128, seed=1, fourier=True):
    d_trunk = 1 + 2 * N_FOURIER if fourier else 1
    return {"branch": init_mlp([m, width, width, r], seed),
            "trunk": init_mlp([d_trunk, width, width, r], seed + 1)}


def deeponet(p, G, x):
    """G: (n, m) sampled inputs, x: (q,) output points.  Returns (n, q):
    sum_j b_j(a) t_j(x), times 4x(1-x) for the boundary conditions."""
    fourier = p["trunk"][0][0].shape[0] > 1
    b = dense(p["branch"], G)                              # (n, r)
    t = dense(p["trunk"], trunk_features(x, fourier))      # (q, r)
    return (b @ t.T) * (4 * x * (1 - x))


def train_deeponet(Gtr, Utr, steps=30000, seed=1, r=32, fourier=True):
    m = Gtr.shape[1]
    x = jnp.asarray(grid(m))
    Gj, Uj = jnp.asarray(Gtr), jnp.asarray(Utr)
    key0 = jax.random.PRNGKey(seed)

    def loss(p, i):
        idx = minibatch(key0, i, len(Gj), min(100, len(Gj)))
        return jnp.mean((deeponet(p, Gj[idx], x) - Uj[idx]) ** 2)

    return train(loss, deeponet_init(m, r, seed=seed, fourier=fourier), steps)


# ----------------------------------------------------------------------
# 4: Fourier neural operator
# ----------------------------------------------------------------------
def fno_init(width=32, modes=12, layers=4, seed=1):
    rng = np.random.default_rng(seed)
    g = lambda *s: jnp.asarray(rng.standard_normal(s))
    p = {"lift": (g(2, width) / np.sqrt(2), jnp.zeros(width)),
         "proj": [(g(width, width) / np.sqrt(width), jnp.zeros(width)),
                  (g(width, 1) / np.sqrt(width), jnp.zeros(1))],
         "layers": []}
    for _ in range(layers):
        p["layers"].append({
            "W": g(width, width) / np.sqrt(width), "b": jnp.zeros(width),
            "Rr": g(modes, width, width) / width,
            "Ri": g(modes, width, width) / width})
    return p


def fno_one(p, gvals):
    """One input function sampled on m cell centres -> u on the same grid."""
    m = gvals.shape[0]
    x = (jnp.arange(m) + 0.5) / m
    v = jnp.stack([gvals, x], 1) @ p["lift"][0] + p["lift"][1]   # (m, w)
    n_layers = len(p["layers"])
    for l, lay in enumerate(p["layers"]):
        modes = lay["Rr"].shape[0]
        vf = jnp.fft.rfft(v, axis=0, norm="forward")[:modes]     # (k, w)
        of = jnp.einsum("kio,ki->ko", lay["Rr"] + 1j * lay["Ri"], vf)
        full = jnp.zeros((m // 2 + 1, v.shape[1]), dtype=of.dtype)
        full = full.at[:modes].set(of)
        v = v @ lay["W"] + lay["b"] + jnp.fft.irfft(full, n=m, axis=0,
                                                    norm="forward")
        if l < n_layers - 1:
            v = jax.nn.gelu(v)
    h = jax.nn.gelu(v @ p["proj"][0][0] + p["proj"][0][1])
    return (h @ p["proj"][1][0] + p["proj"][1][1])[:, 0] * (4 * x * (1 - x))


fno = jax.vmap(fno_one, in_axes=(None, 0))


def train_fno(Gtr, Utr, steps=4000, seed=1):
    Gj, Uj = jnp.asarray(Gtr), jnp.asarray(Utr)
    key0 = jax.random.PRNGKey(seed)

    def loss(p, i):
        idx = minibatch(key0, i, len(Gj), min(50, len(Gj)))
        return jnp.mean((fno(p, Gj[idx]) - Uj[idx]) ** 2)

    return train(loss, fno_init(seed=seed), steps)


def n_parameters(p):
    return sum(x.size for x in jax.tree_util.tree_leaves(p))


if __name__ == "__main__":
    out = {}
    N_TRAIN, N_TEST, M = 1000, 200, 64
    _, Gtr, Utr = make_data(N_TRAIN, seed=0)
    cte, Gte, Ute = make_data(N_TEST, seed=1)
    x = grid(M)
    print("Operator learning for -(a u')' = 1, a = exp(g): "
          f"{N_TRAIN} training")
    print(f"and {N_TEST} test functions on {M} grid points")
    amax = np.exp(Gtr).max(axis=1) / np.exp(Gtr).min(axis=1)
    print(f"contrast max a / min a: median {np.median(amax):.1f}, "
          f"largest {amax.max():.0f}")

    e_lin, e_proj, s = pod_linear(Gtr, Utr, Gte, Ute)
    print("\n1. Mean relative L2 error on the test functions")
    print(f"   best possible in 16 POD modes     {e_proj:.2e}")
    print(f"   POD + linear regression           {e_lin:.2e}")
    e_podnet = pod_network(Gtr, Utr, Gte, Ute)
    print(f"   POD + network                     {e_podnet:.2e}", flush=True)
    p_plain = train_deeponet(Gtr, Utr, fourier=False)
    e_plain = rel_l2(np.asarray(deeponet(p_plain, jnp.asarray(Gte),
                                         jnp.asarray(x))), Ute)
    print(f"   DeepONet, trunk sees x only       {e_plain:.2e}", flush=True)
    t0 = time.perf_counter()
    p_don = train_deeponet(Gtr, Utr)
    t_don = time.perf_counter() - t0
    pred_don = np.asarray(deeponet(p_don, jnp.asarray(Gte), jnp.asarray(x)))
    e_don = rel_l2(pred_don, Ute)
    print(f"   DeepONet, Fourier-feature trunk   {e_don:.2e}", flush=True)
    t0 = time.perf_counter()
    p_fno = train_fno(Gtr, Utr)
    t_fno = time.perf_counter() - t0
    pred_fno = np.asarray(fno(p_fno, jnp.asarray(Gte)))
    e_fno = rel_l2(pred_fno, Ute)
    print(f"   Fourier neural operator           {e_fno:.2e}", flush=True)
    print(f"   parameters: DeepONet {n_parameters(p_don)}, "
          f"FNO {n_parameters(p_fno)}")
    print(f"   training time: DeepONet {t_don:.0f} s, FNO {t_fno:.0f} s")
    out.update(x=x, G_test=Gte[:3], U_test=Ute[:3], don=pred_don[:3],
               fno=pred_fno[:3], svals=s)
    out["errors"] = np.array([e_proj, e_lin, e_podnet, e_plain, e_don, e_fno])

    print("\n2. Other resolutions (same test functions, trained on 64 points)")
    print("   points   DeepONet (output)   FNO (input and output)")
    rows = []
    for m in (64, 128, 256):
        _, Gm, Um = make_data(N_TEST, seed=1, m=m)
        e1 = rel_l2(np.asarray(deeponet(p_don, jnp.asarray(Gte),
                                        jnp.asarray(grid(m)))), Um)
        e2 = rel_l2(np.asarray(fno(p_fno, jnp.asarray(Gm))), Um)
        rows.append((m, e1, e2))
        print(f"   {m:6d}   {e1:17.2e}   {e2:22.2e}")
    out["resolution"] = np.array(rows)

    print("\n3. Other input distributions (trained on sigma = 0.5)")
    print("   sigma   POD + linear   DeepONet        FNO")
    rows = []
    for sigma in (0.25, 0.5, 0.75, 1.0):
        _, Gs, Us = make_data(N_TEST, seed=2, sigma=sigma)
        e0 = pod_linear(Gtr, Utr, Gs, Us)[0]
        e1 = rel_l2(np.asarray(deeponet(p_don, jnp.asarray(Gs),
                                        jnp.asarray(x))), Us)
        e2 = rel_l2(np.asarray(fno(p_fno, jnp.asarray(Gs))), Us)
        rows.append((sigma, e0, e1, e2))
        print(f"   {sigma:5.2f}   {e0:12.2e}   {e1:8.2e}   {e2:8.2e}")
    out["shift"] = np.array(rows)

    print("\n4. The amount of data (test error, same number of steps)")
    print("   functions   POD + linear   DeepONet        FNO")
    rows = []
    for n in (30, 100, 300, 1000):
        e0 = pod_linear(Gtr[:n], Utr[:n], Gte, Ute, r=min(16, n - 1))[0]
        if n == N_TRAIN:
            e1, e2 = e_don, e_fno
        else:
            e1 = rel_l2(np.asarray(deeponet(
                train_deeponet(Gtr[:n], Utr[:n]), jnp.asarray(Gte),
                jnp.asarray(x))), Ute)
            e2 = rel_l2(np.asarray(fno(train_fno(Gtr[:n], Utr[:n]),
                                       jnp.asarray(Gte))), Ute)
        rows.append((n, e0, e1, e2))
        print(f"   {n:9d}   {e0:12.2e}   {e1:8.2e}   {e2:8.2e}", flush=True)
    out["data"] = np.array(rows)

    print("\n5. Cost of one solution, 5000 new coefficients")
    c5, G5, U5 = make_data(5000, seed=3)
    t0 = time.perf_counter()
    solve_exact(c5)
    t_ex = (time.perf_counter() - t0) / 5000
    f_don = jax.jit(lambda G: deeponet(p_don, G, jnp.asarray(x)))
    f_don(jnp.asarray(G5[:10]))
    t0 = time.perf_counter()
    P5 = np.asarray(f_don(jnp.asarray(G5)))
    t_net = (time.perf_counter() - t0) / 5000
    print(f"   quadrature on 4097 points  {1e6 * t_ex:6.0f} microseconds")
    print(f"   DeepONet                   {1e6 * t_net:6.1f} microseconds")
    print(f"   DeepONet error on these 5000: {rel_l2(P5, U5):.2e}")

    print("\n6. A distribution of coefficients pushed through the operator")
    print("   (5000 samples; u in units of 1/8)")
    i_mid = M // 2
    print("                         exact solver   DeepONet")
    print(f"   mean of u(1/2)        {U5[:, i_mid].mean():12.4f}   "
          f"{P5[:, i_mid].mean():8.4f}")
    print(f"   std of u(1/2)         {U5[:, i_mid].std():12.4f}   "
          f"{P5[:, i_mid].std():8.4f}")
    q = lambda v: np.quantile(v.max(axis=1), 0.95)
    print(f"   95% quantile, max u   {q(U5):12.4f}   {q(P5):8.4f}")
    out.update(uq_mean=np.stack([U5.mean(0), P5.mean(0)]),
               uq_std=np.stack([U5.std(0), P5.std(0)]),
               uq_max=np.stack([U5.max(1), P5.max(1)]))
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "operator_learning.npz"), **out)

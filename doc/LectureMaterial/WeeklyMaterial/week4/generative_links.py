"""The experiments of Section "From one solution to a distribution of
solutions" of Chapter 9, where the methods of the chapter are linked to the
generative models of Chapters 15-17.

Both experiments use smooth Gaussian random fields on 32 grid points, for
which every quantity a probabilistic model is supposed to learn is known in
closed form, so that the learned model can be checked and not only looked at.

  1. A Bayesian inverse problem: a field observed at five points with noise.
     A network trained by least squares returns the posterior mean and
     nothing else; a network trained on the Gaussian negative log likelihood
     returns the posterior standard deviation as well.  Both are compared
     with the exact Gaussian posterior.
  2. A diffusion model for the fields: a network trained by denoising score
     matching is compared with the exact score, and the fields it generates
     by integrating the reverse-time stochastic differential equation are
     compared with the true covariance.

Run:  python3 generative_links.py > generative_links.txt   (about four
minutes on two cores; it also writes generative_links.npz for the figures)
"""
import os
import numpy as np
import jax
import jax.numpy as jnp

from pinn_extensions import init_mlp, train
from operator_learning import dense

jax.config.update("jax_enable_x64", True)

M, K_MODES, DECAY = 32, 8, 1.5
X = (np.arange(M) + 0.5) / M
_k = np.arange(1, K_MODES + 1)
_arg = 2 * np.pi * np.outer(X, _k)
PHI = np.hstack([np.cos(_arg), np.sin(_arg)])              # (M, 2K)
LAM = np.concatenate([_k ** (-2 * DECAY)] * 2)             # mode variances
COV = PHI @ np.diag(LAM) @ PHI.T                           # prior covariance
SQRT_LAM = jnp.asarray(np.sqrt(LAM))
PHI_J = jnp.asarray(PHI)


def sample_fields(key, n):
    """n fields u = sum_k (alpha_k cos 2 pi k x + beta_k sin 2 pi k x)/k^1.5,
    i.e. u ~ N(0, COV)."""
    return (jax.random.normal(key, (n, 2 * K_MODES)) * SQRT_LAM) @ PHI_J.T


# ----------------------------------------------------------------------
# 1. The inverse problem  y = H u + noise
# ----------------------------------------------------------------------
SENSORS = np.array([3, 9, 16, 22, 28])
NOISE = 0.1
H = np.zeros((len(SENSORS), M))
H[np.arange(len(SENSORS)), SENSORS] = 1.0
_S = H @ COV @ H.T + NOISE ** 2 * np.eye(len(SENSORS))
GAIN = COV @ H.T @ np.linalg.inv(_S)                       # m_p = GAIN y
COV_POST = COV - GAIN @ H @ COV                            # C_p


def observe(key, u):
    return u[:, SENSORS] + NOISE * jax.random.normal(key, (u.shape[0],
                                                           len(SENSORS)))


def inverse_problem(steps=6000, batch=256, seed=1, width=64):
    key0 = jax.random.PRNGKey(seed)

    def data(i):
        k1, k2 = jax.random.split(jax.random.fold_in(key0, i))
        u = sample_fields(k1, batch)
        return u, observe(k2, u)

    # (a) least squares: one answer for each observation
    def loss_mse(p, i):
        u, y = data(i)
        return jnp.mean((dense(p, y) - u) ** 2)

    p_mse = train(loss_mse, init_mlp([len(SENSORS), width, width, M], seed),
                  steps)

    # (b) Gaussian negative log likelihood: a mean and a variance
    def split(p, y):
        out = dense(p, y)
        return out[:, :M], out[:, M:]                      # mean, log var

    def loss_nll(p, i):
        u, y = data(i)
        mu, logvar = split(p, y)
        return jnp.mean(0.5 * logvar + 0.5 * (u - mu) ** 2 / jnp.exp(logvar))

    p_nll = train(loss_nll,
                  init_mlp([len(SENSORS), width, width, 2 * M], seed + 1),
                  steps)

    k1, k2 = jax.random.split(jax.random.PRNGKey(999))
    u = sample_fields(k1, 5000)
    y = observe(k2, u)
    m_exact = y @ jnp.asarray(GAIN).T
    f = dense(p_mse, y)
    mu, logvar = split(p_nll, y)
    std_net = jnp.sqrt(jnp.exp(logvar))
    std_exact = np.sqrt(np.diag(COV_POST))
    inside = jnp.abs(u - mu) < 1.6449 * std_net            # 90% interval
    res = {
        "mean_err": float(jnp.sqrt(jnp.mean((f - m_exact) ** 2)
                                   / jnp.mean(m_exact ** 2))),
        "mse": float(jnp.mean((f - u) ** 2)),
        "mse_bayes": float(np.trace(COV_POST) / M),
        "mse_prior": float(np.trace(COV) / M),
        "std_err": float(jnp.max(jnp.abs(std_net.mean(0) - std_exact)
                                 / std_exact)),
        "std_spread": float(jnp.max(std_net.std(0) / std_exact)),
        "coverage": float(jnp.mean(inside)),
        "coverage_exact": float(jnp.mean(
            jnp.abs(u - m_exact) < 1.6449 * std_exact)),
    }
    example = dict(u=np.asarray(u[0]), y=np.asarray(y[0]),
                   m_exact=np.asarray(m_exact[0]), f=np.asarray(f[0]),
                   mu=np.asarray(mu[0]), std_net=np.asarray(std_net[0]),
                   std_exact=std_exact)
    return res, example


# ----------------------------------------------------------------------
# 2. A diffusion model for the fields
# ----------------------------------------------------------------------
B_MIN, B_MAX, T_MIN = 0.1, 20.0, 1e-3


def beta(t):
    return B_MIN + t * (B_MAX - B_MIN)


def alpha_bar(t):
    """exp(-int_0^t beta): u_t = sqrt(alpha_bar) u_0 + sqrt(1-alpha_bar) eps."""
    return jnp.exp(-(B_MIN * t + 0.5 * (B_MAX - B_MIN) * t ** 2))


def eps_exact(u, t):
    """E[eps | u_t = u] = sqrt(1 - alpha_bar) C_t^{-1} u for a Gaussian field,
    with C_t = alpha_bar C + (1 - alpha_bar) I."""
    ab = alpha_bar(t)
    Ct = ab * jnp.asarray(COV) + (1 - ab) * jnp.eye(M)
    return jnp.sqrt(1 - ab) * jnp.linalg.solve(Ct, u.T).T


def time_features(t):
    k = jnp.arange(1, 5)
    return jnp.concatenate([t[:, None], jnp.sin(2 * jnp.pi * t[:, None] * k),
                            jnp.cos(2 * jnp.pi * t[:, None] * k)], 1)


def eps_net(p, u, t):
    return dense(p, jnp.concatenate([u, time_features(t)], 1), jax.nn.gelu)


def train_score(steps=15000, batch=256, seed=1, width=256):
    key0 = jax.random.PRNGKey(seed)

    def loss(p, i):
        k1, k2, k3 = jax.random.split(jax.random.fold_in(key0, i), 3)
        u0 = sample_fields(k1, batch)
        t = jax.random.uniform(k2, (batch,), minval=T_MIN, maxval=1.0)
        eps = jax.random.normal(k3, (batch, M))
        ab = alpha_bar(t)[:, None]
        ut = jnp.sqrt(ab) * u0 + jnp.sqrt(1 - ab) * eps
        return jnp.mean((eps_net(p, ut, t) - eps) ** 2)

    return train(loss, init_mlp([M + 9, width, width, M], seed), steps)


def reverse_sde(eps_fn, key, n=4000, n_steps=500):
    """Euler-Maruyama for du = [-beta u/2 - beta score] dt + sqrt(beta) dW,
    run from t = 1 down to T_MIN, with score = -eps / sqrt(1 - alpha_bar)."""
    ts = jnp.linspace(1.0, T_MIN, n_steps + 1)
    k0, key = jax.random.split(key)
    u = jax.random.normal(k0, (n, M))

    def step(u, inp):
        t, t_next, k = inp
        dt = t - t_next
        score = -eps_fn(u, jnp.full((n,), t)) / jnp.sqrt(1 - alpha_bar(t))
        drift = -0.5 * beta(t) * u - beta(t) * score
        u = u - drift * dt + jnp.sqrt(beta(t) * dt) * jax.random.normal(
            k, (n, M))
        return u, None

    keys = jax.random.split(key, n_steps)
    u, _ = jax.lax.scan(step, u, (ts[:-1], ts[1:], keys))
    return u


def diffusion_model():
    p = train_score()
    rows = []
    key = jax.random.PRNGKey(7)
    for t in (0.05, 0.2, 0.5, 0.9):
        k1, k2, key = jax.random.split(key, 3)
        ab = alpha_bar(t)
        ut = (jnp.sqrt(ab) * sample_fields(k1, 2000)
              + jnp.sqrt(1 - ab) * jax.random.normal(k2, (2000, M)))
        tt = jnp.full((2000,), t)
        ex = eps_exact(ut, t)
        rows.append((t, float(ab), float(jnp.sqrt(
            jnp.mean((eps_net(p, ut, tt) - ex) ** 2) / jnp.mean(ex ** 2)))))
    cov = lambda u: np.cov(np.asarray(u).T)
    fro = lambda C: float(np.linalg.norm(C - COV) / np.linalg.norm(COV))
    gen = reverse_sde(lambda u, t: eps_net(p, u, t), jax.random.PRNGKey(11))
    ref = reverse_sde(lambda u, t: eps_exact(u, t[0]), jax.random.PRNGKey(11))
    direct = sample_fields(jax.random.PRNGKey(12), 4000)
    spectrum = lambda u: np.var(np.asarray(u) @ PHI * (2 / M), axis=0)
    out = dict(rows=np.array(rows),
               cov_err=np.array([fro(cov(gen)), fro(cov(ref)),
                                 fro(cov(direct))]),
               spec_gen=spectrum(gen), spec_true=LAM,
               spec_direct=spectrum(direct),
               fields_gen=np.asarray(gen[:4]),
               fields_true=np.asarray(direct[:4]),
               var_gen=np.asarray(gen).var(0), var_true=np.diag(COV))
    return out


if __name__ == "__main__":
    out = {}
    print("1. Inverse problem: a Gaussian field on 32 points observed at "
          "5 points,")
    print("   noise 0.1; networks [5, 64, 64, .], 6000 Adam steps; "
          "5000 test fields")
    res, example = inverse_problem()
    print(f"   least squares, |f(y) - m_p| / |m_p|               "
          f"{res['mean_err']:.2e}")
    print(f"   mean squared error of the least-squares network   "
          f"{res['mse']:.4f}")
    print(f"   trace of the posterior covariance / 32            "
          f"{res['mse_bayes']:.4f}")
    print(f"   prior variance of a field value                   "
          f"{res['mse_prior']:.4f}")
    print(f"   likelihood network: largest deviation of its standard")
    print(f"   deviation from the exact posterior one            "
          f"{100 * res['std_err']:.1f} per cent")
    print(f"   coverage of its 90 per cent intervals             "
          f"{res['coverage']:.3f}")
    print(f"   coverage of the exact posterior intervals         "
          f"{res['coverage_exact']:.3f}")
    out.update({"inv_" + k: v for k, v in example.items()})

    print("\n2. Diffusion model for the fields: network [41, 256, 256, 32],")
    print("   15000 Adam steps of 256 fresh fields")
    d = diffusion_model()
    print("   learned against exact noise prediction E[eps | u_t]")
    print("      t   alpha_bar   rel. error")
    for t, ab, e in d["rows"]:
        print(f"   {t:4.2f}   {ab:9.3f}   {e:10.2e}")
    print("   covariance of 4000 generated fields, relative Frobenius error")
    print(f"     reverse SDE with the learned score   {d['cov_err'][0]:.3f}")
    print(f"     reverse SDE with the exact score     {d['cov_err'][1]:.3f}")
    print(f"     4000 fields drawn directly           {d['cov_err'][2]:.3f}")
    out.update({"dm_" + k: v for k, v in d.items()})
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "generative_links.npz"), **out)

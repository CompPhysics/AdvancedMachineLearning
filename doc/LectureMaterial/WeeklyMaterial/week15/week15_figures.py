"""Figures of the week 15 slides, from the arrays written by the
programs (diffusion_own.npz, diffusion_pytorch.npz,
diffusion_keras.npz).  No number is placed by hand.  Each function
takes dictionaries of arrays and returns a figure, so that the
notebook can show the same figures; run as a program it writes the
pdf and png files."""
import numpy as np
import matplotlib.pyplot as plt

import diffusion_own as D

plt.rcParams.update({"font.size": 10, "axes.grid": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200})
BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                               "#228833")


def save(fig, name):
    fig.savefig(name + ".pdf", bbox_inches="tight")
    fig.savefig(name + ".png", bbox_inches="tight")
    plt.close(fig)


def fig_forward(d):
    """The forward process in one dimension: the exact density of
    x_t with a few paths of the chain, and the signal-to-noise ratio
    of three schedules."""
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0),
                            gridspec_kw={"width_ratios": [1.5, 1]})
    mix, sch = D.line_mixture(), D.linear_schedule(200)
    x = np.linspace(-3.5, 3.5, 281)
    P = np.array([np.exp(mix.logp(x[:, None], a))
                  for a in np.append(1.0, sch.abar)])
    ax = axs[0]
    ax.imshow(np.sqrt(P.T), origin="lower", aspect="auto", cmap="Blues",
              extent=(0, 200, x[0], x[-1]))
    rng = np.random.default_rng(3)
    xt = mix.sample(6, rng)[:, 0]
    path = [xt]
    for i in range(200):
        xt = (np.sqrt(sch.alpha[i]) * xt
              + np.sqrt(sch.beta[i]) * rng.standard_normal(6))
        path.append(xt)
    ax.plot(np.arange(201), np.array(path), lw=0.7, color=RED)
    ax.set_xlabel("step $t$")
    ax.set_ylabel("$x_t$")
    ax.set_title("(a) $p_t(x)$ (exact) and six paths of the chain",
                 fontsize=10)
    ax = axs[1]
    u = d["snr_u"]
    ax.semilogy(u, d["snr_linear"], color=BLUE, label="linear")
    ax.semilogy(u, d["snr_cosine"], color=RED, label="cosine")
    ax.semilogy(u, d["snr_short"], color=GREY, ls="--",
                label="$10^{-4}$ to $0.02$ in 200 steps")
    ax.axhline(1, color="k", lw=0.6, ls=":")
    ax.set_ylim(1e-6, 1e4)
    ax.set_xlabel("$t/T$")
    ax.set_ylabel(r"SNR $=\bar\alpha_t/(1-\bar\alpha_t)$")
    ax.set_title("(b) three schedules", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_fokker_planck(d):
    """The Fokker-Planck equation: the numerical solution and the
    exact density, and the divergence to the normal distribution."""
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.9),
                            gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    cols = (GREY, BLUE, GREEN, YEL, RED)
    for s, p, e, c in zip(d["fp_s"], d["fp_p"], d["fp_exact"], cols):
        ax.plot(d["fp_x"], p, color=c, label=f"$s={s:g}$")
        ax.plot(d["fp_x"][::12], e[::12], "o", color=c, ms=2.5)
    ax.set_xlim(-4, 4)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$p(x,s)$")
    ax.set_title("(a) Crank-Nicolson (lines), exact (dots)", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[1]
    kl = np.abs(d["fp_kl"])
    ax.semilogy(np.linspace(0, 1, len(kl)), kl, color=BLUE)
    ax.set_ylim(1e-7, 3)
    ax.set_xlabel("$s$")
    ax.set_ylabel(r"$D_{\mathrm{KL}}(p_s\,\|\,\mathcal{N}(0,1))$")
    ax.set_title("(b) relaxation to equilibrium", fontsize=10)
    fig.tight_layout()
    return fig


def fig_score(d):
    """What the network should learn and what it learned, one
    dimension."""
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.9))
    ax = axs[0]
    for t, net, star, c in zip(d["curve_t"], d["curve_net"],
                               d["curve_star"], (BLUE, GREEN, RED)):
        ax.plot(d["curve_x"], star, color=c, label=f"$t={t}$")
        ax.plot(d["curve_x"], net, color=c, ls="--")
    ax.set_xlabel("$x_t$")
    ax.set_ylabel(r"$\epsilon$")
    ax.set_title(r"(a) $\mathbb{E}[\epsilon\mid x_t]$ (lines),"
                 r" $\epsilon_\theta$ (dashed)", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[1]
    t = np.arange(1, len(d["floor"]) + 1)
    ax.semilogy(t, d["floor"], color=GREY,
                label="floor of the cost at level $t$")
    ax.semilogy(t, d["err_1d"] ** 2, color=RED,
                label=r"$\mathbb{E}(\epsilon_\theta"
                      r"-\mathbb{E}[\epsilon\mid x_t])^2$")
    ax.set_ylim(1e-5, 2)
    ax.set_xlabel("step $t$")
    ax.set_title("(b) the cost and the error, by noise level",
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_sample1d(d):
    """Samples in one dimension against the exact density."""
    fig, axs = plt.subplots(1, 3, figsize=(9.4, 2.8))
    mix = D.line_mixture()
    x = np.linspace(-3, 2.5, 400)
    p = np.exp(mix.logp(x[:, None]))
    for ax, key, title in ((axs[0], "exact_1d",
                            "(a) exact score, $T=200$"),
                           (axs[1], "net_1d", "(b) the network, $T=200$")):
        ax.hist(d[key], bins=110, range=(-3, 2.5), density=True,
                color=BLUE, alpha=0.55)
        ax.plot(x, p, color="k", lw=1)
        ax.set_xlabel("$x_0$")
        ax.set_title(title, fontsize=10)
    ax = axs[2]
    ax.loglog(d["T_list"], d["T_ks"], "o-", color=BLUE,
              label=r"variance $\tilde\beta_t$")
    ax.loglog(d["T_list"], d["T_ks_beta"], "s-", color=RED,
              label=r"variance $\beta_t$")
    ax.axhline(0.0061, color=GREY, ls=":",
               label="20000 exact samples (typical)")
    ax.set_xlabel("steps $T$")
    ax.set_ylabel("KS distance")
    ax.set_title("(c) exact score: the cost of few steps", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    return fig


def fig_ring(d, t, k):
    """The ring: data, samples with the exact score and reverse
    paths, samples of the three codes, and their error by level."""
    fig, axs = plt.subplots(2, 3, figsize=(9.0, 5.8))

    def cloud(ax, x, title, col=BLUE):
        ax.scatter(x[:, 0], x[:, 1], s=2, color=col, alpha=0.6)
        ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=10)

    cloud(axs[0, 0], d["ring_data"], "(a) data", "k")
    cloud(axs[0, 1], d["ring_exact"], "(b) exact score, with four paths")
    for j in range(4):
        axs[0, 1].plot(d["ring_path"][:, j, 0], d["ring_path"][:, j, 1],
                       lw=0.5, color=RED, alpha=0.8)
    cloud(axs[0, 2], d["ring_net"], "(c) our own code")
    cloud(axs[1, 0], t["ring_torch"], "(d) PyTorch")
    cloud(axs[1, 1], k["ring_keras"], "(e) Keras")
    ax = axs[1, 2]
    lev = np.arange(1, len(d["ring_err"]) + 1)
    ax.semilogy(lev, d["ring_err"] ** 2, color=BLUE, label="own code")
    ax.semilogy(lev, t["ring_err_torch"] ** 2, color=RED, label="PyTorch")
    ax.semilogy(lev, k["ring_err_keras"] ** 2, color=YEL, label="Keras")
    ax.set_xlabel("step $t$")
    ax.set_title(r"(f) $\mathbb{E}\|\epsilon_\theta"
                 r"-\mathbb{E}[\epsilon\mid x_t]\|^2$", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_moons(t):
    """Two moons: data and samples."""
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, key, title, col in ((axs[0], "moons_data", "(a) data", "k"),
                                (axs[1], "moons_torch",
                                 "(b) samples, PyTorch", BLUE)):
        ax.scatter(t[key][:, 0], t[key][:, 1], s=2, color=col, alpha=0.6)
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    own = np.load("diffusion_own.npz")
    pt = np.load("diffusion_pytorch.npz")
    ke = np.load("diffusion_keras.npz")
    save(fig_forward(own), "week15_forward")
    save(fig_fokker_planck(own), "week15_fokkerplanck")
    save(fig_score(own), "week15_score")
    save(fig_sample1d(own), "week15_sample1d")
    save(fig_ring(own, pt, ke), "week15_ring")
    save(fig_moons(pt), "week15_moons")

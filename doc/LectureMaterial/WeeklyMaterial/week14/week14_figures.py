"""Figures of the week 14 slides, from the arrays written by the
programs (vae_own.npz, vae_pytorch.npz, vae_keras.npz, vae_ising.npz).
No number is placed by hand.  Each function takes dictionaries of
arrays and returns a figure, so that the notebook can show the same
figures; run as a program it writes the pdf and png files."""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.grid": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200})
BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                               "#228833")


def save(fig, name):
    fig.savefig(name + ".pdf", bbox_inches="tight")
    fig.savefig(name + ".png", bbox_inches="tight")
    plt.close(fig)


def fig_estimators(d):
    """The two gradient estimators: spread against the number of
    draws, and the variance ratio against the latent dimension."""
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9))
    ax = axs[0]
    n = d["est_n"]
    ax.loglog(n, d["est_sf"], "o-", color=RED, label="score function")
    ax.loglog(n, d["est_rep"], "s-", color=BLUE, label="reparameterised")
    ax.loglog(n, 2 / np.sqrt(n), color=GREY, ls=":", lw=1)
    ax.loglog(n, np.sqrt(26.9961 / n), color=GREY, ls=":", lw=1,
              label="exact")
    ax.set_xlabel("draws $n$")
    ax.set_ylabel("standard deviation of the estimate")
    ax.set_title("(a) one dimension, $f=-(h-c)^2$", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[1]
    ax.loglog(d["dim_dh"], d["dim_ratio"], "o-", color=RED, base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlabel("latent dimension $d_h$")
    ax.set_ylabel("variance ratio")
    ax.set_title(r"(b) $f=\log p(x\mid h)$ of a network, 64 pixels",
                 fontsize=10)
    fig.tight_layout()
    return fig


def fig_bound(d):
    """Bars and stripes: the exact posterior and the encoder for one
    pattern, the encoder means of all patterns, and L_K."""
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.0))
    g, i = d["bas_g"], int(d["bas_i"])
    mu, sg = d["bas_mu"], d["bas_sigma"]
    ax = axs[0]
    P = d["bas_post"].T
    ax.contourf(g, g, P, levels=np.linspace(0.02, 1, 8) * P.max(),
                cmap="Blues")
    t = np.linspace(0, 2 * np.pi, 200)
    for r, ls in ((1, "-"), (2, "--")):
        ax.plot(mu[i, 0] + r * sg[i, 0] * np.cos(t),
                mu[i, 1] + r * sg[i, 1] * np.sin(t), color=RED, lw=1.2,
                ls=ls)
    w = 4.5 * max(sg[i].max(), 0.2)
    ax.set_xlim(mu[i, 0] - w, mu[i, 0] + w)
    ax.set_ylim(mu[i, 1] - w, mu[i, 1] + w)
    ax.set_xlabel("$h_1$"); ax.set_ylabel("$h_2$")
    ax.set_title("(a) $p(h\\mid x)$ (blue), $q(h\\mid x)$ (red)",
                 fontsize=10)
    ax = axs[1]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GREY, ls=":"))
    ax.add_patch(plt.Circle((0, 0), 2, fill=False, color=GREY, ls=":"))
    for k in range(len(mu)):
        ax.fill(mu[k, 0] + sg[k, 0] * np.cos(t),
                mu[k, 1] + sg[k, 1] * np.sin(t), color=RED, lw=0)
        im = d["bas_X"][k].reshape(3, 3)
        r = np.hypot(*mu[k])
        u = mu[k] / r if r > 0.3 else np.array([0.0, -1.0])
        c = mu[k] + 0.62 * u
        ins = ax.inset_axes([c[0] - 0.26, c[1] - 0.26, 0.52, 0.52],
                            transform=ax.transData)
        ins.imshow(im, cmap="Greys", vmin=0, vmax=1)
        ins.set_xticks([]); ins.set_yticks([])
        for s in ins.spines.values():
            s.set_color(GREY); s.set_linewidth(0.5)
    ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.set_xlabel("$h_1$")
    ax.set_title("(b) the 14 encoders (one $\\sigma$)", fontsize=10)
    ax = axs[2]
    ax.semilogx(d["bas_K"], d["bas_LK"], "o-", color=BLUE, base=2,
                label=r"$\mathcal{L}_K$ (sampled)")
    ax.axhline(float(d["bas_logp"]), color=RED, label=r"$\log p(x)$")
    ax.axhline(float(d["bas_elbo"]), color=GREY, ls=":",
               label="ELBO (quadrature)")
    ax.axhline(-np.log(14), color=YEL, ls="--", label=r"$-\log 14$")
    ax.set_xlabel("$K$")
    ax.set_ylabel("nats per pattern")
    ax.set_title("(c) Proposition 16.2", fontsize=10)
    ax.set_ylim(-3.6, -2.2)
    ax.legend(fontsize=7.5, loc="upper center", ncol=2,
              columnspacing=1.0, handlelength=1.6)
    fig.tight_layout()
    return fig


def fig_training(d, t, k):
    """The two terms of the bound on the test set, three codes."""
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.8), sharex=True)
    ep = np.arange(1, 6)
    own2, own20 = d["mnist_2_1_hist"], d["mnist_20_1_hist"]
    for ax, j, name in ((axs[0], 0, "reconstruction term"),
                        (axs[1], 1, "divergence")):
        ax.plot(ep, own2[:, j], "o-", color=BLUE, label="$d_h=2$, own code")
        ax.plot(ep, k["hist_2"][:, j], "o:", color=BLUE, mfc="w",
                label="$d_h=2$, Keras")
        ax.plot(ep, own20[:, j], "s-", color=RED,
                label="$d_h=20$, own code")
        ax.plot(ep, k["hist_20"][:, j], "s:", color=RED, mfc="w",
                label="$d_h=20$, Keras")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("epoch")
    axs[0].set_ylabel("nats per image (test)")
    axs[0].legend(fontsize=7.5)
    ax = axs[2]
    ax.plot(ep, own2[:, 2], "o-", color=BLUE)
    ax.plot(ep, own20[:, 2], "s-", color=RED)
    ax.plot(ep, k["hist_2"][:, 0] - k["hist_2"][:, 1], "o:", color=BLUE,
            mfc="w")
    ax.plot(ep, k["hist_20"][:, 0] - k["hist_20"][:, 1], "s:", color=RED,
            mfc="w")
    ax.set_title("ELBO", fontsize=10)
    ax.set_xlabel("epoch")
    ax.set_xticks(ep)
    fig.tight_layout()
    return fig


def strip(ax, imgs, title):
    n = len(imgs)
    ax.imshow(np.hstack([im.reshape(28, 28) for im in imgs]),
              cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=9, loc="left", pad=2)


def fig_samples(d, t):
    """Test images, reconstructions and samples from the prior."""
    fig, axs = plt.subplots(7, 1, figsize=(8.4, 6.3))
    strip(axs[0], d["mnist_test"], "(a) test images (binarised)")
    strip(axs[1], d["mnist_2_1_recon"],
          "(b) reconstruction $\\mathrm{sigmoid}(\\mathrm{decoder}"
          "(\\mu(x)))$, $d_h=2$")
    strip(axs[2], d["mnist_20_1_recon"], "(c) the same, $d_h=20$")
    strip(axs[3], d["mnist_20_1_prior"][:10],
          "(d) $h\\sim\\mathcal{N}(0,I)$, the Bernoulli means, $d_h=20$,"
          " $\\beta=1$")
    strip(axs[4], d["mnist_20_0_prior"][:10],
          "(e) the same with $\\beta=0$: an autoencoder with noise"
          " removed")
    strip(axs[5], t["prior_1.0"],
          "(f) PyTorch, $d_h=50$, $\\beta=1$: the means")
    strip(axs[6], t["draw_1.0"],
          "(g) and one draw $x\\sim p(x\\mid h)$ from each of the means"
          " in (f)")
    fig.tight_layout(h_pad=0.3)
    return fig


def fig_latent(d):
    """The latent plane of the d_h = 2 machine."""
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0))
    ax = axs[0]
    sc = ax.scatter(d["mnist_mu"][:, 0], d["mnist_mu"][:, 1],
                    c=d["mnist_y"], cmap="tab10", s=3, alpha=0.7)
    t = np.linspace(0, 2 * np.pi, 200)
    for r in (1, 2):
        ax.plot(r * np.cos(t), r * np.sin(t), color="k", lw=0.8, ls=":")
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect("equal")
    ax.set_xlabel("$\\mu_1(x)$"); ax.set_ylabel("$\\mu_2(x)$")
    cb = fig.colorbar(sc, ax=ax, ticks=range(10), fraction=0.046)
    cb.ax.tick_params(labelsize=8)
    ax.set_title("(a) encoder means of 5000 test images", fontsize=10)
    ax = axs[1]
    M = d["mnist_manifold"].reshape(15, 15, 28, 28)
    ax.imshow(np.vstack([np.hstack(list(row)) for row in M]),
              cmap="Greys", extent=(-2.2, 2.2, -2.2, 2.2))
    ax.set_xlabel("$h_1$"); ax.set_ylabel("$h_2$")
    ax.set_title("(b) decoder means on a grid in the latent plane",
                 fontsize=10)
    fig.tight_layout()
    return fig


def fig_collapse(t):
    """Posterior collapse: the divergence of every coordinate."""
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 2.9))
    ax = axs[0]
    for dh, col in ((2, GREY), (5, GREEN), (10, YEL), (20, RED),
                    (50, BLUE)):
        v = t[f"klj_{dh}"]
        ax.semilogy(np.arange(1, dh + 1), v, "o-", ms=3, color=col,
                    label=f"$d_h={dh}$")
    ax.axhline(0.01, color="k", lw=0.8, ls=":")
    ax.set_xlabel("latent coordinate, sorted")
    ax.set_ylabel(r"$\overline{\mathrm{KL}}_j$ (nats)")
    ax.set_title(r"(a) $\beta=1$", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax = axs[1]
    for beta, col in ((0.25, GREEN), (1.0, BLUE), (2.0, YEL),
                      (4.0, RED), (8.0, GREY)):
        ax.semilogy(np.arange(1, 51), t[f"beta_{beta}"], "o-", ms=3,
                    color=col, label=f"$\\beta={beta:g}$")
    ax.axhline(0.01, color="k", lw=0.8, ls=":")
    ax.set_ylim(1e-5, 10)
    ax.set_xlabel("latent coordinate, sorted")
    ax.set_title(r"(b) $d_h=50$", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    return fig


def fig_ising(d):
    """The Ising model: the latent variable and the magnetisation,
    both against temperature, and the energy of generated states."""
    fig, axs = plt.subplots(1, 3, figsize=(9.4, 3.0))
    T = d["temps"]
    tc = 2 / np.log(1 + np.sqrt(2))
    ax = axs[0]
    TT = np.repeat(T[:, None], d["m"].shape[1], 1)
    sc = ax.scatter(d["m"].ravel(), d["mu"].ravel(), c=TT.ravel(), s=3,
                    cmap="coolwarm")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046)
    cb.set_label("$T$", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    ax.set_xlabel("magnetisation $m$ per spin")
    ax.set_ylabel(r"latent mean $\mu(x)$")
    ax.set_title("(a) $d_h=1$, test configurations", fontsize=10)
    ax = axs[1]
    ax.plot(T, np.abs(d["m"]).mean(1), "o-", color=BLUE,
            label=r"$\langle|m|\rangle$")
    a = np.abs(d["mu"]).mean(1)
    ax.plot(T, a / a.max(), "s-", color=RED,
            label=r"$\langle|\mu|\rangle$ (scaled)")
    ax.axvline(tc, color=GREY, ls=":")
    ax.set_xlabel("$T$")
    ax.set_title("(b) the order parameter", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[2]
    ax.plot(T, d["e_data"], "o-", color="k", label="Metropolis")
    ax.plot(T, d["e_1"], "s-", color=RED, label="VAE, $d_h=1$")
    ax.plot(T, d["e_8"], "^-", color=BLUE, label="VAE, $d_h=8$")
    ax.plot(T, d["e_mf"], color=GREY, ls="--", label="$-2m^2$")
    ax.axvline(tc, color=GREY, ls=":")
    ax.set_xlabel("$T$")
    ax.set_ylabel("energy per spin")
    ax.set_title("(c) what the decoder misses", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    own = np.load("vae_own.npz")
    pt = np.load("vae_pytorch.npz")
    ke = np.load("vae_keras.npz")
    save(fig_estimators(own), "week14_estimators")
    save(fig_bound(own), "week14_bound")
    save(fig_training(own, pt, ke), "week14_training")
    save(fig_samples(own, pt), "week14_samples")
    save(fig_latent(own), "week14_latent")
    save(fig_collapse(pt), "week14_collapse")
    save(fig_ising(np.load("vae_ising.npz")), "week14_ising")

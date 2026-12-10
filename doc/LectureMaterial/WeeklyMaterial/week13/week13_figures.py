"""Figures of the week 13 slides, from the arrays written by the
programs (rbm_own.npz, rbm_pytorch.npz, rbm_keras.npz, rbm_ising.npz,
energy_langevin.npz).  No number is placed by hand.  Each function
takes dictionaries of arrays and returns a figure, so that the
notebook can show the same figures; run as a program it writes the pdf
and png files."""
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


def fig_bias(d):
    """The bias of CD-k: the mean of 60 chains and the exact
    expectation, and the exact bias for scaled weights."""
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.1))
    ax = axs[0]
    k = np.arange(1, len(d["cd_exact"]) + 1)
    ax.loglog(k, d["cd_exact"], color=BLUE, label="exact expectation")
    ax.loglog(d["cd_ks"], d["cd_sampled"], "o", color=RED,
              label="mean of 60 chains")
    ax.loglog(k, d["cd_tv"], color=GREY, ls=":",
              label=r"TV$(p_k,p_\infty)$")
    ax.set_ylim(1e-9, 2)
    ax.set_xlabel("Gibbs sweeps $k$")
    ax.set_ylabel(r"$\|\mathrm{CD}_k-\nabla\mathcal{L}\|/"
                  r"\|\nabla\mathcal{L}\|$")
    ax.set_title("(a) the bias is below the sampling noise", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    ax = axs[1]
    for c, col in zip((0.5, 1.0, 2.0, 4.0), (GREEN, BLUE, RED, YEL)):
        e = d[f"cd_exact_c{c}"][:30]
        ax.semilogy(np.arange(1, len(e) + 1), e, color=col,
                    label=f"$c={c:g}$")
    ax.set_ylim(1e-12, 2)
    ax.set_xlabel("Gibbs sweeps $k$")
    ax.set_title("(b) exact bias, weights multiplied by $c$",
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_bas(d):
    """Bars and stripes: log-likelihood during 30000 updates."""
    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    it = np.arange(1, 301) * 100
    for name, col in (("CD-1", RED), ("CD-10", BLUE), ("PCD-1", YEL),
                      ("exact", GREY)):
        ax.semilogx(it, d[f"bas_{name}_30000"], color=col, label=name)
    ax.axhline(np.log(1 / 14), color="k", ls=":", lw=1)
    ax.set_ylim(-6.2, -2.4)
    ax.set_xlabel("update")
    ax.set_ylabel("log-likelihood per image (exact)")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    return fig


def fig_pl(own, pt, kr):
    """Pseudo-likelihood on MNIST against the epoch: three training
    signals in three codes."""
    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    ep = np.arange(1, 6)
    for name, col in (("CD-1", RED), ("CD-10", BLUE), ("PCD-1", YEL)):
        ax.plot(ep, own[f"mnist_pl_{name}"], "-", color=col, label=name)
        ax.plot(ep, pt[f"torch_pl_{name}"], "--", color=col)
        ax.plot(ep, kr[f"keras_pl_{name}"], ":", color=col)
    ax.plot([], [], "-", color="k", label="own code")
    ax.plot([], [], "--", color="k", label="PyTorch")
    ax.plot([], [], ":", color="k", label="Keras")
    ax.set_xticks(ep)
    ax.set_xlabel("epoch")
    ax.set_ylabel("log PL per test image")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def fig_mnist(d):
    """Filters of the PCD-1 machine and Gibbs chains from noise in the
    CD-1 and in the PCD-1 machine."""
    fig = plt.figure(figsize=(8.6, 3.0))
    gs = fig.add_gridspec(4, 20, wspace=0.08, hspace=0.08)
    for i in range(24):
        ax = fig.add_subplot(gs[i // 6, i % 6])
        w = d["mnist_filters"][i].reshape(28, 28)
        ax.imshow(w, cmap="RdBu_r", vmin=-abs(w).max(),
                  vmax=abs(w).max())
        ax.axis("off")
    for block, key in ((7, "mnist_noise_cd1"), (14, "mnist_noise_pcd")):
        for r in range(4):
            for c in range(6):
                ax = fig.add_subplot(gs[r, block + c])
                ax.imshow(d[key][r, c].reshape(28, 28), cmap="gray_r",
                          vmin=0, vmax=1)
                ax.set_xticks([]); ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(("1", "10", "100", "1000")[r],
                                  fontsize=7, rotation=0, labelpad=9,
                                  va="center")
    fig.text(0.24, 0.93, "24 filters (PCD-1)", ha="center", fontsize=9)
    fig.text(0.515, 0.93, "chains from noise, CD-1 machine",
             ha="center", fontsize=9)
    fig.text(0.79, 0.93, "chains from noise, PCD-1 machine",
             ha="center", fontsize=9)
    return fig


def fig_ising(d):
    """The distribution of the energy of the Ising model and of the
    trained machines (N = 16, CD-10)."""
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.7), sharey=True)
    E = (np.arange(17) * 4 - 32) / 16
    for ax, T in zip(axs, (1.5, 2.269, 3.5)):
        ax.bar(E - 0.045, d[f"pE_ising_{T}"], width=0.09, color=GREY,
               label="Ising")
        ax.bar(E + 0.045, d[f"pE_rbm_{T}"], width=0.09, color=BLUE,
               label="machine")
        ax.set_title(f"$T={T}$", fontsize=10)
        ax.set_xlabel("energy per spin")
        ax.set_xlim(-2.15, 0.6)
    axs[0].set_ylabel("probability")
    axs[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_gauss(d):
    """The Gaussian-binary machine with two hidden units: the four
    centres, with areas proportional to the weights."""
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharex=True,
                            sharey=True)
    for ax, c, w, name in (
            (axs[0], d["gb_centres"], d["gb_weights"], "exact gradient"),
            (axs[1], d["gb_centres_cd"], d["gb_weights_cd"], "CD-10")):
        X = d["gb_data"]
        ax.plot(X[:, 0], X[:, 1], ".", ms=1.5, color=GREY, alpha=0.5)
        ax.scatter(c[:, 0], c[:, 1], s=600 * w + 8, color=RED,
                   zorder=3, edgecolor="k", lw=0.5)
        ax.set_title(name, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
    axs[0].set_ylabel("$x_2$")
    fig.tight_layout()
    return fig


def fig_ebm(d):
    """Energy networks on the three Gaussians: the data, the two
    learned densities and Langevin chains in the second."""
    fig, axs = plt.subplots(1, 4, figsize=(8.8, 2.6), sharex=True,
                            sharey=True)
    ext = (-5, 5, -4, 6)
    axs[0].plot(d["data"][:, 0], d["data"][:, 1], ".", ms=1.5,
                color=GREY)
    axs[0].set_title("data", fontsize=10)
    axs[1].imshow(d["q_ml"], origin="lower", extent=ext, cmap="Blues")
    axs[1].set_title("ML with Langevin chains", fontsize=10)
    axs[2].imshow(d["q_dsm"], origin="lower", extent=ext, cmap="Blues")
    axs[2].set_title("denoising score matching", fontsize=10)
    s = d["samples_DSM"]
    axs[3].plot(s[:, 0], s[:, 1], ".", ms=1.5, color=RED)
    axs[3].set_title("Langevin chains in (c)", fontsize=10)
    for ax, lab in zip(axs, "abcd"):
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-1.7, 3.7)
        ax.set_aspect("equal")
        ax.text(0.04, 0.92, f"({lab})", transform=ax.transAxes,
                fontsize=9)
        ax.set_xticks([-2, 0, 2])
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    own = np.load("rbm_own.npz")
    save(fig_bias(own), "week13_bias")
    save(fig_bas(own), "week13_bas")
    save(fig_mnist(own), "week13_mnist")
    save(fig_gauss(own), "week13_gauss")
    save(fig_pl(own, np.load("rbm_pytorch.npz"),
                np.load("rbm_keras.npz")), "week13_pl")
    save(fig_ising(np.load("rbm_ising.npz")), "week13_ising")
    save(fig_ebm(np.load("energy_langevin.npz")), "week13_ebm")

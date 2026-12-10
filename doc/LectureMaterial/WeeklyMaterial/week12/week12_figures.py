"""Figures of the week 12 slides, from the arrays written by
energy_models.py (energy_models.npz).  No number is placed by hand.
Each function takes the dictionary of arrays and returns a figure, so
that the notebook can show the same figures; run as a program it
writes the pdf and png files."""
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


def fig_chains(d):
    """Total-variation distance to the stationary distribution for the
    two single-site samplers, and the second eigenvalue of block Gibbs
    sampling as the weights grow."""
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6),
                            gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axs[0]
    n = int(d["d_chain"])
    t = np.arange(len(d["tvM"])) / n
    ax.semilogy(t, d["tvM"], color=BLUE, label="Metropolis")
    ax.semilogy(t, d["tvG"], color=RED, label="Gibbs")
    for tv, l2, col in ((d["tvM"], d["l2M"], BLUE),
                        (d["tvG"], d["l2G"], RED)):
        ref = tv[20 * n] * float(l2) ** (np.arange(len(tv)) - 20 * n)
        ax.semilogy(t, ref, color=col, ls=":", lw=1)
    ax.set_ylim(1e-13, 2)
    ax.set_xlim(0, 45)
    ax.set_xlabel("sweeps (7 single-unit steps each)")
    ax.set_ylabel(r"TV$(p_t,\pi)$")
    ax.set_title(r"(a) single-site chains; dotted: $\lambda_2^{\,t}$",
                 fontsize=10)
    ax.legend(fontsize=9)
    ax = axs[1]
    c = np.array([1, 2, 4, 8])
    ax.plot(c, 1 / (1 - d["lambda_block"]), "o-", color=BLUE)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(c)
    ax.set_xticklabels([str(v) for v in c])
    ax.set_xlabel("weights multiplied by $c$")
    ax.set_ylabel(r"sweeps to forget, $1/(1-\lambda_2)$")
    ax.set_title("(b) block Gibbs, $M=9$, $N=5$", fontsize=10)
    fig.tight_layout()
    return fig


def fig_gibbs(d):
    """Gibbs sampling of a correlated Gaussian: the first 30 sweeps on
    top of 3000 later points."""
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.9), sharex=True,
                            sharey=True)
    for ax, rho in zip(axs, (0.5, 0.9, 0.99)):
        pts, path = d[f"gibbs_pts_{rho}"], d[f"gibbs_path_{rho}"]
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=1.5, color=GREY, alpha=0.4)
        ax.plot(path[:, 0], path[:, 1], "-", lw=0.8, color=RED)
        ax.plot(*path[0], "o", ms=4, color=RED)
        ax.set_title(rf"$\rho={rho}$", fontsize=10)
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_aspect("equal")
        ax.set_xlabel("$a$")
    axs[0].set_ylabel("$b$")
    fig.tight_layout()
    return fig


def fig_ising(d):
    """The couplings a fully visible machine learns from Ising
    configurations."""
    fig, axs = plt.subplots(1, 4, figsize=(8.6, 2.5))
    mats = (0.3 * d["bonds"], d["J_300"], d["J_30000"], d["J_sampled"])
    names = ("true couplings", "300 samples", "30000 samples",
             "3000 samples,\nGibbs chains")
    for ax, Jm, name in zip(axs, mats, names):
        im = ax.imshow(Jm, cmap="RdBu_r", vmin=-0.45, vmax=0.45)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02, label="$J_{ij}$")
    return fig


def fig_hidden(d):
    """What the hidden units buy: KL against the number of them."""
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    ax = axs[0]
    ax.bar(range(5), np.r_[np.log(2), d["kl_parity"]],
           color=[GREY] + [BLUE] * 4)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["visible\nonly", "1", "2", "3", "4"])
    ax.axhline(np.log(2), color=GREY, ls=":", lw=1)
    ax.set_xlabel("hidden units $N$")
    ax.set_ylabel(r"KL(data $\|$ model)")
    ax.set_title("(a) parity of three bits", fontsize=10)
    ax = axs[1]
    ax.semilogy([2, 4, 8, 16], d["kl_bas"], "o-", color=BLUE)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xticklabels(["2", "4", "8", "16"])
    ax.set_xlabel("hidden units $N$")
    ax.set_ylabel(r"KL(data $\|$ model)")
    ax.set_title(r"(b) bars and stripes, $3\times3$", fontsize=10)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    d = np.load("energy_models.npz")
    save(fig_chains(d), "week12_chains")
    save(fig_gibbs(d), "week12_gibbs")
    save(fig_ising(d), "week12_ising")
    save(fig_hidden(d), "week12_hidden")

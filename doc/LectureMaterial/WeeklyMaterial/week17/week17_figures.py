"""Figures of the week 17 slides, from the arrays written by the
programs (flows_own.npz, flows_pytorch.npz, flows_boltzmann.npz,
flows_ising.npz).  No number is placed by hand.  Each function takes
dictionaries of arrays and returns a figure, so that the notebook can
show the same figures; run as a program it writes the pdf and png
files."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

from diffusion_own import line_mixture
from flows_own import mixture_cdf

plt.rcParams.update({"font.size": 10, "axes.grid": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200})
BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                               "#228833")


def save(fig, name):
    fig.savefig(name + ".pdf", bbox_inches="tight")
    fig.savefig(name + ".png", bbox_inches="tight")
    plt.close(fig)


def bare(ax, lim=2.5):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def fig_map(d):
    """The increasing map from the normal density to the two
    Gaussians of week 15, with the two densities on the axes."""
    mix = line_mixture()
    grid = np.linspace(-6, 6, 24001)
    cdf = mixture_cdf(mix, grid, 1.0)
    z = np.linspace(-3, 3, 601)
    x = np.interp(0.5 * (1 + erf(z / np.sqrt(2))), cdf, grid)
    fig = plt.figure(figsize=(4.2, 3.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 3.2], height_ratios=[3.2, 1],
                          hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(z, x, color=BLUE)
    ax.plot(d["map_z"], d["map_x"], "o", color=RED, ms=3)
    ax.set_xlim(-3, 3); ax.set_ylim(-2.6, 1.9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("$x=g(z)$", fontsize=10)
    ay = fig.add_subplot(gs[0, 0])
    xx = np.linspace(-2.6, 1.9, 400)
    ay.plot(np.exp(mix.logp(xx[:, None])), xx, color=RED)
    ay.set_ylim(-2.6, 1.9); ay.invert_xaxis()
    ay.set_xticks([]); ay.set_ylabel("$x$: data")
    az = fig.add_subplot(gs[1, 1])
    az.plot(z, np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi), color=GREY)
    az.set_xlim(-3, 3); az.invert_yaxis()
    az.set_yticks([]); az.set_xlabel("$z$: standard normal")
    return fig


def fig_ring(d):
    """The ring: density of the data, density of the flow with eight
    layers, and its samples."""
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.7))
    g = d["grid"]
    for ax, key, title in ((axs[0], "logp_data", "(a) data, $\\log p$"),
                           (axs[1], "logp_model", "(b) flow, $\\log p$")):
        ax.imshow(np.clip(d[key], -8, 1.5), origin="lower", cmap="magma",
                  extent=[g[0], g[-1], g[0], g[-1]], vmin=-8, vmax=1.5)
        bare(ax)
        ax.set_title(title, fontsize=10)
    axs[2].scatter(d["samples"][:, 0], d["samples"][:, 1], s=1.5,
                   color=BLUE, alpha=0.6)
    bare(axs[2])
    axs[2].set_title("(c) flow, 2000 samples", fontsize=10)
    fig.tight_layout()
    return fig


def fig_moons(t):
    """Two moons: the data, the flow, and the flow whose masks were
    trained."""
    fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.6))
    g = t["moons_grid"]
    axs[0].scatter(t["moons_data"][:, 0], t["moons_data"][:, 1], s=1.5,
                   color=GREY, alpha=0.6)
    axs[0].set_title("(a) data", fontsize=10)
    axs[1].imshow(np.clip(t["moons_logp"], -8, 1.5), origin="lower",
                  cmap="magma", extent=[g[0], g[-1], g[0], g[-1]],
                  vmin=-8, vmax=1.5)
    axs[1].set_title("(b) flow, $\\log p$", fontsize=10)
    axs[2].scatter(t["moons_fixed"][:, 0], t["moons_fixed"][:, 1], s=1.5,
                   color=BLUE, alpha=0.6)
    axs[2].set_title("(c) flow, samples", fontsize=10)
    axs[3].scatter(t["moons_trained"][:, 0], t["moons_trained"][:, 1],
                   s=1.5, color=RED, alpha=0.6)
    axs[3].set_title("(d) masks trained, samples", fontsize=10)
    for ax in axs[:3]:
        bare(ax)
    bare(axs[3], 12.0)
    fig.tight_layout()
    return fig


def fig_matching(t):
    """Flow matching on the ring: twelve paths from noise to data, and
    samples from ten Euler steps."""
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.8))
    p = t["fm_paths"]
    axs[0].plot(p[:, :, 0], p[:, :, 1], color=BLUE, lw=0.8)
    axs[0].plot(p[0, :, 0], p[0, :, 1], "o", color=GREY, ms=3)
    axs[0].plot(p[-1, :, 0], p[-1, :, 1], "o", color=RED, ms=3)
    axs[0].set_title("(a) paths, noise to data", fontsize=10)
    axs[1].scatter(t["fm_10"][:, 0], t["fm_10"][:, 1], s=1.5, color=BLUE,
                   alpha=0.6)
    axs[1].set_title("(b) 10 Euler steps", fontsize=10)
    for ax in axs:
        bare(ax)
    fig.tight_layout()
    return fig


def fig_boltzmann(b):
    """The double well: the mean field of the samples of the two
    flows, and the bound during training."""
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.6))
    bins = np.linspace(-2.2, 2.2, 61)
    ax = axs[0]
    ax.hist(b["double_well_sym"].mean(1), bins=bins, color=BLUE,
            density=True, alpha=0.6, label="symmetric flow")
    ax.hist(b["double_well"].mean(1), bins=bins, color=RED, density=True,
            histtype="step", lw=1.2, label="plain flow")
    ax.set_xlabel("mean field of a sample")
    ax.set_yticks([])
    ax.set_title("(a) samples", fontsize=10)
    ax.legend(fontsize=8, loc="upper center")
    ax = axs[1]
    for key, name, col in (("double_well_hist", "plain", RED),
                           ("double_well_sym_hist", "symmetric", BLUE)):
        h = b[key].reshape(-1, 50).mean(1)
        ax.plot(50 * np.arange(1, len(h) + 1), h, color=col, label=name)
    ax.axhline(float(b["double_well_exact"]), color="k", ls=":",
               label="$-\\log Z$")
    ax.set_ylim(float(b["double_well_exact"]) - 0.3,
                float(b["double_well_exact"]) + 2.5)
    ax.set_xlabel("updates"); ax.set_ylabel("$F_q$")
    ax.set_title("(b) the bound", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_ising(d):
    """The Ising model: entropy, energy and free energy per spin of
    the autoregressive model against the exact results."""
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.8))
    T = d["temps"]
    tc = 2 / np.log(1 + np.sqrt(2))
    ax = axs[0]
    ax.plot(T, d["entropy"], color="k", label="exact entropy")
    ax.plot(T, d["nll"], "s", color=RED, ms=4, label="$-\\log q$, test set")
    ax.set_xlabel("$T$"); ax.set_ylabel("per spin")
    ax.set_title("(a) entropy", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[1]
    ax.plot(T, d["e_exact"], color="k", label="exact")
    ax.plot(T, d["e_test"], "o", color=GREY, ms=4, label="Metropolis")
    ax.plot(T, d["e_gen"], "s", color=RED, ms=4, label="model")
    ax.set_xlabel("$T$"); ax.set_ylabel("energy per spin")
    ax.set_title("(b) energy", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[2]
    ax.plot(d["T4"], d["Fq"] - d["F"], "s-", color=RED, ms=4,
            label="$F_q-F$")
    ax.plot(d["T4"], np.abs(d["Fw"] - d["F"]), "o-", color=BLUE, ms=4,
            label="$|F_w-F|$, reweighted")
    ax.set_yscale("log")
    ax.set_xlabel("$T$"); ax.set_ylabel("per spin")
    ax.set_title("(c) free energy: distance to exact", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    for ax in axs:
        ax.axvline(tc, color=GREY, ls=":")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    own = np.load("flows_own.npz")
    pt = np.load("flows_pytorch.npz")
    save(fig_map(own), "week17_map")
    save(fig_ring(own), "week17_ring")
    save(fig_moons(pt), "week17_moons")
    save(fig_matching(pt), "week17_matching")
    save(fig_boltzmann(np.load("flows_boltzmann.npz")), "week17_boltzmann")
    save(fig_ising(np.load("flows_ising.npz")), "week17_ising")

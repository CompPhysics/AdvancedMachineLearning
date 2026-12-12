"""Figures of the week 16 slides, from the arrays written by the
programs (samplers_own.npz, samplers_pytorch.npz, diffusion_mnist.npz,
diffusion_ising.npz).  No number is placed by hand.  Each function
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


def fig_solvers(d):
    """The reverse process as a stochastic and as an ordinary
    differential equation, and the error of four solvers."""
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.9))
    s = np.linspace(1, 0, d["sde_path"].shape[0])
    axs[0].plot(s, d["sde_path"], lw=0.6, color=RED)
    axs[0].set_title("(a) reverse chain (stochastic)", fontsize=10)
    axs[1].plot(np.linspace(1, 0, d["flow_path"].shape[0]),
                d["flow_path"], lw=0.8, color=BLUE)
    axs[1].set_title("(b) probability flow (deterministic)", fontsize=10)
    for ax in axs[:2]:
        ax.set_xlim(1, 0)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlabel("$s$ (noise $\\to$ data)")
    axs[0].set_ylabel("$x$")
    ax = axs[2]
    for key, name, col, mk in (("euler", "Euler", GREY, "o"),
                               ("ddim", "DDIM", RED, "s"),
                               ("heun", "Heun", GREEN, "^"),
                               ("rk4", "Runge-Kutta 4", BLUE, "D")):
        ax.loglog(d["nfe"], d[key], mk + "-", color=col, ms=4, label=name)
    ax.set_xlabel("evaluations of the score")
    ax.set_ylabel("error of $x(0)$")
    ax.set_title("(c) four solvers, exact score", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_few_steps(d, t):
    """Few steps: the distance to the data in one dimension, and
    samples of the ring with ten steps."""
    fig = plt.figure(figsize=(5.8, 3.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1])
    ax = fig.add_subplot(gs[:, 0])
    st, few = d["few_steps"], d["few"]
    for j, (name, col, ls) in enumerate((
            ("ancestral, exact", BLUE, "-"), ("DDIM(1), exact", GREY, "-"),
            ("DDIM(0), exact", RED, "-"), ("ancestral, network", BLUE, "--"),
            ("DDIM(1), network", GREY, "--"),
            ("DDIM(0), network", RED, "--"))):
        ax.loglog(st, few[:, j], "o", ls=ls, color=col, ms=3, label=name)
    ax.set_xlabel("steps")
    ax.set_ylabel("KS distance")
    ax.set_title("(a) two Gaussians", fontsize=10)
    ax.legend(fontsize=7)
    for row, key, title in ((0, "ring_eta1", "(b) 10 steps, ancestral"),
                            (1, "ring_eta0", "(c) 10 steps, DDIM")):
        ax = fig.add_subplot(gs[row, 1])
        ax.scatter(t[key][:, 0], t[key][:, 1], s=1.5, color=BLUE, alpha=0.6)
        ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def fig_likelihood(t):
    """The likelihood of the model against the exact density."""
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.scatter(t["ll_exact"], t["ll_model"], s=3, color=BLUE, alpha=0.5)
    lim = [t["ll_exact"].min(), t["ll_exact"].max()]
    ax.plot(lim, lim, color="k", lw=0.8)
    ax.set_xlabel("exact $\\log p(x)$")
    ax.set_ylabel("model, from the flow")
    fig.tight_layout()
    return fig


def fig_guidance(t):
    """Samples of the conditional model on the ring with guidance
    (DDIM); the colour is the centre that was asked for."""
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    k = t["guided_k"]
    for ax, w, title in ((axs[0], "-1", "(a) $w=-1$: no condition"),
                         (axs[1], "0", "(b) $w=0$"),
                         (axs[2], "3", "(c) $w=3$")):
        ax.scatter(t["guided_" + w][:, 0], t["guided_" + w][:, 1], s=2,
                   c=k, cmap="tab10", alpha=0.6)
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def grid(ax, imgs, title):
    """imgs: (rows, cols, 16, 16)."""
    rows = [np.hstack(list(r)) for r in imgs]
    ax.imshow(np.vstack(rows), cmap="Greys", vmin=-1, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10)


def fig_mnist(m):
    """Generated digits, one class per row, without and with
    guidance (stochastic sampler, 50 steps)."""
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.4))
    grid(axs[0], m["gen_w0"], "(a) $w=0$")
    grid(axs[1], m["gen_w1"], "(b) $w=1$")
    fig.tight_layout()
    return fig


def fig_mnist_steps(m):
    """Test images, and digits from ten steps of DDIM."""
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.4))
    grid(axs[0], m["data"].reshape(4, 5, 16, 16), "(a) test images")
    grid(axs[1], m["gen_10steps"], "(b) $w=1$, DDIM, 10 steps")
    fig.tight_layout()
    return fig


def fig_ising(d):
    """The Ising model: energy, magnetisation, correlation function
    and configurations."""
    fig = plt.figure(figsize=(10.0, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    T = d["temps"]
    tc = 2 / np.log(1 + np.sqrt(2))
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(T, d["e_exact"], color="k", label="exact ($16\\times16$)")
    ax.plot(T, d["e_test"], "o", color=GREY, ms=4, label="Metropolis")
    ax.plot(T, d["e_ddim"], "s", color=BLUE, ms=4, mfc="w",
            label="diffusion, DDIM")
    ax.plot(T, d["e_gen"], "s", color=RED, ms=4,
            label="diffusion, stochastic")
    ax.axvline(tc, color=GREY, ls=":")
    ax.set_xlabel("$T$"); ax.set_ylabel("energy per spin")
    ax.set_title("(a) energy", fontsize=10)
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(T, d["m_test"], "o-", color=GREY, ms=4, label="Metropolis")
    ax.plot(T, d["m_gen"], "s-", color=RED, ms=4, label="diffusion model")
    ax.axvline(tc, color=GREY, ls=":")
    ax.set_xlabel("$T$"); ax.set_ylabel(r"$\langle|m|\rangle$")
    ax.set_title("(b) magnetisation", fontsize=10)
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    r = np.arange(9)
    for key, col in (("2.2", BLUE), ("2.6", GREEN), ("4.0", RED)):
        ax.plot(r, d["g_data_" + key], "o-", color=col, ms=3,
                label=f"$T={key}$")
        ax.plot(r, d["g_gen_" + key], "s--", color=col, ms=3, mfc="w")
    ax.set_xlabel("distance $r$")
    ax.set_ylabel(r"$\langle s_is_{i+r}\rangle$")
    ax.set_title("(c) correlations: data (full), model (dashed)",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, :])
    top = np.hstack([np.pad(p, 1, constant_values=0) for p in d["pics_data"]])
    bot = np.hstack([np.pad(p, 1, constant_values=0) for p in d["pics_gen"]])
    ax.imshow(np.vstack([top, bot]), cmap="Greys", vmin=-1, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(d) configurations at $T=" + ", ".join(
        f"{t:.1f}" for t in T[::3]) + "$: Metropolis (top), diffusion"
        " model (bottom)", fontsize=10)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    own = np.load("samplers_own.npz")
    pt = np.load("samplers_pytorch.npz")
    save(fig_solvers(own), "week16_solvers")
    save(fig_few_steps(own, pt), "week16_fewsteps")
    save(fig_likelihood(pt), "week16_likelihood")
    save(fig_guidance(pt), "week16_guidance")
    mn = np.load("diffusion_mnist.npz")
    save(fig_mnist(mn), "week16_mnist")
    save(fig_mnist_steps(mn), "week16_mnist_steps")
    save(fig_ising(np.load("diffusion_ising.npz")), "week16_ising")

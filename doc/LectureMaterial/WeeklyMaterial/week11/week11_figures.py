"""Figures of the week 11 slides, from the arrays written by the programs
(transformer_layers.npz, attention_pde.npz).  No number is placed by
hand.  Each function takes a dictionary of arrays and returns a figure,
so that the notebook can show the same figures; run as a program it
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


def smooth(c, w=50):
    return np.convolve(c, np.ones(w) / w, mode="valid")


def fig_recall(d):
    """Associative recall with our own code: the training cost with one
    and with two blocks."""
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.plot(smooth(d["cost_L4_b1"]), color=RED, label="one block")
    ax.plot(smooth(d["cost_L4_b2"]), color=BLUE, label="two blocks")
    ax.axhline(np.log(8), color=GREY, ls=":", lw=1)
    ax.text(2900, np.log(8) + 0.03, r"$\log 8$", ha="right", fontsize=9,
            color=GREY)
    ax.set_xlabel("update"); ax.set_ylabel("cross-entropy (mean of 50)")
    ax.set_title("training on associative recall, $L=4$", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def fig_heads(d):
    """The two attention patterns of the trained two-block model."""
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3),
                            gridspec_kw={"width_ratios": [1, 1.25]})
    names = ["$k_1$", "$v_1$", "$k_2$", "$v_2$", "$k_3$", "$v_3$", "$k_4$",
             "$v_4$", "$k_q$"]
    ax = axs[0]
    im = ax.imshow(d["A1"], cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(9)); ax.set_xticklabels(names, fontsize=8)
    ax.set_yticks(range(9)); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("attends to"); ax.set_ylabel("token")
    ax.set_title("(a) block 1: one place back", fontsize=10)
    ax = axs[1]
    im = ax.imshow(d["A2_last"], cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(9)); ax.set_xticklabels(names, fontsize=8)
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"$k_q=k_{j}$" for j in range(1, 5)], fontsize=8)
    ax.set_xlabel("the last token attends to")
    ax.set_title("(b) block 2: the wanted value", fontsize=10)
    fig.colorbar(im, ax=axs[1], fraction=0.035, pad=0.03)
    fig.tight_layout()
    return fig


def fig_heat(d):
    """The heat equation as one attention layer."""
    x = d["heat_x"]
    fig, axs = plt.subplots(1, 4, figsize=(10.4, 2.9),
                            gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    ax = axs[0]
    ax.plot(x, d["heat_u0"], color=GREY, lw=1, label="$u_0$")
    ax.plot(x, d["heat_ut"], color=BLUE, lw=2.5, alpha=0.5,
            label="exact $u(t=0.5)$")
    ax.plot(x, d["heat_A"] @ d["heat_u0"], color=RED, lw=1, ls="--",
            label="attention")
    ax.set_xlim(-6, 6); ax.set_xlabel("$x$")
    ax.set_title("(a) one head, no training", fontsize=9)
    ax.legend(fontsize=7)
    mid = np.abs(x) < 3
    for ax, key, t in zip(axs[1:], ("heat_A_small", "heat_A", "heat_A_large"),
                          (0.01, 0.5, 2.0)):
        A = d[key][mid][:, mid]
        ax.imshow(A, cmap="Blues", extent=(-3, 3, 3, -3))
        ax.set_title(f"$A$ at $t={t}$", fontsize=9)
        ax.set_xlabel("$x_j$")
    axs[1].set_ylabel("$x_i$")
    fig.tight_layout()
    return fig


def fig_green(d):
    """The learned attention matrix and the Green's function."""
    x = d["gr_x"]
    fig, axs = plt.subplots(1, 4, figsize=(10.4, 2.9),
                            gridspec_kw={"width_ratios": [1, 1, 1.25, 1.25]})
    vmax = d["gr_A_exact"].max()
    for ax, key, title in zip(axs[:2], ("gr_A", "gr_A_exact"),
                              ("(a) learned $A$",
                               "(b) $G$, rows normalised")):
        ax.imshow(d[key], cmap="Blues", vmin=0, vmax=vmax,
                  extent=(0, 1, 1, 0))
        ax.set_title(title, fontsize=9); ax.set_xlabel("$x_j$")
    axs[0].set_ylabel("$x_i$")
    ax = axs[2]
    for i, c in ((4, GREEN), (16, BLUE), (26, RED)):
        ax.plot(x, d["gr_A_exact"][i], color=c, lw=2.5, alpha=0.4)
        ax.plot(x, d["gr_A"][i], color=c, lw=1, ls="--")
    ax.set_xlabel("$x_j$")
    ax.set_title("(c) three rows: exact (thick), learned", fontsize=9)
    ax = axs[3]
    ax.plot(d["gr_pts"], d["gr_u"], color=BLUE, lw=2.5, alpha=0.5,
            label="exact $u$")
    ax.plot(d["gr_pts"], d["gr_pred"], color=RED, lw=1, ls="--",
            label="attention")
    ax.set_xlabel("$x$")
    ax.set_title("(d) trained on 33 points, used on 129", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_burgers(d):
    """Burgers: fields, and the attention matrices by hand and learned."""
    x = d["bg_x"]
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.1),
                            gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axs[0]
    ax.plot(x, d["bg_u0"], color=GREY, lw=1, label="$u_0$")
    ax.plot(x, d["bg_u"], color=BLUE, lw=3, alpha=0.4, label="exact $u(t)$")
    ax.plot(x, d["bg_lin"], color=YEL, lw=1.2, label="best linear map")
    ax.plot(x, d["bg_att"], color=RED, lw=1, ls="--", label="attention, by hand")
    ax.plot(x, d["bg_learned"], color=GREEN, lw=1, ls=":",
            label="attention, learned")
    ax.set_xlabel("$x$"); ax.set_title("(a) one test field", fontsize=9)
    ax.legend(fontsize=7)
    foot = np.mod(x - d["bg_u"] * float(d["bg_t"]), 2 * np.pi)
    for ax, key, title in zip(axs[1:], ("bg_A", "bg_A_learned"),
                              ("(b) $A$ by hand", "(c) $A$ learned")):
        ax.imshow(d[key], cmap="Blues", extent=(0, 2 * np.pi, 2 * np.pi, 0),
                  vmax=0.6 * d[key].max())
        ax.plot(x, x, color=GREY, lw=0.6, ls=":")
        ax.plot(foot, x, ".", color=RED, ms=0.8)
        ax.set_xlim(0, 2 * np.pi); ax.set_ylim(2 * np.pi, 0)
        ax.set_xlabel("$x_j$"); ax.set_title(title, fontsize=9)
    axs[1].set_ylabel("$x_i$")
    fig.tight_layout()
    return fig


def load_arrays():
    d = {}
    for name in ("transformer_layers.npz", "attention_pde.npz"):
        d.update(np.load(name))
    return d


FIGURES = {"week11_recall": fig_recall, "week11_heads": fig_heads,
           "week11_heat": fig_heat,
           "week11_green": fig_green, "week11_burgers": fig_burgers}

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    arrays = load_arrays()
    for name, make in FIGURES.items():
        save(make(arrays), name)

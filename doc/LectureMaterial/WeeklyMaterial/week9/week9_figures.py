"""Figures of the week 9 slides, from pca_and_linear_ae.npz (written by
pca_and_linear_ae.py).  No number is placed by hand.  Each function takes
the dictionary of arrays and returns a figure, so that the notebook can
show the same figures; run as a program it writes the pdf and png files."""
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


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GREY); s.set_linewidth(0.6)


def fig_gauss(d):
    """The two-dimensional Gaussian: principal axes and the projection."""
    X, mu, U, lam = d["gauss_X"], d["gauss_mu"], d["gauss_U"], d["gauss_lam"]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.plot(X[:, 0], X[:, 1], ".", color=GREY, ms=2, alpha=0.5)
    for j, col in ((0, RED), (1, BLUE)):
        v = 2 * np.sqrt(lam[j]) * U[:, j]
        ax.annotate("", xy=mu + v, xytext=mu,
                    arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax.text(*(mu + 1.25 * v), rf"$2\sqrt{{\lambda_{j + 1}}}\,u_{j + 1}$",
                color=col, fontsize=9, ha="center", va="center",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    for x in X[:12]:
        foot = mu + ((x - mu) @ U[:, 0]) * U[:, 0]
        ax.plot([x[0], foot[0]], [x[1], foot[1]], color=GREEN, lw=0.9)
        ax.plot(*foot, "o", color=GREEN, ms=3)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    return fig


def fig_spectra(d):
    """Spectra: the cancer data and MNIST."""
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    if "cancer_lam" in d:
        lc = d["cancer_lam"]
        axs[0].bar(np.arange(1, 31), lc / lc.sum(), color=BLUE, width=0.8)
        ax2 = axs[0].twinx()
        ax2.plot(np.arange(1, 31), np.cumsum(lc) / lc.sum(), "o-", color=RED,
                 ms=3, lw=1.2)
        ax2.set_ylim(0, 1.02); ax2.set_ylabel("cumulative", color=RED)
        ax2.spines["top"].set_visible(False)
        axs[0].set_xlabel("principal direction $i$")
        axs[0].set_ylabel(r"$\lambda_i/\sum_j\lambda_j$", color=BLUE)
        axs[0].set_title("cancer data, $d=30$", fontsize=9)
    lm = d["mnist_lam"]
    frac = np.cumsum(lm) / lm.sum()
    axs[1].plot(np.arange(1, 785), frac, color=BLUE, lw=1.6)
    for f in (0.90, 0.95, 0.99):
        p = int(np.searchsorted(frac, f) + 1)
        axs[1].plot([p, p], [0, f], color=GREY, lw=0.8, ls="--")
        axs[1].plot(p, f, "o", color=RED, ms=4)
        axs[1].text(p + 12, f - 0.07, f"{int(100 * f)} %: $p={p}$", fontsize=8)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("number of directions $p$")
    axs[1].set_ylabel("fraction of the variance")
    axs[1].set_title("MNIST, $d=784$", fontsize=9)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_digits(d):
    """Eigen-digits and reconstructions."""
    fig, axs = plt.subplots(5, 9, figsize=(9.0, 5.2),
                            gridspec_kw={"width_ratios": [1.1] + [1] * 8})
    axs[0, 0].imshow(d["mnist_mean"].reshape(28, 28), cmap="gray")
    axs[0, 0].set_title("mean", fontsize=8)
    bare(axs[0, 0])
    for j in range(8):
        v = d["mnist_U"][:, j].reshape(28, 28)
        axs[0, j + 1].imshow(v, cmap="RdBu_r", vmin=-np.abs(v).max(),
                             vmax=np.abs(v).max())
        axs[0, j + 1].set_title(f"$u_{{{j + 1}}}$", fontsize=8)
        bare(axs[0, j + 1])
    for r, (key, lab) in enumerate((("mnist_img", "test\nimages"),
                                    ("mnist_rec2", "$p=2$"),
                                    ("mnist_rec16", "$p=16$"),
                                    ("mnist_rec64", "$p=64$")), start=1):
        axs[r, 0].axis("off")
        axs[r, 0].text(0.5, 0.5, lab, ha="center", va="center", fontsize=10,
                       transform=axs[r, 0].transAxes)
        for j in range(8):
            axs[r, j + 1].imshow(d[key][j].reshape(28, 28), cmap="gray",
                                 vmin=0, vmax=1)
            bare(axs[r, j + 1])
    fig.tight_layout(pad=0.3)
    return fig


def fig_training(d):
    """Training of the linear autoencoder."""
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.1))
    c, floor = d["ae_costs"], float(d["ae_floor"])
    t = np.arange(1, len(c) + 1)
    axs[0].loglog(t, np.maximum(c - floor, 1e-16), color=BLUE, lw=1.5)
    axs[0].set_xlabel("gradient-descent step")
    axs[0].set_ylabel(r"cost $-\ \sum_{i>p}\lambda_i$")
    axs[0].set_title("random start of size 0.5", fontsize=9)
    cs, tails = d["stair_costs"], d["stair_tails"]
    axs[1].semilogy(np.arange(len(cs)), cs, color=BLUE, lw=1.6)
    for k, tl in enumerate(tails):
        axs[1].axhline(tl, color=RED, lw=0.8, ls="--")
        axs[1].text(395, tl * 1.12, rf"$\sum_{{i>{k}}}\lambda_i$", color=RED,
                    fontsize=8, ha="right")
    axs[1].set_xlim(0, 400)
    axs[1].set_xlabel("gradient-descent step")
    axs[1].set_ylabel("cost")
    axs[1].set_title("start of size $10^{-4}$: one direction at a time",
                     fontsize=9)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_fourier(d):
    """PCA of a translation-invariant ensemble."""
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.9),
                            gridspec_kw={"width_ratios": [1, 1.4, 1.2]})
    S = d["shift_S"]
    top = np.abs(S).max()
    axs[0].imshow(S, cmap="RdBu_r", vmin=-top, vmax=top)
    axs[0].set_title("covariance: circulant", fontsize=9)
    bare(axs[0])
    for j, col in zip(range(5), (BLUE, BLUE, RED, RED, GREEN)):
        axs[1].plot(d["shift_U"][:, j] + 0.0, color=col, lw=1.3,
                    ls="-" if j % 2 == 0 else "--", label=f"$u_{j + 1}$")
    axs[1].set_title("principal directions: plane waves", fontsize=9)
    axs[1].legend(fontsize=7.5, ncol=5, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), columnspacing=0.8,
                  handlelength=1.5)
    lam, power = d["shift_lam"], np.sort(d["shift_power"])[::-1]
    axs[2].semilogy(np.arange(1, len(lam)), lam[:-1], "o", color=BLUE, ms=4,
                    label=r"eigenvalues $\lambda_i$")
    axs[2].semilogy(np.arange(1, len(lam)), power[:-1], "x", color=RED, ms=6,
                    label="power spectrum")
    axs[2].set_xlabel("index")
    axs[2].legend(fontsize=8)
    axs[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig


FIGURES = {"week9_gauss": fig_gauss, "week9_spectra": fig_spectra,
           "week9_digits": fig_digits, "week9_training": fig_training,
           "week9_fourier": fig_fourier}

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    arrays = np.load("pca_and_linear_ae.npz")
    for name, make in FIGURES.items():
        save(make(arrays), name)

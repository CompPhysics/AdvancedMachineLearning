"""Figures of the week 10 slides, from the arrays written by the programs
(beyond_pca.npz, ae_layers.npz, ae_pytorch.npz).  No number is placed by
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


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GREY); s.set_linewidth(0.6)


def fig_helix(d):
    """The helix: PCA with one direction, the autoencoder with a code of
    one number, and that code against the position on the curve."""
    X, t = d["hx_X"], d["hx_t"]
    fig = plt.figure(figsize=(9.6, 3.1))
    for k, (key, title) in enumerate((("hx_pca", "PCA, $p=1$"),
                                      ("hx_rec", "autoencoder, $p=1$"))):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=3,
                   alpha=0.5)
        R = d[key]
        ax.scatter(R[:, 0], R[:, 1], R[:, 2], color=RED, s=2)
        ax.set_title(title, fontsize=9, pad=-2)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.view_init(elev=22, azim=-60)
    ax = fig.add_subplot(1, 3, 3)
    ax.scatter(t, d["hx_z"], c=t, cmap="viridis", s=5)
    ax.set_xlabel("position on the curve $t$")
    ax.set_ylabel("code $z$")
    ax.set_title("the code is not a coordinate", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_score(d):
    """The displacement field (r(x) - x) / s^2 of an overcomplete
    autoencoder without and with noise, and the exact score."""
    G = d["sc_grid"]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2), sharex=True,
                            sharey=True)
    scale = 60.0
    for ax, key, title in zip(
            axs, ("sc_plain", "sc_learned", "sc_exact"),
            ("trained without noise", "trained with noise $s=0.3$",
             r"exact $\nabla\log p_s$")):
        ax.plot(d["sc_X"][:, 0], d["sc_X"][:, 1], ".", color=GREY, ms=1.5,
                alpha=0.4)
        V = d[key]
        ax.quiver(G[:, 0], G[:, 1], V[:, 0], V[:, 1], color=BLUE,
                  angles="xy", scale_units="xy", scale=scale, width=0.005)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-3.3, 3.3); ax.set_ylim(-2.3, 4.3)
    axs[0].set_ylabel(r"$(r(x)-x)/s^2$")
    fig.tight_layout()
    return fig


def image_rows(rows, labels, figsize):
    n = len(rows[0])
    fig, axs = plt.subplots(len(rows), n + 1, figsize=figsize,
                            gridspec_kw={"width_ratios": [1.7] + [1] * n})
    for r, (imgs, lab) in enumerate(zip(rows, labels)):
        axs[r, 0].axis("off")
        axs[r, 0].text(0.5, 0.5, lab, ha="center", va="center", fontsize=9,
                       transform=axs[r, 0].transAxes)
        for j in range(n):
            axs[r, j + 1].imshow(imgs[j], cmap="gray", vmin=0, vmax=1)
            bare(axs[r, j + 1])
    fig.tight_layout(pad=0.3)
    return fig


def fig_mnist(d):
    """Eight test images and their reconstructions at p = 32."""
    e = lambda k: f"{float(d['err_' + k]):.2f}"
    return image_rows(
        [d["clean"], d["rec_pca"], d["rec_dense"], d["rec_conv"]],
        ["test\nimages", "PCA\n" + e("floor"), "dense\n" + e("dense"),
         "convolutional\n" + e("conv")], (9.0, 4.3))


def fig_denoise(d):
    """Clean, noisy, the best linear denoiser, the denoising
    autoencoder."""
    return image_rows(
        [d["dn_clean"], d["dn_noisy"], d["dn_wiener"], d["dn_denoised"]],
        ["clean", "noisy,\n$s=0.5$", "Wiener\nfilter",
         "denoising\nautoencoder"], (9.0, 4.3))


def fig_latent(d):
    """Codes of two numbers of 3000 test digits: PCA and the
    autoencoder."""
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.9))
    y = d["lat_y"]
    for ax, key, title in zip(axs, ("lat_pca", "lat_ae"),
                              ("PCA, $p=2$", "autoencoder, $p=2$")):
        sc = ax.scatter(d[key][:, 0], d[key][:, 1], c=y, cmap="tab10", s=3,
                        vmin=-0.5, vmax=9.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("$z_1$"); ax.set_ylabel("$z_2$")
    fig.colorbar(sc, ax=axs, ticks=range(10), fraction=0.03, pad=0.02,
                 label="digit")
    return fig


def fig_generate(d):
    """Decoding codes of data, codes drawn from N(0, I), and codes drawn
    uniformly from the box that contains the codes of the test set."""
    return image_rows(
        [d["gen_data"], d["gen_normal"], d["gen_box"]],
        ["codes of\ntest images", "$z\\sim\\mathcal{N}(0,I)$",
         "$z$ uniform\nin the box"], (9.0, 3.3))


def load_arrays():
    d = {}
    for name in ("beyond_pca.npz", "ae_layers.npz", "ae_pytorch.npz"):
        d.update(np.load(name))
    return d


FIGURES = {"week10_helix": fig_helix, "week10_score": fig_score,
           "week10_mnist": fig_mnist, "week10_denoise": fig_denoise,
           "week10_latent": fig_latent, "week10_generate": fig_generate}

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    arrays = load_arrays()
    for name, make in FIGURES.items():
        save(make(arrays), name)

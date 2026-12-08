"""Figures of the week 7 slides, from convolution_mathematics.npz (written
by convolution_mathematics.py).  No number is placed by hand."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.grid": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200})
BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                               "#228833")
d = np.load("convolution_mathematics.npz")


def matrix(ax, M, title, vmax=None):
    vmax = np.abs(M).max() if vmax is None else vmax
    ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GREY)
    ax.set_title(title, fontsize=9)


# ---- frequency responses of three filters of length three
fig, ax = plt.subplots(figsize=(4.6, 3.1))
n = 256
k = np.arange(n // 2 + 1)
for ker, col, lab in (([1 / 3, 1 / 3, 1 / 3], BLUE, "mean $(1,1,1)/3$"),
                      ([-1.0, 0, 1], RED, "difference $(-1,0,1)$"),
                      ([0.25, 0.5, 0.25], GREEN,
                       "binomial $(1,2,1)/4$")):
    c = np.zeros(n); c[:3] = ker
    ax.plot(2 * k / n, np.abs(np.fft.fft(c))[k], color=col, lw=1.6,
            label=lab)
ax.set_xlabel(r"frequency $2k/n$ (1 = fastest oscillation)")
ax.set_ylabel(r"$|\hat{c}_k|$, eigenvalues of the circulant matrix")
ax.set_ylim(0, 2.9)
ax.legend(fontsize=8.5, loc="upper left", ncol=1)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("week7_spectrum.pdf", bbox_inches="tight")
fig.savefig("week7_spectrum.png", bbox_inches="tight")

# ---- the group average
fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.8))
vmax = np.abs(d["A"]).max()
matrix(axs[0], d["A"], r"a random linear map $A$", vmax)
matrix(axs[1], d["Abar"],
       r"$\bar{A}=\frac{1}{n}\sum_s T_s^{-1}AT_s$: circulant", vmax)
fig.tight_layout()
fig.savefig("week7_average.pdf", bbox_inches="tight")
fig.savefig("week7_average.png", bbox_inches="tight")

# ---- the receptive field, measured
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.9))
for ax, key, title in ((axs[0], "touched_avg", "average pooling"),
                       (axs[1], "touched_max", "max pooling")):
    M = d[key].astype(float)
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1.4)
    ax.set_xticks([0, 9, 18, 27]); ax.set_yticks([0, 9, 18, 27])
    ax.set_title(f"{title}: {int(M.sum())} pixels", fontsize=9)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GREY)
fig.tight_layout()
fig.savefig("week7_receptive.pdf", bbox_inches="tight")
fig.savefig("week7_receptive.png", bbox_inches="tight")

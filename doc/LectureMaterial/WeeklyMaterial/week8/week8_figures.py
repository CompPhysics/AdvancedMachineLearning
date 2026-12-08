"""Figures of the week 8 slides, from the files written by cnn_layers.py,
three_codes.py and shift_experiment.py.  No number is placed by hand."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.grid": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200})
BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                               "#228833")
d = np.load("cnn_layers.npz")


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GREY); s.set_linewidth(0.6)


# ---- what the first layer learned: filters, frequency responses, maps
W = d["W1"][:, 0]                                   # (8, 3, 3)
fig, axs = plt.subplots(3, 9, figsize=(10.5, 3.7),
                        gridspec_kw={"width_ratios": [1.15] + [1] * 8})
axs[0, 0].imshow(d["image"], cmap="gray"); bare(axs[0, 0])
axs[0, 0].set_title("test image", fontsize=8)
for r in (1, 2):
    axs[r, 0].axis("off")
axs[1, 0].text(0.5, 0.5, r"$|\hat{W}(k_x,k_y)|$" + "\n(zero frequency\n"
               "in the centre)", ha="center", va="center", fontsize=8,
               transform=axs[1, 0].transAxes)
axs[2, 0].text(0.5, 0.5, "feature map\nafter ReLU", ha="center",
               va="center", fontsize=8, transform=axs[2, 0].transAxes)
vmax = np.abs(W).max()
for k in range(8):
    axs[0, k + 1].imshow(W[k], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axs[0, k + 1].set_title(f"filter {k + 1}, sum {W[k].sum():+.2f}",
                            fontsize=7)
    pad = np.zeros((16, 16)); pad[:3, :3] = W[k]
    axs[1, k + 1].imshow(np.fft.fftshift(np.abs(np.fft.fft2(pad))),
                         cmap="viridis", vmin=0)
    axs[2, k + 1].imshow(d["relu1"][k], cmap="gray_r")
    for r in range(3):
        bare(axs[r, k + 1])
fig.tight_layout(pad=0.3)
fig.savefig("week8_filters.pdf", bbox_inches="tight")
fig.savefig("week8_filters.png", bbox_inches="tight")

# ---- training with our code: the cost, batch by batch
t = np.load("three_codes.npz")
fig, ax = plt.subplots(figsize=(4.6, 3.0))
bc = d["batch_costs"]
win = 25
smooth = np.convolve(bc, np.ones(win) / win, mode="valid")
ax.semilogy(np.arange(len(bc)) + 1, bc, color=GREY, lw=0.4, alpha=0.5)
ax.semilogy(np.arange(len(smooth)) + win, smooth, color=BLUE, lw=1.5,
            label=f"mean over {win} batches")
ax.set_xlabel("mini-batch (32 images); one epoch")
ax.set_ylabel("cost")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("week8_cost.pdf", bbox_inches="tight")
fig.savefig("week8_cost.png", bbox_inches="tight")

# ---- the three codes against each other
fig, ax = plt.subplots(figsize=(4.4, 3.0))
steps = np.arange(1, 201)
floor = 1e-17
for key, col, lab, col_idx in (
        ("costs0", GREY, "gradient descent: ours - Keras", 2),
        ("costs1", BLUE, "Adam: ours - PyTorch", 1),
        ("costs1", RED, "Adam: ours - Keras", 2),
        ("costs2", GREEN, "Adam written as in Keras: ours - Keras", 2)):
    c = t[key]
    ax.semilogy(steps, np.maximum(np.abs(c[:, 0] - c[:, col_idx]), floor),
                color=col, lw=1.0, label=lab)
ax.set_ylim(floor / 3, 1e0)
ax.set_xlabel("training step (identical mini-batches)")
ax.set_ylabel("|difference of the costs|")
ax.legend(fontsize=8, loc="center right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("week8_agreement.pdf", bbox_inches="tight")
fig.savefig("week8_agreement.png", bbox_inches="tight")

# ---- a digit that moved
s = np.load("shift_experiment.npz")
fig, ax = plt.subplots(figsize=(4.8, 3.2))
labels = {"dense": "dense network", "CNN": "CNN, flatten + dense",
          "CNN, GAP": "CNN, global average pooling",
          "CNN, aug": "CNN, trained on moved digits"}
for i, (name, col, mk) in enumerate(zip(s["names"],
                                        (GREY, BLUE, GREEN, RED),
                                        ("o", "s", "^", "D"))):
    a = s["acc"][i]
    ax.fill_between(s["shifts"], a.min(axis=0), a.max(axis=0), color=col,
                    alpha=0.2, lw=0)
    ax.plot(s["shifts"], a.mean(axis=0), mk + "-", color=col, lw=1.4, ms=4,
            label=labels[str(name)])
ax.set_xlabel("test digits moved to the right (pixels)")
ax.set_ylabel("test accuracy")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=7.5, loc="lower left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("week8_shift.pdf", bbox_inches="tight")
fig.savefig("week8_shift.png", bbox_inches="tight")

# ---- twelve of the errors
fig, axs = plt.subplots(1, 12, figsize=(9.6, 1.15))
for k, ax in enumerate(axs):
    ax.imshow(d["wrong_images"][k], cmap="gray_r"); bare(ax)
    ax.set_title(f"{d['wrong_true'][k]} read as {d['wrong_pred'][k]}",
                 fontsize=7)
fig.tight_layout(pad=0.2)
fig.savefig("week8_errors.pdf", bbox_inches="tight")
fig.savefig("week8_errors.png", bbox_inches="tight")

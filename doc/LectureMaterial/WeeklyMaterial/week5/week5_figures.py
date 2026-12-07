"""Figures of the week 5 slides, from rnn_dynamics.npz (written by
rnn_dynamics.py, the program of Section 11.9 of the lecture notes).  No number is placed by hand."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200})


def find(name):
    """A file of Chapter 11: next to this script, or in BookPrograms."""
    prog = os.path.join("..", "..", "..", "BookPrograms",
                        "chapter11_recurrent_networks", name)
    return name if os.path.exists(name) else prog


BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                               "#228833")
d = np.load(find("rnn_dynamics.npz"))

# ---- fixed points and forgetting
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5))
ax = axs[0]
w, h = d["bif_w"], d["bif_h"]
ax.plot(w[w <= 1], 0 * w[w <= 1], color=BLUE, lw=1.8, label="stable")
ax.plot(w[w > 1], h[w > 1], color=BLUE, lw=1.8)
ax.plot(w[w > 1], -h[w > 1], color=BLUE, lw=1.8)
ax.plot(w[w >= 1], 0 * w[w >= 1], color=RED, lw=1.5, ls="--",
        label="unstable")
ax.set_xlabel(r"recurrent weight $w$")
ax.set_ylabel(r"fixed points $h^\star$")
ax.set_title(r"(a) fixed points of $h\leftarrow\tanh(wh)$")
ax.legend(fontsize=8)
ax = axs[1]
t = d["dist_t"]
for key, lab, col in (("dist_05", r"$\sigma_{\max}=0.5$", BLUE),
                      ("dist_09", r"$\sigma_{\max}=0.9$", GREEN),
                      ("dist_15", r"$\sigma_{\max}=1.5$", YEL),
                      ("dist_30", r"$\sigma_{\max}=3.0$", RED)):
    ax.semilogy(t, np.where(d[key] > 0, d[key], np.nan), color=col, lw=1.6,
                label=lab)
ax.semilogy(t, 0.9 ** t, color=GREEN, lw=1.0, ls=":", label=r"bound $0.9^{t}$")
ax.set_ylim(1e-23, 1e2)
ax.set_xlabel(r"step $t$")
ax.set_ylabel("distance / initial distance")
ax.set_title("(b) two initial states, the same inputs")
ax.legend(fontsize=8, ncol=3, loc="lower left")
fig.tight_layout()
fig.savefig("week5_dynamics.pdf", bbox_inches="tight")
fig.savefig("week5_dynamics.png", bbox_inches="tight")

# ---- the velocity in the hidden state
fig, ax = plt.subplots(figsize=(4.6, 3.3))
n = np.arange(1, 41)
ax.plot(n, d["r2_h"], "o-", color=BLUE, ms=3, lw=1.2,
        label=r"from $h_n$, trained network")
ax.plot(n, d["r2_u"], "s--", color=GREEN, ms=3, lw=1.0,
        label=r"from $h_n$, untrained network")
ax.plot(n, d["r2_x"][:40], "^:", color=RED, ms=3, lw=1.0,
        label=r"from $x_n$ alone")
ax.set_xlim(0.5, 12.5)
ax.set_ylim(-0.15, 1.08)
ax.set_xlabel("number of inputs seen")
ax.set_ylabel(r"$R^{2}$ of a linear readout of $v_n$")
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig("week5_readout.pdf", bbox_inches="tight")
fig.savefig("week5_readout.png", bbox_inches="tight")
print("week5_dynamics, week5_readout")

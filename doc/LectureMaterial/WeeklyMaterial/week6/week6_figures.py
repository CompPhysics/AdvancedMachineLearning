"""Figures of the week 6 slides, from gated_networks.npz (written by
gated_networks.py) and rnn_dynamics.npz (written by rnn_dynamics.py).
No number is placed by hand."""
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
g = np.load("gated_networks.npz")
d = np.load(find("rnn_dynamics.npz"))

# ---- the adding problem
fig, ax = plt.subplots(figsize=(4.6, 3.3))
T, A = g["adding_T"], g["adding"]
for k, (lab, col, mk) in enumerate((("predict the mean", GREY, ":"),
                                    ("simple network", RED, "o-"),
                                    (r"LSTM, $b_f=0$", YEL, "s-"),
                                    (r"LSTM, $b_f=1$", BLUE, "s-"),
                                    ("GRU", GREEN, "^-"))):
    ax.semilogy(T, A[:, k], mk, color=col, lw=1.4, ms=5, label=lab)
ax.set_xticks(T)
ax.set_xlabel(r"sequence length $T$")
ax.set_ylabel("mean squared error")
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig("week6_adding.pdf", bbox_inches="tight")
fig.savefig("week6_adding.png", bbox_inches="tight")

# ---- free runs of the LSTM
fig, axs = plt.subplots(2, 1, figsize=(5.4, 4.6), sharex=True)
t = 0.1 * np.arange(101)
for ax, name, title in ((axs[0], "oscillator", "driven oscillator"),
                        (axs[1], "pendulum", "pendulum")):
    for j, col in enumerate((BLUE, RED, GREEN)):
        ax.plot(t, g[f"true_{name}"][j], color=col, lw=1.0)
        ax.plot(t[30:], g[f"free_{name}"][j], "--", color=col, lw=1.6)
    ax.axvline(3.0, color=GREY, lw=0.8, ls=":")
    ax.set_ylabel(r"$x(t)$")
    ax.set_title(title + ": exact (solid) and the LSTM on its own output "
                 "(dashed)", fontsize=8.5)
axs[1].set_xlabel(r"$t$")
fig.tight_layout()
fig.savefig("week6_forecast.pdf", bbox_inches="tight")
fig.savefig("week6_forecast.png", bbox_inches="tight")

# ---- rollouts with other step lengths
fig, axs = plt.subplots(2, 1, figsize=(5.4, 4.6), sharex=True)
for ax, key, dt in ((axs[0], "005", 0.05), (axs[1], "020", 0.2)):
    n = len(d[f"roll_Euler_{key}"])
    ax.plot(d["roll_t"], d["roll_x"], color="k", lw=1.0, label="exact")
    ax.plot(dt * np.arange(n), d[f"roll_Euler_{key}"], color=RED, lw=1.4,
            label="field trained in an Euler step")
    ax.plot(dt * np.arange(n), d[f"roll_RK4_{key}"], "--", color=BLUE,
            lw=1.4, label="field trained in a Runge-Kutta step")
    ax.set_ylabel(r"$x(t)$")
    ax.set_title(rf"rollout with $\Delta t={dt}$, trained at $\Delta t=0.1$",
                 fontsize=9)
axs[0].legend(fontsize=7.5, loc="upper right")
axs[1].set_xlabel(r"$t$")
fig.tight_layout()
fig.savefig("week6_rollout.pdf", bbox_inches="tight")
fig.savefig("week6_rollout.png", bbox_inches="tight")
print("week6_adding, week6_forecast, week6_rollout")

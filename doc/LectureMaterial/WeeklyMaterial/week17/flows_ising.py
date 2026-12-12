"""Week 17: a model with an exact likelihood for the Ising model.

A flow needs continuous variables.  Its relative for discrete ones is
the autoregressive model, p(s) = prod_i p(s_i | s_1, ..., s_{i-1}):
triangular like a coupling flow, with an exact likelihood and exact
sampling in one sweep over the lattice.  The configurations of weeks
14 and 16 (16 x 16 spins, 16 temperatures) are given to a network of
masked convolutions with the temperature as a condition.  Because
log q(s) is known for every configuration, the model can be compared
with the exact entropy and free energy of the finite lattice, and its
samples can be reweighted.  The program prints

1. two checks: the model is autoregressive and normalised
2. training by maximum likelihood, and the cross-entropy against the
   exact entropy
3. generated configurations: the energy against the exact result
4. what an exact density buys: the variational free energy and
   reweighting

and writes the arrays for the figures to flows_ising.npz (about six
minutes on two cores).
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ising_data import energy, ising_data, log_partition


def exact(T, L=16, h=1e-5):
    """Energy, free energy and entropy per spin of the L x L
    lattice from Kaufman's log Z."""
    up = log_partition(L, 1 / (1 / T + h))
    down = log_partition(L, 1 / (1 / T - h))
    e = -(up - down) / (2 * h) / L ** 2
    f = -T * log_partition(L, T) / L ** 2
    return e, f, (e - f) / T


class MaskedConv(nn.Conv2d):
    """A convolution which sees only the sites before the centre
    in reading order (kind A), or those and the centre (kind B)."""

    def __init__(self, kind, c_in, c_out, k):
        super().__init__(c_in, c_out, k, padding=k // 2)
        mask = torch.ones(k, k)
        mask[k // 2, k // 2 + (kind == "B"):] = 0
        mask[k // 2 + 1:] = 0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias,
                        padding=self.padding)


class Autoregressive(nn.Module):
    """log q(s | T) for spins +-1 on a periodic lattice.  Besides
    the spins the first layer sees the first row and the first
    column, repeated over the lattice: they come earlier in the
    reading order and are the neighbours, across the boundary, of
    the last row and the last column."""

    def __init__(self, ch=32, n_cond=2):
        super().__init__()
        self.first = MaskedConv("A", 3, ch, 7)
        self.cond = nn.Linear(n_cond, ch, bias=False)
        self.rest = nn.ModuleList(MaskedConv("B", ch, ch, 5)
                                  for _ in range(3))
        self.out = nn.Conv2d(ch, 1, 1)

    def network(self, x, c):
        h = self.first(x) + self.cond(c)[:, :, None, None]
        for layer in self.rest:
            h = h + layer(F.relu(h))
        return self.out(F.relu(h))

    def logits(self, s, c):
        """The log-odds of s_i = +1 given the earlier spins."""
        x = torch.cat([s, s[:, :, :1].expand_as(s),
                       s[:, :, :, :1].expand_as(s)], 1)
        return self.network(x, c)

    def log_prob(self, s, c):
        """log q(s | T), summed over the lattice."""
        return -F.binary_cross_entropy_with_logits(
            self.logits(s, c), (s + 1) / 2, reduction="none").sum((1, 2, 3))

    @torch.no_grad()
    def sample(self, c, L=16):
        """One spin after the other, in reading order.  The output
        at a site depends on the nine rows above it at most (three
        from the first layer, two from each of the others), so only
        these rows are passed through the network.  Returns the
        configurations and their log q."""
        s = torch.zeros(len(c), 1, L, L)
        first_row = torch.zeros(len(c), 1, 1, L)
        for i in range(L):
            top = max(0, i - 9)
            for j in range(L):
                rows = s[:, :, top:i + 1]
                x = torch.cat([rows, first_row.expand_as(rows),
                               rows[:, :, :, :1].expand_as(rows)], 1)
                p = torch.sigmoid(self.network(x, c)[:, 0, -1, j])
                s[:, 0, i, j] = 2.0 * (torch.rand(len(c)) < p).float() - 1
                if i == 0:
                    first_row[:, 0, 0, j] = s[:, 0, 0, j]
        return s, self.log_prob(s, c)


def condition(T):
    T = np.atleast_1d(np.asarray(T, np.float32))
    return torch.tensor(np.column_stack([(T - 2.5) / 1.5,
                                         np.ones_like(T)]))


def part_1(model):
    print("=== 1. two checks ===")
    torch.manual_seed(0)
    s = 2.0 * torch.randint(0, 2, (1, 1, 16, 16)) - 1
    c = condition([2.5])
    with torch.no_grad():
        before = model.logits(s, c)[0, 0].flatten()
        worst_earlier, least_later = 0.0, np.inf
        for site in (0, 15, 100, 240, 255):
            t = s.clone().flatten()
            t[site] = -t[site]
            diff = (model.logits(t.reshape(1, 1, 16, 16), c)[0, 0].flatten()
                    - before).abs()
            worst_earlier = max(worst_earlier, diff[:site + 1].max().item())
            if site < 255:
                least_later = min(least_later, diff[site + 1:].max().item())
        print("  one spin flipped: largest change of the output at that"
              " site and at")
        print(f"  earlier sites {worst_earlier:.1e}; at later sites"
              f" at least {least_later:.1e}")
        bits = ((torch.arange(65536)[:, None] >> torch.arange(16)) & 1)
        states = (2.0 * bits - 1).reshape(-1, 1, 4, 4)
        total = sum(model.log_prob(states[k:k + 8192],
                                   c.expand(len(states[k:k + 8192]), 2)
                                   ).exp().sum().item()
                    for k in range(0, 65536, 8192))
        print("  the same network on a 4 x 4 lattice: sum of q over all"
              f" 65536 states {total:.6f}")
    print()


def part_2(model, temps, Str, Ste, iters=4000):
    print("=== 2. maximum likelihood ===")
    n = Str.shape[1]
    X = torch.tensor(Str.reshape(-1, 1, 16, 16))
    C = condition(np.repeat(temps, n))
    rng = np.random.default_rng(1)

    def batch(size=64):
        """A batch with the symmetries of the lattice applied."""
        idx = torch.tensor(rng.integers(0, len(X), size))
        x = torch.roll(X[idx], tuple(rng.integers(0, 16, 2)), (2, 3))
        if rng.random() < 0.5:
            x = x.transpose(2, 3)
        sign = torch.tensor(rng.choice([-1.0, 1.0], size),
                            dtype=torch.float32)
        return x * sign[:, None, None, None], C[idx]

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0, hist = time.time(), []
    for it in range(iters):
        x, c = batch()
        cost = -model.log_prob(x, c).mean() / 256
        opt.zero_grad()
        cost.backward()
        opt.step()
        plan.step()
        hist.append(cost.item())
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  masked convolutions, {n_par} parameters, the temperature"
          " as condition;")
    print(f"  {iters} updates of 64 configurations, {time.time() - t0:.0f} s")
    print(f"  cost (minus log q per spin): first 100 updates"
          f" {np.mean(hist[:100]):.4f}, last 100 {np.mean(hist[-100:]):.4f}")
    with torch.no_grad():
        nll = np.array([-model.log_prob(
            torch.tensor(Ste[k].reshape(-1, 1, 16, 16)),
            condition(np.full(Ste.shape[1], temps[k]))).mean().item() / 256
            for k in range(len(temps))])
    ent = np.array([exact(T)[2] for T in temps])
    with torch.no_grad():
        se = np.array([model.log_prob(
            torch.tensor(Ste[k].reshape(-1, 1, 16, 16)),
            condition(np.full(Ste.shape[1], temps[k]))).std().item()
            / 256 / np.sqrt(Ste.shape[1]) for k in range(len(temps))])
    sel = slice(0, len(temps), 3)
    print("  minus log q per spin on the test set, against the exact"
          " entropy")
    print("       T                  " + " ".join(
        f"{T:7.2f}" for T in temps[sel]))
    for name, v in (("exact entropy", ent), ("-log q, test set", nll),
                    ("difference", nll - ent), ("   std. error", se)):
        print(f"    {name:19s}  " + " ".join(f"{u:7.4f}" for u in v[sel]))
    print("  the difference estimates KL(data || model) per spin; mean"
          f" over the 16\n  temperatures {np.mean(nll - ent):.4f},"
          f" largest {np.max(nll - ent):.4f} (at T ="
          f" {temps[np.argmax(nll - ent)]:.1f})")
    print()
    return {"temps": temps, "entropy": ent, "nll": nll,
            "hist": np.array(hist)}


def part_3(model, temps, Ste, m=100):
    print("=== 3. generated configurations, by temperature ===")
    torch.manual_seed(1)
    t0 = time.time()
    s, logq = model.sample(condition(np.repeat(temps, m)))
    G = s.numpy().reshape(len(temps), m, 16, 16)
    print(f"  {m} configurations at each temperature, one sweep of 256"
          f" conditional\n  probabilities each ({time.time() - t0:.0f} s)")
    e_exact = np.array([exact(T)[0] for T in temps])
    e_gen, e_test = energy(G).mean(1), energy(Ste).mean(1)
    se = energy(G).std(1) / np.sqrt(m)
    m_gen = np.abs(G.mean((2, 3))).mean(1)
    m_test = np.abs(Ste.mean((2, 3))).mean(1)
    sel = slice(0, len(temps), 3)
    print("       T                  " + " ".join(
        f"{T:7.2f}" for T in temps[sel]))
    for name, v in (("E/N exact", e_exact), ("E/N Metropolis", e_test),
                    ("E/N model", e_gen), ("   std. error", se),
                    ("<|m|> Metropolis", m_test), ("<|m|> model", m_gen)):
        print(f"    {name:19s}  " + " ".join(f"{u:7.3f}" for u in v[sel]))
    d = np.abs(e_gen - e_exact)
    print("  largest difference of E/N to the exact value over the 16"
          " temperatures:")
    print(f"    {d.max():.3f} (at T = {temps[d.argmax()]:.1f}),   mean"
          f" {d.mean():.3f}")
    print("    (the diffusion model of week 16: 0.088 and 0.036)")
    up = np.mean(G.mean((2, 3)) > 0, 1)
    print("  fraction of generated configurations with positive"
          " magnetisation,")
    print(f"  T <= 2.0: {up[temps <= 2.0].mean():.2f} (0.5 expected)")
    print()
    return {"e_exact": e_exact, "e_test": e_test, "e_gen": e_gen,
            "m_test": m_test, "m_gen": m_gen, "pics_gen": G[::3, 0],
            "pics_data": Ste[::3, 0]}


def part_4(model, n=1500):
    print("=== 4. what an exact density buys ===")
    print(f"  {n} configurations at each temperature, with log q for"
          " each.  Per spin:")
    print("  F_q = <E + T log q> is an upper bound on the free energy;"
          " the weights")
    print("  w = exp(-E/T) / q give an estimate of Z and of any"
          " average")
    print("     T   F exact      F_q   F from w   ESS/n   E exact"
          "   E model   E reweighted")
    out = {"T4": [], "F": [], "Fq": [], "Fw": [], "ess": []}
    for T in (1.6, 2.2, 2.4, 2.8, 4.0):
        torch.manual_seed(2)
        s, logq = model.sample(condition(np.full(n, T)))
        E = energy(s.numpy()[:, 0]) * 256
        logq = logq.numpy().astype(float)
        logw = -E / T - logq
        top = logw.max()
        w = np.exp(logw - top)
        e_ex, f_ex, _ = exact(T)
        fq = np.mean(E + T * logq) / 256
        fw = -T * (top + np.log(w.mean())) / 256
        ess = w.sum() ** 2 / np.sum(w ** 2) / n
        e_w = np.sum(w * E) / w.sum()
        se = np.sqrt(np.sum(w ** 2 * (E - e_w) ** 2)) / w.sum() / 256
        print(f"   {T:4.1f}  {f_ex:8.4f} {fq:8.4f}  {fw:8.4f}   {ess:5.3f}"
              f"  {e_ex:8.4f}  {E.mean() / 256:8.4f}   {e_w / 256:8.4f}"
              f" +- {se:.4f}")
        for key, v in zip(("T4", "F", "Fq", "Fw", "ess"),
                          (T, f_ex, fq, fw, ess)):
            out[key].append(v)
    print("  ESS/n: the effective fraction of the sample after"
          " reweighting")
    print()
    return {k: np.array(v) for k, v in out.items()}


def main():
    temps, S = ising_data()
    n = S.shape[1]
    Str, Ste = S[:, :n // 2], S[:, n // 2:]
    torch.manual_seed(0)
    model = Autoregressive()
    part_1(model)
    out = part_2(model, temps, Str, Ste)
    out.update(part_3(model, temps, Ste))
    out.update(part_4(model))
    np.savez("flows_ising.npz", **out)


if __name__ == "__main__":
    main()

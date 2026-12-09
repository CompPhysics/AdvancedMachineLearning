"""Week 11: attention and differential equations, three examples.

Attention computes y_i = sum_j A_ij v_j with a row-normalised kernel A:
a discretised integral operator, Eq. (13.19).  Three solution operators
of increasing difficulty, each written as ONE attention layer:

  1. the heat equation: the propagator is the softmax of
     -(x_i - x_j)^2 / (4 D t).  The kernel depends on positions only, and
     the time is the temperature of the softmax.  Exact, by construction;
     then D is recovered from data by fitting the temperature.
  2. the Poisson equation -u'' = f: the attention matrix is the Green's
     function, normalised by rows.  Learned from data (PyTorch), compared
     with the exact Green's function, and evaluated on other grids.
  3. the inviscid Burgers equation: the solution is constant along
     characteristics x_j + u_j t, so the kernel must depend on the DATA.
     By construction, against the best fixed linear map; then learned.

Tokens carry (x_j, field value at x_j), as in Eq. (13.21).

Run:  python3 attention_pde.py        (about two minutes on two cores)
"""
import numpy as np
import torch
import torch.nn as nn

from transformer_layers import attention, softmax_rows


# ============================================================ 1. heat
D_HEAT = 0.5


def bumps(x, rng, n_bumps=4):
    """A random sum of Gaussians, and its exact evolution under
    u_t = D u_xx on the real line: returns the function u(t)."""
    amp = rng.uniform(-1, 1, n_bumps)
    cen = rng.uniform(-3, 3, n_bumps)
    wid = rng.uniform(0.3, 1.0, n_bumps)

    def u(t):
        w2 = wid ** 2 + 2 * D_HEAT * t
        return np.sum(amp * wid / np.sqrt(w2)
                      * np.exp(-(x[:, None] - cen) ** 2 / (2 * w2)), axis=1)

    return u


def heat_attention(x, t, D=D_HEAT):
    """Queries and keys from the positions alone,
        q_i = sqrt(2) (x_i, 1),  k_j = (2 x_j, -x_j^2) / tau,
    with tau = 4 D t.  Their scaled dot product is
    -(x_i - x_j)^2 / tau up to a constant in every row; the
    sqrt(2) is sqrt(d_k), with d_k = 2."""
    tau = 4 * D * t                      # the temperature
    ones = np.ones_like(x)
    Q = np.sqrt(2.0) * np.column_stack([x, ones])
    K = np.column_stack([2 * x, -x ** 2]) / tau
    return Q, K


def row_entropy(A):
    return float(-np.sum(A * np.log(A + 1e-300), axis=1).mean())


def part_1():
    print("=== 1. the heat equation is attention at temperature 4 D t ===")
    n = 201
    x = np.linspace(-10, 10, n)
    rng = np.random.default_rng(0)
    u = bumps(x, rng)
    print(f"  u_t = D u_xx, D = {D_HEAT}; {n} tokens (x_j, u0(x_j)) on "
          "[-10, 10]")
    print("  one head: values u0(x_j), queries and keys from x alone")
    print("     t    max |attention - exact u(t)|   entropy of a row")
    keep = {}
    for t in (0.01, 0.1, 0.5, 2.0):
        Q, K = heat_attention(x, t)
        y, A = attention(Q, K, u(0.0)[:, None])
        mid = np.abs(x) < 5                     # away from the two ends
        print(f"  {t:5.2f}{np.abs(y[mid, 0] - u(t)[mid]).max():20.1e}"
              f"{row_entropy(A[mid]):21.3f}")
        keep[t] = A
    print("  small t: a hard maximum, the identity; large t: an average")

    def error(length, n_points, t):
        xs = np.linspace(-length, length, n_points)
        us = bumps(xs, np.random.default_rng(0))        # the same u0
        ys = attention(*heat_attention(xs, t), us(0.0)[:, None])[0]
        inner = np.abs(xs) < 5
        return np.abs(ys[inner, 0] - us(t)[inner]).max()

    print("  the two larger errors belong to the points, not the layer:")
    print(f"    t = 0.01 with half the spacing:     {error(10, 401, 0.01):.1e}")
    print(f"    t = 2.00 on the interval [-20, 20]: {error(20, 401, 2.0):.1e}")
    A1 = keep[0.5]
    Q, K = heat_attention(x, 1.0)
    A2 = attention(Q, K, x[:, None])[1]
    mid = np.abs(x) < 5
    print("  two layers are two time steps: at t = 0.5,")
    print("    max |A(t) A(t) - A(2t)| = "
          f"{np.abs((A1 @ A1 - A2)[mid][:, mid]).max():.1e}")
    # the inverse problem: fit the temperature to data, read off D
    print("  the diffusion constant from data: one parameter beta in the")
    print("  scores -beta (x_i - x_j)^2, fitted to 20 pairs (u0, u(t))")
    print("     t    beta fitted   1/(4 D t)   D = 1/(4 beta t)")
    d2 = (x[:, None] - x[None]) ** 2
    out = []
    for t in (0.1, 0.5, 2.0):
        fields = [bumps(x, rng) for _ in range(20)]
        U0 = np.array([f(0.0) for f in fields])
        Ut = np.array([f(t) for f in fields]) + 1e-3 * rng.normal(
            size=(20, n))
        log_beta = 0.0
        for _ in range(60):                     # Newton on log beta
            c = lambda lb: np.mean(((softmax_rows(-np.exp(lb) * d2) @ U0.T).T
                                    - Ut)[:, mid] ** 2)
            h = 1e-4
            g = (c(log_beta + h) - c(log_beta - h)) / (2 * h)
            H = (c(log_beta + h) - 2 * c(log_beta) + c(log_beta - h)) / h ** 2
            log_beta -= np.clip(g / H if H > 0 else np.sign(g), -1, 1)
        beta = np.exp(log_beta)
        out.append((t, beta))
        print(f"  {t:5.2f}{beta:12.4f}{1 / (4 * D_HEAT * t):12.4f}"
              f"{1 / (4 * beta * t):14.4f}")
    return {"heat_x": x, "heat_u0": u(0.0), "heat_ut": u(0.5),
            "heat_A": keep[0.5], "heat_A_small": keep[0.01],
            "heat_A_large": keep[2.0]}


# ========================================================= 2. Poisson
def green(x, y):
    """The Green's function of -u'' = f on (0, 1), u(0) = u(1) = 0."""
    return np.minimum(x, y) * (1.0 - np.maximum(x, y))


class GreenAttention(nn.Module):
    """u(x_i) = c(x_i) sum_j softmax_j(phi(x_i).psi(x_j) / sqrt(d_k)) f_j:
    one attention head whose queries and keys are learned functions of
    the positions, with values f_j and a learned scale for every row."""

    def __init__(self, d_k=32, width=64):
        super().__init__()
        mlp = lambda n_out: nn.Sequential(
            nn.Linear(1, width), nn.Tanh(), nn.Linear(width, width),
            nn.Tanh(), nn.Linear(width, n_out))
        self.phi, self.psi, self.c, self.d_k = mlp(d_k), mlp(d_k), mlp(1), d_k

    def attention(self, xq, xk):
        S = self.phi(xq[:, None]) @ self.psi(xk[:, None]).T
        return torch.softmax(S / self.d_k ** 0.5, dim=-1)

    def forward(self, xq, xk, f):               # f is (batch, n)
        return self.c(xq[:, None])[:, 0] * (f @ self.attention(xq, xk).T)


def sine_fields(x, rng, n_fields, n_modes=6):
    """Smooth sources f = sum_k a_k sin(k pi x) and the exact solutions."""
    k = np.arange(1, n_modes + 1)
    a = rng.normal(size=(n_fields, n_modes)) / k
    S = np.sin(np.pi * k[None] * x[:, None])
    return a @ S.T, (a / (np.pi * k) ** 2) @ S.T


def part_2():
    print("=== 2. Poisson: the attention matrix is the Green's function ===")
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(1)
    n = 33
    x = np.linspace(0, 1, n + 2)[1:-1]
    h = x[1] - x[0]
    G = green(x[:, None], x[None])
    xt = torch.tensor(x)
    Gt = torch.tensor(G * h)
    model = GreenAttention()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, 2000, 0.5)
    print(f"  -u'' = f on (0, 1); {n} interior points; training pairs are")
    print("  random f at the points and u_i = h sum_j G(x_i, x_j) f_j")
    print("   update      cost")
    for it in range(1, 8001):
        f = torch.randn(64, n)
        loss = torch.mean((model(xt, xt, f) - f @ Gt.T) ** 2) / torch.mean(
            (f @ Gt.T) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it in (1, 500, 2000, 8000):
            print(f"   {it:6d}{loss.item():12.2e}")
    with torch.no_grad():
        A = model.attention(xt, xt).numpy()
        c = model.c(xt[:, None])[:, 0].numpy()
    A_exact = G / G.sum(axis=1, keepdims=True)
    c_exact = h * G.sum(axis=1)
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    m = n // 2
    print("  relative differences (Frobenius norm):")
    print(f"    learned attention A against G / (row sums of G)   "
          f"{rel(A, A_exact):.4f}")
    print(f"    learned operator c_i A_ij against h G(x_i, x_j)    "
          f"{rel(c[:, None] * A, h * G):.4f}")
    print(f"  the middle row at its peak: learned {A[m, m]:.4f}, exact "
          f"{A_exact[m, m]:.4f}")
    print("    (the kink of G at x_i = x_j is rounded off)")
    print("  the same weights on other point sets, smooth f: relative")
    print("  error of u for 20 sources; last column: the exact G on the")
    print("  same points, used in the same way")
    print("    points                         learned   exact G")
    out = {}
    for name, pts in (("the training grid, 33", x),
                      ("a uniform grid of 129",
                       np.linspace(0, 1, 131)[1:-1]),
                      ("200 random points", np.sort(rng.uniform(0, 1, 200))),
                      ("3200 random points",
                       np.sort(rng.uniform(0, 1, 3200)))):
        f, u = sine_fields(pts, np.random.default_rng(2), 20)
        with torch.no_grad():
            p = torch.tensor(pts)
            pred = model(p, p, torch.tensor(f)).numpy()
        Gp = green(pts[:, None], pts[None])
        ref = (pts * (1 - pts) / 2) * (f @ (Gp / Gp.sum(1, keepdims=True)).T)
        print(f"    {name:28s}{rel(pred, u):10.4f}{rel(ref, u):10.4f}")
        out[name] = (pts, pred[0], u[0])
    torch.set_default_dtype(torch.float32)
    return {"gr_x": x, "gr_A": A, "gr_A_exact": A_exact, "gr_c": c,
            "gr_c_exact": c_exact,
            "gr_pts": out["a uniform grid of 129"][0],
            "gr_pred": out["a uniform grid of 129"][1],
            "gr_u": out["a uniform grid of 129"][2]}


# ========================================================= 3. Burgers
def burgers_fields(x, rng, n_fields, t):
    """Random smooth periodic u0 and the exact solution of
    u_t + u u_x = 0 at time t, from u = u0(x - u t) by Newton."""
    U0, U = [], []
    for _ in range(n_fields):
        a = rng.normal(size=3) / np.arange(1, 4)
        ph = rng.uniform(0, 2 * np.pi, 3)
        k = np.arange(1, 4)
        u0 = lambda z: 0.5 + np.sum(a * np.sin(k * z[..., None] + ph), -1)
        du0 = lambda z: np.sum(a * k * np.cos(k * z[..., None] + ph), -1)
        u = u0(x)
        for _ in range(50):
            F = u - u0(x - u * t)
            u = u - F / (1.0 + t * du0(x - u * t))
        U0.append(u0(x))
        U.append(u)
    return np.array(U0), np.array(U)


def shock_time(u0, dx):
    return 1.0 / max(-np.gradient(u0, dx).min(), 1e-12)


def characteristic_attention(x, u0, t, width):
    """One head.  Queries (cos x_i, sin x_i) from positions;
    keys (cos X_j, sin X_j) from the DATA, X_j = x_j + u_j t
    being where the characteristic from x_j has got to;
    values u_j.  The score is cos(x_i - X_j) / width^2."""
    X = x + u0 * t
    Q = np.column_stack([np.cos(x), np.sin(x)])
    K = np.column_stack([np.cos(X), np.sin(X)])
    Q = np.sqrt(2.0) * Q / width ** 2
    return attention(Q, K, u0[:, None])


def part_3():
    print("=== 3. Burgers: the kernel has to follow the solution ===")
    t = 0.4
    print(f"  u_t + u u_x = 0, periodic on [0, 2 pi), time t = {t}; tokens")
    print("  (x_j, u0(x_j)); the exact solution is constant along")
    print("  x_j + u0(x_j) t, found here by Newton iteration")
    rng = np.random.default_rng(0)
    print("  (a) one attention head with keys from x_j + u_j t, by hand:")
    print("       n   relative error   (kernel width one grid spacing)")
    for n in (64, 128, 256, 512):
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        U0, U = burgers_fields(x, np.random.default_rng(0), 50, t)
        dx = x[1] - x[0]
        ok = np.array([shock_time(u, dx) > 1.5 * t for u in U0])
        pred = np.array([characteristic_attention(x, u, t, 1.0 * dx)[0][:, 0]
                         for u in U0[ok]])
        e = np.linalg.norm(pred - U[ok]) / np.linalg.norm(U[ok])
        print(f"    {n:4d}{e:13.4f}")
    n = 128
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dx = x[1] - x[0]
    U0, U = burgers_fields(x, rng, 3000, t)
    ok = np.array([shock_time(u, dx) > 1.5 * t for u in U0])
    U0, U = U0[ok], U[ok]
    n_train = len(U0) - 200
    print(f"  (b) {n} points; {n_train} training, 200 test fields, "
          "no shocks")
    print("      model                                   test error")
    mean = U[:n_train].mean()
    lam = 1e-6 * n_train
    W = np.linalg.solve(U0[:n_train].T @ U0[:n_train] + lam * np.eye(n),
                        U0[:n_train].T @ (U[:n_train] - mean))
    e_lin = (np.linalg.norm(U0[n_train:] @ W + mean - U[n_train:])
             / np.linalg.norm(U[n_train:]))
    shift = np.array([np.interp(x - 0.5 * t, x, u, period=2 * np.pi)
                      for u in U0[n_train:]])
    e_shift = np.linalg.norm(shift - U[n_train:]) / np.linalg.norm(
        U[n_train:])
    pred = np.array([characteristic_attention(x, u, t, 1.0 * dx)[0][:, 0]
                     for u in U0[n_train:]])
    e_att = np.linalg.norm(pred - U[n_train:]) / np.linalg.norm(U[n_train:])
    e_none = np.linalg.norm(U0[n_train:] - U[n_train:]) / np.linalg.norm(
        U[n_train:])
    print(f"      {'no change, u(t) = u0':40s}{e_none:8.4f}")
    print(f"      {'a fixed shift by the mean speed 0.5 t':40s}{e_shift:8.4f}")
    print(f"      {'the best fixed linear map (ridge)':40s}{e_lin:8.4f}")
    print(f"      {'attention along characteristics, (a)':40s}{e_att:8.4f}")
    A = characteristic_attention(x, U0[n_train], t, 1.0 * dx)[1]
    return ({"bg_x": x, "bg_u0": U0[n_train], "bg_u": U[n_train],
             "bg_att": pred[0], "bg_lin": U0[n_train] @ W + mean,
             "bg_A": A, "bg_t": t},
            (x, U0, U, n_train, t))


class DataAttention(nn.Module):
    """One attention head for u0 -> u(t): queries from x_i, keys from
    the token (x_j, u_j) through a small network, values u_j, and a
    learned sharpness.  Nothing about characteristics is put in."""

    def __init__(self, d_k=16, width=64):
        super().__init__()
        self.key = nn.Sequential(nn.Linear(3, width), nn.Tanh(),
                                 nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, d_k))
        self.query = nn.Linear(2, d_k, bias=False)
        self.log_beta = nn.Parameter(torch.tensor(2.0))

    def attention(self, x, u0):                 # u0 is (batch, n)
        pos = torch.stack([torch.cos(x), torch.sin(x)], -1)      # (n, 2)
        tok = torch.cat([pos.expand(len(u0), -1, -1), u0[..., None]], -1)
        K = nn.functional.normalize(self.key(tok), dim=-1)
        Q = nn.functional.normalize(self.query(pos), dim=-1)
        return torch.softmax(torch.exp(self.log_beta) * Q @ K.transpose(1, 2),
                             dim=-1)

    def forward(self, x, u0):
        return (self.attention(x, u0) @ u0[..., None])[..., 0]


def part_4(data):
    x, U0, U, n_train, t = data
    print("=== 4. Burgers: the same layer, learned from data ===")
    torch.manual_seed(0)
    xt = torch.tensor(x, dtype=torch.float32)
    A0 = torch.tensor(U0, dtype=torch.float32)
    A1 = torch.tensor(U, dtype=torch.float32)
    model = DataAttention()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, 1000, 0.5)
    gen = torch.Generator().manual_seed(0)
    print("  queries from x_i, keys from a network of (x_j, u_j), values")
    print("  u_j; Adam, 4000 updates of 64 fields")
    print("   update   training cost")
    for it in range(1, 4001):
        idx = torch.randint(0, n_train, (64,), generator=gen)
        loss = torch.mean((model(xt, A0[idx]) - A1[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it in (1, 500, 2000, 4000):
            print(f"   {it:6d}{loss.item():14.2e}")
    with torch.no_grad():
        pred = model(xt, A0[n_train:]).numpy()
        A = model.attention(xt, A0[n_train:]).numpy()
    e = np.linalg.norm(pred - U[n_train:]) / np.linalg.norm(U[n_train:])
    print(f"  test error of the learned layer: {e:.4f}")
    # where does row i look?  the foot of the characteristic through x_i
    foot = x[None] - U[n_train:] * t            # x_i - u(x_i, t) t
    z = np.exp(1j * x)
    look = np.angle(A @ z)                      # circular mean of x_j
    d = np.angle(np.exp(1j * (look - foot)))
    print("  the centre of row i of the attention against the foot")
    print(f"  x_i - u(x_i, t) t of the characteristic through x_i: mean")
    print(f"  distance {np.abs(d).mean():.4f}; the grid spacing is "
          f"{x[1] - x[0]:.4f}, the mean")
    print(f"  displacement u t is {np.abs(U[n_train:] * t).mean():.4f}")
    return {"bg_learned": pred[0], "bg_A_learned": A[0]}


def main():
    saved = part_1()
    print()
    saved.update(part_2())
    print()
    arrays, data = part_3()
    saved.update(arrays)
    print()
    saved.update(part_4(data))
    np.savez("attention_pde.npz", **saved)


if __name__ == "__main__":
    main()

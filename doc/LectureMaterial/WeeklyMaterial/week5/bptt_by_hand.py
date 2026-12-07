"""Week 5: backpropagation through time, written out and checked.

The simple recurrent network of Eq. (11.4) of the lecture notes,

    a_t = U x_t + W h_{t-1} + b,   h_t = tanh(a_t),   o_t = V h_t + c,

with the weighted cost L = sum_t alpha_t (1/2)|o_t - y_t|^2 of Eq. (11.23).
Everything derived in the lecture is computed twice: once from the formula
and once by automatic differentiation of the forward pass.

  1. the worked example of Section 11.4.5: two steps, one final target
  2. the delta recursion, Eq. (11.27), against jax.grad for three choices
     of the weights alpha_t
  3. the unrolled network is a feed-forward network with tied weights
  4. the path sum, Eq. (11.34): every (loss, parameter use) pair
  5. the Euler oscillator: BPTT is the discrete adjoint, Eq. (11.37), and
     recovers the damping from one observation

Run:  python3 bptt_by_hand.py     (a few seconds)
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# ----------------------------------------------------------- the network
def forward(p, x, h0):
    """Returns the hidden states H[0..T] (H[0] = h0) and the outputs."""
    H, O = [h0], []
    for t in range(x.shape[0]):
        H.append(jnp.tanh(p["U"] @ x[t] + p["W"] @ H[-1] + p["b"]))
        O.append(p["V"] @ H[-1] + p["c"])
    return jnp.stack(H), jnp.stack(O)


def cost(p, x, y, alpha, h0):
    O = forward(p, x, h0)[1]
    return 0.5 * jnp.sum(alpha[:, None] * (O - y) ** 2)


def bptt(p, x, y, alpha, h0):
    """Eq. (11.27):  delta_t = (V^T e_t + W^T delta_{t+1}) * (1 - h_t^2),
    and the outer products of Eq. (11.31)."""
    H, O = (np.asarray(q) for q in forward(p, x, h0))
    q = {k: np.asarray(v) for k, v in p.items()}
    T = x.shape[0]
    g = {k: np.zeros_like(v) for k, v in q.items()}
    gx = np.zeros_like(np.asarray(x))
    E = np.asarray(alpha)[:, None] * (O - np.asarray(y))    # e_t
    back = np.zeros(q["W"].shape[0])                         # W^T delta_{t+1}
    for t in reversed(range(T)):
        delta = (q["V"].T @ E[t] + back) * (1 - H[t + 1] ** 2)
        g["V"] += np.outer(E[t], H[t + 1])
        g["c"] += E[t]
        g["U"] += np.outer(delta, np.asarray(x[t]))
        g["W"] += np.outer(delta, H[t])
        g["b"] += delta
        gx[t] = q["U"].T @ delta
        back = q["W"].T @ delta
    return g, gx, back                       # back is now dL/dh_0


def random_network(n_x, n_h, n_y, T, seed):
    rng = np.random.default_rng(seed)
    r = lambda *s: jnp.asarray(rng.standard_normal(s) * 0.5)
    p = {"U": r(n_h, n_x), "W": r(n_h, n_h), "b": r(n_h),
         "V": r(n_y, n_h), "c": r(n_y)}
    return p, r(T, n_x), r(T, n_y), r(n_h)


# ------------------------------------------------- 1. the worked example
def worked_example():
    print("=== 1. two steps and one final target (Section 11.4.5) ===")
    u, v, w, y = 1.0, 1.0, 0.5, 0.5
    x = [1.0, 0.0]
    h, a = [0.0], []
    for t in range(2):
        a.append(u * x[t] + w * h[-1])
        h.append(np.tanh(a[-1]))
    print("   t    x_t       a_t       h_t    1 - h_t^2")
    for t in range(2):
        print(f"   {t + 1}   {x[t]:4.1f}  {a[t]:9.6f} {h[t + 1]:9.6f}"
              f"  {1 - h[t + 1] ** 2:9.6f}")
    e2 = v * h[2] - y
    d2 = (1 - h[2] ** 2) * v * e2
    d1 = (1 - h[1] ** 2) * w * d2
    print(f"   e_2 = {e2:.6f}   L = {0.5 * e2 ** 2:.8f}")
    print(f"   delta_2 = {d2:.6f}   delta_1 = {d1:.6f}")

    def L(th):
        h1 = jnp.tanh(th[0] * x[0])
        h2 = jnp.tanh(th[0] * x[1] + th[2] * h1)
        return 0.5 * (th[1] * h2 - y) ** 2
    auto = jax.grad(L)(jnp.array([u, v, w]))
    hand = (d1 * x[0] + d2 * x[1], e2 * h[2], d1 * h[0] + d2 * h[1])
    print("   derivative     by hand     jax.grad")
    for name, a_, b_ in zip(("dL/du", "dL/dv", "dL/dw"), hand, auto):
        print(f"   {name}      {a_:10.6f}   {float(b_):10.6f}")
    print(f"   stopping the reverse pass at h_1 would give dL/du = "
          f"{abs(d2 * x[1]):.1f}")


# ---------------------------------------------- 2. the delta recursion
def delta_recursion():
    print("\n=== 2. the delta recursion against jax.grad ===")
    n_x, n_h, n_y, T = 2, 6, 1, 12
    p, x, y, h0 = random_network(n_x, n_h, n_y, T, 0)
    some = np.zeros(T)
    some[[3, 7, 11]] = 1.0
    print(f"   n_x = {n_x}, n_h = {n_h}, n_y = {n_y}, T = {T}, non-zero h_0;")
    print("   largest difference over all entries of U, W, V, b, c,")
    print("   of dL/dx_t for all t, and of dL/dh_0")
    print("   supervision                  parameters   inputs     h_0")
    for name, alpha in (("every step, alpha_t = 1/T", np.full(T, 1 / T)),
                        ("final step only", np.eye(T)[-1]),
                        ("steps 4, 8 and 12 only", some)):
        alpha = jnp.asarray(alpha)
        g, gx, gh = bptt(p, x, y, alpha, h0)
        ap, ax, ah = jax.grad(cost, (0, 1, 4))(p, x, y, alpha, h0)
        dp = max(float(np.max(np.abs(g[k] - ap[k]))) for k in g)
        print(f"   {name:27s}  {dp:9.1e}  "
              f"{float(np.max(np.abs(gx - ax))):9.1e} "
              f"{float(np.max(np.abs(gh - ah))):9.1e}")


# ------------------------------------------------- 3. tied weights
def tied_weights():
    print("\n=== 3. the unrolled network has tied weights ===")
    n_x, n_h, n_y, T = 2, 6, 1, 12
    p, x, y, h0 = random_network(n_x, n_h, n_y, T, 0)
    alpha = jnp.full(T, 1 / T)

    def untied(Ws):
        """The same forward pass with a separate matrix W_t at every step."""
        h, L = h0, 0.0
        for t in range(T):
            h = jnp.tanh(p["U"] @ x[t] + Ws[t] @ h + p["b"])
            L = L + 0.5 * alpha[t] * jnp.sum((p["V"] @ h + p["c"] - y[t]) ** 2)
        return L
    per_layer = jax.grad(untied)(jnp.stack([p["W"]] * T))   # (T, n_h, n_h)
    tied = jax.grad(cost)(p, x, y, alpha, h0)["W"]
    print(f"   a feed-forward network of depth {T} with one W per layer:")
    print("   |sum over the layers of dL/dW_t - dL/dW of the recurrent net|")
    print(f"   = {float(jnp.max(jnp.abs(per_layer.sum(0) - tied))):.1e}")
    norms = [float(jnp.linalg.norm(per_layer[t])) for t in range(T)]
    print("   size of the contribution of each layer (time step) to dL/dW:")
    print("    " + " ".join(f"{v:.3f}" for v in norms[:6]))
    print("    " + " ".join(f"{v:.3f}" for v in norms[6:]))


# --------------------------------------------------- 4. the path sum
def path_sum():
    print("\n=== 4. the path sum, Eq. (11.34) ===")
    n_x, n_h, n_y, T = 2, 4, 1, 6
    p, x, y, h0 = random_network(n_x, n_h, n_y, T, 1)
    alpha = jnp.full(T, 1 / T)
    H, O = (np.asarray(q) for q in forward(p, x, h0))
    W, V = np.asarray(p["W"]), np.asarray(p["V"])
    D = [np.diag(1 - H[t] ** 2) for t in range(T + 1)]      # D[t], t >= 1
    q = [V.T @ (np.asarray(alpha)[t - 1] * (O[t - 1] - np.asarray(y)[t - 1]))
         for t in range(1, T + 1)]                          # q[t-1] = q^(t)
    gW, n_paths = np.zeros_like(W), 0
    for t in range(1, T + 1):                # the loss at step t
        for k in range(1, t + 1):            # the use of W at step k
            P = np.eye(n_h)                  # P^(t:k) = J^(t) ... J^(k+1)
            for j in range(k + 1, t + 1):
                P = D[j] @ W @ P
            gW += np.outer(D[k] @ P.T @ q[t - 1], H[k - 1])
            n_paths += 1
    auto = np.asarray(jax.grad(cost)(p, x, y, alpha, h0)["W"])
    print(f"   T = {T}: {n_paths} pairs (loss at t, use of W at k <= t)")
    print(f"   |double sum over the paths - jax.grad| = "
          f"{np.max(np.abs(gW - auto)):.1e}")


# ----------------------------------------------- 5. the discrete adjoint
def euler_matrix(eta, dt):
    return jnp.array([[1.0, dt], [-dt, 1.0 - eta * dt]])


def final_position(eta, dt, n, s0):
    A = euler_matrix(eta, dt)
    s = s0
    for _ in range(n):
        s = A @ s
    return s[0]


def adjoint_gradient(eta, dt, n, s0, x_obs):
    """Eqs. (11.36)-(11.37): forward for the states, backward for lambda."""
    A = np.asarray(euler_matrix(eta, dt))
    S = [np.asarray(s0)]
    for _ in range(n):
        S.append(A @ S[-1])
    lam = np.array([S[-1][0] - x_obs, 0.0])          # lambda_N
    grad = 0.0
    for i in reversed(range(n)):
        grad += -dt * lam[1] * S[i][1]               # -dt lambda_{i+1,v} v_i
        lam = A.T @ lam
    return grad, 0.5 * (S[-1][0] - x_obs) ** 2


def discrete_adjoint():
    print("\n=== 5. BPTT for the Euler oscillator is the discrete adjoint ===")
    dt, n, s0 = 0.05, 100, jnp.array([1.0, 0.0])
    eta_true = 0.2
    x_obs = float(final_position(eta_true, dt, n, s0))
    L = lambda eta: 0.5 * (final_position(eta, dt, n, s0) - x_obs) ** 2
    eta = 0.5
    g_adj = adjoint_gradient(eta, dt, n, s0, x_obs)[0]
    g_auto = float(jax.grad(L)(eta))
    g_fd = float((L(eta + 1e-6) - L(eta - 1e-6)) / 2e-6)
    print(f"   {n} Euler steps of dt = {dt}; one observation, the final")
    print(f"   position x_N = {x_obs:.6f}, generated with eta = {eta_true}")
    print(f"   dL/d eta at eta = {eta}:")
    print(f"     adjoint formula, Eq. (11.37)   {g_adj:.10f}")
    print(f"     jax.grad through the {n} steps   {g_auto:.10f}")
    print(f"     central difference              {g_fd:.10f}")
    print("   gradient descent on eta with the adjoint gradient:")
    print("     iteration     eta          cost")
    for it in range(21):
        g, c = adjoint_gradient(eta, dt, n, s0, x_obs)
        if it in (0, 1, 2, 5, 10, 20):
            print(f"     {it:6d}     {eta:.8f}    {c:.1e}")
        eta = eta - 2.0 * g
    return x_obs


if __name__ == "__main__":
    worked_example()
    delta_recursion()
    tied_weights()
    path_sum()
    discrete_adjoint()

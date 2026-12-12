"""Week 8: our own convolutional network, as layers and a model class.

Everything is NumPy.  The file has four parts:

  1. im2col and col2im: a convolution as one matrix product, Eq. (10.34)
  2. the layers, each with the same three methods

         build(input_shape, rng) -> output_shape    shapes without batch
         forward(X, training)    -> Y               keeps what backward needs
         backward(dY)            -> dX              fills self.grads

  3. the cost (softmax and cross-entropy) and two optimisers
  4. the model: add(), summary(), fit(), predict()

The organisation into layer classes and a model that checks every layer
as it is added follows the code written by Eric Reber and Gregor Kajda
for the 2026 lectures; the convolution itself is the im2col form of
Section 10.9 of the lecture notes.  Arrays are (N, C, H, W), as in
PyTorch.

    model = CNN(input_shape=(1, 28, 28), seed=0)
    model.add(Conv2D(8, 3, padding="same"))
    model.add(ReLU())
    model.add(MaxPool2D(2))
    model.add(Flatten())
    model.add(Dense(10))
    model.summary()
    model.fit(x, y, epochs=1, batch=32,
              optimizer=Adam(1e-3),
              validation=(x_test, y_test))

Run:  python3 cnn_layers.py     (checks, then one epoch on MNIST; one to
                                 two minutes)
"""
import time
import numpy as np


# ------------------------------------------------- 1. im2col and col2im
def im2col(X, F, S, P):
    """Every F x F patch of X as a column.  X: (N, C, H, W); the
    result is (N, C F F, H2 W2): a convolution is then one matrix
    product."""
    N, C, H, W = X.shape
    H2, W2 = (H - F + 2 * P) // S + 1, (W - F + 2 * P) // S + 1
    hs, ws = S * H2, S * W2
    Xp = np.pad(X, ((0, 0), (0, 0), (P, P), (P, P)))
    cols = np.empty((N, C, F, F, H2, W2))
    for m in range(F):
        for n in range(F):
            cols[:, :, m, n] = Xp[:, :, m:m + hs:S, n:n + ws:S]
    return cols.reshape(N, C * F * F, H2 * W2)


def col2im(cols, X_shape, F, S, P):
    """The adjoint of im2col: put the columns back, adding where
    patches overlap."""
    N, C, H, W = X_shape
    H2, W2 = (H - F + 2 * P) // S + 1, (W - F + 2 * P) // S + 1
    hs, ws = S * H2, S * W2
    cols = cols.reshape(N, C, F, F, H2, W2)
    Xp = np.zeros((N, C, H + 2 * P, W + 2 * P))
    for m in range(F):
        for n in range(F):
            Xp[:, :, m:m + hs:S, n:n + ws:S] += cols[:, :, m, n]
    return Xp[:, :, P:P + H, P:P + W]


# ---------------------------------------------------------- 2. the layers
class Layer:
    """The interface.  Layers without parameters keep the two dicts empty."""

    def __init__(self):
        self.params, self.grads = {}, {}

    def build(self, input_shape, rng):
        return input_shape

    def forward(self, X, training=False):
        raise NotImplementedError

    def backward(self, dY):
        raise NotImplementedError

    def n_parameters(self):
        return sum(v.size for v in self.params.values())

    def __repr__(self):
        return type(self).__name__


class Conv2D(Layer):
    """Eq. (10.16): K filters of shape (C, F, F), stride S, padding P."""

    def __init__(self, filters, kernel_size, stride=1, padding=0):
        super().__init__()
        self.K, self.F, self.S, self.P = filters, kernel_size, stride, padding

    def build(self, input_shape, rng):
        if len(input_shape) != 3:
            raise ValueError(f"Conv2D needs an input of shape (C, H, W), got "
                             f"{input_shape}; is there a Flatten before it?")
        C, H, W = input_shape
        K, F, S = self.K, self.F, self.S
        if self.P == "same":
            if F % 2 == 0 or S != 1:
                raise ValueError("padding='same' needs an odd kernel and "
                                 "stride 1")
            self.P = (F - 1) // 2
        P = self.P
        if F > H + 2 * P or F > W + 2 * P:
            raise ValueError(f"a {F}x{F} kernel does not fit in a {H}x{W} "
                             f"input with padding {P}")
        if (H - F + 2 * P) % S or (W - F + 2 * P) % S:
            raise ValueError(f"stride {S} does not divide H - F + 2P = "
                             f"{H - F + 2 * P}: the last rows would be "
                             "dropped silently, Eq. (10.17)")
        self.params = {"W": rng.normal(0.0, np.sqrt(2.0 / (C * F * F)),
                                       (K, C, F, F)),      # He, fan-in C F F
                       "b": np.zeros(K)}
        return (K, (H - F + 2 * P) // S + 1, (W - F + 2 * P) // S + 1)

    def forward(self, X, training=False):
        N, K = X.shape[0], self.K
        self.X_shape = X.shape
        self.cols = im2col(X, self.F, self.S, self.P)  # (N,CFF,H2W2)
        Z = self.params["W"].reshape(K, -1) @ self.cols  # Eq. (10.34)
        H2 = (X.shape[2] - self.F + 2 * self.P) // self.S + 1
        b = self.params["b"][None, :, None, None]
        return Z.reshape(N, K, H2, -1) + b

    def backward(self, dY):
        N, K = dY.shape[:2]
        d = dY.reshape(N, K, -1)                     # (N, K, H2 W2)
        W = self.params["W"]
        self.grads["W"] = np.tensordot(              # Eq. (10.29)
            d, self.cols, axes=([0, 2], [0, 2])).reshape(W.shape)
        self.grads["b"] = d.sum(axis=(0, 2))         # Eq. (10.30)
        dcols = W.reshape(K, -1).T @ d               # Eq. (10.31)
        return col2im(dcols, self.X_shape, self.F, self.S, self.P)

    def __repr__(self):
        return f"Conv2D({self.K}, {self.F}, stride={self.S}, padding={self.P})"


class MaxPool2D(Layer):
    """Eq. (10.21) with stride equal to the window; the backward pass
    sends the gradient to the element that won, Eq. (10.33)."""

    def __init__(self, pool=2):
        super().__init__()
        self.F = pool

    def build(self, input_shape, rng):
        if len(input_shape) != 3:
            raise ValueError(f"MaxPool2D needs (C, H, W), got {input_shape}")
        C, H, W = input_shape
        if H % self.F or W % self.F:
            raise ValueError(f"a {self.F}x{self.F} pooling window does not "
                             f"tile a {H}x{W} map")
        return (C, H // self.F, W // self.F)

    def forward(self, X, training=False):
        N, C, H, W = X.shape
        F = self.F
        win = X.reshape(N, C, H // F, F, W // F, F)
        win = win.transpose(0, 1, 2, 4, 3, 5)        # windows last
        win = win.reshape(N, C, H // F, W // F, F * F)
        self.idx = win.argmax(axis=-1)               # the winners
        self.X_shape = X.shape
        Y = np.take_along_axis(win, self.idx[..., None], axis=-1)
        return Y[..., 0]

    def backward(self, dY):
        N, C, H, W = self.X_shape
        F = self.F
        win = np.zeros((N, C, H // F, W // F, F * F))
        np.put_along_axis(win, self.idx[..., None], dY[..., None],
                          axis=-1)
        win = win.reshape(N, C, H // F, W // F, F, F)
        return win.transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)

    def __repr__(self):
        return f"MaxPool2D({self.F})"


class ReLU(Layer):
    def forward(self, X, training=False):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dY):
        return dY * self.mask


class Tanh(Layer):
    """A smooth activation, used for the gradient check."""

    def forward(self, X, training=False):
        self.Y = np.tanh(X)
        return self.Y

    def backward(self, dY):
        return dY * (1 - self.Y ** 2)


class Flatten(Layer):
    def build(self, input_shape, rng):
        self.shape = input_shape
        return (int(np.prod(input_shape)),)

    def forward(self, X, training=False):
        return X.reshape(X.shape[0], -1)

    def backward(self, dY):
        return dY.reshape((dY.shape[0],) + self.shape)


class Dense(Layer):
    """z = x W + b, with W of shape (n_in, n_out) as in Chapter 8."""

    def __init__(self, units):
        super().__init__()
        self.units = units

    def build(self, input_shape, rng):
        if len(input_shape) != 1:
            raise ValueError(f"Dense needs a vector, got an input of shape "
                             f"{input_shape}; add a Flatten layer first")
        n_in = input_shape[0]
        self.params = {"W": rng.normal(0.0, np.sqrt(2.0 / n_in),
                                       (n_in, self.units)),
                       "b": np.zeros(self.units)}
        return (self.units,)

    def forward(self, X, training=False):
        self.X = X
        return X @ self.params["W"] + self.params["b"]

    def backward(self, dY):
        self.grads["W"] = self.X.T @ dY
        self.grads["b"] = dY.sum(axis=0)
        return dY @ self.params["W"].T

    def __repr__(self):
        return f"Dense({self.units})"


class Dropout(Layer):
    """Eq. (10.36): active in training only, rescaled by 1 / (1 - p)."""

    def __init__(self, p=0.5, seed=0):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("the dropout probability must be in [0, 1)")
        self.p, self.rng = p, np.random.default_rng(seed)

    def forward(self, X, training=False):
        self.mask = None
        if training and self.p > 0:
            self.mask = (self.rng.random(X.shape) >= self.p) / (1 - self.p)
            return X * self.mask
        return X

    def backward(self, dY):
        return dY if self.mask is None else dY * self.mask

    def __repr__(self):
        return f"Dropout({self.p})"


# ------------------------------------------ 3. the cost and the optimisers
def softmax_cross_entropy(logits, y):
    """Mean cross-entropy of the softmax, and its gradient with
    respect to the logits, (p - y) / n.  y: integer class labels."""
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(y)
    d = np.exp(logp)
    d[np.arange(n), y] -= 1.0
    return -logp[np.arange(n), y].mean(), d / n


class SGD:
    def __init__(self, gamma=0.1):
        self.gamma = gamma

    def step(self, layers):
        for layer in layers:
            for k in layer.params:
                layer.params[k] -= self.gamma * layer.grads[k]


class Adam:
    """Adam (Chapter 4): the bias-corrected first moment divided by the
    root of the bias-corrected second moment plus eps, as in PyTorch."""

    def __init__(self, gamma=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.gamma, self.b1, self.b2, self.eps = gamma, beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, layers):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for i, layer in enumerate(layers):
            for k, g in layer.grads.items():
                m = self.b1 * self.m.get((i, k), 0.0) + (1 - self.b1) * g
                v = self.b2 * self.v.get((i, k), 0.0) + (1 - self.b2) * g ** 2
                self.m[(i, k)], self.v[(i, k)] = m, v
                layer.params[k] -= (self.gamma * (m / c1)
                                    / (np.sqrt(v / c2) + self.eps))


# ------------------------------------------------------------ 4. the model
class CNN:
    """A sequence of layers.  The output of the last layer is the logits;
    the softmax is in the cost."""

    def __init__(self, input_shape, seed=0):
        self.input_shape = tuple(input_shape)
        self.rng = np.random.default_rng(seed)
        self.layers, self.shapes = [], [self.input_shape]
        self.batch_costs = []

    def add(self, layer):
        """Shapes are checked here, when the layer is added."""
        shape = layer.build(self.shapes[-1], self.rng)
        self.shapes.append(tuple(shape))
        self.layers.append(layer)
        return self

    def n_parameters(self):
        return sum(layer.n_parameters() for layer in self.layers)

    def summary(self):
        print(f"  {'layer':36s}{'output shape':14s}parameters")
        print(f"  {'input':36s}{str(self.input_shape):14s}")
        for layer, shape in zip(self.layers, self.shapes[1:]):
            print(f"  {repr(layer):36s}{str(shape):14s}"
                  f"{layer.n_parameters():10d}")
        print(f"  {'total':50s}{self.n_parameters():10d}")

    def forward(self, X, training=False):
        if X.shape[1:] != self.input_shape:
            raise ValueError(f"the model was built for inputs of shape "
                             f"{self.input_shape}, got {X.shape[1:]}")
        for layer in self.layers:
            X = layer.forward(X, training)
        return X

    def backward(self, d):
        for layer in reversed(self.layers):
            d = layer.backward(d)
        return d                         # gradient w.r.t. the input

    def loss_and_gradients(self, X, y, training=True):
        """One forward and one backward pass; the gradients are left
        in layer.grads.  Returns the cost."""
        cost, d = softmax_cross_entropy(self.forward(X, training), y)
        self.backward(d)
        return cost

    def predict(self, X, batch=1000):
        return np.concatenate([self.forward(X[i:i + batch]).argmax(axis=1)
                               for i in range(0, len(X), batch)])

    def accuracy(self, X, y):
        return float((self.predict(X) == y).mean())

    def fit(self, X, y, epochs=1, batch=32, optimizer=None, validation=None,
            shuffle=True, verbose=True):
        optimizer = Adam() if optimizer is None else optimizer
        history = []
        for epoch in range(1, epochs + 1):
            order = (self.rng.permutation(len(X)) if shuffle
                     else np.arange(len(X)))
            total, t0 = 0.0, time.time()
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                cost = self.loss_and_gradients(X[idx], y[idx])
                optimizer.step(self.layers)
                self.batch_costs.append(cost)
                total += cost * len(idx)
            row = [epoch, total / len(X), time.time() - t0]
            if validation is not None:
                row.append(self.accuracy(*validation))
            history.append(row)
            if verbose:
                tail = (f"   test accuracy {row[3]:.4f}"
                        if validation is not None else "")
                print(f"  epoch {epoch}: cost {row[1]:.4f}   "
                      f"{row[2]:.0f} s{tail}", flush=True)
        return history


def lecture_network(K1=8, K2=16, n_dense=None, dropout=0.0, seed=0,
                    input_shape=(1, 28, 28), activation=ReLU):
    """conv - act - pool - conv - act - pool - flatten - [dense - act -
    dropout] - dense(10): Eq. (10.35).  n_dense=None gives the small
    network of Section 10.9.3; K1=32, K2=64, n_dense=1024, dropout=0.5 the
    network of the PyTorch and Keras listings."""
    m = CNN(input_shape, seed)
    m.add(Conv2D(K1, 3, padding="same")).add(activation()).add(MaxPool2D(2))
    m.add(Conv2D(K2, 3, padding="same")).add(activation()).add(MaxPool2D(2))
    m.add(Flatten())
    if n_dense is not None:
        m.add(Dense(n_dense)).add(activation())
        if dropout > 0:
            m.add(Dropout(dropout, seed))
    m.add(Dense(10))
    return m


def gradient_check(model, X, y, h=1e-6, n_probe=40, seed=0):
    """Largest relative difference between the gradient of the backward
    pass and a central difference, over n_probe random entries of every
    array."""
    rng = np.random.default_rng(seed)
    model.loss_and_gradients(X, y, training=False)
    analytic = [{k: g.copy() for k, g in layer.grads.items()}
                for layer in model.layers]
    worst = {}
    for i, layer in enumerate(model.layers):
        for k, p in layer.params.items():
            err = 0.0
            for _ in range(min(n_probe, p.size)):
                j = tuple(rng.integers(0, s) for s in p.shape)
                old = p[j]
                p[j] = old + h
                up = softmax_cross_entropy(model.forward(X), y)[0]
                p[j] = old - h
                down = softmax_cross_entropy(model.forward(X), y)[0]
                p[j] = old
                num = (up - down) / (2 * h)
                err = max(err, abs(num - analytic[i][k][j])
                          / max(abs(num) + abs(analytic[i][k][j]), 1e-12))
            worst[f"{i}:{type(layer).__name__}.{k}"] = err
    return worst


def adjoint_check(layer, input_shape, seed=0):
    """<A x, y> - <x, A* y> for the linear part of a layer: forward with
    the bias set to zero, backward as it is."""
    rng = np.random.default_rng(seed)
    out_shape = layer.build(input_shape, rng)
    if "b" in layer.params:
        layer.params["b"][:] = 0.0
    x = rng.normal(size=(4,) + tuple(input_shape))
    y = rng.normal(size=(4,) + tuple(out_shape))
    return abs(np.sum(layer.forward(x) * y) - np.sum(x * layer.backward(y)))


def profile(model, X, y, repeats=20):
    """Seconds per call of forward and backward, layer by layer."""
    fwd, bwd = np.zeros(len(model.layers)), np.zeros(len(model.layers))
    for _ in range(repeats):
        a = X
        for i, layer in enumerate(model.layers):
            t0 = time.perf_counter()
            a = layer.forward(a, True)
            fwd[i] += time.perf_counter() - t0
        d = softmax_cross_entropy(a, y)[1]
        for i in reversed(range(len(model.layers))):
            t0 = time.perf_counter()
            d = model.layers[i].backward(d)
            bwd[i] += time.perf_counter() - t0
    return fwd / repeats, bwd / repeats


def load_data():
    """MNIST as (N, 1, 28, 28) arrays in double precision."""
    from mnist_data import load_mnist
    (xtr, ytr), (xte, yte) = load_mnist(normalise="standard")
    return (xtr[:, None].astype(float), ytr,
            xte[:, None].astype(float), yte)


def part_1():
    """The model of the lectures, layer by layer."""
    print("=== 1. the model, layer by layer ===")
    model = lecture_network()
    model.summary()


def part_2():
    """Four mistakes that add() refuses."""
    print("=== 2. errors that are caught when a layer is added ===")
    for what, build in (
            ("Dense without Flatten",
             lambda: CNN((1, 28, 28)).add(Conv2D(8, 3)).add(Dense(10))),
            ("a kernel larger than the map",
             lambda: CNN((1, 4, 4)).add(Conv2D(8, 7))),
            ("a stride that does not divide",
             lambda: CNN((1, 28, 28)).add(Conv2D(8, 3, stride=2))),
            ("Conv2D after Flatten",
             lambda: CNN((1, 28, 28)).add(Flatten()).add(Conv2D(8, 3)))):
        try:
            build()
        except ValueError as e:
            msg = str(e)
            print(f"  {what}:")
            while msg:                       # wrap at 56 characters
                cut = len(msg) if len(msg) <= 56 else msg.rfind(" ", 0, 56)
                print(f"    {msg[:cut]}")
                msg = msg[cut:].lstrip()


def part_3(data):
    """The adjoint identity, the gradient check and dropout."""
    xtr, ytr, xte, yte = data
    print("=== 3. checks before any training ===")
    print("  the adjoint identity <A x, y> - <x, A* y>, layer by layer")
    for layer, shape in ((Conv2D(4, 3, padding=1), (3, 8, 8)),
                         (Conv2D(4, 3, stride=2, padding=1), (3, 9, 9)),
                         (MaxPool2D(2), (3, 8, 8)),
                         (Dense(5), (12,)), (Flatten(), (3, 4, 4))):
        print(f"    {repr(layer):36s} {adjoint_check(layer, shape):.1e}")
    print("  gradient check, central differences with h = 1e-6, on")
    print("  eight MNIST images; largest relative error per array")
    print("          conv1 W  conv1 b  conv2 W  conv2 b  dense W  dense b")
    for name, act in (("tanh", Tanh), ("ReLU", ReLU)):
        m = lecture_network(K1=3, K2=4, activation=act, seed=1)
        worst = gradient_check(m, xtr[:8], ytr[:8])
        print(f"    {name:4s}  " + "  ".join(f"{v:.1e}"
                                           for v in worst.values()))
    drop = Dropout(0.5, seed=0)
    a = np.ones((1000, 100))
    kept = drop.forward(a, training=True)
    print(f"  dropout, p = 0.5: mean in training {kept.mean():.4f}, "
          f"values {np.unique(kept)}")
    print(f"    in evaluation the layer is the identity: "
          f"{np.array_equal(drop.forward(a), a)}")


def part_4(data):
    """One epoch on MNIST.  Returns the trained model."""
    xtr, ytr, xte, yte = data
    print("=== 4. one epoch on MNIST, Adam, batches of 32 ===")
    model = lecture_network()
    model.fit(xtr, ytr, epochs=1, batch=32, optimizer=Adam(1e-3),
              validation=(xte, yte))
    pred = model.predict(xte)
    errors = int((pred != yte).sum())
    print(f"  {model.n_parameters()} parameters, {errors} errors on the "
          f"{len(yte)} test images")
    print("  mean cost over batches 1-100, 901-1000 and 1776-1875:")
    bc = np.array(model.batch_costs)
    print(f"    {bc[:100].mean():.4f}   {bc[900:1000].mean():.4f}   "
          f"{bc[1775:].mean():.4f}")
    return model


def part_5(model, data):
    """Time per layer, forward and backward."""
    xtr, ytr, xte, yte = data
    print("=== 5. where the time goes: one batch of 32, milliseconds ===")
    fwd, bwd = profile(model, xtr[:32], ytr[:32])
    print("  layer                                 forward  backward")
    for layer, f, b in zip(model.layers, fwd, bwd):
        print(f"  {repr(layer):36s}{1e3 * f:9.2f}{1e3 * b:10.2f}")
    print(f"  {'total':36s}{1e3 * fwd.sum():9.2f}{1e3 * bwd.sum():10.2f}")
    conv = sum(f + b for layer, f, b in zip(model.layers, fwd, bwd)
               if isinstance(layer, Conv2D))
    print(f"  the two convolutions: {100 * conv / (fwd.sum() + bwd.sum()):.0f}"
          " % of the time")


def part_6(model):
    """The learned filters of the first layer, read in frequency."""
    print("=== 6. the eight learned filters of the first layer ===")
    print("  filter  sum of weights  largest |W^(kx,ky)| at (kx, ky)/pi")
    W1 = model.layers[0].params["W"][:, 0]
    for k in range(8):
        pad = np.zeros((16, 16))
        pad[:3, :3] = W1[k]
        spec = np.abs(np.fft.fft2(pad))[:9]          # ky = 0 .. pi
        ky, kx = np.unravel_index(spec.argmax(), spec.shape)
        kx = kx if kx <= 8 else kx - 16
        print(f"    {k + 1}        {W1[k].sum():+.2f}          "
              f"{spec.max():.2f} at ({kx / 8:+.2f}, {ky / 8:.2f})")


def save_for_figures(model, data):
    """What the figures of the slides need."""
    xtr, ytr, xte, yte = data
    pred = model.predict(xte)
    bc = np.array(model.batch_costs)
    x0 = xte[:1]
    maps = [x0]
    for layer in model.layers[:6]:
        maps.append(layer.forward(maps[-1]))
    wrong = np.where(pred != yte)[0][:12]
    np.savez("cnn_layers.npz", W1=model.layers[0].params["W"],
             W1_start=lecture_network().layers[0].params["W"],
             image=x0[0, 0], relu1=maps[2][0], pool1=maps[3][0],
             relu2=maps[5][0], pool2=maps[6][0], batch_costs=bc,
             wrong_images=xte[wrong, 0], wrong_pred=pred[wrong],
             wrong_true=yte[wrong])


def main():
    data = load_data()
    part_1()
    print()
    part_2()
    print()
    part_3(data)
    print()
    model = part_4(data)
    print()
    part_5(model, data)
    print()
    part_6(model)
    save_for_figures(model, data)


if __name__ == "__main__":
    main()

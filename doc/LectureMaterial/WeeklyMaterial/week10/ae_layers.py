"""Week 10: our own autoencoders, built on the layers of week 8.

Everything is NumPy.  cnn_layers.py (week 8, unchanged) gives im2col and
col2im, the layers Conv2D, ReLU, Tanh, Flatten and Dense, and the
optimisers SGD and Adam.  This file adds what an autoencoder needs:

  1. three layers: Sigmoid, Reshape, and the transposed convolution
     ConvTranspose2D, whose forward pass is the backward pass of Conv2D
  2. two costs: the squared error, Eq. (12.2), and the binary
     cross-entropy, Eq. (12.3), both per sample
  3. the model: an encoder and a decoder, with noise on the input
     (denoising, Eq. (12.17)) and an l1 penalty on the code (sparse,
     Eq. (12.19)) as options of fit()

    ae = Autoencoder(input_shape=(1, 28, 28), seed=0)
    ae.encoder(Conv2D(8, 4, stride=2, padding=1), ReLU(),
               Conv2D(16, 4, stride=2, padding=1), ReLU(),
               Flatten(), Dense(32))
    ae.decoder(Dense(16 * 7 * 7), ReLU(), Reshape((16, 7, 7)),
               ConvTranspose2D(8, 4, stride=2, padding=1), ReLU(),
               ConvTranspose2D(1, 4, stride=2, padding=1))
    ae.summary()
    ae.fit(x, epochs=2, batch=64, optimizer=Adam(1e-3), cost="bce")
    z = ae.encode(x_test);  x_hat = ae.reconstruct(x_test)

The last layer of the decoder is linear.  With cost="bce" its output is
read as logits and reconstruct() applies the sigmoid; with cost="mse" the
output is the reconstruction.

Run:  python3 ae_layers.py      (checks, then autoencoders on MNIST;
                                 about four minutes)
"""
import time
import numpy as np
from cnn_layers import (Layer, Conv2D, ReLU, Tanh, Flatten, Dense, Adam,
                        im2col, col2im)


# ------------------------------------------------------------ 1. the layers
class Sigmoid(Layer):
    def forward(self, X, training=False):
        self.Y = 1.0 / (1.0 + np.exp(-X))
        return self.Y

    def backward(self, dY):
        return dY * self.Y * (1.0 - self.Y)


class Reshape(Layer):
    """A vector to a stack of feature maps: the inverse of Flatten."""

    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)

    def build(self, input_shape, rng):
        if int(np.prod(input_shape)) != int(np.prod(self.shape)):
            raise ValueError(f"cannot reshape {input_shape} to {self.shape}")
        self.input_shape = tuple(input_shape)
        return self.shape

    def forward(self, X, training=False):
        return X.reshape((X.shape[0],) + self.shape)

    def backward(self, dY):
        return dY.reshape((dY.shape[0],) + self.input_shape)

    def __repr__(self):
        return f"Reshape({self.shape})"


class ConvTranspose2D(Layer):
    """The transposed convolution: the adjoint of a Conv2D with the same
    kernel size F, stride S and padding P.  It takes K maps of size
    H x W to C maps of size (H - 1) S - 2 P + F, and its weights have the
    shape (K, C, F, F) of the convolution it is the adjoint of.

    Conv2D:           forward  Z = W cols(X)          backward  col2im(W^T d)
    ConvTranspose2D:  forward  X = col2im(W^T Z)      backward  W cols(d)
    """

    def __init__(self, filters, kernel_size, stride=1, padding=0):
        super().__init__()
        self.C, self.F, self.S, self.P = filters, kernel_size, stride, padding

    def build(self, input_shape, rng):
        if len(input_shape) != 3:
            raise ValueError(f"ConvTranspose2D needs (K, H, W), got "
                             f"{input_shape}; is there a Reshape before it?")
        K, H, W = input_shape
        C, F, S, P = self.C, self.F, self.S, self.P
        self.out_shape = (C, (H - 1) * S - 2 * P + F, (W - 1) * S - 2 * P + F)
        if min(self.out_shape[1:]) < 1:
            raise ValueError(f"padding {P} is too large for a {H}x{W} input")
        self.params = {"W": rng.normal(0.0, np.sqrt(2.0 / (K * F * F / S**2)),
                                       (K, C, F, F)),
                       "b": np.zeros(C)}
        return self.out_shape

    def forward(self, Z, training=False):
        N, K = Z.shape[:2]
        self.hw = Z.shape[2:]
        self.Z = Z.reshape(N, K, -1)             # (N, K, HW)
        cols = self.params["W"].reshape(K, -1).T @ self.Z
        out = (N,) + self.out_shape
        X = col2im(cols, out, self.F, self.S, self.P)
        return X + self.params["b"][None, :, None, None]

    def backward(self, dX):
        N, K = self.Z.shape[:2]
        W = self.params["W"]
        dcols = im2col(dX, self.F, self.S, self.P)  # (N,CFF,HW)
        self.grads["W"] = np.tensordot(
            self.Z, dcols, axes=([0, 2], [0, 2])).reshape(W.shape)
        self.grads["b"] = dX.sum(axis=(0, 2, 3))
        dZ = W.reshape(K, -1) @ dcols
        return dZ.reshape(N, K, *self.hw)

    def __repr__(self):
        return (f"ConvTranspose2D({self.C}, {self.F}, stride={self.S}, "
                f"padding={self.P})")


# ------------------------------------------------------------- 2. the costs
def mse_cost(out, target):
    """Eq. (12.2): the squared error per sample, and its gradient with
    respect to the output."""
    n = len(out)
    diff = out - target
    return np.sum(diff ** 2) / n, 2.0 * diff / n


def bce_cost(logits, target):
    """Eq. (12.3) for an output sigmoid(logits): the binary cross-entropy
    per sample, summed over pixels, and its gradient with respect to the
    logits, (sigmoid(logits) - target) / n."""
    n = len(logits)
    cost = np.sum(np.maximum(logits, 0) - logits * target
                  + np.log1p(np.exp(-np.abs(logits)))) / n
    return cost, (1.0 / (1.0 + np.exp(-logits)) - target) / n


COSTS = {"mse": mse_cost, "bce": bce_cost}


# ------------------------------------------------------------- 3. the model
class Autoencoder:
    """An encoder and a decoder, each a list of layers; Eq. (12.1)."""

    def __init__(self, input_shape, seed=0):
        self.input_shape = tuple(input_shape)
        self.rng = np.random.default_rng(seed)
        self.enc, self.dec = [], []
        self.shapes = [self.input_shape]
        self.cost_name = "mse"
        self.batch_costs = []

    def _add(self, where, layers):
        for layer in layers:
            self.shapes.append(tuple(layer.build(self.shapes[-1], self.rng)))
            where.append(layer)
        return self

    def encoder(self, *layers):
        return self._add(self.enc, layers)

    def decoder(self, *layers):
        """Shapes are checked here: the decoder must end at the input."""
        self._add(self.dec, layers)
        if self.shapes[-1] != self.input_shape:
            raise ValueError(f"the decoder ends with shape {self.shapes[-1]}"
                             f", the input has {self.input_shape}")
        return self

    @property
    def layers(self):
        return self.enc + self.dec

    @property
    def code_shape(self):
        return self.shapes[len(self.enc)]

    def n_parameters(self):
        return sum(layer.n_parameters() for layer in self.layers)

    def summary(self):
        print(f"  {'layer':44s}{'output shape':14s}parameters")
        print(f"  {'input':44s}{str(self.input_shape):14s}")
        for i, (layer, shape) in enumerate(zip(self.layers, self.shapes[1:])):
            mark = "  <- the code" if i == len(self.enc) - 1 else ""
            print(f"  {repr(layer):44s}{str(shape):14s}"
                  f"{layer.n_parameters():10d}{mark}")
        print(f"  {'total':58s}{self.n_parameters():10d}")

    # ---- forward
    def encode(self, X, training=False):
        for layer in self.enc:
            X = layer.forward(X, training)
        return X

    def decode(self, Z, training=False):
        """The output of the last layer: logits if the cost is bce."""
        for layer in self.dec:
            Z = layer.forward(Z, training)
        return Z

    def reconstruct(self, X, batch=1000):
        out = np.concatenate([self.decode(self.encode(X[i:i + batch]))
                              for i in range(0, len(X), batch)])
        return 1.0 / (1.0 + np.exp(-out)) if self.cost_name == "bce" else out

    def codes(self, X, batch=1000):
        return np.concatenate([self.encode(X[i:i + batch])
                               for i in range(0, len(X), batch)])

    def mse(self, X, X_in=None):
        """Squared error per sample of the reconstruction of X_in (X
        itself by default) against X."""
        X_in = X if X_in is None else X_in
        return float(np.sum((self.reconstruct(X_in) - X) ** 2) / len(X))

    # ---- backward
    def cost_and_gradients(self, X_in, X_target, l1=0.0):
        """One forward and one backward pass.  The cost is the
        reconstruction cost of X_target from X_in plus l1 times
        the mean over the batch of |z|_1; the gradients are left
        in layer.grads."""
        Z = self.encode(X_in, True)
        cost_function = COSTS[self.cost_name]
        cost, d = cost_function(self.decode(Z, True), X_target)
        for layer in reversed(self.dec):
            d = layer.backward(d)
        if l1 > 0.0:
            cost += l1 * np.abs(Z).sum() / len(Z)
            d = d + l1 * np.sign(Z) / len(Z)
        for layer in reversed(self.enc):
            d = layer.backward(d)
        return cost

    def jacobian(self, x):
        """The Jacobian of the reconstruction map r = g(f(.)) at one
        point x, row by row with the backward pass.  For cost='mse'."""
        out = self.decode(self.encode(x[None]))
        J = np.empty((out.size, x.size))
        for i in range(out.size):
            d = np.zeros(out.size)
            d[i] = 1.0
            d = d.reshape(out.shape)
            for layer in reversed(self.layers):
                d = layer.backward(d)
            J[i] = d.ravel()
        return J

    # ---- training
    def fit(self, X, epochs=1, batch=64, optimizer=None, cost="mse",
            noise=0.0, l1=0.0, validation=None, verbose=True):
        """noise > 0: Gaussian noise of that standard deviation is added
        to the input, the target stays clean (denoising).  l1 > 0: the
        sparse penalty on the code."""
        self.cost_name = cost
        optimizer = Adam() if optimizer is None else optimizer
        history = []
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(X))
            total, t0 = 0.0, time.time()
            for s in range(0, len(order), batch):
                x = X[order[s:s + batch]]
                x_in = (x + noise * self.rng.normal(size=x.shape)
                        if noise > 0 else x)
                c = self.cost_and_gradients(x_in, x, l1)
                optimizer.step(self.layers)
                self.batch_costs.append(c)
                total += c * len(x)
            row = [epoch, total / len(X), time.time() - t0]
            if validation is not None:
                row.append(self.mse(validation))
            history.append(row)
            if verbose:
                tail = (f"   test error {row[3]:.4f}"
                        if validation is not None else "")
                print(f"    epoch {epoch}: cost {row[1]:9.4f}   "
                      f"{row[2]:3.0f} s{tail}", flush=True)
        return history


# ------------------------------------------------------------ the networks
def dense_autoencoder(d, hidden, p, activation=ReLU, seed=0):
    """d -> hidden -> p -> hidden (mirrored) -> d; hidden=() is the linear
    autoencoder of Section 12.3 with biases."""
    ae = Autoencoder((d,), seed)
    down, up = [], []
    for h in hidden:
        down += [Dense(h), activation()]
    for h in reversed(hidden):
        up += [Dense(h), activation()]
    return ae.encoder(*down, Dense(p)).decoder(*up, Dense(d))


def conv_autoencoder(p=32, K1=8, K2=16, seed=0):
    """(1,28,28) -> (K1,14,14) -> (K2,7,7) -> p -> (K2,7,7) -> (K1,14,14)
    -> (1,28,28): two strided convolutions down, two transposed ones up."""
    ae = Autoencoder((1, 28, 28), seed)
    ae.encoder(Conv2D(K1, 4, stride=2, padding=1), ReLU(),
               Conv2D(K2, 4, stride=2, padding=1), ReLU(),
               Flatten(), Dense(p))
    return ae.decoder(Dense(K2 * 7 * 7), ReLU(), Reshape((K2, 7, 7)),
                      ConvTranspose2D(K1, 4, stride=2, padding=1), ReLU(),
                      ConvTranspose2D(1, 4, stride=2, padding=1))


# ---------------------------------------------------------------- the checks
def adjoint_pair(input_shape, K, F, S, P, seed=0):
    """<Conv x, y> - <x, ConvT y> for a Conv2D and a ConvTranspose2D
    which share one array of weights, biases zero."""
    rng = np.random.default_rng(seed)
    conv = Conv2D(K, F, stride=S, padding=P)
    out_shape = conv.build(input_shape, rng)
    convT = ConvTranspose2D(input_shape[0], F, stride=S, padding=P)
    back_shape = convT.build(out_shape, rng)
    convT.params["W"] = conv.params["W"]            # the same array
    x = rng.normal(size=(3,) + tuple(input_shape))
    y = rng.normal(size=(3,) + tuple(out_shape))
    lhs, rhs = np.sum(conv.forward(x) * y), np.sum(x * convT.forward(y))
    return out_shape, back_shape, abs(lhs - rhs) / abs(lhs)


def gradient_check(ae, X, l1=0.0, h=1e-6, n_probe=30, seed=0):
    """Largest relative difference between the gradients of the backward
    pass and central differences, over n_probe random entries of every
    parameter array."""
    rng = np.random.default_rng(seed)
    ae.cost_and_gradients(X, X, l1)
    analytic = [{k: g.copy() for k, g in layer.grads.items()}
                for layer in ae.layers]

    def cost():
        Z = ae.encode(X)
        c = COSTS[ae.cost_name](ae.decode(Z), X)[0]
        return c + l1 * np.abs(Z).sum() / len(Z)

    worst = 0.0
    for layer, grads in zip(ae.layers, analytic):
        for k, p in layer.params.items():
            for _ in range(min(n_probe, p.size)):
                j = tuple(rng.integers(0, s) for s in p.shape)
                old = p[j]
                p[j] = old + h
                up = cost()
                p[j] = old - h
                down = cost()
                p[j] = old
                num = (up - down) / (2 * h)
                worst = max(worst, abs(num - grads[k][j])
                            / max(abs(num) + abs(grads[k][j]), 1e-12))
    return worst


# ------------------------------------------------------------------ the data
def load_data():
    from mnist_data import load_mnist
    (xtr, _), (xte, yte) = load_mnist(flat=False, normalise=False)
    return xtr.astype(float)[:, None], xte.astype(float)[:, None], yte


def pca_floor(xtr, xte, p):
    """The test error per sample of the rank-p PCA of the training set:
    a held-out benchmark using the training mean and eigenvectors."""
    A, B = xtr.reshape(len(xtr), -1), xte.reshape(len(xte), -1)
    mean = A.mean(axis=0)
    lam, U = np.linalg.eigh((A - mean).T @ (A - mean) / len(A))
    Up = U[:, ::-1][:, :p]
    R = (B - mean) - (B - mean) @ Up @ Up.T
    return float(np.sum(R ** 2) / len(B)), lam[::-1], U[:, ::-1], mean


def wiener_floor(lam, sigma):
    """The error per sample of the best linear denoiser at noise level
    sigma: sum_i lam_i sigma^2 / (lam_i + sigma^2)."""
    lam = np.maximum(lam, 0.0)
    return float(np.sum(lam * sigma ** 2 / (lam + sigma ** 2)))


# ----------------------------------------------------------------- the parts
def part_1():
    print("=== 1. the transposed convolution is the adjoint ===")
    print("  Conv2D (C,H,W) -> (K,H2,W2), ConvTranspose2D back, one W")
    print("    input         F  S  P   conv out      back          "
          "adjoint")
    for shape, K, F, S, P in (((1, 28, 28), 8, 4, 2, 1),
                              ((8, 14, 14), 16, 4, 2, 1),
                              ((3, 9, 9), 5, 3, 2, 1),
                              ((2, 12, 12), 4, 3, 1, 0),
                              ((2, 11, 11), 4, 5, 3, 0)):
        out, back, err = adjoint_pair(shape, K, F, S, P)
        print(f"    {str(shape):14s}{F:1d}  {S:1d}  {P:1d}   {str(out):14s}"
              f"{str(back):14s}{err:9.1e}")
    print("  adjoint: |<Cx,y> - <x,C*y>| / |<Cx,y>|, random x and y")
    print("  size: H2 = (H - F + 2P)/S + 1 down, (H2 - 1) S - 2P + F up")
    ae = Autoencoder((1, 8, 8), seed=1)
    ae.encoder(Conv2D(3, 4, stride=2, padding=1), Tanh(), Flatten(),
               Dense(5))
    ae.decoder(Dense(3 * 4 * 4), Tanh(), Reshape((3, 4, 4)),
               ConvTranspose2D(1, 4, stride=2, padding=1))
    X = np.random.default_rng(0).uniform(size=(6, 1, 8, 8))
    print("  gradient check of a small convolutional autoencoder,")
    print("  largest relative error against central differences:")
    for name, l1 in (("mse", 0.0), ("bce", 0.0), ("mse", 0.05)):
        ae.cost_name = name
        tag = name + (f" + {l1} |z|_1" if l1 else "")
        print(f"    cost {tag:18s}{gradient_check(ae, X, l1):9.1e}")


def train_and_report(name, ae, xtr, xte, epochs, cost, gamma, batch=64,
                     noise=0.0):
    t0 = time.time()
    ae.fit(xtr, epochs=epochs, batch=batch, optimizer=Adam(gamma), cost=cost,
           noise=noise, verbose=False)
    err = ae.mse(xte)
    print(f"    {name:26s}{ae.n_parameters():7d}{epochs:4d}{err:8.3f}"
          f"{err / 784:9.5f}{time.time() - t0:5.0f} s", flush=True)
    return err


def part_2(data):
    xtr, xte, _ = data
    p = 32
    print(f"=== 2. autoencoders on MNIST with our own code, p = {p} ===")
    floor, lam, U, mean = pca_floor(xtr, xte, p)
    print("  test error per image, and per pixel (divide by 784)")
    print("    model                     param.  ep.   error   /pixel"
          "   time")
    print(f"    {'PCA, test images':26s}{'':7s}{'':4s}{floor:8.3f}"
          f"{floor / 784:9.5f}")
    ftr = xtr.reshape(len(xtr), -1) - mean
    fte = xte.reshape(len(xte), -1) - mean
    out = {"floor": floor}
    ae = dense_autoencoder(784, (), p, seed=0)
    out["linear"] = train_and_report("linear 784-32-784", ae, ftr, fte, 8,
                                     "mse", 1e-3, batch=128)
    ae = dense_autoencoder(784, (256,), p, seed=0)
    out["dense"] = train_and_report("dense 784-256-32-256-784", ae,
                                    xtr.reshape(len(xtr), -1),
                                    xte.reshape(len(xte), -1), 8, "bce",
                                    1e-3, batch=128)
    dense = ae
    ae = conv_autoencoder(p, seed=0)
    out["conv"] = train_and_report("convolutional, 8 and 16", ae, xtr,
                                   xte, 3, "bce", 1e-3)
    print(f"  ratio PCA / dense {floor / out['dense']:.2f},  "
          f"PCA / convolutional {floor / out['conv']:.2f}")
    return out, dense, ae, (lam, U, mean)


def part_3(data, spectrum):
    xtr, xte, _ = data
    lam, U, mean = spectrum
    sigma = 0.5
    print(f"=== 3. denoising on MNIST, sigma = {sigma} ===")
    rng = np.random.default_rng(3)
    noisy = xte + sigma * rng.normal(size=xte.shape)
    B, Bn = xte.reshape(len(xte), -1), noisy.reshape(len(xte), -1)
    print("  error per image against the clean test images")
    print(f"    {'the noisy images themselves':44s}"
          f"{np.sum((Bn - B) ** 2) / len(B):9.2f}")
    for p in (16, 32, 64, 128):
        Up = U[:, :p]
        e = np.sum(((Bn - mean) @ Up @ Up.T + mean - B) ** 2) / len(B)
        print(f"    {f'PCA projection of the noisy image, p = {p}':44s}"
              f"{e:9.2f}")
    shrink = np.maximum(lam, 0) / (np.maximum(lam, 0) + sigma ** 2)
    wien = ((Bn - mean) @ U * shrink) @ U.T + mean
    e_w = np.sum((wien - B) ** 2) / len(B)
    print(f"    {'best linear map (Wiener filter), measured':44s}{e_w:9.2f}")
    print(f"    {'  predicted, sum lam s^2 / (lam + s^2)':44s}"
          f"{wiener_floor(lam, sigma):9.2f}")
    t0 = time.time()
    ae = conv_autoencoder(64, seed=0)
    ae.fit(xtr, epochs=3, batch=64, optimizer=Adam(1e-3), cost="bce",
           noise=sigma, verbose=False)
    den = ae.reconstruct(noisy)
    e_ae = np.sum((den - xte) ** 2) / len(xte)
    name = "denoising convolutional autoencoder, p = 64"
    print(f"    {name:44s}{e_ae:9.2f}")
    print(f"      (3 epochs, {time.time() - t0:.0f} s)")
    print(f"  Wiener / autoencoder: {e_w / e_ae:.2f}")
    return {"noisy": noisy[:8, 0], "wiener": wien[:8].reshape(8, 28, 28),
            "denoised": den[:8, 0], "clean": xte[:8, 0]}


def figure_arrays(data, out, dense, conv, spectrum, pics):
    """What week10_figures.py needs from parts 2 and 3."""
    xte = data[1]
    lam, U, mean = spectrum
    flat = xte[:8].reshape(8, -1) - mean
    arrays = {"clean": xte[:8, 0],
              "rec_pca": (flat @ U[:, :32] @ U[:, :32].T + mean).reshape(
                  8, 28, 28),
              "rec_dense": dense.reconstruct(
                  xte[:8].reshape(8, -1)).reshape(8, 28, 28),
              "rec_conv": conv.reconstruct(xte[:8])[:, 0]}
    arrays.update({"dn_" + k: v for k, v in pics.items()})
    arrays.update({"err_" + k: v for k, v in out.items()})
    return arrays


def main():
    part_1()
    print()
    data = load_data()
    out, dense, conv, spectrum = part_2(data)
    print()
    pics = part_3(data, spectrum)
    np.savez("ae_layers.npz",
             **figure_arrays(data, out, dense, conv, spectrum, pics))


if __name__ == "__main__":
    main()

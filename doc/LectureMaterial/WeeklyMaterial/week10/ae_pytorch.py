"""Week 10: autoencoders in PyTorch.

  DenseAE   784 - 256 - p - 256 - 784, the network of Section 12.8.4
  ConvAE    two strided convolutions down, two transposed convolutions
            up: the network of ae_layers.py with nn.ConvTranspose2d

The decoders end with a linear layer; the cost is the binary
cross-entropy of Eq. (12.3) on the logits, summed over the pixels of an
image.  Denoising, Eq. (12.17), and the sparse penalty, Eq. (12.19), are
two arguments of train(): one line each in the training loop.

  1. the two networks of ae_layers.py, trained in the same way
  2. the regularised variants: denoising and sparse codes
  3. a code of two numbers, for a picture of the latent space

Run:  python3 ae_pytorch.py        (about three minutes on two cores)
"""
import time

import numpy as np
import torch
import torch.nn as nn

from mnist_data import load_mnist


class DenseAE(nn.Module):
    def __init__(self, p=32, hidden=256, relu_code=False):
        super().__init__()
        code = [nn.Linear(hidden, p)] + ([nn.ReLU()] if relu_code else [])
        self.encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(), *code)
        self.decoder = nn.Sequential(
            nn.Linear(p, hidden), nn.ReLU(), nn.Linear(hidden, 784),
            nn.Unflatten(1, (1, 28, 28)))

    def forward(self, x):                       # logits, (N, 1, 28, 28)
        return self.decoder(self.encoder(x))


class ConvAE(nn.Module):
    def __init__(self, p=32, K1=8, K2=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, K1, 4, stride=2, padding=1),    # 14x14
            nn.ReLU(),
            nn.Conv2d(K1, K2, 4, stride=2, padding=1),   # 7x7
            nn.ReLU(), nn.Flatten(), nn.Linear(K2 * 7 * 7, p))
        self.decoder = nn.Sequential(
            nn.Linear(p, K2 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (K2, 7, 7)),
            nn.ConvTranspose2d(K2, K1, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(K1, 1, 4, stride=2, padding=1))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def train(model, x, epochs, batch=128, gamma=1e-3, noise=0.0, l1=0.0,
          seed=0):
    """Adam on the cross-entropy per image.  noise: standard deviation
    of the Gaussian noise added to the input (the target stays clean);
    l1: weight of the mean of |z|_1 over the batch."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    bce = nn.BCEWithLogitsLoss(reduction="sum")
    model.train()
    for epoch in range(epochs):
        order = torch.randperm(len(x), generator=gen)
        for s in range(0, len(x), batch):
            xb = x[order[s:s + batch]]
            x_in = xb
            if noise > 0:                                # Eq. (12.17)
                xi = torch.randn(xb.shape, generator=gen)
                x_in = xb + noise * xi
            z = model.encoder(x_in)
            loss = bce(model.decoder(z), xb) / len(xb)   # Eq. (12.3)
            if l1 > 0:                                   # Eq. (12.19)
                loss = loss + l1 * z.abs().sum() / len(xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def reconstruct(model, x):
    return torch.cat([torch.sigmoid(model(x[i:i + 1000]))
                      for i in range(0, len(x), 1000)])


@torch.no_grad()
def codes(model, x):
    return torch.cat([model.encoder(x[i:i + 1000])
                      for i in range(0, len(x), 1000)])


def test_error(model, x, x_in=None):
    """Squared error per image of the reconstruction of x_in against x."""
    r = reconstruct(model, x if x_in is None else x_in)
    return float(((r - x) ** 2).sum() / len(x))


def load_data():
    (xtr, _), (xte, yte) = load_mnist(flat=False, normalise=False)
    as_t = lambda a: torch.tensor(a[:, None], dtype=torch.float32)
    return as_t(xtr), as_t(xte), yte


def part_1(data):
    xtr, xte, _ = data
    print("=== 1. PyTorch: the two networks of ae_layers.py, p = 32 ===")
    print("    model                     param.  ep.   error   /pixel"
          "   time")
    out = {}
    for name, make, epochs, batch in (
            ("dense 784-256-32-256-784", lambda: DenseAE(32), 8, 128),
            ("convolutional, 8 and 16", lambda: ConvAE(32), 3, 64)):
        torch.manual_seed(0)
        model, t0 = make(), time.time()
        train(model, xtr, epochs, batch)
        e = test_error(model, xte)
        print(f"    {name:26s}{n_parameters(model):7d}{epochs:4d}{e:8.3f}"
              f"{e / 784:9.5f}{time.time() - t0:5.0f} s", flush=True)
        out[name.split()[0]] = model
    return out


def part_2(data):
    xtr, xte, _ = data
    print("=== 2. PyTorch: regularised variants, 784-256-64-256-784 ===")
    print("  the code has a ReLU; a unit is active if its code is > 0")
    print("    variant                  error   /pixel  mean |z|_1"
          "  active")
    rows = []
    for name, noise, l1 in (("plain", 0.0, 0.0),
                            ("denoising, s = 0.3", 0.3, 0.0),
                            ("denoising, s = 0.6", 0.6, 0.0),
                            ("sparse, lambda = 0.01", 0.0, 0.01),
                            ("sparse, lambda = 0.1", 0.0, 0.1),
                            ("sparse, lambda = 1", 0.0, 1.0),
                            ("sparse, lambda = 10", 0.0, 10.0)):
        torch.manual_seed(0)
        model = train(DenseAE(64, relu_code=True), xtr, 5, 128, noise=noise,
                      l1=l1)
        z = codes(model, xte)
        e = test_error(model, xte)
        rows.append((noise, l1, e, float(z.abs().sum(1).mean()),
                     float((z > 0).float().sum(1).mean())))
        print(f"    {name:23s}{e:7.3f}{e / 784:9.5f}{rows[-1][3]:11.2f}"
              f"{rows[-1][4]:8.1f}", flush=True)
    mean = xtr.mean(dim=0, keepdim=True)
    print(f"    {'the mean image':23s}"
          f"{float(((xte - mean) ** 2).sum() / len(xte)):7.3f}"
          f"{float(((xte - mean) ** 2).mean()):9.5f}")
    return np.array(rows)


def part_3(data):
    xtr, xte, yte = data
    print("=== 3. PyTorch: a code of two numbers, 784-256-2-256-784 ===")
    torch.manual_seed(0)
    model = train(DenseAE(2), xtr, 8, 128)
    e = test_error(model, xte)
    A = xtr.reshape(len(xtr), -1).double().numpy()
    B = xte.reshape(len(xte), -1).double().numpy()
    mean = A.mean(axis=0)
    lam, U = np.linalg.eigh((A - mean).T @ (A - mean) / len(A))
    U2 = U[:, ::-1][:, :2]
    zp = (B - mean) @ U2
    ep = float(np.sum((B - mean - zp @ U2.T) ** 2) / len(B))
    z = codes(model, xte).numpy()
    print(f"  test error per image: PCA {ep:.2f}, autoencoder {e:.2f}")
    print("  how well do the two numbers separate the ten digits?  the")
    print("  class of the nearest of 2000 other test codes is the same for")
    for name, c in (("PCA", zp), ("autoencoder", z)):
        ref, qry = c[:2000], c[2000:4000]
        d = ((qry[:, None, :] - ref[None]) ** 2).sum(-1)
        acc = (yte[:2000][d.argmin(1)] == yte[2000:4000]).mean()
        print(f"    {name:12s}{100 * acc:5.1f} % of the images")
    # decoding codes that are not codes of data
    rng = np.random.default_rng(0)
    lo, hi = z.min(axis=0), z.max(axis=0)
    print(f"  the codes: mean ({z[:, 0].mean():.1f}, {z[:, 1].mean():.1f}), "
          f"standard deviation ({z[:, 0].std():.1f}, {z[:, 1].std():.1f})")

    def decode(c):
        with torch.no_grad():
            c = torch.tensor(c, dtype=torch.float32)
            return torch.sigmoid(model.decoder(c))[:, 0].numpy()

    return {"lat_pca": zp[:3000], "lat_ae": z[:3000], "lat_y": yte[:3000],
            "gen_data": decode(z[:8]),
            "gen_normal": decode(rng.normal(size=(8, 2))),
            "gen_box": decode(rng.uniform(lo, hi, size=(8, 2)))}


def main():
    torch.set_num_threads(2)
    print(f"torch {torch.__version__}")
    data = load_data()
    models = part_1(data)
    print()
    rows = part_2(data)
    print()
    lat = part_3(data)
    xte = data[1]
    np.savez("ae_pytorch.npz", variants=rows,
             pt_rec_conv=reconstruct(models["convolutional,"],
                                     xte[:8])[:, 0], **lat)


if __name__ == "__main__":
    main()

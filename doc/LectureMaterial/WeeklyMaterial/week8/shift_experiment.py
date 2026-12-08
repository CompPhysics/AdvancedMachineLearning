"""Week 8: what does a convolutional network do with a digit that moved?

Four networks are trained on the centred MNIST images and tested on the
test images moved s pixels to the right:

  dense      784 - 128 - 10
  CNN        conv - pool - conv - pool - flatten - dense   (9098 par.)
  CNN, GAP   the same with 16 and 32 filters, and the flatten - dense
             replaced by a mean over the 7 x 7 positions and a dense
             layer on the 32 means
  CNN, aug   the first CNN, trained on images moved at random by up to
             four pixels in each direction

The convolutions are equivariant (week 7); whether the classifier is
invariant is decided by what comes after them.

Run:  python3 shift_experiment.py     (about five minutes on two cores)
"""
import time

import numpy as np
import torch
import torch.nn as nn

from mnist_data import load_mnist

MEAN, STD = 0.1307, 0.3081
SHIFTS = (0, 1, 2, 3, 4, 6, 8)


def move(x, dx, dy=0):
    """Move images (N, 28, 28) dx pixels right and dy down; what enters
    is background (0), what leaves is lost."""
    out = np.zeros_like(x)
    H, W = x.shape[1:]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else \
        (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else \
        (slice(-dx, W), slice(0, W + dx))
    out[:, yd, xd] = x[:, ys, xs]
    return out


def to_tensor(x):
    return torch.tensor(((x - MEAN) / STD)[:, None])


def dense():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
                         nn.Linear(128, 10))


def cnn(K1=8, K2=16):
    return nn.Sequential(
        nn.Conv2d(1, K1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(K1, K2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(K2 * 49, 10))


def cnn_gap(K1=16, K2=32):
    return nn.Sequential(
        nn.Conv2d(1, K1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(K1, K2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(K2, 10))


def train(model, x, y, epochs, rng, augment=False, batch=64):
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    yt = torch.tensor(y)
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            idx = order[s:s + batch]
            xb = x[idx]
            if augment:
                xb = move(xb, int(rng.integers(-4, 5)),
                          int(rng.integers(-4, 5)))
            opt.zero_grad()
            lossf(model(to_tensor(xb)), yt[idx]).backward()
            opt.step()
    return model


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(to_tensor(x[i:i + 2000])).argmax(1)
                          for i in range(0, len(x), 2000)]).numpy()
    return float((pred == y).mean())


def main(seeds=(0, 1, 2), epochs=3):
    (xtr, ytr), (xte, yte) = load_mnist(normalise="unit")
    models = (("dense", dense, False), ("CNN", cnn, False),
              ("CNN, GAP", cnn_gap, False), ("CNN, aug", cnn, True))
    acc = np.zeros((len(models), len(seeds), len(SHIFTS)))
    npar, t0 = [], time.time()
    for i, (name, make, aug) in enumerate(models):
        for j, seed in enumerate(seeds):
            torch.manual_seed(seed)
            model = train(make(), xtr, ytr, epochs,
                          np.random.default_rng(seed), aug)
            acc[i, j] = [accuracy(model, move(xte, s), yte) for s in SHIFTS]
        npar.append(sum(p.numel() for p in model.parameters()))
    print(f"test accuracy, mean of {len(seeds)} seeds, {epochs} epochs,"
          f" Adam; {time.time() - t0:.0f} s")
    print("  shift     " + "".join(f"{m[0]:>11s}" for m in models))
    print("  parameters" + "".join(f"{n:11d}" for n in npar))
    for k, s in enumerate(SHIFTS):
        print(f"  {s} px      "
              + "".join(f"{acc[i, :, k].mean():11.4f}"
                        for i in range(len(models))))
    print("  largest standard deviation over seeds, per network")
    print("            " + "".join(f"{acc[i].std(axis=0).max():11.4f}"
                                  for i in range(len(models))))
    np.savez("shift_experiment.npz", acc=acc, shifts=np.array(SHIFTS),
             names=np.array([m[0] for m in models]), npar=np.array(npar))


if __name__ == "__main__":
    main()

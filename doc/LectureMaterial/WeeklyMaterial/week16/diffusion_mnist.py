"""Week 16: a conditional diffusion model for MNIST.

MNIST reduced to 16 x 16 pixels (so that a laptop trains the model in
a few minutes), a U-Net as noise-prediction network, the class as a
condition, and classifier-free guidance.  A small classifier trained
on the real digits judges the generated ones.  The program prints

1. the data and the classifier
2. training
3. generated digits: does the classifier recognise the class that
   was asked for, with and without guidance, and how varied are they
4. fewer steps

and writes the arrays for the figures to diffusion_mnist.npz (about
five minutes on two cores).
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_own import linear_schedule
from mnist_data import load_mnist
from unet import UNet, sample, train


def mnist16():
    """MNIST at 16 x 16 pixels with values in [-1, 1]."""
    out = []
    for x, y in load_mnist(flat=True):
        x = torch.tensor(x, dtype=torch.float32).reshape(-1, 1, 28, 28)
        x = F.interpolate(x, size=16, mode="bilinear", antialias=True)
        out.append((2 * x - 1, torch.tensor(y)))
    return out


def classifier(Xtr, ytr, Xte, yte):
    """Two convolutions and a dense layer, one epoch."""
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 16, 10))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i + 128]
        loss = F.cross_entropy(net(Xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (net(Xte).argmax(1) == yte).float().mean().item()
    return net, acc


def judge(net, x, labels):
    """Fraction of the images x which the classifier assigns to
    the labels, and the mean over classes and pixels of the
    standard deviation within a class."""
    with torch.no_grad():
        pred = net(torch.tensor(x[:, None], dtype=torch.float32))
    acc = (pred.argmax(1).numpy() == labels).mean()
    spread = np.mean([x[labels == k].std(0).mean() for k in range(10)])
    return acc, spread


def main():
    print("=== 1. the data and the classifier ===")
    (Xtr, ytr), (Xte, yte) = mnist16()
    net, acc = classifier(Xtr, ytr, Xte, yte)
    _, spread = judge(net, Xte[:, 0].numpy(), yte.numpy())
    print(f"  MNIST at 16 x 16 pixels, {len(Xtr)} training images")
    print(f"  classifier (two convolutions, one epoch): {acc:.4f} of"
          " the test images")
    print(f"  standard deviation of a pixel within a class, test"
          f" images: {spread:.3f}")

    print("\n=== 2. training ===")
    rng = np.random.default_rng(1)
    onehot = F.one_hot(ytr, 10).float()

    def batches(size=128):
        idx = torch.tensor(rng.integers(0, len(Xtr), size))
        return Xtr[idx], onehot[idx]

    torch.manual_seed(0)
    sch = linear_schedule(200)
    model = UNet(10, ch=24)
    n_par = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    hist = train(model, batches, sch, 2000, p_drop=0.1)
    print(f"  U-Net, {n_par} parameters, the class as condition"
          " (dropped for one")
    print(f"  image in ten); 2000 updates of 128 images,"
          f" {time.time() - t0:.0f} s")
    print(f"  cost of Eq. (17.9) per pixel: first 100 updates"
          f" {hist[0]:.4f}, last 100 {hist[-1]:.4f}")

    print("\n=== 3. generated digits ===")
    labels = np.repeat(np.arange(10), 30)
    cond = F.one_hot(torch.tensor(labels), 10).float()
    print("  30 digits of each class, 50 steps; 'accuracy' is the"
          " fraction the")
    print("  classifier assigns to the class asked for, 'spread' as"
          " above")
    print("                  DDIM (eta = 0)        stochastic (eta = 1)")
    print("    guidance w   accuracy   spread     accuracy   spread")
    out = {"hist": hist, "data": Xte[:20, 0].numpy()}
    for w in (0.0, 1.0, 3.0):
        row = f"    {w:8.1f}  "
        for eta in (0.0, 1.0):
            torch.manual_seed(1)
            x = sample(model, cond, sch, steps=50, guidance=w, eta=eta)
            acc, spread = judge(net, x, labels)
            row += f"   {acc:6.3f}    {spread:6.3f}  "
            if eta == 1.0:
                out[f"gen_w{w:.0f}"] = x.reshape(10, 30, 16, 16)[:, :10]
        print(row.rstrip())
    print("  without a condition, 300 samples: the classes the"
          " classifier finds")
    print("                 " + " ".join(f"{k:3d}" for k in range(10)))
    for eta, name in ((0.0, "DDIM"), (1.0, "stochastic")):
        torch.manual_seed(1)
        x = sample(model, torch.zeros(300, 10), sch, steps=50, eta=eta)
        with torch.no_grad():
            pred = net(torch.tensor(x[:, None])).argmax(1).numpy()
        count = np.bincount(pred, minlength=10)
        print(f"    {name:12s} " + " ".join(f"{c:3d}" for c in count))
    out["gen_none"] = x[:20]

    print("\n=== 4. fewer steps (guidance 1) ===")
    print("            DDIM (eta = 0)        stochastic (eta = 1)")
    print("    steps   accuracy   spread     accuracy   spread")
    for steps in (5, 10, 20, 50):
        row = f"    {steps:5d}"
        for eta in (0.0, 1.0):
            torch.manual_seed(1)
            x = sample(model, cond, sch, steps=steps, guidance=1.0,
                       eta=eta)
            acc, spread = judge(net, x, labels)
            row += f"   {acc:8.3f}   {spread:6.3f}  "
            if steps == 10 and eta == 0.0:
                out["gen_10steps"] = x.reshape(10, 30, 16, 16)[:, :10]
        print(row.rstrip())
    print()
    np.savez("diffusion_mnist.npz", **out)


if __name__ == "__main__":
    main()

"""Week 16: a small U-Net for noise prediction on 16 x 16 images, and
the training and sampling functions that go with it (PyTorch).

The network has two resolutions below the input (16 -> 8 -> 4), one
block of two convolutions at each, skip connections, and an embedding
of the step t and of a condition c (a class, a temperature) which is
added to the feature maps of every block.  With circular padding the
convolutions respect periodic boundary conditions, which is what a
lattice model needs.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t, dim):
    """Sines and cosines of the step index at dim / 2 frequencies."""
    half = dim // 2
    freq = torch.exp(-math.log(1000.0) * torch.arange(half) / half)
    ang = t.float()[:, None] * freq[None]
    return torch.cat([ang.sin(), ang.cos()], 1)


class Block(nn.Module):
    """Two 3 x 3 convolutions with group normalisation and SiLU;
    the embedding is added between them, the input at the end."""

    def __init__(self, c_in, c_out, emb, mode):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1,
                               padding_mode=mode)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1,
                               padding_mode=mode)
        self.norm1 = nn.GroupNorm(4, c_out)
        self.norm2 = nn.GroupNorm(4, c_out)
        self.emb = nn.Linear(emb, c_out)
        self.skip = (nn.Conv2d(c_in, c_out, 1) if c_in != c_out
                     else nn.Identity())

    def forward(self, x, e):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.emb(e)[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """eps_theta(x_t, t, c) for images of 16 x 16 pixels."""

    def __init__(self, n_cond, ch=24, emb=64, circular=False):
        super().__init__()
        mode = "circular" if circular else "zeros"
        self.dim = emb
        self.t_emb = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(),
                                   nn.Linear(emb, emb))
        self.c_emb = nn.Linear(n_cond, emb, bias=False)
        self.down1 = Block(1, ch, emb, mode)            # 16 x 16
        self.down2 = Block(ch, 2 * ch, emb, mode)       #  8 x 8
        self.mid = Block(2 * ch, 2 * ch, emb, mode)     #  4 x 4
        self.up2 = Block(4 * ch, ch, emb, mode)         #  8 x 8
        self.up1 = Block(2 * ch, ch, emb, mode)         # 16 x 16
        self.out = nn.Conv2d(ch, 1, 1)

    def forward(self, x, t, c):
        e = self.t_emb(time_embedding(t, self.dim)) + self.c_emb(c)
        h1 = self.down1(x, e)
        h2 = self.down2(F.avg_pool2d(h1, 2), e)
        m = self.mid(F.avg_pool2d(h2, 2), e)
        u = F.interpolate(m, scale_factor=2.0)
        u = self.up2(torch.cat([u, h2], 1), e)
        u = F.interpolate(u, scale_factor=2.0)
        u = self.up1(torch.cat([u, h1], 1), e)
        return self.out(u)


def train(model, batches, sch, iters, gamma=2e-3, p_drop=0.1):
    """Adam on Eq. (17.9) with the learning rate on half a cosine.
    batches(n) yields (x_0, c); with probability p_drop the
    condition is replaced by zeros, so that the network also learns
    the unconditional model (classifier-free guidance)."""
    abar = torch.tensor(sch.abar, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    hist, block = [], []
    for it in range(1, iters + 1):
        x0, c = batches()
        keep = (torch.rand(len(x0), 1) > p_drop).float()
        t = torch.randint(0, sch.T, (len(x0),))
        eps = torch.randn_like(x0)
        a = abar[t][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        cost = ((model(xt, t, c * keep) - eps) ** 2).mean()
        opt.zero_grad()
        cost.backward()
        opt.step()
        plan.step()
        block.append(cost.item())
        if it % 100 == 0:
            hist.append(np.mean(block))
            block = []
    return np.array(hist)


@torch.no_grad()
def sample(model, c, sch, steps=50, guidance=0.0, eta=0.0,
           batch=256):
    """Eq. (17.14) on `steps` of the T levels, for the conditions
    c (one row per sample): DDIM for eta = 0, the noise of
    ancestral sampling for eta = 1.  With guidance w the noise
    prediction is (1 + w) eps(x, t, c) - w eps(x, t, 0)."""
    levels = np.linspace(sch.T - 1, 0, steps).round().astype(int)
    out = []
    for k in range(0, len(c), batch):
        cb = c[k:k + batch]
        x = torch.randn(len(cb), 1, 16, 16)
        for j, i in enumerate(levels):
            a = sch.abar[i]
            a_next = sch.abar[levels[j + 1]] if j + 1 < steps else 1.0
            t = torch.full((len(cb),), int(i))
            e = model(x, t, cb)
            if guidance > 0:
                e = (1 + guidance) * e - guidance * model(
                    x, t, torch.zeros_like(cb))
            x0 = (x - math.sqrt(1 - a) * e) / math.sqrt(a)
            x0 = x0.clamp(-1.5, 1.5)
            sig = eta * math.sqrt((1 - a_next) / (1 - a)
                                  * (1 - a / a_next))
            x = (math.sqrt(a_next) * x0
                 + math.sqrt(max(1 - a_next - sig ** 2, 0.0)) * e
                 + sig * torch.randn_like(x))
        out.append(x)
    return torch.cat(out)[:, 0].numpy()

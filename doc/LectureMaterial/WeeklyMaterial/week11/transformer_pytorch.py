"""Week 11: the transformer in PyTorch.

  Block               Eq. (13.14), pre-norm, written out with
                      nn.MultiheadAttention and nn.LayerNorm
  TransformerRecall   embedding + positions -> blocks -> readout of the
                      last token; positions sinusoidal (Eq. (13.9)) or
                      learned
  LSTMRecall          the recurrent network of weeks 5 and 6 on the same
                      task

  1. associative recall, Table 13.2: one block, two blocks, two blocks
     with learned positions, and an LSTM
  2. the cost of attention, Proposition 13.3: time and memory against the
     number of tokens

Run:  python3 transformer_pytorch.py     (about three minutes on two cores)
"""
import time

import numpy as np
import torch
import torch.nn as nn

from transformer_layers import make_batch, positional_encoding, N_SYM


class Block(nn.Module):
    """Eq. (13.14), pre-norm, written out in full."""

    def __init__(self, d=32, H=2, d_ff=64):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)          # Eq. (13.15)
        self.attn = nn.MultiheadAttention(d, H,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d_ff), nn.GELU(),
            nn.Linear(d_ff, d))

    def forward(self, x, mask=None):
        h = self.ln1(x)
        a, self.A = self.attn(h, h, h, attn_mask=mask,
                              average_attn_weights=False)
        x = x + a                           # the residual
        return x + self.mlp(self.ln2(x))


def causal_mask(n):
    """Eq. (13.8) for attn_mask: True where attention is forbidden."""
    return torch.triu(torch.ones(n, n, dtype=torch.bool), 1)


class TransformerRecall(nn.Module):
    def __init__(self, d=32, H=2, d_ff=64, n_blocks=2, n_ctx=9,
                 learned_positions=False):
        super().__init__()
        self.emb = nn.Embedding(N_SYM, d)
        if learned_positions:
            self.pos = nn.Parameter(0.02 * torch.randn(n_ctx, d))
        else:
            pe = positional_encoding(n_ctx, d)
            self.register_buffer("pos", torch.tensor(pe, dtype=torch.float32))
        self.blocks = nn.ModuleList(
            [Block(d, H, d_ff) for _ in range(n_blocks)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_SYM)

    def forward(self, idx):                         # idx is (B, n), integers
        x = self.emb(idx) + self.pos[:idx.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln(x[:, -1]))


class LSTMRecall(nn.Module):
    def __init__(self, d=32, hidden=48):
        super().__init__()
        self.emb = nn.Embedding(N_SYM, d)
        self.rnn = nn.LSTM(d, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_SYM)

    def forward(self, idx):
        return self.head(self.rnn(self.emb(idx))[0][:, -1])


def batch(n, L, rng):
    """The task of transformer_layers.make_batch, as integer symbols."""
    X, y = make_batch(n, L, rng)
    return torch.tensor(X.argmax(axis=2)), torch.tensor(y)


def train(model, L, updates=3000, gamma=3e-3, seed=0):
    """Adam on fresh batches of 64 sequences, gradients clipped at 1."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    cost = nn.CrossEntropyLoss()
    for _ in range(updates):
        X, y = batch(64, L, rng)
        opt.zero_grad()
        cost(model(X), y).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    X, y = batch(400, L, np.random.default_rng(seed + 999))
    with torch.no_grad():
        return float((model(X).argmax(1) == y).double().mean())


MODELS = (("transformer, 1 block", lambda n: TransformerRecall(
              n_blocks=1, n_ctx=n)),
          ("transformer, 2 blocks", lambda n: TransformerRecall(
              n_blocks=2, n_ctx=n)),
          ("2 blocks, learned positions", lambda n: TransformerRecall(
              n_blocks=2, n_ctx=n, learned_positions=True)),
          ("LSTM (weeks 5 and 6)", lambda n: LSTMRecall()))


def part_1(L=4):
    print("=== 1. PyTorch: associative recall, Table 13.2 ===")
    print(f"  L = {L} pairs, {2 * L + 1} tokens; Adam, gamma = 0.003, 3000 "
          "updates;")
    print("  accuracy on 400 new sequences; chance is 0.125")
    print("  model                      parameters  accuracy, two seeds")
    table, keep = {}, None
    for name, make in MODELS:
        t0, runs = time.time(), []
        for seed in (0, 1):
            torch.manual_seed(seed)
            model = make(2 * L + 1)
            runs.append(train(model, L, seed=seed))
            if name == "transformer, 2 blocks" and seed == 0:
                keep = model
        n_par = sum(p.numel() for p in model.parameters())
        table[name] = runs
        print(f"  {name:27s}{n_par:10d}   {np.mean(runs):.3f}  "
              f"({runs[0]:.3f}, {runs[1]:.3f}) {time.time() - t0:4.0f} s",
              flush=True)
    return table, keep


def part_2():
    print("=== 2. PyTorch: the cost of attention, Proposition 13.3 ===")
    print("  one block, d = 64, H = 4, one sequence of n tokens, forward")
    print("       n    time (ms)   A in memory, 4 heads")
    torch.manual_seed(0)
    block = Block(64, 4, 256).eval()
    rows = []
    for n in (128, 256, 512, 1024, 2048):
        x = torch.randn(1, n, 64)
        with torch.no_grad():
            block(x)
            t0 = time.perf_counter()
            for _ in range(5):
                block(x)
            dt = (time.perf_counter() - t0) / 5
        rows.append((n, 1e3 * dt, 4 * n * n * 4 / 2 ** 20))
        print(f"    {n:4d}{rows[-1][1]:12.1f}{rows[-1][2]:14.1f} MiB")
    print(f"  n from 512 to 2048, a factor 4: time grows by "
          f"{rows[4][1] / rows[2][1]:.0f}, memory by 16")
    print("  a field on a 256 x 256 grid is n = 65536 tokens: A alone")
    print(f"  would need {4 * 65536 ** 2 * 4 / 2 ** 30:.0f} GiB")
    return np.array(rows)


def main():
    torch.set_num_threads(2)
    print(f"torch {torch.__version__}")
    table, model = part_1()
    print()
    rows = part_2()
    np.savez("transformer_pytorch.npz", cost=rows,
             recall=np.array(list(table.values())))


if __name__ == "__main__":
    main()

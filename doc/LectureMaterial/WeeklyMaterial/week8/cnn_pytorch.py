"""Week 8: the convolutional network in PyTorch.

Two networks, both of the form of Eq. (10.35):

  SmallCNN    the network of cnn_layers.py: 8 and 16 filters, 9098
              parameters
  LectureCNN  the network of the 2026 lectures: 32 and 64 filters, a
              dense layer with 1024 units and dropout

A model is a class with the layers in __init__ and the forward pass in
forward(); the training loop is written out, and is the same five
lines as in our own code: forward, cost, backward, step, repeat.

Run:  python3 cnn_pytorch.py        (about five minutes on two cores)
"""
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mnist_data import load_mnist


class SmallCNN(nn.Module):
    def __init__(self, K1=8, K2=16):
        super().__init__()
        self.conv1 = nn.Conv2d(1, K1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(K1, K2, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(K2 * 7 * 7, 10)

    def forward(self, x):                      # x: (N, 1, 28, 28)
        x = self.pool(torch.relu(self.conv1(x)))   # (N, K1, 14, 14)
        x = self.pool(torch.relu(self.conv2(x)))   # (N, K2, 7, 7)
        return self.fc(torch.flatten(x, 1))        # logits (N, 10)


class LectureCNN(nn.Module):
    def __init__(self, p_drop=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 1024)
        self.dropout = nn.Dropout(p_drop)
        self.fc2 = nn.Linear(1024, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.relu(self.fc1(torch.flatten(x, 1)))
        return self.fc2(self.dropout(x))


def summary(model):
    total = 0
    for name, p in model.named_parameters():
        print(f"    {name:14s}{str(tuple(p.shape)):18s}{p.numel():9d}")
        total += p.numel()
    print(f"    {'total':32s}{total:9d}")
    return total


def accuracy(model, x, y, batch=1000):
    model.eval()                            # dropout off
    with torch.no_grad():
        pred = torch.cat([model(x[i:i + batch]).argmax(dim=1)
                          for i in range(0, len(x), batch)])
    return (pred == y).float().mean().item()


def train(model, train_set, test_set, epochs, batch=32, gamma=1e-3):
    loader = DataLoader(TensorDataset(*train_set), batch_size=batch,
                        shuffle=True)
    cost_function = nn.CrossEntropyLoss()   # softmax + cross-entropy
    optimizer = torch.optim.Adam(model.parameters(), lr=gamma)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()                       # dropout on
        total, t0 = 0.0, time.time()
        for xb, yb in loader:
            optimizer.zero_grad()           # gradients accumulate
            cost = cost_function(model(xb), yb)
            cost.backward()                 # backpropagation
            optimizer.step()
            total += cost.item() * len(xb)
        acc = accuracy(model, *test_set)
        history.append((epoch, total / len(train_set[0]),
                        time.time() - t0, acc))
        print(f"    epoch {epoch}: cost {history[-1][1]:.4f}   "
              f"{history[-1][2]:.0f} s   test accuracy {acc:.4f}",
              flush=True)
    return history


NETWORKS = {"SmallCNN": (SmallCNN, 3), "LectureCNN": (LectureCNN, 2)}


def load_data():
    """MNIST as tensors (N, 1, 28, 28), single precision."""
    (xtr, ytr), (xte, yte) = load_mnist(normalise="standard")
    return ((torch.tensor(xtr[:, None]), torch.tensor(ytr)),
            (torch.tensor(xte[:, None]), torch.tensor(yte)))


def run(name, data, seed=0):
    """Build, show and train one of the two networks."""
    train_set, test_set = data
    make, epochs = NETWORKS[name]
    torch.manual_seed(seed)
    model = make()
    print(f"=== {name} ===")
    summary(model)
    hist = train(model, train_set, test_set, epochs)
    errors = int(round((1 - hist[-1][3]) * len(test_set[1])))
    print(f"    {errors} errors on the {len(test_set[1])} test images")
    return model, np.array(hist)


def main():
    print(f"PyTorch {torch.__version__.split('+')[0]}, "
          f"{torch.get_num_threads()} threads, single precision")
    data, out = load_data(), {}
    for name in NETWORKS:
        print()
        model, out[name] = run(name, data)
    np.savez("cnn_pytorch.npz", **out)


if __name__ == "__main__":
    main()

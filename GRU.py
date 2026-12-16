"""Probabilistic GRU: 1 hour of glucose in (12 readings), sampled next hours out. All mg/dL.

Predicts the next 5-min change as one of 81 whole-number classes (-40 to +40 mg/dL),
trained with cross-entropy. Generation samples a change, clamps to 40-400 and feeds it back.

Run to train on cgmacros_windows.npz and save gru.pt.
"""

from pathlib import Path

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

NPZ = Path.home() / "Datasets/cgm/cgmacros/cgmacros_windows.npz"
CKPT = Path(__file__).with_name("gru.pt")


class GRU(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(2, hidden, batch_first=True)  # level, change
        self.head = nn.Linear(hidden, 81)  # change -40..40

    def forward(self, z):  # (B, 12) z-scored
        dz = torch.diff(z, dim=1, prepend=z[:, :1])  # 5-min changes
        h, _ = self.gru(torch.stack([z, dz], -1))
        return self.head(h[:, -1])  # logits


def _xy(X, y_next, mean, sd):
    z = torch.tensor((X - mean) / sd, dtype=torch.float32)
    return z, torch.tensor(np.round(y_next - X[:, -1]), dtype=torch.long).clamp(-40, 40) + 40  # change class


def fit_gru(X_train, y_next_train, train_mean, train_sd, seed=0, epochs=30, X_val=None, y_val=None):
    """With X_val/y_val: keeps the epoch with the lowest val loss, stops after 5 without improving."""
    torch.manual_seed(seed)
    X, y = _xy(X_train, y_next_train, train_mean, train_sd)
    if X_val is not None:
        Xv, yv = _xy(X_val, y_val, train_mean, train_sd)
    model = GRU()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(512):
            loss = nn.functional.cross_entropy(model(X[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if X_val is None:
            continue
        with torch.no_grad():
            v = nn.functional.cross_entropy(model(Xv), yv).item()
        if v < best:
            best, state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad == 5:
                break
    if state:
        model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def generate_gru_paths(model, histories, train_mean, train_sd, n_paths, seed=0):
    torch.manual_seed(seed)
    train_mean, train_sd = float(train_mean), float(train_sd)  # npz arrays ok
    x = torch.tensor(histories, dtype=torch.float32).repeat_interleave(n_paths, 0)
    for _ in range(12):
        logits = model((x[:, -12:] - train_mean) / train_sd)
        step = torch.multinomial(logits.softmax(-1), 1)[:, 0] - 40  # sampled change
        x = torch.cat([x, (x[:, -1] + step).clamp(40, 400)[:, None]], 1)  # clamp, feed back
    return x[:, 12:].reshape(-1, n_paths, 12).numpy()  # (n, n_paths, 12)


def load_gru(path=CKPT):
    model = GRU()
    model.load_state_dict(torch.load(path))
    return model.eval()


if __name__ == "__main__":
    d = np.load(NPZ)
    m, s = float(d["train_mean"]), float(d["train_sd"])
    V = sliding_window_view(np.concatenate([d["X_validation"], d["y_validation"]], 1), 13, axis=1).reshape(-1, 13)  # every val step
    model = fit_gru(d["X_train"], d["y_train"][:, 0], m, s, epochs=100, X_val=V[:, :12], y_val=V[:, 12])
    torch.save(model.state_dict(), CKPT)
    paths = generate_gru_paths(load_gru(), d["X_validation"], m, s, n_paths=30)
    assert paths.shape == (len(d["X_validation"]), 30, 12) and paths.min() >= 40 and paths.max() <= 400
    print(f"saved {CKPT}")

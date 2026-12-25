"""Meal-conditioned probabilistic GRU for the hour after a meal. All glucose in mg/dL.

Starts from the trained unconditional GRU (gru.pt) and adds a conditioning head. The head
sees the GRU's hidden state plus
    - minutes since the meal (which of the 12 post-meal steps is being predicted), and
    - meal features: net carbs, fiber, protein and fat (log grams), meal type, time of day.
It adds offsets to the GRU's 81 change logits (-40..+40 mg/dL). Its last layer starts at zero,
so before fine-tuning MealGRU samples exactly like the unconditional GRU.

Two variants are fine-tuned on the training people's meal windows from `Data Pipelines/meal.py`
(1h in / 1h out around each logged meal), keeping the epoch with the lowest validation loss:
    "meal"    timing + meal features (the meal-conditioned GRU)
    "timing"  timing only, meal features zeroed (ablation: is it the macros, or just knowing
              a meal happened at t=0?)

Run to fine-tune both and save meal_gru.pt:
    python MealGRU.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from GRU import GRU, load_gru

sys.path.insert(0, str(Path(__file__).with_name("Data Pipelines")))
import meal  # noqa: E402  (meal windows and macros)

CKPT = Path(__file__).with_name("meal_gru.pt")
MACROS = ("net_carbs", "net_fiber", "net_protein", "net_fat")
MEAL_TYPES = ("breakfast", "lunch", "dinner", "snack")
N_FEAT = len(MACROS) + 2 + len(MEAL_TYPES)  # macros, time of day (sin, cos), meal type
STEPS = 12  # post-meal readings, 5 to 60 min


def meal_features(meta, use_meal=True):
    """(N, N_FEAT) float32 meal features from meal.py's meta rows. Zeros when use_meal=False."""
    macros = np.log1p(meta[list(MACROS)].to_numpy(float)) / np.log1p(100.0)  # 100 g -> 1
    hour = (meta["ts"].dt.hour + meta["ts"].dt.minute / 60).to_numpy(float)
    tod = np.c_[np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
    kind = (meta["meal_type"].to_numpy()[:, None] == np.array(MEAL_TYPES)).astype(float)
    f = np.c_[macros, tod, kind].astype("float32")
    return f if use_meal else np.zeros_like(f)


class MealGRU(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.base = GRU(hidden)
        self.cond = nn.Sequential(
            nn.Linear(hidden + N_FEAT + STEPS, 64), nn.ReLU(), nn.Linear(64, 81)
        )
        nn.init.zeros_(self.cond[-1].weight)  # start as the unconditional GRU
        nn.init.zeros_(self.cond[-1].bias)

    def forward(self, z, feats, step):  # z (B, 12) z-scored, feats (B, N_FEAT), step (B,)
        dz = torch.diff(z, dim=1, prepend=z[:, :1])
        h, _ = self.base.gru(torch.stack([z, dz], -1))
        h = h[:, -1]
        when = nn.functional.one_hot(step, STEPS).float()  # minutes since meal
        return self.base.head(h) + self.cond(torch.cat([h, feats, when], -1))


def _steps(X, feats, mean, sd):
    """Teacher-forced training pairs: every post-meal step of every (N, 24) meal window."""
    k = np.repeat(np.arange(STEPS)[None], len(X), 0).ravel()
    i = np.repeat(np.arange(len(X)), STEPS)
    hist = X[i[:, None], k[:, None] + np.arange(12)]  # history ends at reading 11 + k
    nxt = X[i, 12 + k]
    z = torch.tensor((hist - mean) / sd, dtype=torch.float32)
    y = torch.tensor(np.round(nxt - hist[:, -1]), dtype=torch.long).clamp(-40, 40) + 40
    return z, torch.tensor(feats[i]), torch.tensor(k), y


def fit_meal_gru(train, val, mean, sd, use_meal=True, seed=0, epochs=200, lr=3e-4, patience=10):
    """Fine-tune from gru.pt on (X, meta) meal windows; keep the best validation epoch."""
    torch.manual_seed(seed)
    tr = _steps(train[0], meal_features(train[1], use_meal), mean, sd)
    va = _steps(val[0], meal_features(val[1], use_meal), mean, sd)
    model = MealGRU()
    model.base.load_state_dict(load_gru().state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def loss(batch, idx=slice(None)):
        z, f, k, y = (t[idx] for t in batch)
        return nn.functional.cross_entropy(model(z, f, k), y)

    with torch.no_grad():
        best, state, bad = loss(va).item(), None, 0
    start = best
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(tr[0])).split(256):
            opt.zero_grad()
            loss(tr, idx).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss(va).item()
        if v < best:
            best, state, bad = v, {n: t.clone() for n, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad == patience:
                break
    if state:
        model.load_state_dict(state)
    return model.eval(), start, best


@torch.no_grad()
def generate_meal_paths(model, histories, feats, train_mean, train_sd, n_paths, seed=0):
    """Sample n_paths post-meal hours per (12-reading history, meal features). (n, n_paths, 12)."""
    torch.manual_seed(seed)
    m, s = float(train_mean), float(train_sd)
    x = torch.tensor(histories, dtype=torch.float32).repeat_interleave(n_paths, 0)
    f = torch.tensor(feats, dtype=torch.float32).repeat_interleave(n_paths, 0)
    for k in range(STEPS):
        step_idx = torch.full((len(x),), k, dtype=torch.long)
        logits = model((x[:, -12:] - m) / s, f, step_idx)
        step = torch.multinomial(logits.softmax(-1), 1)[:, 0] - 40  # sampled change
        x = torch.cat([x, (x[:, -1] + step).clamp(40, 400)[:, None]], 1)
    return x[:, 12:].reshape(-1, n_paths, STEPS).numpy()


def load_meal_gru(variant="meal", path=CKPT):
    model = MealGRU()
    model.load_state_dict(torch.load(path)[variant])
    return model.eval()


if __name__ == "__main__":
    data = meal.load_data()
    m, s = float(data["mean"]), float(data["sd"])
    states = {}
    for variant, use_meal in (("timing", False), ("meal", True)):
        model, start, best = fit_meal_gru(
            data["train_meals"], data["val_meals"], m, s, use_meal=use_meal
        )
        states[variant] = model.state_dict()
        print(f"{variant:6} val loss {start:.4f} (gru.pt) -> {best:.4f} (fine-tuned)")
    torch.save(states, CKPT)

    X, meta = data["val_meals"]
    paths = generate_meal_paths(
        load_meal_gru(), X[:, :12], meal_features(meta), m, s, n_paths=5
    )
    assert paths.shape == (len(X), 5, STEPS) and paths.min() >= 40 and paths.max() <= 400
    zero = MealGRU()  # untrained head == unconditional GRU
    zero.base.load_state_dict(load_gru().state_dict())
    z = torch.tensor((X[:4, :12] - m) / s, dtype=torch.float32)
    f, k = torch.tensor(meal_features(meta.iloc[:4])), torch.zeros(4, dtype=torch.long)
    assert torch.allclose(zero(z, f, k), load_gru()(z))
    print(f"saved {CKPT}")

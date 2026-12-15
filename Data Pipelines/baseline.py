"""Baseline stratified pipeline: just the basics.

Real 5-min Dexcom readings, cleaned, split 80/5/15 by person and diabetes group (35/3/7 people), cut into
1h in / 1h out windows in mg/dL, plus z-scored copies (train_z, val_z, test_z) from the
train people's mean and SD for the GRU. scale() and unscale() convert between the two.
Run with --save to write the shared cgmacros_windows.npz for both models.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import train_test_split

DATA = Path.home() / "Datasets" / "cgm" / "cgmacros" / "CGMacros"
NPZ = DATA.parent / "cgmacros_windows.npz"  # shared file
WIN = 24  # 12 in, 12 out


def load_person(f):
    d = pd.read_csv(f, usecols=["Timestamp", "Dexcom GL"]).dropna()
    t, g = pd.to_datetime(d["Timestamp"]), d["Dexcom GL"]
    whole = g.eq(g.round())  # real readings
    hour, phase = t.dt.floor("h"), t.dt.minute % 5
    best = (
        whole.groupby([hour, phase]).mean().unstack().idxmax(axis=1)
    )  # reading minute
    keep = whole & phase.eq(hour.map(best))
    s = pd.Series(g[keep].to_numpy(), t[keep].dt.round("5min")).groupby(level=0).mean()
    s = s.clip(40, 400).asfreq("5min")  # 5-min grid
    s[s.diff().abs() > 40] = np.nan  # drop jumps
    return s


def windows(grid, people, step):
    X, who = [], []
    for p in sorted(people):
        v = grid[p].to_numpy()
        for run in np.split(v, np.flatnonzero(np.isnan(v))):  # cut at gaps
            run = run[~np.isnan(run)]
            if len(run) >= WIN:
                X.append(sliding_window_view(run, WIN)[::step])
                who += [p] * len(X[-1])
    return np.concatenate(X), np.array(who)


def scale(X, mean, sd):
    return (X - mean) / sd  # plain z-score


def unscale(Z, mean, sd):
    return Z * sd + mean  # back to mg/dL


def load_data(seed=0):
    grid = {
        int(f.stem[-3:]): load_person(f) for f in sorted(DATA.glob("CGMacros-0*/*.csv"))
    }
    a1c = pd.read_csv(DATA / "bio.csv").set_index("subject")["A1c PDL (Lab)"]
    group = pd.cut(a1c, [0, 5.7, 6.5, 99], right=False, labels=["No", "Pre", "T2"])
    people = np.array(sorted(grid))
    rest, test = train_test_split(
        people, test_size=0.15, stratify=group[people], random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=0.05 / 0.85, stratify=group[rest], random_state=seed  # 5% of all; sklearn rounds up to 3, one per group
    )
    readings = np.concatenate([grid[p].dropna() for p in train])  # train only
    data = {
        "train": windows(grid, train, 1),
        "val": windows(grid, val, 12),  # hourly: no overlapping windows
        "test": windows(grid, test, 12),  # hourly, once
        "mean": readings.mean(),
        "sd": readings.std(),
        "grid": grid,  # 5-min readings per person
        "split": {"train": train, "val": val, "test": test},  # people
    }
    for k in ("train", "val", "test"):
        data[f"{k}_z"] = scale(data[k][0], data["mean"], data["sd"])
    return data


def save_npz(data, path=NPZ):
    out = {"train_mean": data["mean"], "train_sd": data["sd"]}
    for k, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        X, who = data[k]
        for s, W in [("", X), ("_z", data[f"{k}_z"])]:  # mg/dL, z-score
            out[f"X_{name}{s}"] = W[:, :12].astype("float32")  # 12 in
            out[f"y_{name}{s}"] = W[:, 12:].astype("float32")  # 12 out
        out[f"who_{name}"] = who
    np.savez_compressed(path, **out)
    return path


if __name__ == "__main__":
    data = load_data()
    for k in ("train", "val", "test"):
        X, who = data[k]
        assert X.shape[1] == WIN and np.abs(np.diff(X)).max() <= 40  # no gaps crossed
        print(f"{k:5} {len(set(who)):2} people {len(X):6,} windows")
    assert not set(data["train"][1]) & set(data["test"][1])  # no leaks
    print(f"mean {data['mean']:.2f}, sd {data['sd']:.2f} mg/dL")
    if "--save" in sys.argv:
        npz = np.load(save_npz(data))
        assert np.allclose(npz["X_test"], data["test"][0][:, :12])  # saved right
        assert np.allclose(unscale(npz["y_train_z"], npz["train_mean"], npz["train_sd"]), npz["y_train"], atol=1e-3)  # z round-trips
        print(f"saved {NPZ}")

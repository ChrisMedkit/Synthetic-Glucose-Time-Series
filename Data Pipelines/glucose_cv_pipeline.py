"""Glucose CV pipeline: the no images 5 fold cv pipeline.

This is the main glucose-only pipeline, and both models use it: the GRU trains on it, and my
teammate's AR reads the shared cgmacros_windows.npz it writes. It pulls only the real 5-minute
Dexcom readings out of CGMacros (the 1-minute rows in between are filled in), cleans them, and
never fills gaps. People get split 31/7/7 by diabetes group, and the 38 non-test people get
rotated through 5 folds so every keep or drop call is judged on everyone, not just 7 people.
Windows are 1 hour in, 1 hour out: the AR uses them in mg/dL, and the GRU gets them z-scored
with one mean and SD from the training people's readings, then back to mg/dL before scoring.
The 7 test people stay locked until the final run.

Use it:
    from glucose_cv_pipeline import load_data, for_ar, for_gru, K

    for i in range(K):                 # tuning: one fit per fold, pool the val scores
        data = load_data(fold=i)       # 30-31 train / 7-8 val people
        Z, who = data["train"]         # Z: (windows, 24) z-scored readings, who: whose window
        x, y = for_gru(Z)              # GRU: readings in order -> next hour
    final = load_data()                # standard 31/7/7 split: final model, then test once
    mgdl = final["unscale"](Z)         # back to mg/dL

Write the shared file (mg/dL, my teammate's key names: X_train, y_train, X_validation, ...):
    ~/.venvs/aml/bin/python glucose_cv_pipeline.py --save      # -> ~/Datasets/cgm/cgmacros/

Run the checks:  ~/.venvs/aml/bin/python glucose_cv_pipeline.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA = Path.home() / "Datasets" / "cgm" / "cgmacros" / "CGMacros"  # outside onedrive
NPZ_PATH = DATA.parent / "cgmacros_windows.npz"  # shared file
LO, HI, MAX_JUMP = (
    40,
    400,
    40,
)  # sensor limits (mg/dL)
HIST, HORIZON = 12, 12  # 1h in/out
K = 5  # 5 fold cv


def load_person(file):
    """Pull one person's real 5-minute Dexcom readings and clean them."""
    d = pd.read_csv(file, usecols=["Timestamp", "Dexcom GL"]).dropna()
    t, g = pd.to_datetime(d["Timestamp"]), d["Dexcom GL"]
    # real readings only
    whole = g.eq(g.round())  # whole numbers
    hour, phase = t.dt.floor("h"), t.dt.minute % 5
    best = (
        whole.groupby([hour, phase]).mean().unstack().idxmax(axis=1)
    )  # reading minute
    keep = whole & phase.eq(hour.map(best))
    s = pd.Series(g[keep].to_numpy(), index=t[keep].dt.round("5min"))
    s = s.groupby(level=0).mean().clip(LO, HI).asfreq("5min")  # 5-min grid
    s[s.diff().abs() > MAX_JUMP] = np.nan  # drop jumps
    return s  # gaps stay NaN


def split_people(people, group, seed=0):
    """Split people 31/7/7, keeping every diabetes group in each set."""
    rest, test = train_test_split(
        people, test_size=7, stratify=group.loc[people], random_state=seed
    )  # locked test
    train, val = train_test_split(
        rest, test_size=7, stratify=group.loc[rest], random_state=seed
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def dev_folds(split, group, k=K, seed=0):
    """Rotate the 38 non-test people through k folds; test stays the same."""
    dev = np.concatenate([split["train"], split["val"]])  # 38 dev people
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)  # stratified folds
    return [
        {"train": np.sort(dev[a]), "val": np.sort(dev[b]), "test": split["test"]}
        for a, b in skf.split(dev, group.loc[dev])
    ]


def sufficiency(grid):
    """Flag anyone under 70% of expected readings (Battelino 2019)."""
    rows = {}
    for p, s in grid.items():
        days = s.notna().groupby(s.index.date).any().sum()  # days worn
        rows[p] = {"days": int(days), "readings": int(s.notna().sum())}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df["pct"] = (100 * df["readings"] / (288 * df["days"])).round(1)  # 288 per day
    df["ok"] = df["pct"] >= 70  # 70% rule
    return df


def windows(grid, people, step):
    """Cut 24-reading windows from unbroken stretches, never across a gap."""
    X, who = [], []
    for p in people:
        v = grid[p].to_numpy()
        ok = ~np.isnan(v)
        run = np.cumsum(~ok)  # stretch ids
        for r in np.unique(run[ok]):
            x = v[ok & (run == r)]  # one stretch
            if len(x) >= HIST + HORIZON:
                w = sliding_window_view(x, HIST + HORIZON)[::step]  # 24-windows
                X.append(w)
                who.append(np.full(len(w), p))  # whose window
    return np.concatenate(X), np.concatenate(who)


def load_people():
    """Load every person's cleaned grid and their HbA1c group."""
    grid = {
        int(f.stem.split("-")[1]): load_person(f)
        for f in sorted(DATA.glob("CGMacros-0*/CGMacros-0*.csv"))
    }
    a1c = pd.read_csv(DATA / "bio.csv").set_index("subject")["A1c PDL (Lab)"]
    # a1c groups
    group = pd.Series(
        np.select([a1c < 5.7, a1c < 6.5], ["No diabetes", "Prediabetes"], "Type 2"),
        index=a1c.index,
    )
    return grid, group


def make_split(grid, group, seed=0, fold=None, k=K):
    """fold=None gives the standard 31/7/7 split; fold=i gives cv fold i."""
    split = split_people(np.array(sorted(grid)), group, seed)
    return split if fold is None else dev_folds(split, group, k, seed)[fold]


def train_stats(grid, split):
    """One mean and SD (mg/dL) from the training people's readings, each reading once."""
    train = np.concatenate(
        [grid[p].dropna() for p in split["train"]]
    )  # no window overlap
    return float(train.mean()), float(train.std())


def save_npz(path=NPZ_PATH, seed=0):
    """Write the shared cgmacros_windows.npz in mg/dL that both models use."""
    grid, group = load_people()
    split = make_split(grid, group, seed)
    folds = dev_folds(split, group, K, seed)
    fold_of = {p: i for i, f in enumerate(folds) for p in f["val"]}  # cv fold
    people = np.array(sorted(grid))
    out = {}
    for key, part, step in [
        ("train", "train", 1),  # every 5 min
        ("validation", "val", 1),  # early stopping
        ("validation_hourly", "val", HORIZON),  # tuning scores
        ("test", "test", HORIZON),  # final test, once
    ]:
        X, who = windows(grid, split[part], step)
        out[f"X_{key}"] = X[:, :HIST].astype("float32")  # 12 in
        out[f"y_{key}"] = X[:, HIST:].astype("float32")  # 12 out
        out[f"who_{key}"] = who
    mu, sd = train_stats(grid, split)
    out.update(
        people=people,
        group=group.loc[people].to_numpy(dtype=str),
        fold=np.array([fold_of.get(p, -1) for p in people]),  # -1 = test
        train_mean=mu,  # for the GRU
        train_sd=sd,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return Path(path)


def load_data(seed=0, fold=None, k=K):
    """Build z-scored windows for one fold (or the final split), ready for the models."""
    grid, group = load_people()
    split = make_split(grid, group, seed, fold, k)

    mu, sd = train_stats(grid, split)  # train-only scaling

    def scaled(people, step):
        X, who = windows(grid, people, step)
        return (X - mu) / sd, who  # z-score

    def unscale(z):
        return np.clip(z * sd + mu, LO, HI)  # back to mg/dL

    return {
        "train": scaled(split["train"], 1),  # every 5 min
        "val": scaled(split["val"], 1),  # early stopping
        "val_hourly": scaled(split["val"], HORIZON),  # tuning scores
        "test_hourly": scaled(split["test"], HORIZON),  # final test, once
        "split": split,
        "group": group,
        "sufficiency": sufficiency(grid),
        "unscale": unscale,
        "glucose_stats": (float(mu), float(sd)),
    }


def for_ar(Z, p):
    """AR input: the last p readings (newest first) and the next reading."""
    return Z[:, HIST - p : HIST][:, ::-1], Z[:, HIST]


def for_gru(Z):
    """GRU input: readings 0-22 in order, and the 12 next-hour targets."""
    Z = Z.astype("float32")
    return Z[:, :-1, None], Z[:, HIST:]


# self-checks
if __name__ == "__main__":
    import argparse
    import tempfile

    import torch

    parser = argparse.ArgumentParser(description="Glucose CV pipeline")
    parser.add_argument(
        "--save",
        nargs="?",
        const=NPZ_PATH,
        metavar="PATH",
        help=f"write the shared cgmacros_windows.npz (default {NPZ_PATH})",
    )
    args = parser.parse_args()

    data = load_data()
    s, Z = data["split"], data["train"][0]
    assert [len(v) for v in s.values()] == [31, 7, 7]  # 31/7/7
    assert len(set(np.concatenate(list(s.values())))) == 45  # nobody in two
    for part, people in [
        ("train", "train"),
        ("val", "val"),
        ("val_hourly", "val"),
        ("test_hourly", "test"),
    ]:
        X, who = data[part]
        mg = data["unscale"](X)
        assert X.shape[1] == 24 and np.isfinite(X).all()  # 24, no NaNs
        assert set(who) <= set(s[people])  # no leaks
        assert np.abs(np.diff(mg)).max() <= MAX_JUMP + 1e-6  # no fake jumps
        print(f"{part:12} {len(set(who)):3} people {len(X):7,} windows")

    # same target
    lags, nxt = for_ar(Z, 11)
    x, y = for_gru(Z)
    assert np.allclose(nxt, y[:, 0], atol=1e-6) and np.allclose(
        lags[:, 0], x[:, HIST - 1, 0], atol=1e-6
    )

    # both models run
    A = np.column_stack([np.ones(len(lags)), lags])
    coef = np.linalg.lstsq(A, nxt, rcond=None)[0]
    assert (nxt - A @ coef).std() < (nxt - lags[:, 0]).std()  # beats last reading
    out, _ = torch.nn.GRU(1, 32, batch_first=True)(torch.from_numpy(x[:256]))
    assert out[:, HIST - 1 :].shape[:2] == y[:256].shape

    # data sufficiency
    suff = data["sufficiency"]
    print(f"Data sufficiency: {suff['ok'].sum()}/{len(suff)} people at >= 70%.")
    print(suff[~suff["ok"]].to_string())

    # fold checks
    folds = dev_folds(s, data["group"])
    dev = np.concatenate([s["train"], s["val"]])
    assert np.array_equal(
        np.sort(np.concatenate([f["val"] for f in folds])), np.sort(dev)
    )  # everyone validated once
    for f in folds:
        assert not set(f["train"]) & set(f["val"]) and np.array_equal(
            f["test"], s["test"]
        )  # test untouched
        assert data["group"].loc[f["val"]].nunique() == 3  # all 3 groups
    fold = load_data(fold=0)
    assert np.array_equal(fold["split"]["val"], folds[0]["val"])
    assert set(fold["val"][1]) <= set(folds[0]["val"]) and set(fold["train"][1]) <= set(
        folds[0]["train"]
    )
    print(
        f"{len(folds)} folds: train {[len(f['train']) for f in folds]}, val {[len(f['val']) for f in folds]}"
    )

    # z-score round trip
    mu, sd = data["glucose_stats"]
    Zt, _ = data["test_hourly"]
    assert abs(Zt.mean()) < 1 and 0.5 < Zt.std() < 2  # roughly standard
    raw_test, _ = windows(load_people()[0], s["test"], HORIZON)
    assert np.allclose(data["unscale"](Zt), raw_test)  # back to mg/dL

    # shared npz
    with tempfile.TemporaryDirectory() as tmp:
        npz = np.load(save_npz(Path(tmp) / "cgmacros_windows.npz"))
        assert np.allclose(npz["X_test"], raw_test[:, :HIST])  # mg/dL, same windows
        assert np.allclose(npz["y_test"], raw_test[:, HIST:])
        assert np.isclose(npz["train_mean"], mu) and np.isclose(npz["train_sd"], sd)
        assert (npz["fold"] == -1).sum() == 7  # 7 test people
        assert set(npz["who_validation"]) == set(s["val"])  # same people
        print("npz keys:", ", ".join(k for k in npz.files if k.startswith("X_")))
    if args.save:
        print(f"Saved {save_npz(args.save)}")
    print("AR and GRU both accept the windows. All checks passed.")

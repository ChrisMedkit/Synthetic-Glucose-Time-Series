from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA = Path.home() / "Datasets" / "cgm" / "cgmacros" / "CGMacros"
LO, HI, MAX_JUMP = (
    40,
    400,
    40,
)  # mg/dL: the sensor's range, and the largest believable 5-minute change
HIST, HORIZON = 12, 12  # 1 hour in, 1 hour out
K = 5  # folds: 30-31 train / 7-8 val, the same shape as the 31/7 split


def load_person(file):
    d = pd.read_csv(file, usecols=["Timestamp", "Dexcom GL"]).dropna()
    t, g = pd.to_datetime(d["Timestamp"]), d["Dexcom GL"]
    whole = g.eq(g.round())
    hour, phase = t.dt.floor("h"), t.dt.minute % 5
    best = whole.groupby([hour, phase]).mean().unstack().idxmax(axis=1)
    keep = whole & phase.eq(hour.map(best))
    s = pd.Series(g[keep].to_numpy(), index=t[keep].dt.round("5min"))
    s = s.groupby(level=0).mean().clip(LO, HI).asfreq("5min")
    s[s.diff().abs() > MAX_JUMP] = np.nan
    return s


def split_people(people, group, seed=0):
    rest, test = train_test_split(
        people, test_size=7, stratify=group.loc[people], random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=7, stratify=group.loc[rest], random_state=seed
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def dev_folds(split, group, k=K, seed=0):
    dev = np.concatenate([split["train"], split["val"]])
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    return [
        {"train": np.sort(dev[a]), "val": np.sort(dev[b]), "test": split["test"]}
        for a, b in skf.split(dev, group.loc[dev])
    ]


def sufficiency(grid):
    rows = {}
    for p, s in grid.items():
        days = s.notna().groupby(s.index.date).any().sum()
        rows[p] = {"days": int(days), "readings": int(s.notna().sum())}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df["pct"] = (100 * df["readings"] / (288 * df["days"])).round(1)
    df["ok"] = df["pct"] >= 70
    return df


def windows(grid, people, step):
    X, who = [], []
    for p in people:
        v = grid[p].to_numpy()
        ok = ~np.isnan(v)
        run = np.cumsum(~ok)
        for r in np.unique(run[ok]):
            x = v[ok & (run == r)]
            if len(x) >= HIST + HORIZON:
                w = sliding_window_view(x, HIST + HORIZON)[::step]
                X.append(w)
                who.append(np.full(len(w), p))
    return np.concatenate(X), np.concatenate(who)


def load_people():
    grid = {
        int(f.stem.split("-")[1]): load_person(f)
        for f in sorted(DATA.glob("CGMacros-0*/CGMacros-0*.csv"))
    }
    a1c = pd.read_csv(DATA / "bio.csv").set_index("subject")["A1c PDL (Lab)"]
    group = pd.Series(
        np.select([a1c < 5.7, a1c < 6.5], ["No diabetes", "Prediabetes"], "Type 2"),
        index=a1c.index,
    )
    return grid, group


def make_split(grid, group, seed=0, fold=None, k=K):
    split = split_people(np.array(sorted(grid)), group, seed)
    return split if fold is None else dev_folds(split, group, k, seed)[fold]


def load_data(seed=0, fold=None, k=K):
    grid, group = load_people()
    split = make_split(grid, group, seed, fold, k)

    log_train = np.log(np.concatenate([grid[p].dropna() for p in split["train"]]))
    mu, sd = log_train.mean(), log_train.std()

    def scaled(people, step):
        X, who = windows(grid, people, step)
        return (np.log(X) - mu) / sd, who

    def unscale(z):
        with np.errstate(over="ignore"):
            return np.clip(np.exp(z * sd + mu), LO, HI)

    return {
        "train": scaled(split["train"], 1),
        "val": scaled(split["val"], 1),
        "val_hourly": scaled(split["val"], HORIZON),
        "test_hourly": scaled(split["test"], HORIZON),
        "split": split,
        "group": group,
        "sufficiency": sufficiency(grid),
        "unscale": unscale,
        "glucose_stats": (float(mu), float(sd)),
    }


def for_ar(Z, p):
    return Z[:, HIST - p : HIST][:, ::-1], Z[:, HIST]


def for_gru(Z):
    Z = Z.astype("float32")
    return Z[:, :-1, None], Z[:, HIST:]


if __name__ == "__main__":
    import torch

    data = load_data()
    s, Z = data["split"], data["train"][0]
    assert [len(v) for v in s.values()] == [31, 7, 7]
    assert len(set(np.concatenate(list(s.values())))) == 45
    for part, people in [
        ("train", "train"),
        ("val", "val"),
        ("val_hourly", "val"),
        ("test_hourly", "test"),
    ]:
        X, who = data[part]
        mg = data["unscale"](X)
        assert X.shape[1] == 24 and np.isfinite(X).all()
        assert set(who) <= set(s[people])
        assert (
            np.abs(np.diff(mg)).max() <= MAX_JUMP + 1e-6
        )  # no gap or error became a change
        print(f"{part:12} {len(set(who)):3} people {len(X):7,} windows")

    lags, nxt = for_ar(Z, 11)
    x, y = for_gru(Z)
    assert np.allclose(nxt, y[:, 0], atol=1e-6) and np.allclose(
        lags[:, 0], x[:, HIST - 1, 0], atol=1e-6
    )

    A = np.column_stack([np.ones(len(lags)), lags])
    coef = np.linalg.lstsq(A, nxt, rcond=None)[0]
    assert (nxt - A @ coef).std() < (nxt - lags[:, 0]).std()
    out, _ = torch.nn.GRU(1, 32, batch_first=True)(torch.from_numpy(x[:256]))
    assert out[:, HIST - 1 :].shape[:2] == y[:256].shape
    suff = data["sufficiency"]
    print(f"Data sufficiency: {suff['ok'].sum()}/{len(suff)} people at >= 70%.")
    print(suff[~suff["ok"]].to_string())

    folds = dev_folds(s, data["group"])
    dev = np.concatenate([s["train"], s["val"]])
    assert np.array_equal(
        np.sort(np.concatenate([f["val"] for f in folds])), np.sort(dev)
    )
    for f in folds:
        assert not set(f["train"]) & set(f["val"]) and np.array_equal(
            f["test"], s["test"]
        )
        assert data["group"].loc[f["val"]].nunique() == 3
    fold = load_data(fold=0)
    assert np.array_equal(fold["split"]["val"], folds[0]["val"])
    assert set(fold["val"][1]) <= set(folds[0]["val"]) and set(fold["train"][1]) <= set(
        folds[0]["train"]
    )
    print(
        f"{len(folds)} folds: train {[len(f['train']) for f in folds]}, val {[len(f['val']) for f in folds]}"
    )
    print("AR and GRU both accept the windows. All checks passed.")

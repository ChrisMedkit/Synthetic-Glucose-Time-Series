"""Glucose-only pipeline with 5-fold person-level cross-validation (no meal images).

Raw CGMacros Dexcom files in, the same scaled 24-reading windows out for the AR and GRU models.
Same cleaning as Phase 3 `data_pipeline.py`. Keep/reject decisions use 5 stratified person folds
over the 38 train+val people. The 7 test people are the same in every fold and are scored once, at the end.

    from glucose_cv_pipeline import load_data, for_ar, for_gru, K

    for i in range(K):                 # tuning: one fit per fold, pool the val scores
        data = load_data(fold=i)       # 30-31 train / 7-8 val people, scaler fit on this fold's train
        Z, who = data["train"]         # Z: (windows, 24) scaled readings; who: whose window it is
        lags, nxt = for_ar(Z, p=11)    # AR:  the last 11 readings -> the next one
        x, y = for_gru(Z)              # GRU: the readings in order -> the next hour
    final = load_data()                # the standard 31/7/7 split: final model, then test once
    mgdl = final["unscale"](Z)         # back to mg/dL

Run it to check it:  ~/.venvs/aml/bin/python glucose_cv_pipeline.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA = (
    Path.home() / "Datasets" / "cgm" / "cgmacros" / "CGMacros"
)  # raw files live outside OneDrive
LO, HI, MAX_JUMP = (
    40,
    400,
    40,
)  # mg/dL: the sensor's range, and the largest believable 5-minute change
HIST, HORIZON = 12, 12  # 1 hour in, 1 hour out
K = 5  # folds: 30-31 train / 7-8 val, the same shape as the 31/7 split


def load_person(file):
    # 1. LOAD. The minutes between Dexcom readings are straight-line fill. Real readings are whole
    # numbers at one minute position (minute % 5), found hour by hour; keep only those.
    d = pd.read_csv(file, usecols=["Timestamp", "Dexcom GL"]).dropna()
    t, g = pd.to_datetime(d["Timestamp"]), d["Dexcom GL"]
    whole = g.eq(g.round())
    hour, phase = t.dt.floor("h"), t.dt.minute % 5
    best = whole.groupby([hour, phase]).mean().unstack().idxmax(axis=1)
    keep = whole & phase.eq(hour.map(best))
    # 2. CLEAN. 5-minute grid, sensor range, no impossible jumps. Gaps stay empty (NaN).
    s = pd.Series(g[keep].to_numpy(), index=t[keep].dt.round("5min"))
    s = s.groupby(level=0).mean().clip(LO, HI).asfreq("5min")
    s[s.diff().abs() > MAX_JUMP] = np.nan
    return s


def split_people(people, group, seed=0):
    # 3. SPLIT by person, so nobody is in two sets, with every diabetes group in each set.
    rest, test = train_test_split(
        people, test_size=7, stratify=group.loc[people], random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=7, stratify=group.loc[rest], random_state=seed
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def dev_folds(split, group, k=K, seed=0):
    # Validation for keep/reject decisions: stratified k-fold over the 38 train+val people.
    # Each fold is a split dict with the same locked test people.
    dev = np.concatenate([split["train"], split["val"]])
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    return [
        {"train": np.sort(dev[a]), "val": np.sort(dev[b]), "test": split["test"]}
        for a, b in skf.split(dev, group.loc[dev])
    ]


def sufficiency(grid):
    # Per-person data sufficiency (Battelino 2019 asks for >= 70% of readings).
    # shortcut: expected readings = 288 per calendar day with any reading, so partial first/last days count as full.
    rows = {}
    for p, s in grid.items():
        days = s.notna().groupby(s.index.date).any().sum()
        rows[p] = {"days": int(days), "readings": int(s.notna().sum())}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df["pct"] = (100 * df["readings"] / (288 * df["days"])).round(1)
    df["ok"] = df["pct"] >= 70
    return df


def windows(grid, people, step):
    # 5. WINDOW. 24 readings in a row from one person, never across a gap.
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
    # The cleaned 5-minute grid for every person, and their HbA1c group.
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
    # fold=None: the standard 31/7/7 split. fold=i: CV fold i of the 38 dev people, same test people.
    split = split_people(np.array(sorted(grid)), group, seed)
    return split if fold is None else dev_folds(split, group, k, seed)[fold]


def load_data(seed=0, fold=None, k=K):
    grid, group = load_people()
    split = make_split(grid, group, seed, fold, k)

    # 4. SCALE with the training people's numbers only.
    log_train = np.log(np.concatenate([grid[p].dropna() for p in split["train"]]))
    mu, sd = log_train.mean(), log_train.std()

    def scaled(people, step):
        X, who = windows(grid, people, step)
        return (np.log(X) - mu) / sd, who

    def unscale(z):
        with np.errstate(
            over="ignore"
        ):  # a wild sample overflows to inf, then clips to HI
            return np.clip(np.exp(z * sd + mu), LO, HI)

    return {
        "train": scaled(split["train"], 1),  # fitting: a new window every 5 minutes
        "val": scaled(split["val"], 1),  # early stopping
        "val_hourly": scaled(
            split["val"], HORIZON
        ),  # tuning: start once an hour, so hours don't overlap
        "test_hourly": scaled(
            split["test"], HORIZON
        ),  # final score: use once, at the end
        "split": split,
        "group": group,
        "sufficiency": sufficiency(grid),
        "unscale": unscale,
        "glucose_stats": (float(mu), float(sd)),
    }


def for_ar(Z, p):
    # Lags (most recent first) and the next reading.
    return Z[:, HIST - p : HIST][:, ::-1], Z[:, HIST]


def for_gru(Z):
    # Readings 0-22 in order, shape (n, 23, 1), and the 12 next-hour targets (the GRU's last 12 outputs).
    Z = Z.astype("float32")
    return Z[:, :-1, None], Z[:, HIST:]


if __name__ == "__main__":
    import torch

    data = load_data()
    s, Z = data["split"], data["train"][0]
    assert [len(v) for v in s.values()] == [31, 7, 7]
    assert len(set(np.concatenate(list(s.values())))) == 45  # nobody in two sets
    for part, people in [
        ("train", "train"),
        ("val", "val"),
        ("val_hourly", "val"),
        ("test_hourly", "test"),
    ]:
        X, who = data[part]
        mg = data["unscale"](X)
        assert X.shape[1] == 24 and np.isfinite(X).all()
        assert set(who) <= set(s[people])  # windows only from that split's people
        assert (
            np.abs(np.diff(mg)).max() <= MAX_JUMP + 1e-6
        )  # no gap or error became a change
        print(f"{part:12} {len(set(who)):3} people {len(X):7,} windows")

    # Same target for both models: the AR's next reading is the GRU's first.
    lags, nxt = for_ar(Z, 11)
    x, y = for_gru(Z)
    assert np.allclose(nxt, y[:, 0], atol=1e-6) and np.allclose(
        lags[:, 0], x[:, HIST - 1, 0], atol=1e-6
    )

    # Both models run on it.
    A = np.column_stack([np.ones(len(lags)), lags])
    coef = np.linalg.lstsq(A, nxt, rcond=None)[0]
    assert (nxt - A @ coef).std() < (
        nxt - lags[:, 0]
    ).std()  # beats repeating the last reading
    out, _ = torch.nn.GRU(1, 32, batch_first=True)(torch.from_numpy(x[:256]))
    assert out[:, HIST - 1 :].shape[:2] == y[:256].shape
    # Data sufficiency: flag anyone under 70% of expected readings.
    suff = data["sufficiency"]
    print(f"Data sufficiency: {suff['ok'].sum()}/{len(suff)} people at >= 70%.")
    print(suff[~suff["ok"]].to_string())

    # CV folds: every dev person validated exactly once, groups in each fold, test untouched.
    folds = dev_folds(s, data["group"])
    dev = np.concatenate([s["train"], s["val"]])
    assert np.array_equal(np.sort(np.concatenate([f["val"] for f in folds])), np.sort(dev))
    for f in folds:
        assert not set(f["train"]) & set(f["val"]) and np.array_equal(f["test"], s["test"])
        assert data["group"].loc[f["val"]].nunique() == 3
    fold = load_data(fold=0)
    assert np.array_equal(fold["split"]["val"], folds[0]["val"])
    assert set(fold["val"][1]) <= set(folds[0]["val"]) and set(fold["train"][1]) <= set(folds[0]["train"])
    print(f"{len(folds)} folds: train {[len(f['train']) for f in folds]}, val {[len(f['val']) for f in folds]}")
    print("AR and GRU both accept the windows. All checks passed.")

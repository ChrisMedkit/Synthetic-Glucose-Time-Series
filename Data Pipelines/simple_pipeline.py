"""Simple pipeline (dataset 1): my teammate's pipeline, the simple one.

This is my teammate's AML_Glucose.ipynb Colab notebook turned into a script, with the same steps
and the same output. It takes the Dexcom readings that land on :00, :05, :10 and so on, splits
the 45 people 36 train / 2 validation / 7 test with seed 42, and turns every clean 24-reading
stretch into 12 readings in and 12 readings out. Values stay in raw mg/dL, with no range or
jump cleaning and no scaling. It's here so we can see how much the simpler setup changes the
GRU and AR results compared to the 5 fold cv pipelines.

Use it:
    from simple_pipeline import load_data
    data = load_data()
    X, y, info = data["train"]["X"], data["train"]["y"], data["train"]["info"]

Run the checks:  ~/.venvs/aml/bin/python simple_pipeline.py [--save OUT_DIR]

Heads up: for 36 of 38 dev people, the real readings aren't on :00/:05, so this grid mostly
reads CGMacros' filled-in minutes. Its test people also differ from the CV pipelines', so
compare each model to its own test people.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

DATA = Path.home() / "Datasets" / "cgm" / "cgmacros" / "CGMacros"  # raw cgmacros files
HISTORY, FUTURE = 12, 12  # 1h in/out
WINDOW = HISTORY + FUTURE  # 24 readings


def preprocess_participant(path, participant_id):
    """Turn one person's CSV into history (X), future (y) and window info."""
    # dexcom only
    df = pd.read_csv(
        path, usecols=["Timestamp", "Dexcom GL"], parse_dates=["Timestamp"]
    )
    dexcom = df.set_index("Timestamp")["Dexcom GL"].sort_index()

    # :00/:05 grid
    grid = pd.date_range(
        start=dexcom.index.min().ceil("5min"),
        end=dexcom.index.max().floor("5min"),
        freq="5min",
    )
    glucose = dexcom.reindex(grid)  # missing = NaN

    v = glucose.to_numpy(dtype=float)
    if len(v) < WINDOW:  # too short
        return (
            np.empty((0, HISTORY), np.float32),
            np.empty((0, FUTURE), np.float32),
            pd.DataFrame(),
        )
    w = sliding_window_view(v, WINDOW)  # every 24-window
    starts = np.flatnonzero(~np.isnan(w).any(axis=1))  # skip any gaps
    w = w[starts]
    info = pd.DataFrame(
        {
            "participant_id": participant_id,
            "history_start": grid[starts],
            "future_start": grid[starts + HISTORY],
        }
    )
    return w[:, :HISTORY].astype(np.float32), w[:, HISTORY:].astype(np.float32), info


def split_participants(ids, seed=42):
    """Shuffle people once and split them 36/2/7."""
    shuffled = np.random.default_rng(seed).permutation(sorted(ids))  # seed 42
    return {
        "train": shuffled[:36],
        "validation": shuffled[36:38],
        "test": shuffled[38:],
    }


def load_data(seed=42):
    """Build the train, validation and test windows for all 45 people."""
    files_by_id = {
        path.stem.rsplit("-", 1)[-1]: path
        for path in sorted(DATA.glob("CGMacros-0*/CGMacros-0*.csv"))
    }
    if len(files_by_id) != 45:  # all 45 people
        raise ValueError(f"Expected 45 participant CSVs, found {len(files_by_id)}.")
    splits = split_participants(files_by_id, seed)  # split by person

    datasets, counts = {}, []
    for split_name, participant_ids in splits.items():
        parts = []
        for pid in participant_ids:
            X, y, info = preprocess_participant(files_by_id[pid], pid)
            if len(X) == 0:
                raise ValueError(f"Participant {pid} has no complete windows.")
            parts.append((X, y, info))
            counts.append((pid, split_name, len(X)))
        # stack per split
        datasets[split_name] = {
            "X": np.concatenate([p[0] for p in parts]),
            "y": np.concatenate([p[1] for p in parts]),
            "info": pd.concat([p[2] for p in parts], ignore_index=True),
        }
    datasets["splits"] = splits
    datasets["summary"] = pd.DataFrame(
        counts, columns=["participant_id", "split", "valid_windows"]
    )
    return datasets


def save(data, output_dir):
    """Write the same .npz and CSV files the notebook saves."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for split_name in ("train", "validation", "test"):
        arrays[f"X_{split_name}"] = data[split_name]["X"]
        arrays[f"y_{split_name}"] = data[split_name]["y"]
        data[split_name]["info"].to_csv(
            output_dir / f"{split_name}_windows.csv", index=False
        )
    np.savez_compressed(output_dir / "cgmacros_windows.npz", **arrays)  # X, y arrays
    data["summary"].to_csv(output_dir / "participant_splits.csv", index=False)


# self-checks
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simple CGMacros pipeline (team member's notebook)"
    )
    parser.add_argument(
        "--save", metavar="OUT_DIR", help="Write cgmacros_windows.npz and CSVs here"
    )
    args = parser.parse_args()

    data = load_data()
    s = data["splits"]
    assert [len(v) for v in s.values()] == [36, 2, 7]  # 36/2/7
    assert len(set(np.concatenate(list(s.values())))) == 45  # nobody in two sets
    for name in ("train", "validation", "test"):
        d = data[name]
        assert d["X"].shape[1] == HISTORY and d["y"].shape[1] == FUTURE  # 12 and 12
        assert np.isfinite(d["X"]).all() and np.isfinite(d["y"]).all()  # no NaNs
        assert set(d["info"]["participant_id"]) <= set(s[name])  # right people

    # matches notebook loop
    path = DATA / "CGMacros-001" / "CGMacros-001.csv"
    X, y, info = preprocess_participant(path, "001")
    df = pd.read_csv(
        path, usecols=["Timestamp", "Dexcom GL"], parse_dates=["Timestamp"]
    )
    dex = df.set_index("Timestamp")["Dexcom GL"].sort_index()
    g = dex.reindex(
        pd.date_range(
            dex.index.min().ceil("5min"), dex.index.max().floor("5min"), freq="5min"
        )
    )
    loop = [g.iloc[i : i + WINDOW] for i in range(len(g) - WINDOW + 1)]
    loop = np.array(
        [w.to_numpy() for w in loop if not w.isna().any()], dtype=np.float32
    )
    assert np.array_equal(loop[:, :HISTORY], X) and np.array_equal(loop[:, HISTORY:], y)

    # window counts
    print(
        data["summary"]
        .groupby("split")
        .agg(
            participants=("participant_id", "nunique"),
            valid_windows=("valid_windows", "sum"),
        )
        .reindex(["train", "validation", "test"])
    )
    if args.save:
        save(data, args.save)
        print(f"Saved files in {args.save}")
    print("All checks passed.")

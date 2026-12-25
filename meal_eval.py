"""Post-meal evaluation: unconditional GRU vs. meal-conditioned GRU. All glucose in mg/dL.

For every meal window of a split (1h before / 1h after, from `Data Pipelines/meal.py`), each
model gets the 12 pre-meal readings and samples n_paths post-meal hours. We score
    - Wasserstein-1 (W1) between observed and simulated 5-minute changes (as in val.py), and
    - W1 between observed and simulated spike metrics (delta peak, time-to-peak, iAUC) and
      the per-meal error of the median simulated delta peak / iAUC (does the model know which
      meals spike?).
Figures go to images/, the printed table to meal_results/<split>_meal_results.txt.

    python MealGRU.py                               # fine-tune, saves meal_gru.pt
    python meal_eval.py --split val                 # model selection
    python meal_eval.py --split test                # once, at the end
"""

from __future__ import annotations

import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

from GRU import generate_gru_paths, load_gru  # noqa: E402
from MealGRU import generate_meal_paths, load_meal_gru, meal, meal_features  # noqa: E402
from meal_metrics import spike_metrics  # noqa: E402
from val import score_paths  # noqa: E402

ROOT = Path(__file__).parent
SPIKE = (("delta_peak", "Delta peak (mg/dL)"), ("time_to_peak", "Time to peak (min)"), ("iauc", "iAUC (mg/dL x min)"))
COLORS = {"Observed": "black", "GRU": "tab:orange", "Meal-timing GRU": "tab:blue", "MealGRU": "tab:green"}


def carb_tiers(train_carbs, carbs):
    """low / medium / high by tertiles of the training meals' net carbs."""
    cuts = np.percentile(train_carbs, [100 / 3, 200 / 3])
    return np.digitize(carbs, cuts), cuts


def plot_trajectories(X, paths_by_model, tiers, cuts, path):
    minutes = np.arange(-55, 61, 5)
    names = ["Low", "Medium", "High"]
    edges = [f"< {cuts[0]:.0f} g", f"{cuts[0]:.0f}-{cuts[1]:.0f} g", f">= {cuts[1]:.0f} g"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, constrained_layout=True)
    for t, ax in enumerate(axes):
        sel = tiers == t
        base = X[sel, 11:12]
        obs = X[sel] - base
        q25, q75 = np.percentile(obs, [25, 75], axis=0)
        ax.fill_between(minutes, q25, q75, color="gray", alpha=0.25, label="Observed IQR")
        ax.plot(minutes, obs.mean(0), color="black", lw=2.5, label="Observed mean")
        for name, paths in paths_by_model.items():
            sim = paths[sel] - base[:, :, None]  # (n, K, 12)
            ax.plot(minutes[12:], sim.mean((0, 1)), color=COLORS[name], lw=2,
                    ls="--" if name == "Meal-timing GRU" else "-", label=f"{name} mean")
            if name == "MealGRU":
                s25, s75 = np.percentile(sim.reshape(-1, 12), [25, 75], axis=0)
                ax.fill_between(minutes[12:], s25, s75, color=COLORS[name], alpha=0.15,
                                label="MealGRU IQR")
        ax.axvline(0, color="gray", ls=":")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set(title=f"{names[t]} net carbs ({edges[t]}, n={sel.sum()})",
               xlabel="Minutes from meal start")
    axes[0].set_ylabel("Glucose change from meal start (mg/dL)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_spike_ecdfs(obs_m, sim_m, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for ax, (key, label) in zip(axes, SPIKE):
        for name, vals in [("Observed", obs_m[key])] + [(n, m[key]) for n, m in sim_m.items()]:
            v = np.sort(np.ravel(vals))
            ax.step(np.r_[v[0], v], np.r_[0, np.arange(1, len(v) + 1) / len(v)], where="post",
                    color=COLORS[name], lw=2.5 if name == "Observed" else 1.5,
                    ls="--" if name == "Meal-timing GRU" else "-", label=name)
        ax.set(xlabel=label, ylabel="Cumulative fraction")
    axes[0].legend()
    fig.suptitle("Observed vs. simulated post-meal spike metrics")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare GRU and MealGRU after meals.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n-paths", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = meal.load_data()
    m, s = float(data["mean"]), float(data["sd"])
    X, meta = data[f"{args.split}_meals"]
    hist, fut, base = X[:, :12], X[:, 12:], X[:, 11]

    gen = {
        "GRU": generate_gru_paths(load_gru(), hist, m, s, args.n_paths, seed=args.seed),
        "Meal-timing GRU": generate_meal_paths(
            load_meal_gru("timing"), hist, meal_features(meta, use_meal=False), m, s,
            args.n_paths, seed=args.seed),
        "MealGRU": generate_meal_paths(
            load_meal_gru("meal"), hist, meal_features(meta), m, s, args.n_paths, seed=args.seed),
    }
    obs_m = spike_metrics(base, fut)
    sim_m = {name: spike_metrics(base, p) for name, p in gen.items()}
    tiers, cuts = carb_tiers(data["train_meals"][1]["net_carbs"], meta["net_carbs"].to_numpy())

    out = io.StringIO()
    with redirect_stdout(out):
        print(f"Split: {args.split}  meals: {len(X):,}  people: {meta['person'].nunique()}  "
              f"paths per meal: {args.n_paths}  seed: {args.seed}\n")
        print(f"{'Model':16} | {'W1 changes':>10} | {'W1 dPeak':>8} | {'W1 TTP':>7} | "
              f"{'W1 iAUC':>8} | {'MAE dPeak':>9} | {'MAE iAUC':>8}")
        for name, sm in sim_m.items():
            w = [wasserstein_distance(obs_m[k], np.ravel(sm[k])) for k, _ in SPIKE]
            mae_dp = np.mean(np.abs(np.median(sm["delta_peak"], 1) - obs_m["delta_peak"]))
            mae_auc = np.mean(np.abs(np.median(sm["iauc"], 1) - obs_m["iauc"]))
            print(f"{name:16} | {score_paths(hist, fut, gen[name]):10.4f} | {w[0]:8.2f} | "
                  f"{w[1]:7.2f} | {w[2]:8.1f} | {mae_dp:9.2f} | {mae_auc:8.1f}")
        print(f"\nMean spike metrics by carb tier (cuts at {cuts[0]:.0f} g / {cuts[1]:.0f} g "
              "net carbs, tertiles of training meals)")
        print(f"{'Tier':6} {'n':>4} | {'Source':16} | {'dPeak':>6} | {'TTP':>5} | {'iAUC':>7} | {'returned':>8}")
        for t, tier in enumerate(["low", "medium", "high"]):
            sel = tiers == t
            for name, sm in [("Observed", obs_m)] + list(sim_m.items()):
                print(f"{tier:6} {sel.sum():4d} | {name:16} | {np.mean(sm['delta_peak'][sel]):6.1f} | "
                      f"{np.mean(sm['time_to_peak'][sel]):5.1f} | {np.mean(sm['iauc'][sel]):7.0f} | "
                      f"{np.mean(sm['returned'][sel]):8.2f}")
    print(out.getvalue())

    res = ROOT / "meal_results"
    res.mkdir(exist_ok=True)
    (res / f"{args.split}_meal_results.txt").write_text(out.getvalue())
    img = ROOT / "images"
    plot_trajectories(X, gen, tiers, cuts, img / f"meal_{args.split}_trajectories_by_carb_tier.png")
    plot_spike_ecdfs(obs_m, sim_m, img / f"meal_{args.split}_spike_metrics.png")
    print(f"saved meal_results/{args.split}_meal_results.txt and images/meal_{args.split}_*.png")


if __name__ == "__main__":
    main()

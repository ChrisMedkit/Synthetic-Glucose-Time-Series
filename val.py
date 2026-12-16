import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

from AR import fit_ar, generate_ar_paths
from GRU import load_gru, generate_gru_paths 

def score_paths(histories, observed_futures, generated_paths):
    if (
        histories.ndim != 2
        or histories.shape[1] != 12
        or len(histories) == 0
        or observed_futures.shape != histories.shape
    ):
        raise ValueError("Histories and observed futures must both be (n_windows, 12).")

    if (
        generated_paths.ndim != 3
        or generated_paths.shape[0] != len(histories)
        or generated_paths.shape[1] == 0
        or generated_paths.shape[2] != 12
    ):
        raise ValueError("Generated paths must be (n_windows, n_paths, 12).")

    if not all(
        np.isfinite(values).all()
        for values in (histories, observed_futures, generated_paths)
    ):
        raise ValueError("Glucose readings must all be finite.")

    observed_changes = []
    generated_changes = []

    for history, real_future, simulated_futures in zip(
        histories, observed_futures, generated_paths
    ):
        #include the change from the last observed reading to minute 5
        last_observed = history[-1]
        observed_changes.extend(np.diff(np.r_[last_observed, real_future]))

        for path in simulated_futures:
            generated_changes.extend(np.diff(np.r_[last_observed, path]))

    return wasserstein_distance(observed_changes, generated_changes)


def validate_models(histories, observed_futures, generators, *, n_paths):

    if n_paths < 1:
        raise ValueError("n_paths must be at least 1")

    expected_shape = (len(histories), n_paths, 12)
    scores = {}

    for name, generate in generators.items():
        paths = np.asarray(generate(histories, n_paths))

        if paths.shape != expected_shape:
            raise ValueError(
                f"{name} returned shape {paths.shape}. Expected {expected_shape}."
            )

        scores[name] = score_paths(histories, observed_futures, paths)

    return scores


def main():
    
    parser = argparse.ArgumentParser(
        description="Compare glucose forecast generators on validation data."
    )
    parser.add_argument("npz_path", type=Path, help="Path to cgmacros_windows.npz")
    parser.add_argument("--n-paths", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.n_paths < 1:
        parser.error("--n-paths must be at least 1.")

    with np.load(args.npz_path) as data:
        X_train = data["X_train"]
        y_next_train=data["y_train"][:, 0]
        X_validation=data["X_validation"]
        y_validation=data["y_validation"]
        train_mean=float(data["train_mean"])
        train_sd=float(data["train_sd"])


    ar_model, train_residuals = fit_ar(X_train, y_next_train)
    gru_model = load_gru()

    def ar_generator(histories, n_paths):
        return generate_ar_paths(
            ar_model,
            histories,
            train_residuals,
            n_paths=n_paths,
            seed=args.seed,
        )

    def gru_generator(histories, n_paths):
        return generate_gru_paths(
            gru_model,
            histories,
            train_mean=train_mean,
            train_sd=train_sd,
            n_paths=n_paths,
            seed=args.seed,
        )
    generators = {"Pooled AR(12)": ar_generator,
                  "Probabilistic GRU": gru_generator,}

    scores = validate_models(
        X_validation,
        y_validation,
        generators,
        n_paths=args.n_paths,
    )

    print(f"Validation histories: {len(X_validation):,}")
    print(f"Paths per history: {args.n_paths}")
    for name, score in scores.items():
        print(f"{name} Wasserstein-1: {score:.4f} mg/dL")

    

    history_idx = 0
    history = X_validation[history_idx]
    observed_future = y_validation[history_idx]

    history_minutes = np.arange(-55, 1, 5)
    future_minutes = np.arange(0, 61, 5)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4), sharex=True, sharey=True,
        constrained_layout=True,
    )

    for ax, (name, generate) in zip(axes, generators.items()):
        paths = generate(X_validation[history_idx : history_idx + 1], 3)[0]

        ax.plot(history_minutes, history, "o-", color="tab:blue",
                label="Observed history")
        ax.plot(future_minutes, np.r_[history[-1], observed_future],
                color="black", linewidth=2, label="Observed future")

        for i, path in enumerate(paths):
            ax.plot(future_minutes, np.r_[history[-1], path], "--",
                    color="tab:orange", alpha=0.7,
                    label="Simulated futures" if i == 0 else None)

        ax.axvline(0, color="gray", linestyle=":")
        ax.set(title=name, xlabel="Minutes from forecast start")

    axes[0].set_ylabel("CGM glucose (mg/dL)")
    axes[0].legend()
    fig.savefig("validation_ar_vs_gru.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
if __name__ == "__main__":
    main()
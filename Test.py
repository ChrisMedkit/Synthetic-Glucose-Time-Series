import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from AR import fit_ar, generate_ar_paths
from GRU import load_gru, generate_gru_paths
from val import score_paths

def five_minute_changes(histories, observed_futures, generated_paths):
    # The first change goes from the last observed reading to minute 5.
    last_observed = histories[:, -1]

    observed_changes = np.diff(
        observed_futures, axis=-1, prepend=last_observed[:, None]
    )

    # Each simulated path starts from its own history's last reading.
    path_starts = np.broadcast_to(
        last_observed[:, None, None],
        (len(histories), generated_paths.shape[1], 1),
    )
    generated_changes = np.diff(
        generated_paths, axis=-1, prepend=path_starts
    )

    return observed_changes, generated_changes


def lag1_correlation(changes):
    # Pair consecutive changes within each trajectory before flattening.
    earlier = changes[..., :-1].ravel()
    later = changes[..., 1:].ravel()
    return np.corrcoef(earlier, later)[0, 1]


def plot_change_ecdf(changes_by_source):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    for name, changes in changes_by_source.items():
        values = np.sort(changes.ravel())
        fractions = np.arange(1, len(values) + 1) / len(values)
        ax.step(
            np.r_[values[0], values],
            np.r_[0, fractions],
            where="post",
            label=name,
        )

    ax.axvline(0, color="gray", linestyle=":", linewidth=1)
    ax.set(
        title="Observed and simulated glucose changes on the test set",
        xlabel="Signed five-minute glucose change (mg/dL)",
        ylabel="Cumulative fraction",
    )
    ax.legend()
    fig.savefig("test_glucose_change_ecdf.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Compare AR and GRU on the test set.")
    parser.add_argument("npz_path", type=Path, help="Path to cgmacros_windows.npz")
    parser.add_argument("--n-paths", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.n_paths < 1:
        parser.error("--n-paths must be at least 1.")

    with np.load(args.npz_path) as data:
        X_train = data["X_train"]
        y_next_train = data["y_train"][:, 0]
        X_test = data["X_test"]
        y_test = data["y_test"]
        train_mean = float(data["train_mean"])
        train_sd = float(data["train_sd"])

    # Fit the AR using the training split and load Chris's trained checkpoint.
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

    generators = {
        "Pooled AR(12)": ar_generator,
        "Probabilistic GRU": gru_generator,
    }

    print(f"Test histories: {len(X_test):,}")
    print(f"Paths per history: {args.n_paths}")

    changes_by_source = {}

    for name, generate in generators.items():
        paths = np.asarray(generate(X_test, args.n_paths))

        expected_shape = (len(X_test), args.n_paths, 12)
        if paths.shape != expected_shape:
            raise ValueError(
                f"{name} returned {paths.shape}; expected {expected_shape}."
            )

        score = score_paths(X_test, y_test, paths)
        print(f"{name} test Wasserstein-1: {score:.4f} mg/dL")

        observed_changes, simulated_changes = five_minute_changes(
            X_test, y_test, paths
        )
        changes_by_source["Observed"] = observed_changes
        changes_by_source[name] = simulated_changes

    print("\nSource                     | Changes >15 mg/dL (absolute) | Lag-1 correlation")
    for name, changes in changes_by_source.items():
        large_change_pct = 100 * np.mean(np.abs(changes) > 15)
        lag1 = lag1_correlation(changes)
        print(f"{name:26} | {large_change_pct:>28.2f}% | {lag1:>17.3f}")

    plot_change_ecdf(changes_by_source)
    print("Saved plot: test_glucose_change_ecdf.png")

    # Show three illustrative paths per model for the first test history.
    history = X_test[0]
    observed_future = y_test[0]
    history_minutes = np.arange(-55, 1, 5)
    future_minutes = np.arange(0, 61, 5)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4), sharex=True, sharey=True,
        constrained_layout=True,
    )

    for ax, (name, generate) in zip(axes, generators.items()):
        example_paths = generate(X_test[:1], 3)[0]

        ax.plot(
            history_minutes, history, "o-",
            color="tab:blue", label="Observed history",
        )
        ax.plot(
            future_minutes, np.r_[history[-1], observed_future],
            color="black", linewidth=2, label="Observed future",
        )

        for i, path in enumerate(example_paths):
            ax.plot(
                future_minutes, np.r_[history[-1], path], "--",
                color="tab:orange", alpha=0.7,
                label="Simulated futures" if i == 0 else None,
            )

        ax.axvline(0, color="gray", linestyle=":")
        ax.set(title=name, xlabel="Minutes from forecast start")

    axes[0].set_ylabel("CGM glucose (mg/dL)")
    axes[0].legend()
    fig.savefig("test_ar_vs_gru.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot: test_ar_vs_gru.png")


if __name__ == "__main__":
    main()
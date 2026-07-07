"""Data exploration for the Drivera driving-behavior dataset.

Loads train/test CSVs, reports class balance, missing values, and per-feature
stats, and saves distribution plots to data/processed/plots/.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAW_DIR = "data/raw"
PLOTS_DIR = "data/processed/plots"

FEATURE_COLS = ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]
CLASSES = ["SLOW", "NORMAL", "AGGRESSIVE"]
CLASS_COLORS = {"SLOW": "tab:green", "NORMAL": "tab:blue", "AGGRESSIVE": "tab:red"}


def load(name):
    return pd.read_csv(f"{RAW_DIR}/{name}")


def report_class_balance(df, name):
    print(f"\n--- {name}: class balance ---")
    counts = df["Class"].value_counts()
    pct = df["Class"].value_counts(normalize=True) * 100
    for cls in CLASSES:
        print(f"  {cls:<12} {counts.get(cls, 0):>6}  ({pct.get(cls, 0):.1f}%)")
    print(f"  {'TOTAL':<12} {len(df):>6}")


def report_missing(df, name):
    print(f"\n--- {name}: missing values ---")
    missing = df.isna().sum()
    if missing.sum() == 0:
        print("  none")
    else:
        print(missing[missing > 0].to_string())


def report_stats(df, name):
    print(f"\n--- {name}: per-feature stats (overall) ---")
    print(df[FEATURE_COLS].describe().T.to_string())

    print(f"\n--- {name}: per-feature mean by class ---")
    print(df.groupby("Class")[FEATURE_COLS].mean().reindex(CLASSES).to_string())

    print(f"\n--- {name}: per-feature std by class ---")
    print(df.groupby("Class")[FEATURE_COLS].std().reindex(CLASSES).to_string())


def plot_distributions(df, name):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, FEATURE_COLS):
        for cls in CLASSES:
            subset = df.loc[df["Class"] == cls, col]
            ax.hist(subset, bins=40, alpha=0.5, label=cls, color=CLASS_COLORS[cls], density=True)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("density")
    axes.flat[0].legend()
    fig.suptitle(f"{name}: Accel/Gyro distributions by class")
    fig.tight_layout()
    out_path = f"{PLOTS_DIR}/{name.lower()}_axis_distributions.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")

    # Resultant magnitude distributions
    acc_mag = (df["AccX"] ** 2 + df["AccY"] ** 2 + df["AccZ"] ** 2) ** 0.5
    gyro_mag = (df["GyroX"] ** 2 + df["GyroY"] ** 2 + df["GyroZ"] ** 2) ** 0.5

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for cls in CLASSES:
        mask = df["Class"] == cls
        axes[0].hist(acc_mag[mask], bins=40, alpha=0.5, label=cls, color=CLASS_COLORS[cls], density=True)
        axes[1].hist(gyro_mag[mask], bins=40, alpha=0.5, label=cls, color=CLASS_COLORS[cls], density=True)
    axes[0].set_title("Resultant acceleration magnitude")
    axes[0].set_xlabel("|Acc| (m/s^2)")
    axes[1].set_title("Resultant gyro magnitude")
    axes[1].set_xlabel("|Gyro| (deg/s)")
    axes[0].legend()
    fig.suptitle(f"{name}: resultant magnitude by class")
    fig.tight_layout()
    out_path = f"{PLOTS_DIR}/{name.lower()}_magnitude_distributions.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


def main():
    import os
    os.makedirs(PLOTS_DIR, exist_ok=True)

    train = load("train_motion_data.csv")
    test = load("test_motion_data.csv")

    for df, name in [(train, "Train"), (test, "Test")]:
        report_class_balance(df, name)
        report_missing(df, name)
        report_stats(df, name)
        plot_distributions(df, name)


if __name__ == "__main__":
    main()

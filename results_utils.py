"""
results_utils.py
Reads the per-run JSON files written by run_experiments.py and produces

    results/Results_per_seed.csv   one row per (dataset, activation, seed)
    results/Results.csv            Mean +/- Std over seeds, one row per (dataset, activation)
    results/plots/loss_curves_<dataset>.png    train/val loss, one panel per activation
    results/plots/convergence_<dataset>.png    all activations overlaid (Q4 convergence plot)

Std is the sample standard deviation (ddof = 1) over the seeds.
"""

import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
DATASET_ORDER = ["mnist", "fashion_mnist", "wine_quality"]
DATASET_LABEL = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "wine_quality": "Wine Quality"}
PRETTY = {"relu": "ReLU", "leaky_relu": "Leaky ReLU", "elu": "ELU", "swish": "Swish", "tanh": "Tanh",
          "swiftgate": "SwiftGate"}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " ").title())


def load_runs(results_dir: str = RESULTS_DIR) -> list:
    files = sorted(glob.glob(os.path.join(results_dir, "runs", "*.json")))
    runs = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            runs.append(json.load(fh))
    return runs


def _sort_keys(df: pd.DataFrame, act_order: list) -> pd.DataFrame:
    acts = list(act_order) + [a for a in df["activation"].unique() if a not in act_order]
    df = df.copy()
    df["_d"] = df["dataset"].map({d: i for i, d in enumerate(DATASET_ORDER)}).fillna(99)
    df["_a"] = df["activation"].map({a: i for i, a in enumerate(acts)}).fillna(99)
    return df.sort_values(["_d", "_a"] + (["seed"] if "seed" in df else [])).drop(columns=["_d", "_a"])


def _pm(mean, std, digits):
    std = 0.0 if (std is None or (isinstance(std, float) and math.isnan(std))) else std
    return f"{mean:.{digits}f} \u00b1 {std:.{digits}f}"


def aggregate(results_dir: str = RESULTS_DIR, act_order: list = ()) -> pd.DataFrame:
    runs = load_runs(results_dir)
    if not runs:
        print("No finished runs found, nothing to aggregate.")
        return pd.DataFrame()

    keep = ["dataset", "activation", "seed", "task", "metric_name", "test_metric", "test_loss",
            "best_val_loss", "best_epoch", "epochs_run", "stopped_early",
            "mean_epoch_time_s", "total_train_time_s"]
    raw = pd.DataFrame([{k: r[k] for k in keep} for r in runs])
    raw = _sort_keys(raw, list(act_order))
    raw.to_csv(os.path.join(results_dir, "Results_per_seed.csv"), index=False, encoding="utf-8-sig")

    rows = []
    for (ds, act), g in raw.groupby(["dataset", "activation"], sort=False):
        is_cls = g["task"].iloc[0] == "classification"
        scale = 100.0 if is_cls else 1.0          # accuracy is reported in percent
        metric = g["test_metric"] * scale
        s = lambda col: g[col].std(ddof=1) if len(g) > 1 else 0.0
        rows.append({
            "Dataset": DATASET_LABEL.get(ds, ds),
            "Activation": pretty(act),
            "Metric": "Test Accuracy (%)" if is_cls else "Test MSE",
            "Test Result (Mean \u00b1 Std)": _pm(metric.mean(), metric.std(ddof=1) if len(g) > 1 else 0.0,
                                               2 if is_cls else 4),
            "Test Loss (Mean \u00b1 Std)": _pm(g["test_loss"].mean(), s("test_loss"), 4),
            "Time per Epoch, s (Mean \u00b1 Std)": _pm(g["mean_epoch_time_s"].mean(), s("mean_epoch_time_s"), 3),
            "Epochs to Convergence (Mean \u00b1 Std)": _pm(g["best_epoch"].mean(), s("best_epoch"), 1),
            "Epochs Run (Mean)": round(g["epochs_run"].mean(), 1),
            "Seeds": len(g),
            "test_metric_mean": metric.mean(), "test_metric_std": metric.std(ddof=1) if len(g) > 1 else 0.0,
            "test_loss_mean": g["test_loss"].mean(), "test_loss_std": s("test_loss"),
            "epoch_time_mean": g["mean_epoch_time_s"].mean(), "epoch_time_std": s("mean_epoch_time_s"),
            "best_epoch_mean": g["best_epoch"].mean(), "best_epoch_std": s("best_epoch"),
            "_dataset_key": ds, "_activation_key": act,
        })
    summary = pd.DataFrame(rows).drop(columns=["_dataset_key", "_activation_key"])
    summary.to_csv(os.path.join(results_dir, "Results.csv"), index=False, encoding="utf-8-sig")
    return summary


def print_summary(summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    cols = ["Dataset", "Activation", "Test Result (Mean \u00b1 Std)", "Time per Epoch, s (Mean \u00b1 Std)",
            "Epochs to Convergence (Mean \u00b1 Std)", "Seeds"]
    print("\n" + summary[cols].to_string(index=False))


# ----------------------------------------------------------------------------- plots
def _pad(curves: list) -> np.ndarray:
    n = max(len(c) for c in curves)
    out = np.full((len(curves), n), np.nan)
    for i, c in enumerate(curves):
        out[i, :len(c)] = c
    return out


def plot_curves(results_dir: str = RESULTS_DIR, act_order: list = ()) -> None:
    runs = load_runs(results_dir)
    if not runs:
        return
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    for ds in [d for d in DATASET_ORDER if any(r["dataset"] == d for r in runs)]:
        ds_runs = [r for r in runs if r["dataset"] == ds]
        acts = [a for a in list(act_order) if any(r["activation"] == a for r in ds_runs)]
        acts += [a for a in sorted({r["activation"] for r in ds_runs}) if a not in acts]
        is_reg = ds_runs[0]["task"] == "regression"
        ylab = "MSE loss" if is_reg else "Cross-entropy loss"

        # 1) one panel per activation, every seed drawn
        cols = 3
        rows = math.ceil(len(acts) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False)
        for ax in axes.flat:
            ax.set_visible(False)
        for ax, act in zip(axes.flat, acts):
            ax.set_visible(True)
            seeds = sorted([r for r in ds_runs if r["activation"] == act], key=lambda r: r["seed"])
            for i, r in enumerate(seeds):
                ep = np.arange(1, len(r["history"]["train_loss"]) + 1)
                ax.plot(ep, r["history"]["train_loss"], color="tab:blue", alpha=0.7, lw=1.3,
                        label="Train" if i == 0 else None)
                ax.plot(ep, r["history"]["val_loss"], color="tab:orange", alpha=0.7, lw=1.3,
                        label="Validation" if i == 0 else None)
            ax.set_title(pretty(act))
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylab + (" (log scale)" if is_reg else ""))
            if is_reg:
                ax.set_yscale("log")   # first-epoch MSE is huge (target is in original units), log scale keeps the rest readable
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle(f"{DATASET_LABEL[ds]}: training and validation loss (one line per seed)")
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, f"loss_curves_{ds}.png"), dpi=200)
        plt.close(fig)

        # 2) all activations overlaid, mean over seeds (Q4 convergence plot)
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = plt.get_cmap("tab10")
        for i, act in enumerate(acts):
            rs = [r for r in ds_runs if r["activation"] == act]
            tr = np.nanmean(_pad([r["history"]["train_loss"] for r in rs]), axis=0)
            va = np.nanmean(_pad([r["history"]["val_loss"] for r in rs]), axis=0)
            ep = np.arange(1, len(tr) + 1)
            ax.plot(ep, tr, ls="--", color=colors(i), lw=1.5)
            ax.plot(ep, va, ls="-", color=colors(i), lw=1.8, label=pretty(act))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylab + (" (log scale)" if is_reg else ""))
        if is_reg:
            ax.set_yscale("log")
        ax.set_title(f"{DATASET_LABEL[ds]}: convergence (solid = validation, dashed = train, mean over seeds)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, f"convergence_{ds}.png"), dpi=200)
        plt.close(fig)

"""
make_plots.py
ANN Assignment #1 - Question 4: the four required visualisations

    plots/Q4_1_activation_shapes.png      all activations on x in [-5, 5]
    plots/Q4_2_derivative_shapes.png      all derivatives on x in [-5, 5]
    plots/Q4_3_convergence_<dataset>.png  copy of the convergence plot of one dataset
                                          (train/val loss, all activations, mean over seeds)
    plots/Q4_4_radar_chart.png            multi-metric radar chart

Needs only numpy, pandas and matplotlib. Run it after run_experiments.py:

    py -3.14 make_plots.py                      # convergence plot for MNIST
    py -3.14 make_plots.py --dataset fashion_mnist

Radar chart details
-------------------
Four axes, each scaled per dataset so that 0 = worst of the activations and
1 = best (min-max scaling). Larger area is better.
    Test performance : test accuracy (higher is better) or test MSE (lower is better)
    Stability        : standard deviation of that metric over the seeds (lower is better)
    Convergence speed: epochs to the best validation loss (fewer is better)
    Compute speed    : forward+backward time of the activation from
                       results/activation_benchmark.csv if that file exists,
                       otherwise the measured training time per epoch (lower is better)
Min-max scaling stretches small differences, so read the radar together with the
Mean +/- Std table, not instead of it.
"""

import argparse
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from results_utils import DATASET_LABEL, RESULTS_DIR, pretty

ORDER = ["relu", "leaky_relu", "elu", "swish", "tanh", "swiftgate"]   # same order as activations.py
COLORS = {name: plt.get_cmap("tab10")(i) for i, name in enumerate(ORDER)}   # same colours as convergence plots


# ----------------------------------------------------------------------------- formulas
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _swiftgate(x):
    return np.maximum(x, 0.0) - np.abs(x) / (2.0 * (1.0 + np.abs(x)))


def _swiftgate_d(x):
    t = 0.5 / (1.0 + np.abs(x)) ** 2
    return np.where(x >= 0, 1.0 - t, t)


FUNCS = {
    "relu":       lambda x: np.maximum(x, 0.0),
    "leaky_relu": lambda x: np.where(x > 0, x, 0.01 * x),
    "elu":        lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0))),
    "swish":      lambda x: x * _sigmoid(x),
    "tanh":       np.tanh,
    "swiftgate":  _swiftgate,
}
DERIVS = {
    "relu":       lambda x: (x > 0).astype(float),
    "leaky_relu": lambda x: np.where(x > 0, 1.0, 0.01),
    "elu":        lambda x: np.where(x > 0, 1.0, np.exp(np.minimum(x, 0.0))),
    "swish":      lambda x: _sigmoid(x) + x * _sigmoid(x) * (1 - _sigmoid(x)),
    "tanh":       lambda x: 1 - np.tanh(x) ** 2,
    "swiftgate":  _swiftgate_d,
}


def _overlay(funcs, title, ylabel, path, ylim=None):
    x = np.linspace(-5, 5, 2001)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name in ORDER:
        lw = 2.8 if name == "swiftgate" else 1.7
        ls = {"relu": "--", "leaky_relu": "-."}.get(name, "-")   # dashes keep overlapping lines visible
        ax.plot(x, funcs[name](x), lw=lw, ls=ls, color=COLORS[name], label=pretty(name))
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(-5, 5)
    ax.set_xlabel("x")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- radar
def _scale(values, higher_is_better):
    v = np.asarray(values, dtype=float)
    rng = v.max() - v.min()
    if rng == 0:
        return np.ones_like(v)
    s = (v - v.min()) / rng
    return s if higher_is_better else 1.0 - s


def radar(results_dir, path):
    df = pd.read_csv(os.path.join(results_dir, "Results.csv"), encoding="utf-8-sig")
    bench_path = os.path.join(results_dir, "activation_benchmark.csv")
    bench = None
    if os.path.exists(bench_path):
        b = pd.read_csv(bench_path)
        bench = {pretty(r.activation): r.forward_backward_ms for r in b.itertuples()}
    print("Radar compute-speed axis uses:",
          "activation_benchmark.csv (forward+backward ms)" if bench else "training time per epoch")

    axes_labels = ["Test\nperformance", "Stability\n(low seed std)", "Convergence\nspeed", "Compute\nspeed"]
    order_pretty = [pretty(a) for a in ORDER]
    datasets = [d for d in DATASET_LABEL.values() if d in set(df["Dataset"])]
    per_ds = {}
    for ds in datasets:
        sub = df[df["Dataset"] == ds].set_index("Activation")
        names = [a for a in order_pretty if a in sub.index]
        is_reg = "MSE" in sub["Metric"].iloc[0]
        speed_raw = ([bench[a] for a in names] if bench and all(a in bench for a in names)
                     else sub.loc[names, "epoch_time_mean"].tolist())
        cols = [
            _scale(sub.loc[names, "test_metric_mean"], higher_is_better=not is_reg),
            _scale(sub.loc[names, "test_metric_std"], higher_is_better=False),
            _scale(sub.loc[names, "best_epoch_mean"], higher_is_better=False),
            _scale(speed_raw, higher_is_better=False),
        ]
        per_ds[ds] = (names, np.vstack(cols).T)          # rows = activations, columns = 4 axes

    # average over the datasets
    all_names = [a for a in order_pretty if all(a in per_ds[d][0] for d in datasets)]
    avg = np.mean([np.vstack([per_ds[d][1][per_ds[d][0].index(a)] for a in all_names]) for d in datasets], axis=0)
    panels = [(ds, per_ds[ds][0], per_ds[ds][1]) for ds in datasets] + [("Average of all datasets", all_names, avg)]

    n = len(axes_labels)
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False).tolist()
    rows = math.ceil(len(panels) / 2)
    fig, axs = plt.subplots(rows, 2, subplot_kw=dict(polar=True), figsize=(12, 5.8 * rows), squeeze=False)
    key = {pretty(k): k for k in ORDER}
    for ax in axs.flat:
        ax.set_visible(False)
    for ax, (title, names, mat) in zip(axs.flat, panels):
        ax.set_visible(True)
        for a, row in zip(names, mat):
            vals = row.tolist() + [row[0]]
            ax.plot(angles + [angles[0]], vals, lw=2.6 if a == "SwiftGate" else 1.6,
                    color=COLORS[key[a]], label=a)
            ax.fill(angles + [angles[0]], vals, color=COLORS[key[a]], alpha=0.04)
        ax.set_xticks(angles)
        ax.set_xticklabels(axes_labels, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.5", "0.75", "1"], fontsize=7)
        ax.set_title(title, pad=18)
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("Multi-metric comparison (0 = worst activation, 1 = best, per axis)", y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=list(DATASET_LABEL))
    ap.add_argument("--results_dir", default=RESULTS_DIR)
    args = ap.parse_args()

    plots = os.path.join(args.results_dir, "plots")
    os.makedirs(plots, exist_ok=True)

    _overlay(FUNCS, "Activation functions on [-5, 5]", "f(x)",
             os.path.join(plots, "Q4_1_activation_shapes.png"), ylim=(-1.5, 5))
    _overlay(DERIVS, "Derivatives on [-5, 5]", "f'(x)",
             os.path.join(plots, "Q4_2_derivative_shapes.png"), ylim=(-0.15, 1.2))

    src = os.path.join(plots, f"convergence_{args.dataset}.png")
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(plots, f"Q4_3_convergence_{args.dataset}.png"))
    else:
        print(f"Convergence plot {src} not found. Run run_experiments.py first.")

    if os.path.exists(os.path.join(args.results_dir, "Results.csv")):
        radar(args.results_dir, os.path.join(plots, "Q4_4_radar_chart.png"))
    else:
        print("Results.csv not found, radar chart skipped.")
    print(f"Plots saved in {plots}")


if __name__ == "__main__":
    main()

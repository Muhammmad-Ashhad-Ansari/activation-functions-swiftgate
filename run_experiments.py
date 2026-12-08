"""
run_experiments.py
ANN Assignment #1 - Question 2 (baseline), reusable for Question 3 and Question 4.

Trains the fixed network  input -> 128 -> 64 -> 32 -> output  with every requested
activation, on every requested dataset, for every requested seed.

Fixed settings from the brief
    Optimizer : Adam, lr = 0.001
    Batch size: 32
    Epochs    : up to 100, Early Stopping with patience = 10
    Loss      : Cross-entropy (MNIST, Fashion-MNIST) / MSE (Wine Quality, regression)

Choices the brief leaves open (kept identical for every activation)
    * Early stopping watches validation loss and restores the best weights.
    * "Epochs to Convergence" = the epoch with the lowest validation loss.
    * Test metrics come from those best weights.
    * Weight initialisation = PyTorch default for nn.Linear.
    * Logged train loss = average of the mini-batch losses during that epoch.
    * Time per epoch = wall-clock time of the training loop only (no evaluation).

Every finished run is saved to results/runs/<dataset>_<activation>_seed<seed>.json.
If you stop the script and start it again, finished runs are skipped.

Examples
    py -3.14 run_experiments.py                                   # everything (6 acts x 3 datasets x 3 seeds = 54 runs)
    py -3.14 run_experiments.py --datasets wine_quality --seeds 42 --max_epochs 5     # quick smoke test
    py -3.14 run_experiments.py --aggregate_only                  # only rebuild Results.csv and plots
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from activations import ACTIVATIONS, get_activation
from data_loader import DATASET_NAMES, get_dataset
from results_utils import RESULTS_DIR, aggregate, plot_curves, print_summary

HIDDEN = (128, 64, 32)
LR = 1e-3
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 10
SEEDS = [42, 123, 999]


def build_model(input_dim: int, output_dim: int, act_name: str) -> nn.Sequential:
    layers, prev = [], input_dim
    for h in HIDDEN:
        layers += [nn.Linear(prev, h), get_activation(act_name)]
        prev = h
    layers.append(nn.Linear(prev, output_dim))   # raw logits (classification) or linear output (regression)
    return nn.Sequential(*layers)


@torch.no_grad()
def evaluate(model, X, y, loss_fn, task):
    model.eval()
    n, total, correct = len(X), 0.0, 0
    for i in range(0, n, 4096):
        xb, yb = X[i:i + 4096], y[i:i + 4096]
        out = model(xb)
        total += loss_fn(out, yb).item() * len(xb)
        if task == "classification":
            correct += (out.argmax(dim=1) == yb).sum().item()
    return total / n, (correct / n if task == "classification" else None)


def train_one(bundle, act_name: str, seed: int, max_epochs: int, patience: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = build_model(bundle.input_dim, bundle.output_dim, act_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss() if bundle.task == "classification" else nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)          # controls the batch order
    X, y = bundle.X_train, bundle.y_train
    n = len(X)

    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "epoch_time_s": []}
    best_val, best_epoch, best_state, wait = float("inf"), 0, None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(n, generator=gen)
        running = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb, yb = X[idx], y[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(idx)
        epoch_time = time.perf_counter() - t0

        val_loss, val_acc = evaluate(model, bundle.X_val, bundle.y_val, loss_fn, bundle.task)
        hist["train_loss"].append(running / n)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["epoch_time_s"].append(epoch_time)

        if val_loss < best_val:
            best_val, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, bundle.X_test, bundle.y_test, loss_fn, bundle.task)
    is_cls = bundle.task == "classification"
    epochs_run = len(hist["train_loss"])
    return {
        "dataset": bundle.name, "activation": act_name, "seed": seed, "task": bundle.task,
        "metric_name": "test_accuracy" if is_cls else "test_mse",
        "test_metric": test_acc if is_cls else test_loss,
        "test_loss": test_loss,
        "best_val_loss": best_val, "best_epoch": best_epoch,
        "epochs_run": epochs_run, "stopped_early": epochs_run < max_epochs,
        "mean_epoch_time_s": float(np.mean(hist["epoch_time_s"])),
        "total_train_time_s": float(np.sum(hist["epoch_time_s"])),
        "history": hist,
    }


def run_path(dataset: str, act: str, seed: int) -> str:
    return os.path.join(RESULTS_DIR, "runs", f"{dataset}_{act}_seed{seed}.json")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASET_NAMES, choices=DATASET_NAMES)
    ap.add_argument("--activations", nargs="+", default=list(ACTIVATIONS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--max_epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--force", action="store_true", help="re-run even if a saved result exists")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.join(RESULTS_DIR, "runs"), exist_ok=True)

    if not args.aggregate_only:
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        total = len(args.datasets) * len(args.activations) * len(args.seeds)
        done = 0
        for ds in args.datasets:
            bundle = get_dataset(ds)
            for act in args.activations:
                for seed in args.seeds:
                    done += 1
                    path = run_path(ds, act, seed)
                    if os.path.exists(path) and not args.force:
                        print(f"[{done}/{total}] skip  {ds} | {act} | seed {seed} (already done)")
                        continue
                    t0 = time.perf_counter()
                    res = train_one(bundle, act, seed, args.max_epochs, args.patience)
                    with open(path, "w", encoding="utf-8") as fh:
                        json.dump(res, fh)
                    shown = (f"acc {res['test_metric'] * 100:.2f}%" if res["task"] == "classification"
                             else f"mse {res['test_metric']:.4f}")
                    print(f"[{done}/{total}] {ds} | {act:<10} | seed {seed:<4} | {shown} | "
                          f"best epoch {res['best_epoch']} of {res['epochs_run']} | "
                          f"{res['mean_epoch_time_s']:.2f}s/epoch | run took {time.perf_counter() - t0:.0f}s")

    summary = aggregate(RESULTS_DIR, list(ACTIVATIONS))
    print_summary(summary)
    plot_curves(RESULTS_DIR, list(ACTIVATIONS))
    print(f"\nSaved: {RESULTS_DIR}/Results.csv, Results_per_seed.csv and plots in {RESULTS_DIR}/plots/")


if __name__ == "__main__":
    main()

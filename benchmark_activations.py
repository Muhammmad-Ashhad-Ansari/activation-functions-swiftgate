"""
benchmark_activations.py
ANN Assignment #1 - computational cost of each activation, measured on its own.

Why this exists: the time per epoch in Results.csv includes the whole training loop and
moves a lot between runs (background programs, OneDrive sync, CPU boosting). To judge the
cost of the activation itself, this script times only the activation, on the same tensor,
many times, and keeps the median.

    py -3.14 benchmark_activations.py

The measurement is repeated in ROUNDS interleaved rounds (every activation once per round) and the
final number is the median over rounds, so a slow moment of the CPU hits every activation
equally instead of ruining one of them. Close other programs first for a cleaner measurement.
Output: results/activation_benchmark.csv
(forward_ms = forward pass, forward_backward_ms = forward + backward pass).
"""

import csv
import os
import statistics
import time

import torch

from activations import ACTIVATIONS, get_activation

SHAPE = (4096, 128)     # 524,288 elements, about the size of a few hidden layers over a large batch
WARMUP = 30
REPEATS = 100          # timed calls inside one round
ROUNDS = 7             # interleaved rounds; the final value is the median over rounds
SEED = 0


def median_ms(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main():
    torch.manual_seed(SEED)
    base = torch.randn(*SHAPE)
    acts = {name: get_activation(name) for name in ACTIVATIONS}
    xs = {name: base.clone().requires_grad_(True) for name in ACTIVATIONS}
    fwd_rounds = {name: [] for name in ACTIVATIONS}
    bwd_rounds = {name: [] for name in ACTIVATIONS}

    for _ in range(ROUNDS):
        for name in ACTIVATIONS:          # same order every round, so drift is shared by all
            act, x = acts[name], xs[name]

            def fwd():
                with torch.no_grad():
                    act(base)

            def fwd_bwd():
                x.grad = None
                act(x).sum().backward()

            fwd_rounds[name].append(median_ms(fwd))
            bwd_rounds[name].append(median_ms(fwd_bwd))

    rows = [(n, statistics.median(fwd_rounds[n]), statistics.median(bwd_rounds[n])) for n in ACTIVATIONS]
    spread = {n: (min(bwd_rounds[n]), max(bwd_rounds[n])) for n in ACTIVATIONS}

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "activation_benchmark.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["activation", "forward_ms", "forward_backward_ms"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.4f}", f"{r[2]:.4f}"])

    print(f"tensor shape {SHAPE}, {ROUNDS} rounds x {REPEATS} calls, median over rounds, "
          f"threads = {torch.get_num_threads()}")
    print(f"{'activation':<12}{'forward (ms)':>14}{'fwd+bwd (ms)':>15}   fwd+bwd range over rounds")
    for name, f, fb in rows:
        lo, hi = spread[name]
        print(f"{name:<12}{f:>14.4f}{fb:>15.4f}   {lo:.3f} to {hi:.3f}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

"""
data_loader.py
ANN Assignment #1 - Activation Functions in Feedforward Networks (Milestone 1)

Loads the three datasets required by the brief and returns them in one common
format so the training code in Milestone 2 never has to care which dataset it is
working with.

    MNIST          : 784 features -> 10 classes   (classification)
    Fashion-MNIST  : 784 features -> 10 classes   (classification)
    Wine Quality   : 11 features  -> 1 value      (regression, MSE loss)

Design decisions
----------------
* Wine Quality is treated as REGRESSION (target = the quality score, 0-10 scale).
  The brief allows either, and its results table asks for "Test Accuracy (or MSE)".
  The quality score is ordinal, so squared error respects the fact that predicting
  7 for a true 8 is better than predicting 3.
* The train / validation / test split is fixed (SPLIT_SEED) and is the same for
  every activation function and every model seed. Only weight initialisation and
  batch order change with the model seed, so the 3-seed comparison stays clean.
* All normalisation statistics come from the TRAINING split only (no leakage).
* Labels are returned as class indices. PyTorch's CrossEntropyLoss on raw logits
  is mathematically the same as categorical crossentropy on one-hot targets with
  a softmax output.

Usage
-----
    python data_loader.py                # downloads everything and runs all checks

    from data_loader import get_dataset, make_loaders
    bundle = get_dataset("mnist")
    train_dl, val_dl, test_dl = make_loaders(bundle, batch_size=32, seed=42)

Requirements: torch, torchvision, numpy, pandas, scikit-learn
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

DATA_DIR = "./data"
SPLIT_SEED = 0          # fixed on purpose, see the note in the module docstring
VAL_FRACTION_IMAGE = 0.10   # 6,000 of the 60,000 training images become validation
WINE_URLS = {
    "red": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "white": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
}
DATASET_NAMES = ["mnist", "fashion_mnist", "wine_quality"]


@dataclass
class DataBundle:
    """Everything the training loop needs for one dataset."""
    name: str
    task: str                 # "classification" or "regression"
    input_dim: int
    output_dim: int           # 10 classes, or 1 regression target
    loss_name: str            # "cross_entropy" or "mse"
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    info: dict = field(default_factory=dict)   # normalisation stats, feature names, etc.


# --------------------------------------------------------------------------- #
# MNIST and Fashion-MNIST
# --------------------------------------------------------------------------- #
def _load_image_dataset(cls, name: str) -> DataBundle:
    train_set = cls(root=DATA_DIR, train=True, download=True)
    test_set = cls(root=DATA_DIR, train=False, download=True)

    # uint8 (N, 28, 28) -> float32 (N, 784) in [0, 1]
    X_all = train_set.data.float().div(255.0).reshape(len(train_set), -1)
    y_all = train_set.targets.long()
    X_test = test_set.data.float().div(255.0).reshape(len(test_set), -1)
    y_test = test_set.targets.long()

    # Fixed train / validation split
    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(len(X_all), generator=g)
    n_val = int(len(X_all) * VAL_FRACTION_IMAGE)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]

    # Standardise with ONE mean/std computed over all training pixels
    mean, std = X_train.mean().item(), X_train.std().item()
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return DataBundle(
        name=name, task="classification", input_dim=784, output_dim=10,
        loss_name="cross_entropy",
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        info={"pixel_mean": mean, "pixel_std": std, "classes": list(train_set.classes)},
    )


def load_mnist() -> DataBundle:
    return _load_image_dataset(datasets.MNIST, "mnist")


def load_fashion_mnist() -> DataBundle:
    return _load_image_dataset(datasets.FashionMNIST, "fashion_mnist")


# --------------------------------------------------------------------------- #
# Wine Quality (regression)
# --------------------------------------------------------------------------- #
def _fetch_wine_csv(kind: str) -> str:
    """Download one Wine Quality csv from UCI once and cache it under ./data/wine."""
    folder = os.path.join(DATA_DIR, "wine")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"winequality-{kind}.csv")
    if not os.path.exists(path):
        print(f"Downloading winequality-{kind}.csv ...")
        try:
            urllib.request.urlretrieve(WINE_URLS[kind], path)
        except Exception as err:
            raise RuntimeError(
                f"Could not download the Wine Quality file ({err}).\n"
                f"Download it manually from the UCI repository and save it as:\n  {path}"
            )
    return path


def load_wine_quality(variant: str = "red") -> DataBundle:
    """
    variant = "red"   -> red wine only (1,599 samples, 11 features)   [default]
              "white" -> white wine only (4,898 samples, 11 features)
              "both"  -> red + white merged with an extra is_red flag (6,497 samples, 12 features)
    """
    if variant not in ("red", "white", "both"):
        raise ValueError("variant must be 'red', 'white' or 'both'")

    if variant == "both":
        red = pd.read_csv(_fetch_wine_csv("red"), sep=";")
        white = pd.read_csv(_fetch_wine_csv("white"), sep=";")
        red["is_red"], white["is_red"] = 1, 0
        df = pd.concat([red, white], ignore_index=True)
    else:
        df = pd.read_csv(_fetch_wine_csv(variant), sep=";")

    target_col = "quality"
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float32).reshape(-1, 1)

    # 70 / 15 / 15 split, fixed seed
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=SPLIT_SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=SPLIT_SEED)

    # Standardise features using training statistics only.
    # The target stays in its original units so the reported MSE is easy to read.
    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(a).astype(np.float32)
                              for a in (X_train, X_val, X_test))

    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    return DataBundle(
        name="wine_quality", task="regression",
        input_dim=X_train.shape[1], output_dim=1, loss_name="mse",
        X_train=t(X_train), y_train=t(y_train),
        X_val=t(X_val), y_val=t(y_val),
        X_test=t(X_test), y_test=t(y_test),
        info={"variant": variant, "feature_names": feature_cols,
              "train_target_mean": float(y_train.mean()),
              "train_target_std": float(y_train.std())},
    )


# --------------------------------------------------------------------------- #
# Common entry points
# --------------------------------------------------------------------------- #
def get_dataset(name: str, **kwargs) -> DataBundle:
    """name in {'mnist', 'fashion_mnist', 'wine_quality'}"""
    loaders = {"mnist": load_mnist,
               "fashion_mnist": load_fashion_mnist,
               "wine_quality": load_wine_quality}
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {DATASET_NAMES}")
    return loaders[name](**kwargs)


def make_loaders(bundle: DataBundle, batch_size: int = 32, seed: int = 42):
    """
    Training loader uses the assignment batch size (32) and a seeded shuffle, so a
    given model seed always sees the same batch order. Validation and test loaders
    only run forward passes, so they use a bigger batch purely for speed. This does
    not change any metric.
    """
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(TensorDataset(bundle.X_train, bundle.y_train),
                          batch_size=batch_size, shuffle=True, generator=g)
    val_dl = DataLoader(TensorDataset(bundle.X_val, bundle.y_val),
                        batch_size=1024, shuffle=False)
    test_dl = DataLoader(TensorDataset(bundle.X_test, bundle.y_test),
                         batch_size=1024, shuffle=False)
    return train_dl, val_dl, test_dl


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def verify(bundle: DataBundle) -> None:
    b = bundle
    print(f"\n=== {b.name}  ({b.task}) ===")
    for split in ("train", "val", "test"):
        X, y = getattr(b, f"X_{split}"), getattr(b, f"y_{split}")
        print(f"  {split:<5} X: {tuple(X.shape)} {X.dtype} | y: {tuple(y.shape)} {y.dtype}")
        assert X.shape[1] == b.input_dim, "input dimension mismatch"
        assert len(X) == len(y), "X and y length mismatch"
        assert torch.isfinite(X).all(), "non-finite values in features"
        assert torch.isfinite(y.float()).all(), "non-finite values in targets"
        assert X.dtype == torch.float32

    if b.task == "classification":
        for split in ("train", "val", "test"):
            y = getattr(b, f"y_{split}")
            assert y.dtype == torch.int64 and y.min() >= 0 and y.max() < b.output_dim
        counts = torch.bincount(b.y_train, minlength=b.output_dim).tolist()
        print(f"  class counts (train): {counts}")
        print(f"  train pixel mean/std after scaling: "
              f"{b.X_train.mean():.4f} / {b.X_train.std():.4f}")
        assert abs(b.X_train.mean().item()) < 1e-3
        assert abs(b.X_train.std().item() - 1.0) < 1e-3
        assert all(c > 0 for c in counts), "a class is missing from the training set"
    else:
        mu = b.X_train.mean(0).abs().max().item()
        sd = (b.X_train.std(0, unbiased=False) - 1.0).abs().max().item()
        print(f"  features: {b.info['feature_names']}")
        print(f"  max |feature mean| on train: {mu:.2e} | max |std - 1| on train: {sd:.2e}")
        assert mu < 1e-3 and sd < 1e-3
        mean_pred_mse = ((b.y_test - b.info["train_target_mean"]) ** 2).mean().item()
        print(f"  target range: {b.y_train.min().item():.0f} to {b.y_train.max().item():.0f} "
              f"| train mean {b.info['train_target_mean']:.3f}")
        print(f"  reference: test MSE of always predicting the train mean = {mean_pred_mse:.4f}")

    # one real batch through the loader
    train_dl, _, _ = make_loaders(b, batch_size=32, seed=42)
    xb, yb = next(iter(train_dl))
    print(f"  first training batch: X {tuple(xb.shape)}, y {tuple(yb.shape)}")
    assert xb.shape == (32, b.input_dim)
    print(f"  network will be: {b.input_dim} -> 128 -> 64 -> 32 -> {b.output_dim}")
    print("  checks passed")


def print_environment() -> None:
    import sklearn, torchvision
    print("torch", torch.__version__, "| torchvision", torchvision.__version__,
          "| numpy", np.__version__, "| pandas", pd.__version__,
          "| sklearn", sklearn.__version__)
    print("CUDA available:", torch.cuda.is_available(),
          "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    print_environment()
    for ds_name in DATASET_NAMES:
        verify(get_dataset(ds_name))
    print("\nAll three datasets loaded and verified. Environment is ready for Milestone 2.")

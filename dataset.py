"""
DeepLOB-Attention Dataset & DataLoader Module.

Implements the data pipeline for the DeepLOB-Attention model based on
Zhang et al. (2019). Handles the FI-2010 benchmark dataset with:
  - Z-score normalization (using training-set statistics)
  - Mid-price smoothed labeling (Equation 4 of the paper)
  - Sliding-window "Market Image" construction (T=100, F=40)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_LOB_FEATURES: int = 40          # 10 levels × 4 (ask_p, ask_v, bid_p, bid_v)
WINDOW_SIZE: int = 100            # Number of past timestamps per sample
ASK_PRICE_L1_ROW: int = 0        # Row index for best ask price
BID_PRICE_L1_ROW: int = 2        # Row index for best bid price
LABEL_ROW_OFFSET: int = 144      # First label row in the raw 149-row data
N_TOTAL_ROWS: int = 149          # Total rows in FI-2010 files
DEFAULT_HORIZON: int = 5         # Default prediction horizon k
DEFAULT_ALPHA: float = 0.0001     # Default threshold for labeling
DEFAULT_LABEL_INDEX: int = 4      # FI-2010 label row: 0=k1, 1=k2, 2=k3, 3=k5, 4=k10


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_raw_data(filepath: str | Path) -> np.ndarray:
    """Load a FI-2010 text file and return it as a numpy array.

    On the first call the .txt is parsed with np.loadtxt (slow) and then
    cached as a .npy file next to the original.  Subsequent calls load
    the .npy directly, which is ~100x faster.

    Args:
        filepath: Path to the .txt data file (149 x T).

    Returns:
        Raw data array with shape (149, T).
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    # Try cached .npy first
    npy_path = filepath.with_suffix(".npy")
    if npy_path.exists():
        data = np.load(str(npy_path))
        logger.info("Loaded cached %s  shape=%s", npy_path.name, data.shape)
    else:
        logger.info("Parsing %s (first time -- will cache as .npy) ...", filepath.name)
        data = np.loadtxt(str(filepath))
        np.save(str(npy_path), data)
        logger.info("Saved cache to %s", npy_path.name)

    if data.shape[0] != N_TOTAL_ROWS:
        raise ValueError(
            f"Expected {N_TOTAL_ROWS} rows, got {data.shape[0]} in {filepath.name}"
        )
    return data


def extract_features_and_prices(
    raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the 40 LOB features and compute mid-prices.

    Args:
        raw: Raw FI-2010 array of shape (149, T).

    Returns:
        features: Array of shape (T, 40) — LOB features per timestamp.
        mid_prices: Array of shape (T,) — mid-price per timestamp.
    """
    features = raw[:N_LOB_FEATURES, :].T  # (T, 40)
    ask_p1 = raw[ASK_PRICE_L1_ROW, :]     # best ask
    bid_p1 = raw[BID_PRICE_L1_ROW, :]     # best bid
    mid_prices = (ask_p1 + bid_p1) / 2.0
    return features, mid_prices


# ---------------------------------------------------------------------------
# Labeling (Equation 4 — Zhang et al., 2019)
# ---------------------------------------------------------------------------

def compute_smoothed_labels(
    mid_prices: np.ndarray,
    horizon: int = DEFAULT_HORIZON,
    alpha: float = DEFAULT_ALPHA,
) -> np.ndarray:
    """Compute directional labels using smoothed mid-price returns.

    For each timestamp *t* the label is derived from:
        m_+(t) = (1/k) * Σ_{i=1}^{k} P_{t+i}      (future mean)
        l_t    = (m_+(t) − P_t) / P_t               (pct change)

    Classes:
        0  — Down       (l_t < −α)
        1  — Stationary (−α ≤ l_t ≤ α)
        2  — Up         (l_t > α)

    Timestamps for which the future window extends beyond the series are
    assigned class 1 (Stationary) as a safe default; they are normally
    excluded by the windowing step anyway.

    Args:
        mid_prices: 1-D array of mid-prices, shape (T,).
        horizon: Smoothing horizon *k*.
        alpha: Percentage-change threshold.

    Returns:
        labels: Integer array of shape (T,) with values in {0, 1, 2}.
    """
    T = len(mid_prices)
    labels = np.ones(T, dtype=np.int64)  # default = Stationary

    # Cumulative sum for efficient rolling mean
    cumsum = np.cumsum(mid_prices)

    # Valid range: t in [0, T - horizon - 1]
    valid_end = T - horizon
    if valid_end <= 0:
        logger.warning("Series too short for horizon=%d", horizon)
        return labels

    # m_+(t) = mean of mid_prices[t+1 .. t+k]
    # Using cumsum: sum(t+1..t+k) = cumsum[t+k] - cumsum[t]
    future_mean = (cumsum[horizon:] - cumsum[:valid_end]) / horizon  # length = valid_end

    p_t = mid_prices[:valid_end]
    pct_change = (future_mean - p_t) / p_t

    labels[:valid_end] = np.where(
        pct_change > alpha, 2, np.where(pct_change < -alpha, 0, 1)
    )
    return labels


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def compute_zscore_stats(
    features: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std from a training set.

    Args:
        features: Array of shape (T, 40).

    Returns:
        mean: Shape (40,).
        std:  Shape (40,), with zeros replaced by 1.0 to avoid division errors.
    """
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std == 0] = 1.0  # guard against constant columns
    return mean, std


def apply_zscore(
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Apply Z-score normalization using pre-computed statistics.

    Args:
        features: Array of shape (T, 40).
        mean: Per-feature mean, shape (40,).
        std:  Per-feature std, shape (40,).

    Returns:
        Normalized features, same shape as input.
    """
    return (features - mean) / std


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class LOBDataset(Dataset):
    """FI-2010 Limit Order Book dataset for DeepLOB-Attention.

    Each sample is a *Market Image* of shape ``(1, T, F)`` where
    ``T = WINDOW_SIZE`` (100) and ``F = N_LOB_FEATURES`` (40), paired with
    an integer label ∈ {0, 1, 2}.

    Args:
        features: Normalized feature matrix, shape (N, 40).
        labels: Integer label array, shape (N,).
        window_size: Number of past timestamps per sample.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        window_size: int = WINDOW_SIZE,
    ) -> None:
        super().__init__()
        if features.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Feature length {features.shape[0]} ≠ label length {labels.shape[0]}"
            )
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.window_size = window_size

        # Valid indices: we need `window_size` history for each sample.
        # Index i maps to the window [i, i + window_size).
        self.n_samples = len(self.labels) - self.window_size

        if self.n_samples <= 0:
            raise ValueError(
                f"Not enough data ({len(self.labels)} timestamps) for "
                f"window_size={self.window_size}"
            )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a single (market_image, label) pair.

        Args:
            idx: Sample index in [0, len(self)).

        Returns:
            x: Float tensor of shape (1, window_size, 40) — the "Market Image".
            y: Long tensor scalar — class label.
        """
        # Window covers [idx, idx + window_size)
        # Label corresponds to the *last* timestamp in the window.
        x = self.features[idx : idx + self.window_size, :]   # (100, 40)
        y = self.labels[idx + self.window_size - 1]

        x_tensor = torch.from_numpy(x).unsqueeze(0)  # (1, 100, 40)
        y_tensor = torch.tensor(y, dtype=torch.long)

        return x_tensor, y_tensor


# ---------------------------------------------------------------------------
# High-level builder
# ---------------------------------------------------------------------------

def build_datasets(
    train_file: str | Path,
    test_files: List[str | Path],
    label_index: int = DEFAULT_LABEL_INDEX,
    val_split: float = 0.2,
    window_size: int = WINDOW_SIZE,
) -> Tuple[LOBDataset, LOBDataset, List[LOBDataset], np.ndarray, np.ndarray]:
    """End-to-end construction of train, validation and test LOBDatasets.

    Matches the original DeepLOB pipeline exactly:
    1. Loads raw FI-2010 data.
    2. Splits training data temporally (80/20 by default).
    3. Uses pre-computed labels from the dataset (rows 144-148).
    4. Computes Z-score stats on training split only.
    5. Normalizes all splits with training statistics.
    6. Wraps in LOBDataset objects.

    Args:
        train_file: Path to the training .txt file.
        test_files: List of paths to test .txt files.
        label_index: Index into the 5 FI-2010 label rows
                     (0=k1, 1=k2, 2=k3, 3=k5, 4=k10).
        val_split: Fraction of training data for validation.
        window_size: Sliding-window length.

    Returns:
        train_dataset: LOBDataset for training.
        val_dataset: LOBDataset for validation (from training data).
        test_datasets: List of LOBDatasets for testing.
        mean: Training-set feature mean (40,).
        std: Training-set feature std (40,).
    """
    # --- Load raw training data ---
    raw_train = load_raw_data(train_file)

    # --- Temporal 80/20 split (matches original DeepLOB) ---
    n_timestamps = raw_train.shape[1]
    split_idx = int(np.floor(n_timestamps * (1.0 - val_split)))
    raw_train_split = raw_train[:, :split_idx]
    raw_val_split = raw_train[:, split_idx:]

    # --- Extract features and pre-computed labels ---
    train_feats = raw_train_split[:N_LOB_FEATURES, :].T  # (T_train, 40)
    train_labels = (raw_train_split[LABEL_ROW_OFFSET + label_index, :] - 1).astype(np.int64)

    val_feats = raw_val_split[:N_LOB_FEATURES, :].T  # (T_val, 40)
    val_labels = (raw_val_split[LABEL_ROW_OFFSET + label_index, :] - 1).astype(np.int64)

    logger.info("Train split: %d timestamps, Val split: %d timestamps",
                train_feats.shape[0], val_feats.shape[0])

    # --- Compute Z-score on training split only ---
    mean, std = compute_zscore_stats(train_feats)
    train_feats_norm = apply_zscore(train_feats, mean, std)
    val_feats_norm = apply_zscore(val_feats, mean, std)

    train_dataset = LOBDataset(train_feats_norm, train_labels, window_size)
    val_dataset = LOBDataset(val_feats_norm, val_labels, window_size)

    # --- Test data ---
    test_datasets: List[LOBDataset] = []
    for tf in test_files:
        raw_test = load_raw_data(tf)
        test_feats = raw_test[:N_LOB_FEATURES, :].T
        test_labels = (raw_test[LABEL_ROW_OFFSET + label_index, :] - 1).astype(np.int64)
        test_feats_norm = apply_zscore(test_feats, mean, std)
        test_datasets.append(LOBDataset(test_feats_norm, test_labels, window_size))

    return train_dataset, val_dataset, test_datasets, mean, std


# ---------------------------------------------------------------------------
# Class-weight computation (for handling imbalance)
# ---------------------------------------------------------------------------

def compute_class_weights(
    dataset: LOBDataset,
    n_classes: int = 3,
) -> torch.Tensor:
    """Compute inverse-frequency class weights for a LOBDataset.

    Weights are computed as:  w_c = N_total / (n_classes × N_c)

    Args:
        dataset: A LOBDataset instance.
        n_classes: Number of classes (default 3).

    Returns:
        Tensor of shape (n_classes,) with per-class weights.
    """
    # Gather all labels that are actually used (after windowing)
    all_labels = dataset.labels[dataset.window_size - 1 :]
    counts = np.bincount(all_labels, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0  # avoid division by zero
    total = counts.sum()
    weights = total / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def create_dataloaders(
    train_dataset: LOBDataset,
    test_datasets: List[LOBDataset],
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> Tuple[DataLoader, List[DataLoader]]:
    """Create train and test DataLoaders with standard settings.

    Args:
        train_dataset: Training LOBDataset.
        test_datasets: List of test LOBDatasets.
        batch_size: Mini-batch size.
        num_workers: DataLoader workers.
        pin_memory: Pin memory for GPU transfer.

    Returns:
        train_loader: DataLoader for training (shuffled).
        test_loaders: List of DataLoaders for testing (not shuffled).
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    test_loaders = [
        DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        for ds in test_datasets
    ]

    return train_loader, test_loaders

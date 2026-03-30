"""
Verification script for the DeepLOB-Attention data pipeline.

Runs the full pipeline and prints:
  1. Single batch shape  (expected: [B, 1, 100, 40])
  2. Label distribution   (Down / Stationary / Up)
  3. Class weights for imbalance handling
  4. A heatmap of one "Market Image" sample
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import (
    LOBDataset,
    build_datasets,
    compute_class_weights,
    create_dataloaders,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_FILE = DATA_DIR / "Train_Dst_NoAuction_DecPre_CF_7.txt"
TEST_FILES = [
    DATA_DIR / "Test_Dst_NoAuction_DecPre_CF_7.txt",
    DATA_DIR / "Test_Dst_NoAuction_DecPre_CF_8.txt",
    DATA_DIR / "Test_Dst_NoAuction_DecPre_CF_9.txt",
]
BATCH_SIZE = 64
HORIZON = 5       # prediction horizon k
ALPHA = 0.0001     # labeling threshold α


def label_distribution(dataset: LOBDataset) -> Dict[str, int]:
    """Return counts for each label class in the dataset.

    Args:
        dataset: A LOBDataset instance.

    Returns:
        Dictionary mapping class name to count.
    """
    # Labels that are actually used (after windowing offset)
    used_labels = dataset.labels[dataset.window_size - 1 :]
    counts = np.bincount(used_labels, minlength=3)
    return {
        "Down (0)": int(counts[0]),
        "Stationary (1)": int(counts[1]),
        "Up (2)": int(counts[2]),
    }


def plot_market_image(
    dataset: LOBDataset,
    sample_idx: int = 0,
    save_path: str | Path | None = "market_image.png",
) -> None:
    """Visualize a single Market Image as a heatmap.

    Args:
        dataset: LOBDataset to draw from.
        sample_idx: Index of the sample to plot.
        save_path: If given, saves the figure to this path.
    """
    x, y = dataset[sample_idx]            # x: (1, 100, 40), y: scalar
    img = x.squeeze(0).numpy()            # (100, 40)

    class_names = {0: "Down", 1: "Stationary", 2: "Up"}

    fig, ax = plt.subplots(figsize=(12, 6))
    cax = ax.imshow(img, aspect="auto", cmap="viridis", interpolation="nearest")
    fig.colorbar(cax, ax=ax, label="Z-score normalized value")
    ax.set_title(
        f"Market Image — Sample #{sample_idx}  |  Label: {class_names.get(y.item(), '?')}",
        fontsize=14,
    )
    ax.set_xlabel("Feature index (40 LOB features)")
    ax.set_ylabel("Time step (0 = oldest, 99 = newest)")

    # Feature group separators (every 4 features = 1 price level)
    for i in range(4, 40, 4):
        ax.axvline(x=i - 0.5, color="white", linewidth=0.3, alpha=0.5)

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(str(save_path), dpi=150)
        print(f"  → Heatmap saved to: {save_path}")
    plt.show()


def main() -> None:
    print("=" * 65)
    print("  DeepLOB-Attention — Data Pipeline Verification")
    print("=" * 65)

    # ------------------------------------------------------------------
    # 1. Build datasets
    # ------------------------------------------------------------------
    print("\n[1/4] Building datasets …")
    train_ds, test_ds_list, mean, std = build_datasets(
        train_file=TRAIN_FILE,
        test_files=TEST_FILES,
        horizon=HORIZON,
        alpha=ALPHA,
    )
    print(f"  Train samples : {len(train_ds):,}")
    for i, tds in enumerate(test_ds_list):
        print(f"  Test-{i} samples: {len(tds):,}")

    # ------------------------------------------------------------------
    # 2. Create DataLoaders
    # ------------------------------------------------------------------
    print("\n[2/4] Creating DataLoaders …")
    train_loader, test_loaders = create_dataloaders(
        train_ds, test_ds_list, batch_size=BATCH_SIZE
    )

    # Grab one batch
    x_batch, y_batch = next(iter(train_loader))
    print(f"  Batch x shape : {list(x_batch.shape)}   (expected: [{BATCH_SIZE}, 1, 100, 40])")
    print(f"  Batch y shape : {list(y_batch.shape)}   (expected: [{BATCH_SIZE}])")
    print(f"  x dtype       : {x_batch.dtype}")
    print(f"  y dtype       : {y_batch.dtype}")

    # ------------------------------------------------------------------
    # 3. Label distribution
    # ------------------------------------------------------------------
    print("\n[3/4] Label distribution:")
    print("  --- Training set ---")
    train_dist = label_distribution(train_ds)
    total_train = sum(train_dist.values())
    for cls_name, cnt in train_dist.items():
        pct = 100.0 * cnt / total_train
        print(f"    {cls_name:20s}: {cnt:>8,}  ({pct:5.1f}%)")

    for i, tds in enumerate(test_ds_list):
        print(f"  --- Test set {i} ---")
        dist = label_distribution(tds)
        total = sum(dist.values())
        for cls_name, cnt in dist.items():
            pct = 100.0 * cnt / total
            print(f"    {cls_name:20s}: {cnt:>8,}  ({pct:5.1f}%)")

    # ------------------------------------------------------------------
    # 4. Class weights
    # ------------------------------------------------------------------
    print("\n[4/4] Class weights (for CrossEntropyLoss):")
    weights = compute_class_weights(train_ds)
    print(f"  Down (0)       : {weights[0]:.4f}")
    print(f"  Stationary (1) : {weights[1]:.4f}")
    print(f"  Up (2)         : {weights[2]:.4f}")

    # ------------------------------------------------------------------
    # 5. Heatmap
    # ------------------------------------------------------------------
    print("\nGenerating Market Image heatmap …")
    plot_market_image(train_ds, sample_idx=0, save_path="market_image.png")

    print("\n✓ Verification complete.")


if __name__ == "__main__":
    main()

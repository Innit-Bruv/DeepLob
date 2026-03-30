"""
DeepLOB-Attention -- Training & Evaluation Script.

Implements:
  1. Single-batch overfit sanity check
  2. Full training loop with early stopping
  3. Robust Checkpointing (Model + Optimizer state)
  4. Per-epoch validation with Precision / Recall / F1
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Subset

from dataset import (
    LOBDataset,
    build_datasets,
    compute_class_weights,
    create_dataloaders,
)
from model import DeepLOBAttention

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

LABEL_INDEX: int = 4      # FI-2010 label: 0=k1, 1=k2, 2=k3, 3=k5, 4=k10
BATCH_SIZE: int = 64
LEARNING_RATE: float = 1e-4
NUM_EPOCHS: int = 100
PATIENCE: int = 10
WARMUP_EPOCHS: int = 0
GRAD_CLIP: float = 1.0
CHECKPOINT_PATH: str = "best_deeplob_attention.pth"
METRICS_CSV: str = "training_log.csv"
METRICS_JSON: str = "training_log.json"
CLASS_NAMES: List[str] = ["Down", "Stationary", "Up"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Auto-detect CUDA / CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU   : {torch.cuda.get_device_name(0)}")
    return device


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Train", leave=False, ncols=90)
    for x_batch, y_batch in pbar:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += x_batch.size(0)

        pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.3f}")

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for x_batch, y_batch in tqdm(loader, desc="  Val  ", leave=False, ncols=90):
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)

        total_loss += loss.item() * x_batch.size(0)
        preds = logits.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(y_batch.cpu().tolist())

    n = len(all_labels)
    avg_loss = total_loss / n
    acc = accuracy_score(all_labels, all_preds)

    # Calculate metrics with zero_division=0 to handle cases where a class is never predicted
    prec_per = precision_score(all_labels, all_preds, labels=[0, 1, 2], average=None, zero_division=0)
    rec_per = recall_score(all_labels, all_preds, labels=[0, 1, 2], average=None, zero_division=0)
    f1_per = f1_score(all_labels, all_preds, labels=[0, 1, 2], average=None, zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, labels=[0, 1, 2], average="macro", zero_division=0)

    metrics: Dict[str, float] = {
        "loss": avg_loss,
        "accuracy": acc,
        "f1_macro": f1_macro,
    }
    for i, name in enumerate(CLASS_NAMES):
        metrics[f"precision_{name}"] = float(prec_per[i])
        metrics[f"recall_{name}"] = float(rec_per[i])
        metrics[f"f1_{name}"] = float(f1_per[i])

    return metrics


def print_epoch_summary(
    epoch: int,
    train_loss: float,
    train_acc: float,
    val_metrics: Dict[str, float],
    elapsed: float,
) -> None:
    print(f"\n  Epoch {epoch:>3d}  ({elapsed:.1f}s)")
    print(f"    Train  | Loss: {train_loss:.4f}  Acc: {train_acc:.4f}")
    print(
        f"    Val    | Loss: {val_metrics['loss']:.4f}  "
        f"Acc: {val_metrics['accuracy']:.4f}  "
        f"F1-macro: {val_metrics['f1_macro']:.4f}"
    )
    for name in CLASS_NAMES:
        p = val_metrics[f"precision_{name}"]
        r = val_metrics[f"recall_{name}"]
        f = val_metrics[f"f1_{name}"]
        print(f"      {name:12s}  P={p:.3f}  R={r:.3f}  F1={f:.3f}")


# ---------------------------------------------------------------------------
# Overfit Sanity Check
# ---------------------------------------------------------------------------

def overfit_single_batch(
    model: nn.Module,
    dataset: LOBDataset,
    criterion: nn.Module,
    device: torch.device,
    n_samples: int = 10,
    n_steps: int = 500,
    target_acc: float = 1.0,
) -> bool:
    print("\n" + "=" * 65)
    print("  SANITY CHECK: Overfit single batch")
    print("=" * 65)

    model.train()
    # Disable dropout for sanity check
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
            
    # SGD is often better for brute-force overfitting a tiny batch
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    max_idx = len(dataset)
    # Ensure samples are spaced out to avoid 99% overlap
    spacing = max(1, max_idx // n_samples)
    indices = [i * spacing for i in range(n_samples) if i * spacing < max_idx]
    if len(indices) < n_samples:
        indices = list(range(min(n_samples, max_idx)))

    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=len(indices), shuffle=False)
    x_fixed, y_fixed = next(iter(loader))
    x_fixed = x_fixed.to(device)
    y_fixed = y_fixed.to(device)

    print(f"  Batch size : {len(indices)}")
    print(f"  Labels     : {y_fixed.cpu().tolist()}")

    for step in range(1, n_steps + 1):
        optimizer.zero_grad()
        logits = model(x_fixed)
        loss = criterion(logits, y_fixed)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        acc = (preds == y_fixed).float().mean().item()

        if step % 50 == 0 or step == 1 or acc >= target_acc:
            print(f"    Step {step:>4d}  Loss: {loss.item():.4f}  Acc: {acc:.2f}")

        if acc >= target_acc:
            print("  PASSED -- model can overfit a small batch.")
            return True

    print(f"  FAILED -- could not reach {target_acc:.0%} accuracy in {n_steps} steps.")
    return False


# ---------------------------------------------------------------------------
# Full Training Loop
# ---------------------------------------------------------------------------

def train(skip_sanity: bool = False) -> None:
    print("=" * 65)
    print("  DeepLOB-Attention -- Training")
    print("=" * 65)

    device = get_device()

    # 1. Data
    print("\n[1/5] Loading data ...")
    train_ds, val_ds, test_ds_list, mean, std = build_datasets(
        train_file=TRAIN_FILE,
        test_files=TEST_FILES,
        label_index=LABEL_INDEX,
    )
    print(f"  Train samples : {len(train_ds):,}")
    print(f"  Val samples   : {len(val_ds):,}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    # 2. Model
    print("\n[2/5] Building model ...")
    model = DeepLOBAttention().to(device)
    
    # Compute Class Weights
    class_weights = compute_class_weights(train_ds).to(device)
    print(f"  Class weights: {class_weights.cpu().tolist()}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    # LR scheduler: flat LR (matches original DeepLOB paper)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)

    # 3. Sanity Check
    if not skip_sanity:
        sanity_model = DeepLOBAttention().to(device)
        sanity_criterion = nn.CrossEntropyLoss()
        passed = overfit_single_batch(sanity_model, train_ds, sanity_criterion, device)
        del sanity_model
        if not passed:
            print("\n  Aborting training -- fix the bug first.")
            return
    else:
        print("\n[3/5] Sanity check skipped.")

    # 4. Training
    print("\n" + "=" * 65)
    print("  TRAINING START")
    print(f"  Epochs: {NUM_EPOCHS}  |  Patience: {PATIENCE}  |  LR: {LEARNING_RATE}  |  Warmup: {WARMUP_EPOCHS}")
    print("=" * 65)

    best_val_loss = float("inf")
    patience_counter = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        print_epoch_summary(epoch, train_loss, train_acc, val_metrics, elapsed)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"    LR: {current_lr:.6f}")
        scheduler.step()

        # Log
        row = {"epoch": epoch, "train_loss": round(train_loss, 6), "train_acc": round(train_acc, 6)}
        for k, v in val_metrics.items():
            row[f"val_{k}"] = round(v, 6)
        history.append(row)

        # Early Stopping & Robust Checkpointing
        val_loss = val_metrics["loss"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }
            torch.save(checkpoint, CHECKPOINT_PATH)
            print(f"    >> Saved best model (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"    -- No improvement ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch}.")
                break

    # 5. Final Evaluation
    if history:
        with open(METRICS_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
            
    print("\n" + "=" * 65)
    print("  FINAL EVALUATION (best checkpoint)")
    print("=" * 65)
    
    # Load best model correctly
    checkpoint = torch.load(CHECKPOINT_PATH, weights_only=True)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint) # fallback for old checkpoints

    for i, tds in enumerate(test_ds_list):
        tl = DataLoader(tds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        m = evaluate(model, tl, criterion, device)
        print(f"\n  Test-{i}:")
        print(f"    Loss: {m['loss']:.4f}  Acc: {m['accuracy']:.4f}  F1-macro: {m['f1_macro']:.4f}")
        for name in CLASS_NAMES:
            p = m[f"precision_{name}"]
            r = m[f"recall_{name}"]
            f1 = m[f"f1_{name}"]
            print(f"      {name:12s}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")

    print("\n  Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train DeepLOB-Attention")
    parser.add_argument("--skip-sanity", action="store_true", help="Skip the single-batch overfit sanity check")
    args = parser.parse_args()
    
    train(skip_sanity=args.skip_sanity)
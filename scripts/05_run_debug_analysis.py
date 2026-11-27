#!/usr/bin/env python3
"""
STEP 5: Full debug/explainability analysis for a trained classifier.

Generates:
  - Confusion matrix + ROC curve
  - GradCAM heatmaps (what the CNN focuses on)
  - Misclassification grid (which images were wrong and why)
  - Per-class accuracy breakdown
  - Confidence histogram (calibration)
  - Error case statistics
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rich.console import Console

from src.utils.gpu_utils import get_device, set_seeds
from src.models.cnn_classifier import build_classifier
from src.data.dataset import build_dataloaders
from src.training.debug_analysis import (
    plot_confusion_matrix,
    plot_error_cases,
    plot_gradcam_grid,
    plot_training_history,
    collect_errors,
)

console = Console()


def plot_confidence_histogram(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    out_path: str = "outputs/plots/confidence_hist.png",
):
    """Plot confidence distribution for correct vs incorrect predictions."""
    model.eval()
    correct_confs, wrong_confs = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            probs = torch.sigmoid(model(imgs)).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            labs  = labels.numpy().astype(int)
            for p, l, c in zip(preds, labs, probs):
                if p == l:
                    correct_confs.append(float(c))
                else:
                    wrong_confs.append(float(c))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.hist(correct_confs, bins=40, color="green", alpha=0.7, label=f"Correct (n={len(correct_confs)})")
    ax1.hist(wrong_confs,   bins=40, color="red",   alpha=0.7, label=f"Wrong (n={len(wrong_confs)})")
    ax1.set_xlabel("Predicted Probability (In-Field)")
    ax1.set_ylabel("Count")
    ax1.set_title("Confidence Distribution")
    ax1.legend()
    ax1.grid(True, alpha=0.4)

    # Near-threshold errors (0.4–0.6 = uncertain region)
    thresh_low, thresh_high = 0.4, 0.6
    n_uncertain = sum(thresh_low < c < thresh_high for c in wrong_confs)
    n_confident_wrong = sum(c < thresh_low or c > thresh_high for c in wrong_confs)
    ax2.bar(["Uncertain (0.4–0.6)", "Confident but wrong"],
            [n_uncertain, n_confident_wrong], color=["orange", "red"])
    ax2.set_title("Error breakdown by confidence")
    ax2.set_ylabel("Count")
    ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    console.print(f"[green]Confidence histogram saved: {out_path}[/green]")


def per_vehicle_accuracy(
    model: torch.nn.Module,
    labels_csv: str,
    img_dir: str,
    device: torch.device,
    split_ratio=(0.5, 0.2, 0.3),
):
    """Show accuracy broken down by vehicle type."""
    import pandas as pd
    from src.data.dataset import InFieldDataset, get_val_transforms

    df_all = pd.read_csv(labels_csv)
    rng = np.random.RandomState(42)
    idx = np.arange(len(df_all))
    rng.shuffle(idx)
    tr, va, te = split_ratio
    n = len(idx)
    n_tr = int(tr * n); n_va = int(va * n)
    test_idx = idx[n_tr + n_va:]
    df_test = df_all.iloc[test_idx].reset_index(drop=True)

    transforms = get_val_transforms(256)
    results = []

    for vtype, vdf in df_test.groupby("vehicle_type"):
        correct, total = 0, 0
        for _, row in vdf.iterrows():
            from PIL import Image as PILImage
            img_path = Path(img_dir) / row["filename"]
            if not img_path.exists():
                continue
            img = np.array(PILImage.open(img_path).convert("RGB"))
            tensor = transforms(image=img)["image"].unsqueeze(0).to(device)
            with torch.no_grad():
                prob = torch.sigmoid(model(tensor)).item()
            pred = int(prob > 0.5)
            if pred == int(row["infield"]):
                correct += 1
            total += 1
        if total:
            results.append({"vehicle_type": vtype,
                            "accuracy": correct/total,
                            "n": total})

    df_res = pd.DataFrame(results)
    console.print("\n[bold]Per-vehicle-type accuracy:[/bold]")
    console.print(df_res.to_string(index=False))
    return df_res


def main(args):
    set_seeds(42)
    device = get_device()
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)

    console.print(f"[bold cyan]Loading model from: {args.checkpoint}[/bold cyan]")
    model = build_classifier("cnn", depth=args.depth, use_batchnorm=True, dropout=0.3)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    _, _, test_loader = build_dataloaders(
        labels_csv    = args.labels_csv,
        img_dir       = args.img_dir,
        split_ratio   = (0.5, 0.2, 0.3),
        batch_size    = 32,
        num_workers   = args.num_workers,
        pin_memory    = device.type == "cuda",
    )

    console.print(f"  Test set: {len(test_loader.dataset):,} samples")

    # 1. Confusion matrix + ROC
    plot_confusion_matrix(
        model, test_loader, device, task="binary",
        label_names=["Off-field", "In-field"],
        out_path="outputs/plots/debug_confusion_roc.png",
    )

    # 2. Error cases grid
    plot_error_cases(
        model, test_loader, device, n=16,
        out_path="outputs/plots/debug_error_cases.png",
        label_names=["Off-field", "In-field"],
    )

    # 3. GradCAM
    plot_gradcam_grid(
        model, test_loader, device, n=8,
        out_path="outputs/plots/debug_gradcam.png",
    )

    # 4. Confidence histogram
    plot_confidence_histogram(
        model, test_loader, device,
        out_path="outputs/plots/debug_confidence_hist.png",
    )

    # 5. Error analysis statistics
    df_errors = collect_errors(model, test_loader, device, task="binary")
    df_errors.to_csv("outputs/metrics/error_analysis.csv", index=False)
    console.print(f"\nError cases: {len(df_errors)}")
    console.print(df_errors.head(20).to_string())

    # 6. Per-vehicle accuracy (if vehicle_type in labels CSV)
    df_labels = pd.read_csv(args.labels_csv)
    if "vehicle_type" in df_labels.columns:
        per_vehicle_accuracy(model, args.labels_csv, args.img_dir, device)

    # 7. Training history if checkpoint has it
    if "history" in ckpt:
        plot_training_history(ckpt["history"],
                               out_path="outputs/plots/debug_training_history.png")

    console.print("\n[bold green]Debug analysis complete. Check outputs/plots/[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Debug and explainability analysis")
    parser.add_argument("--checkpoint",  required=True,
                        help="Path to best_model.pth")
    parser.add_argument("--labels_csv",  default="data/images/labels.csv")
    parser.add_argument("--img_dir",     default="data/images")
    parser.add_argument("--depth",       default=4, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    main(parser.parse_args())

#!/usr/bin/env python3
"""Evaluate the saved liver segmentation checkpoint without training.

Place this file beside original_training.py and liver_model_weights.pth.
Install requirements.txt, then run:
    python evaluate_liver.py --image-dir "path/to/img" --mask-dir "path/to/mask"

This wrapper reuses the original implementation's preprocessing, architecture,
split, metric aggregation, threshold selection and LCC post-processing.
Use the exact original, preprocessed dataset (including original filenames).
The original split is by image index, not explicitly by patient.
The reported manuscript metrics must be checked against the generated results.
"""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from original_training import (
    BrainSegNetAux,
    SegDataset,
    evaluate,
    find_best_threshold_by_iou,
    set_seed,
    split_indices,
)

ROOT = Path(__file__).resolve().parent
METRICS = ("dice", "iou", "acc", "precision", "recall", "f1")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", required=True, type=Path,
                        help="Original preprocessed liver image directory")
    parser.add_argument("--mask-dir", required=True, type=Path,
                        help="Original corresponding binary mask directory")
    parser.add_argument("--weights", type=Path,
                        default=ROOT / "liver_model_weights.pth",
                        help="Saved model state_dict, not the full serialized model")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "evaluation_results",
                        help="Directory for local CSV and JSON outputs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    for directory in (args.image_dir, args.mask_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.weights}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )

    set_seed(42)
    dataset = SegDataset(str(args.image_dir), str(args.mask_dir),
                         img_size=224, augment=False)
    if len(dataset.image_paths) != len(dataset.mask_paths):
        raise ValueError("Image and mask counts differ.")
    # Preserve the original independently sorted pairing. Do not rename or
    # reorder the input files; the exported manifest helps verify pairing.
    for path in dataset.image_paths + dataset.mask_paths:
        if not Path(path).is_file():
            raise ValueError(f"Non-file entry in dataset directory: {path}")
    train_idx, val_idx, test_idx = split_indices(len(dataset), seed=42)
    if not train_idx or not val_idx or not test_idx:
        raise ValueError("Dataset too small for the original 60/20/20 split.")

    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=4,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=4,
                             shuffle=False, num_workers=0)

    print("Device:", device)
    print(f"Total samples: {len(dataset)} | Train/Val/Test: "
          f"{len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    print("Loading state dictionary:", args.weights)
    model = BrainSegNetAux(spatial_dropout_p=0.2).to(device)
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    print("Searching validation thresholds (0.30 to 0.70, step 0.01)...")
    best_thr, best_val_iou, best_val_dice = find_best_threshold_by_iou(
        model, val_loader, device, thr_min=0.30, thr_max=0.70, step=0.01
    )
    print(f"Best threshold on VAL (by IoU): {best_thr:.2f} | "
          f"Val IoU {best_val_iou:.4f} | Val Dice {best_val_dice:.4f}")

    val_metrics = evaluate(model, val_loader, device, thr=best_thr, use_lcc=True)
    print("Evaluating the held-out test partition...")
    test_metrics = evaluate(model, test_loader, device, thr=best_thr, use_lcc=True)

    print("\n=== FINAL TEST METRICS (best model + best threshold + LCC) ===")
    print(f"Thr {best_thr:.2f} | Dice {test_metrics['dice']:.4f} | "
          f"IoU {test_metrics['iou']:.4f} | Acc {test_metrics['acc']:.4f} | "
          f"Prec {test_metrics['precision']:.4f} | "
          f"Rec {test_metrics['recall']:.4f} | F1 {test_metrics['f1']:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Export fractions and percentages without substituting manuscript values.
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["partition", "metric", "fraction", "percentage"])
        for partition, metrics in (("validation", val_metrics), ("test", test_metrics)):
            for metric in METRICS:
                value = float(metrics[metric])
                writer.writerow([partition, metric, value, value * 100.0])

    # Contains original filenames: review for sensitive identifiers before sharing.
    with (args.output_dir / "split_manifest.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["partition", "position_in_partition", "original_index",
                         "image_filename", "mask_filename"])
        for partition, indices in (("train", train_idx), ("validation", val_idx),
                                   ("test", test_idx)):
            for pos, idx in enumerate(indices):
                writer.writerow([partition, pos, idx,
                                 Path(dataset.image_paths[idx]).name,
                                 Path(dataset.mask_paths[idx]).name])

    metadata = {
        "checkpoint": args.weights.name,
        "checkpoint_sha256": sha256(args.weights),
        "original_training_sha256": sha256(ROOT / "original_training.py"),
        "architecture": "BrainSegNetAux",
        "image_size": 224,
        "batch_size": 4,
        "seed": 42,
        "spatial_dropout": 0.2,
        "training_epochs_executed": 0,
        "split_method": "original shuffled image indices (not explicitly patient-level)",
        "split_counts": {"train": len(train_idx), "validation": len(val_idx),
                         "test": len(test_idx)},
        "threshold_search": {"min": 0.30, "max": 0.70, "step": 0.01,
                             "selection_metric": "validation IoU"},
        "selected_threshold": float(best_thr),
        "postprocessing": "largest connected component",
        "metric_aggregation": "original unweighted mean of batch-level means",
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "device": str(device),
        "versions": {"python": platform.python_version(),
                     "torch": str(torch.__version__), "numpy": np.__version__,
                     "opencv": cv2.__version__, "cuda": torch.version.cuda},
    }
    with (args.output_dir / "evaluation_summary.json").open(
            "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)

    print("\nResults saved to:", args.output_dir.resolve())
    print("Compare the computed test metrics with the manuscript before claiming reproducibility.")
    print("Check split_manifest.csv for correct image-mask pairing and patient independence.")
    print("No model training was performed.")


if __name__ == "__main__":
    main()

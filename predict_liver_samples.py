#!/usr/bin/env python3
"""Demonstration inference for matched liver image/mask pairs.

Run from the GitHub repository:
    python -m pip install -r requirements.txt
    python predict_liver_samples.py

The script reads image_mask_pairs.zip directly, loads liver_model_weights.pth,
and reuses the architecture and metric functions in original_training.py.
No training or threshold optimization is performed on the sample images.
The default threshold (0.5) is for demonstration only. If the original
validation-selected threshold is known, pass it with --threshold.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
METRICS = ("dice", "iou", "acc", "precision", "recall", "f1")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=ROOT / "image_mask_pairs.zip")
    parser.add_argument("--weights", type=Path, default=ROOT / "liver_model_weights.pth")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "sample_predictions")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def matched_members(archive):
    """Match by exact filename, never by arbitrary directory order."""
    images, masks = {}, {}
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        path = PurePosixPath(entry.filename)
        if path.suffix.lower() not in EXTENSIONS or len(path.parts) < 2:
            continue
        # Supports optional outer directory and image/img/images or mask/masks.
        folder = path.parent.name.lower()
        table = (images if folder in {"image", "images", "img"}
                 else masks if folder in {"mask", "masks"} else None)
        if table is None:
            continue
        if path.name in table:
            raise ValueError(f"Duplicate filename in {folder}: {path.name}")
        table[path.name] = entry
    if not images or set(images) != set(masks):
        raise ValueError(
            f"Image/mask filenames must match exactly. "
            f"Images: {len(images)}, masks: {len(masks)}, "
            f"unmatched images: {sorted(set(images) - set(masks))}, "
            f"unmatched masks: {sorted(set(masks) - set(images))}"
        )
    if len({PurePosixPath(n).stem for n in images}) != len(images):
        raise ValueError("Duplicate filename stems would collide in PNG outputs.")
    return [(name, images[name], masks[name]) for name in sorted(images)]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    import cv2
    import numpy as np
    import torch
    from original_training import (BrainSegNetAux, keep_largest_component,
                                   metrics_from_pred, set_seed)

    set_seed(42)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )

    model = BrainSegNetAux(spatial_dropout_p=0.2).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device,
                                     weights_only=True), strict=True)
    model.eval()

    # Do not overwrite an existing result directory: old masks could be mistaken
    # for the output of a new run. Choose a different --output-dir to rerun.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    pred_dir = args.output_dir / "predicted_masks"
    pred_dir.mkdir()
    rows = []

    with ZipFile(args.archive) as archive, torch.no_grad():
        pairs = matched_members(archive)
        print(f"Matched pairs: {len(pairs)} | Device: {device} | Threshold: {args.threshold}")
        for index, (name, image_member, mask_member) in enumerate(pairs, start=1):
            img = cv2.imdecode(np.frombuffer(archive.read(image_member), dtype=np.uint8),
                               cv2.IMREAD_GRAYSCALE)
            mask = cv2.imdecode(np.frombuffer(archive.read(mask_member), dtype=np.uint8),
                                cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None or img.shape != mask.shape:
                raise ValueError(f"Unreadable or dimension-mismatched pair: {name}")

            # Same preprocessing as the original SegDataset, without augmentation.
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
            x = torch.from_numpy((img.astype(np.float32) / 255.0)[None, None]).to(device)
            target = torch.from_numpy((mask > 127).astype(np.float32)[None, None]).to(device)

            main_logits, _, _ = model(x)
            binary = (torch.sigmoid(main_logits) >= args.threshold).to(torch.uint8)
            pred_np = keep_largest_component(binary[0, 0].cpu().numpy())
            pred = torch.from_numpy(pred_np.astype(np.float32)[None, None]).to(device)

            metrics = metrics_from_pred(pred, target)
            png_name = PurePosixPath(name).stem + ".png"
            # Save lossless 224x224 binary predictions; original JPGs untouched.
            if not cv2.imwrite(str(pred_dir / png_name), pred_np.astype(np.uint8) * 255):
                raise OSError(f"Could not write prediction for {name}")
            rows.append({"image": name, "mask": name, "prediction": png_name,
                         **{k: float(metrics[k]) for k in METRICS}})
            print(f"[{index}/{len(pairs)}] {name}: Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}")

    with (args.output_dir / "sample_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "mask", "prediction", *METRICS])
        writer.writeheader()
        writer.writerows(rows)

    # Equal weight per image rather than the original batch-mean aggregation.
    means = {k: sum(row[k] for row in rows) / len(rows) for k in METRICS}
    summary = {
        "purpose": "Demonstration only; sample membership in the original test set is unverified.",
        "archive": args.archive.name,
        "archive_sha256": sha256(args.archive),
        "checkpoint": args.weights.name,
        "checkpoint_sha256": sha256(args.weights),
        "number_of_pairs": len(rows),
        "threshold": args.threshold,
        "threshold_optimized_on_samples": False,
        "training_performed": False,
        "prediction_size": [224, 224],
        "postprocessing": "largest connected component",
        "aggregation": "arithmetic mean of per-image metrics",
        "mean_metrics_fraction": means,
        "mean_metrics_percentage": {k: v * 100.0 for k, v in means.items()},
        "device": str(device),
    }
    with (args.output_dir / "sample_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print("\nDemonstration mean metrics (%):")
    for key, value in means.items():
        print(f"{key:10s}: {100.0 * value:.4f}")
    print("Outputs:", args.output_dir.resolve())
    print("These sample metrics are NOT verified manuscript test results.")


if __name__ == "__main__":
    main()

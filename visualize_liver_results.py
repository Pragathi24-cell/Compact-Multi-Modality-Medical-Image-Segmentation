#!/usr/bin/env python3
"""Create BAMONet demonstration figures from previously generated predictions.

Place this script in the repository root, beside image_mask_pairs.zip and
sample_predictions/. Install matplotlib, then run:
    python visualize_liver_results.py

No training, inference, threshold tuning or metric recalculation is performed.
Figures are based on the existing CSV and PNG prediction files.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from predict_liver_samples import matched_members

ROOT = Path(__file__).resolve().parent
KEYS = ("dice", "iou", "acc", "precision", "recall", "f1")
LABELS = ("Dice", "IoU", "Accuracy", "Precision", "Recall", "F1")
COLORS = ["#2369A4", "#438BB8", "#209780", "#795AA9", "#DA9140", "#526B83"]
SUBTITLE = "Demonstration samples; original test-set membership unverified"

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ROOT/"image_mask_pairs.zip")
    p.add_argument("--predictions", type=Path, default=ROOT/"sample_predictions")
    p.add_argument("--output-dir", type=Path, default=ROOT/"visualization_results")
    p.add_argument("--representative", type=int, default=10)
    p.add_argument("--compare-manuscript", action="store_true",
                   help="Plot the reported liver Table 3 values separately from demonstration results")
    return p.parse_args()

def save(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def heading(fig, title, note=SUBTITLE):
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.99)
    fig.text(0.5, 0.95, note, ha="center", fontsize=9, color="#475569")

def read_grayscale(data):
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L"))

def nearest_like_cv2(arr, height, width):
    # Original training used OpenCV INTER_NEAREST for masks.
    y = np.minimum(np.arange(height)*arr.shape[0]//height, arr.shape[0]-1)
    x = np.minimum(np.arange(width)*arr.shape[1]//width, arr.shape[1]-1)
    return arr[np.ix_(y, x)]

def panels(archive, entry, root, row):
    name, image_entry, mask_entry = entry
    image = read_grayscale(archive.read(image_entry))
    mask = read_grayscale(archive.read(mask_entry))
    if image.shape != mask.shape:
        raise ValueError(f"Image and mask dimensions differ: {name}")
    with Image.open(root/"predicted_masks"/row["prediction"]) as im:
        pred = np.asarray(im.convert("L"))
    if pred.shape != (224, 224) or not np.isin(pred, [0,255]).all():
        raise ValueError(f"Expected binary 224x224 prediction: {name}")
    # Display input at prediction resolution; this is not a new model input.
    img = np.asarray(Image.fromarray(image).resize((224,224), Image.Resampling.BOX))
    gt = nearest_like_cv2(mask, 224, 224) > 127
    pr = pred > 127
    overlay = np.repeat((img.astype(float)/255)[...,None], 3, axis=2)
    # Green: overlap, orange: false positives, blue: false negatives.
    for region, color in ((gt & pr, [0.1,0.8,0.3]),
                          (pr & ~gt, [1.0,0.5,0.05]),
                          (gt & ~pr, [0.15,0.50,1.0])):
        overlay[region] = 0.42*overlay[region] + 0.58*np.array(color)
    return img, gt, pr, overlay

def draw_row(axes, pictures, row, labels=False):
    titles = ("Input image", "Ground truth", "Predicted mask", "Error overlay")
    for i,(ax,picture) in enumerate(zip(axes,pictures)):
        ax.imshow(picture, cmap="gray" if i<3 else None,
                  vmin=0 if i<3 else None, vmax=(255 if i==0 else 1) if i<3 else None,
                  interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if labels:
            ax.set_title(titles[i], fontsize=10, fontweight="bold")
    axes[0].set_ylabel(row["image"], rotation=0, fontsize=9, labelpad=30, va="center")
    axes[2].text(0.5,-0.06,f"Dice {100*float(row['dice']):.2f}% | IoU {100*float(row['iou']):.2f}%",
                 ha="center",va="top",fontsize=8,transform=axes[2].transAxes)

def overlay_legend(fig):
    fig.legend(handles=[Patch(color="#19CC4D",label="Overlap (TP)"),
                        Patch(color="#FF800D",label="False positive"),
                        Patch(color="#2680FF",label="False negative")],
               loc="lower center", ncol=3, fontsize=9, frameon=False)

def main():
    a=arguments()
    if a.representative<1:
        raise ValueError("--representative must be positive")
    with (a.predictions/"sample_metrics.csv").open(newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    meta=json.loads((a.predictions/"sample_summary.json").read_text(encoding="utf-8"))
    if not rows or meta["number_of_pairs"]!=len(rows):
        raise ValueError("Prediction summary and CSV row counts differ.")
    if hashlib.sha256(a.archive.read_bytes()).hexdigest()!=meta["archive_sha256"]:
        raise ValueError("Sample archive does not match the archive used for prediction.")
    names=[r["image"] for r in rows]
    if len(set(names))!=len(names):
        raise ValueError("Duplicate CSV image names.")
    by_name={r["image"]:r for r in rows}
    values=np.array([[float(r[k])*100 for k in KEYS] for r in rows])
    if not np.isfinite(values).all() or (values<0).any() or (values>100.00001).any():
        raise ValueError("CSV metrics must be finite fractions between 0 and 1.")
    means=values.mean(axis=0)
    if not np.allclose(means,[meta["mean_metrics_percentage"][k] for k in KEYS],atol=1e-5):
        raise ValueError("CSV metrics and prediction summary means differ.")
    for r in rows:
        if r["image"]!=r["mask"] or r["prediction"]!=PurePosixPath(r["image"]).stem+".png":
            raise ValueError("Image, ground truth, and prediction names do not match.")
    a.output_dir.mkdir(parents=True,exist_ok=False)
    individual=a.output_dir/"individual_segmentations"
    individual.mkdir()
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelsize":11})
    note=f"{len(rows)} demonstration samples | Threshold {meta['threshold']:.2f} | Original test membership unverified"

    fig,ax=plt.subplots(figsize=(10,5.4))
    heading(fig,"BAMONet — Mean sample performance",note)
    bars=ax.bar(LABELS,means,color=COLORS,width=0.65)
    ax.bar_label(bars,labels=[f"{v:.2f}%" for v in means],padding=4,fontsize=10)
    ax.set(ylim=(0,107),ylabel="Metric (%)")
    ax.set_yticks(np.arange(0,101,20)); ax.grid(axis="y",alpha=.2)
    fig.subplots_adjust(top=.85,bottom=.13)
    save(fig,a.output_dir/"performance_metrics.png")

    fig,ax=plt.subplots(figsize=(13,5.4))
    heading(fig,"BAMONet — Image-wise Dice and IoU",note)
    x=np.arange(1,len(rows)+1)
    ax.plot(x,values[:,0],"o-",label="Dice",color=COLORS[0],ms=3,lw=1.3)
    ax.plot(x,values[:,1],"s-",label="IoU",color=COLORS[4],ms=3,lw=1.3)
    ax.set(xlabel="Sample (CSV order)",ylabel="Metric (%)",ylim=(0,103))
    ax.legend(frameon=False); ax.grid(alpha=.2); fig.subplots_adjust(top=.84)
    save(fig,a.output_dir/"dice_iou_comparison.png")

    fig,ax=plt.subplots(figsize=(8,5.4))
    heading(fig,"BAMONet — Dice distribution",note)
    ax.hist(values[:,0],bins=np.linspace(0,100,21),color=COLORS[0],edgecolor="white")
    ax.axvline(means[0],color="#B45309",ls="--",lw=2,label=f"Mean {means[0]:.2f}%")
    ax.set(xlabel="Dice (%)",ylabel="Number of samples",xlim=(0,100))
    ax.legend(frameon=False); fig.subplots_adjust(top=.84)
    save(fig,a.output_dir/"dice_distribution.png")

    fig,ax=plt.subplots(figsize=(10,5.4))
    heading(fig,"BAMONet — Sample performance variability",note)
    bp=ax.boxplot(values,patch_artist=True,showmeans=True)
    for box,c in zip(bp["boxes"],COLORS):
        box.set_facecolor(c); box.set_alpha(.65)
    ax.set_xticks(range(1,7),LABELS); ax.set(ylabel="Metric (%)",ylim=(0,103))
    ax.grid(axis="y",alpha=.2); fig.subplots_adjust(top=.84)
    save(fig,a.output_dir/"performance_boxplot.png")

    if a.compare_manuscript:
        reported=np.array([95.43,93.17,99.35,96.27,94.60,98.12])
        fig,ax=plt.subplots(figsize=(11,5.4))
        heading(fig,"Reported Table 3 vs. demonstration",
                "Different evaluation sets and procedures; not a reproduction of Table 3")
        x=np.arange(6)
        ax.bar(x-.2,reported,.4,label="Manuscript (reported)",color="#94A3B8")
        ax.bar(x+.2,means,.4,label="Current samples",color="#2369A4")
        ax.set_xticks(x,LABELS); ax.set(ylabel="Metric (%)",ylim=(0,110))
        ax.legend(frameon=False,loc="lower center",ncol=2)
        fig.subplots_adjust(top=.84); save(fig,a.output_dir/"manuscript_vs_demo.png")

    with ZipFile(a.archive) as archive:
        entries=matched_members(archive)
        if {e[0] for e in entries}!=set(names):
            raise ValueError("CSV and ZIP sample names differ.")
        # Evenly spaced samples in filename order, not chosen for high scores.
        count=min(a.representative,len(entries))
        indices=set(np.linspace(0,len(entries)-1,count,dtype=int))
        selected=[]
        for i,entry in enumerate(entries):
            row=by_name[entry[0]]
            pics=panels(archive,entry,a.predictions,row)
            fig,axes=plt.subplots(1,4,figsize=(10,3.2))
            draw_row(axes,pics,row,labels=True)
            fig.suptitle("BAMONet demonstration segmentation",fontsize=13,fontweight="bold")
            fig.subplots_adjust(left=.13,right=.98,top=.82,bottom=.20,wspace=.07)
            overlay_legend(fig); save(fig,individual/(PurePosixPath(entry[0]).stem+".png"),dpi=160)
            if i in indices:
                selected.append((row,pics))
        fig,axes=plt.subplots(count,4,figsize=(10,2.2*count+1.4),squeeze=False)
        for i,(row,pics) in enumerate(selected):
            draw_row(axes[i],pics,row,labels=i==0)
        fig.suptitle("BAMONet — Representative segmentation examples",fontsize=16,fontweight="bold",y=.995)
        fig.text(.5,.98,"Evenly spaced filename selection; not selected by scores",ha="center",fontsize=10)
        fig.subplots_adjust(left=.13,right=.98,top=.95,bottom=.045,hspace=.38,wspace=.08)
        overlay_legend(fig); save(fig,a.output_dir/"segmentation_results.png",dpi=250)

    print(f"Saved {len(rows)} individual segmentation figures and summary graphs to:")
    print(a.output_dir.resolve())
    print("No model inference or training was performed.")

if __name__=="__main__":
    main()

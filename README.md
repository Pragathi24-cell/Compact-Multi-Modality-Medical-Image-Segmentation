
# A Compact Multi-Modality Learning System for Medical Image Segmentation

## Overview

This repository provides the PyTorch implementation, trained model checkpoints, sample medical images, ground-truth masks, and evaluation scripts for the liver segmentation experiment.

## Repository Contents

| File | Description |
|---|---|
| original_training.py | Original model architecture and training implementation |
| requirements.txt | Required Python libraries |
| liver_model_weights.pth | Saved model state dictionary |
| liver_full_model.pth | Complete serialized model |
| image_mask_pairs.zip | 50 matched input images and ground-truth masks |
| evaluate_liver.py | Evaluation using the original experimental dataset |
| predict_liver_samples.py | Sample segmentation using pretrained weights |

## Installation

Install the required Python dependencies:

```bash
python -m pip install -r requirements.txt
```

## Sample Dataset

The sample archive contains 50 input images and 50 corresponding ground-truth segmentation masks. The original image-mask filenames are preserved.

## Prediction Using Pretrained Weights

Run the following command from the repository directory:

```bash
python predict_liver_samples.py
```

The script generates predicted segmentation masks and saves image-wise and aggregate performance metrics in the sample_predictions directory.

Retraining is not required. The default demonstration threshold is 0.5.

## Evaluation Using the Original Dataset

To evaluate the saved model using the complete original preprocessed dataset, specify the image and mask directories:

```bash
python evaluate_liver.py --image-dir "path/to/img" --mask-dir "path/to/mask"
```

The evaluation script selects the threshold using validation IoU and evaluates the held-out test partition.

## Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input size | 224 x 224 |
| Input channels | 1 |
| Epochs | 100 |
| Batch size | 4 |
| Learning rate | 0.0002 |
| Optimizer | AdamW |
| Random seed | 42 |
| Training/Validation/Testing split | 60:20:20 |
| Spatial dropout | 0.2 |

The original training script contains local dataset paths that must be updated before retraining.

## Performance Metrics

- Dice Coefficient
- Intersection over Union (IoU)
- Accuracy
- Precision
- Recall
- F1-score

## Reproducibility and Data Availability

The included 50 image-mask pairs are provided for demonstration. Their membership in the original test partition has not been verified.


## Sample Prediction Results

The pretrained BAMONet model was evaluated on 50 matched liver image-mask pairs without retraining.

| Metric | Obtained Value (%) |
|---|---:|
| Dice Coefficient | 94.9522 |
| IoU | 90.5887 |
| Accuracy | 99.1969 |
| Precision | 93.9408 |
| Recall | 96.2428 |
| F1-score | 94.9522 |

Two independent executions using the same saved model and sample dataset produced identical metrics to four decimal places.

## Visualization of Segmentation Results

After executing the prediction script, run:

```bash
python visualize_liver_results.py
```

The visualization script generates performance graphs, segmentation comparisons, ground-truth masks, predicted masks, and segmentation overlays.

The generated outputs are available in:

- sample_predictions.zip
- visualization_results.zip

## Qualitative Segmentation Results of BAMONet

The following figures illustrate the liver segmentation
performance of BAMONet using pretrained model weights.

### Sample 64
![Segmentation Sample 64](64.png)

### Sample 65
![Segmentation Sample 65](65.png)

### Sample 66
![Segmentation Sample 66](66.png)

### Sample 67
![Segmentation Sample 67](67.png)

### Sample 68
![Segmentation Sample 68](68.png)


These results demonstrate the repeatability of pretrained model inference on representative samples. 

The original code uses an image-index-based split. Patient-level independence must be verified separately.

Sample prediction metrics should not be interpreted as the complete manuscript results.

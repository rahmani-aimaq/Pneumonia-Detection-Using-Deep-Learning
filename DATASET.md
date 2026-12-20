# Dataset Documentation

## 1. Dataset Information

**Dataset Name:** Chest X-Ray Images (Pneumonia)

**Source:** Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

**Total Images:** 5,856

## 2. Classification Categories

- NORMAL: Chest X-ray images without pneumonia.
- PNEUMONIA: Chest X-ray images showing pneumonia.

## 3. Dataset Organization

The dataset contains training, validation, and testing subsets.

## 4. Download Instructions

1. Visit the original Kaggle dataset page.
2. Sign in to your Kaggle account.
3. Download and extract the dataset.
4. Place the chest_xray folder inside the dataset directory.

## 5. Preprocessing

- Image resizing.
- Tensor conversion.
- Image normalization.
- Random horizontal flipping during training.
- Random rotation during training.

## 6. Important Notes

- The dataset is not included in this GitHub repository.
- Download the dataset before running the notebook.
- Preserve the original train, validation, and test splits.
- Do not use test data for training.

## 7. Research Reference

Kermany, D. S., et al. (2018).
Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.
Cell.
https://doi.org/10.1016/j.cell.2018.02.010
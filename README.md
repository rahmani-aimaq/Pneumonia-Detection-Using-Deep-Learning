# Pneumonia Detection Using Deep Learning

## 1. Project Overview

This project investigates pneumonia detection from chest X-ray images
using deep learning and convolutional neural networks (CNNs).

Multiple pretrained CNN architectures are trained and evaluated
to compare their classification performance.

## 2. Models Evaluated

- ResNet18
- MobileNetV3-Small
- EfficientNet-B0
- DenseNet121
- VGG16

## 3. Dataset

Dataset: Chest X-Ray Images (Pneumonia)

Source:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The dataset contains two classes:
- NORMAL
- PNEUMONIA

Download the dataset from Kaggle and place it inside:

dataset/chest_xray/

Expected structure:

dataset/chest_xray/
    train/
        NORMAL/
        PNEUMONIA/
    test/
        NORMAL/
        PNEUMONIA/
    val/
        NORMAL/
        PNEUMONIA/

Dataset attribution:
Paul Mooney, Chest X-Ray Images (Pneumonia), Kaggle.
See the original dataset page for licensing information.

Original research:
Kermany et al. (2018).
Identifying Medical Diagnoses and Treatable Diseases
by Image-Based Deep Learning.
Cell.
https://doi.org/10.1016/j.cell.2018.02.010

## 4. Technologies

- Python
- PyTorch
- Torchvision
- Scikit-learn
- NumPy
- Matplotlib
- Streamlit

## 5. Repository Structure

- notebooks/: Training and experimentation
- src/: Source code
- models/: Model checkpoint storage
- reports/: Research reports
- results/: Evaluation results and visualizations
- web_app/: Streamlit deployment application

## 6. Evaluation

Evaluation results include:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

See results/ for experimental results.

## 7. Installation

Install dependencies:

pip install -r web_app/requirements.txt

## 8. Run the Application

streamlit run web_app/app.py

## 9. Disclaimer

This project is for educational and research purposes only.
It is not a clinically validated diagnostic system.

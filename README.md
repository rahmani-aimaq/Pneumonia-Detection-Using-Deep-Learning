<p align="center">
  <img
    src="assets/project_banner.png"
    alt="Pneumonia Detection Using Deep Learning"
    width="100%"
  >
</p>

<h1 align="center">
  Pneumonia Detection Using Deep Learning
</h1>

<p align="center">
  Comparative Study of CNN Architectures
  for Pneumonia Classification
</p>

# Pneumonia Detection Using Deep Learning

A comparative study of five convolutional neural network architectures for pneumonia classification from chest X-ray images using PyTorch.

## Project Overview

Pneumonia is a respiratory infection that can cause serious health complications. This project investigates the application of deep learning and convolutional neural networks (CNNs) to classify chest X-ray images into two categories:

- NORMAL
- PNEUMONIA

five deep learning architectures were implemented, trained, and evaluated to compare their classification performance.

## Models Evaluated

The following pretrained CNN architectures were investigated:

1. ResNet18
2. MobileNetV3-Small
3. EfficientNet-B0
4. DenseNet121
5. VGG16
6. ResNet18 Fine-tuned

## Dataset

**Dataset:** Chest X-Ray Images (Pneumonia)

**Source:** [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

**Total images:** 5,856

**Classes:**
- NORMAL
- PNEUMONIA

The dataset contains training, validation, and testing subsets.

Please obtain the dataset from its original Kaggle source and follow its licensing and attribution requirements.

### Dataset Directory Structure

```text
dataset/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

The dataset is not stored directly in this GitHub repository.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Google Colab

## Experimental Results

All five architectures were evaluated on the test dataset.

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 88.30% | 85.78% | 97.44% | 91.24% | 95.32% |
| MobileNetV3-Small | 86.22% | 83.93% | 96.41% | 89.74% | 95.40% |
| EfficientNet-B0 | 87.50% | 86.97% | 94.10% | 90.39% | 93.63% |
| DenseNet121 | 84.46% | 81.64% | 96.92% | 88.63% | 94.28% |
| VGG16 | 85.74% | 88.30% | 88.97% | 88.63% | 93.14% |
| ResNet18 Fine-tuned | 84.46% | 80.71% | 98.72% | 88.81% | 95.73% |

### Key Findings

- **Best Accuracy:** ResNet18 (88.30%).
- **Best F1-score:** ResNet18 (91.24%).
- **Best Precision:** VGG16 (88.30%).
- **Best Recall:** ResNet18 Fine-tuned (98.72%).
- **Best ROC-AUC:** ResNet18 Fine-tuned (95.73%).

ResNet18 achieved the strongest overall F1-score and accuracy, while fine-tuned ResNet18 demonstrated the highest recall and ROC-AUC.

These results demonstrate that model selection depends on the evaluation metric and the intended application.

## Results and Visualizations

The repository includes experimental results and evaluation visualizations.

### Confusion Matrices

![Confusion Matrices](results/confusion_matrices.png)

### ROC Curves

![ROC Curves](results/roc_curves.png)

### Experimental Results Files

- `results/final_model_comparison.csv`
- `results/test_results.csv`
- `results/experiment_summary.txt`
- `results/confusion_matrices.png`
- `results/roc_curves.png`

## Project Structure

```text
Pneumonia-Detection-Using-Deep-Learning/
│
├── notebooks/
│   └── Pneumonia_Detection_using_five_Model.ipynb
│
├── reports/
│   └── Comparative Analysis of CNN models
│       for pneumonia detection.pdf
│
├── results/
│   ├── final_model_comparison.csv
│   ├── test_results.csv
│   ├── experiment_summary.txt
│   ├── confusion_matrices.png
│   └── roc_curves.png
│
├── web_app/
│   ├── app.py
│   ├── model.py
│   ├── requirements.txt
│   └── resnet18_finetuned_best.pth
│
├── dataset/             # Download separately
├── models/              # Training checkpoints excluded
├── src/
│
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rahmani-aimaq/Pneumonia-Detection-Using-Deep-Learning.git
```

### 2. Navigate to the project directory

```bash
cd Pneumonia-Detection-Using-Deep-Learning
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r web_app/requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run web_app/app.py
```

## Model Deployment

A trained ResNet18 fine-tuned checkpoint is included in the `web_app/` directory.

The Streamlit application provides an interface for uploading chest X-ray images and viewing the model's classification output.

## Research Report

The comparative research report is available here:

`reports/Comparative Analysis of CNN models for pneumonia detection.pdf`

## Limitations

- Performance depends on the quality and distribution of the dataset.
- Evaluation on a single dataset does not establish generalization to other hospitals or populations.
- The models have not been clinically validated.
- Further external validation and prospective evaluation are required.

## Disclaimer

This project is intended strictly for educational and research purposes. It is not a medical diagnostic tool and must not be used as a substitute for professional medical assessment.

## Author

**Mohammad Hosain Rahmani**

Computer Science | Artificial Intelligence | Deep Learning

GitHub: [rahmani-aimaq](https://github.com/rahmani-aimaq)

---

*This project explores comparative deep learning approaches for automated pneumonia classification from chest X-ray images.*


## Dataset Documentation

For dataset details, download instructions, preprocessing,
and attribution, see:

[Read Dataset Documentation](DATASET.md)


## Model Checkpoints

For model architectures, checkpoint information, performance results, and loading instructions, see [Model Documentation](MODELS.md).


## Download Trained Models

Download all trained CNN model checkpoints:

**[Google Drive – Download Model Checkpoints](https://drive.google.com/drive/folders/1xUNBbuCDSDm2wTm-x5D2OGFwv_A6HAFK?usp=sharing)**

See [MODELS.md](MODELS.md) for checkpoint details and usage instructions.


## Application Screenshots

### Application Home Page

![Pneumonia Detection Home](screenshots/app_home.png)

### Prediction Result

![Pneumonia Detection Prediction](screenshots/prediction_result.png)


## Deep Learning Project Workflow

```mermaid
flowchart TD
A["Chest X-Ray Dataset"] --> B["Image Preprocessing"]
B --> C["Train five CNN Models"]
C --> D["Evaluate and Compare Models"]
D --> E["Select Fine-Tuned ResNet18"]
E --> F["Streamlit Web Application"]
```


## 🚀 Live Demo

Try the deployed Pneumonia Detection application:

### [🌐 Open Pneumonia Detection Web App](https://pneumonia-detection-using-deep-learning-3cozsggffwpkzyccxtmsvv.streamlit.app/)

Upload a chest X-ray image and explore the model's experimental NORMAL/PNEUMONIA predictions.

**Note:** This application is a research prototype, not a medical diagnostic device.

# Model Checkpoint Documentation

## 1. Overview

This project evaluates six CNN model configurations for pneumonia classification using chest X-ray images.

## 2. Available Models

| Model | Best Checkpoint | Size |
|---|---|---:|
| ResNet18 | resnet18_dropout_0.5_best.pth | 42.72 MB |
| MobileNetV3-Small | mobilenetv3_small_dropout_0.5_best.pth | 5.93 MB |
| EfficientNet-B0 | efficientnet_b0_dropout_0.5_best.pth | 15.59 MB |
| DenseNet121 | densenet121_dropout_0.5_best.pth | 27.13 MB |
| VGG16 | vgg16_dropout_0.5_best.pth | 512.21 MB |
| ResNet18 Fine-tuned | resnet18_finetuned_best.pth | 42.72 MB |

## 3. Training Checkpoints

Each model has best and latest checkpoint versions.

- Best: checkpoint selected according to the training validation criterion.
- Latest: most recent saved training checkpoint.

The latest checkpoints are useful for resuming training when their saved training state is available.

## 4. Test Performance

| Model | Accuracy | Precision | Recall | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 88.30% | 85.78% | 97.44% | 91.24% | 95.32% |
| MobileNetV3-Small | 86.22% | 83.93% | 96.41% | 89.74% | 95.40% |
| EfficientNet-B0 | 87.50% | 86.97% | 94.10% | 90.39% | 93.63% |
| DenseNet121 | 84.46% | 81.64% | 96.92% | 88.63% | 94.28% |
| VGG16 | 85.74% | 88.30% | 88.97% | 88.63% | 93.14% |
| ResNet18 Fine-tuned | 84.46% | 80.71% | 98.72% | 88.81% | 95.73% |

## 5. Deployment Model

The deployment application uses:

`web_app/resnet18_finetuned_best.pth`

Checkpoint size: 42.72 MB.

## 6. Loading a Checkpoint

The model architecture must match the architecture used when the checkpoint was saved.
Refer to `web_app/model.py` for the deployment model implementation.

Example for a state-dictionary checkpoint:

```python
import torch

checkpoint_path = 'web_app/resnet18_finetuned_best.pth'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Construct the matching model using the project's model.py
model = build_model()

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

# Use this if the checkpoint contains a state dictionary directly:
model.load_state_dict(checkpoint)

model.to(device)
model.eval()
```

Note: Some training checkpoints contain additional metadata or a nested state dictionary. Inspect the checkpoint structure and use the appropriate state-dictionary key before loading.

## 7. External Model Storage

Large training checkpoints are not included in the GitHub repository.
They should be distributed through an external storage service with download links added here when available.

The deployment checkpoint is included in the web_app directory.

## 8. Model Selection

ResNet18 achieved the highest test accuracy and F1-score among the evaluated configurations.
Fine-tuned ResNet18 achieved the highest recall and ROC-AUC.

The preferred model depends on the evaluation objective.

## 9. Important Disclaimer

These models are intended for educational and research purposes only.
They are not clinically validated diagnostic systems.

## Download Trained Model Checkpoints

All trained model checkpoints are available through Google Drive.

**[Download All Model Checkpoints](https://drive.google.com/drive/folders/1xUNBbuCDSDm2wTm-x5D2OGFwv_A6HAFK?usp=sharing)**

The collection includes:

- ResNet18
- MobileNetV3-Small
- EfficientNet-B0
- DenseNet121
- VGG16
- ResNet18 Fine-tuned

**Access:** Anyone with the link can view and download the files.

Note: Download the appropriate checkpoint before running the corresponding model.

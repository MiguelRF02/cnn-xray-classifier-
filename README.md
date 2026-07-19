# CNN X-Ray Classifier

A convolutional neural network (CNN) project for binary classification of chest X-ray images: **Normal** vs. **Pleural Effusion**. Built and trained in TensorFlow/Keras, with two candidate architectures compared side by side using ROC/AUC, confusion matrices, and standard classification metrics.

## Overview

Pleural effusion is a build-up of fluid around the lungs that is visible on a chest X-ray. This project trains CNNs to automatically distinguish X-rays showing pleural effusion from normal chest X-rays, as a binary image classification task.

Two model architectures are implemented and compared:

- **Model A** — 2 convolutional blocks (Conv2D + MaxPooling) followed by a fully connected classifier head.
- **Model B** — 3 convolutional blocks (Conv2D + MaxPooling) with more filters, followed by a deeper fully connected classifier head.

## Dataset

Images come from the public **[NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC)** dataset, filtered to the `Normal` and `Effusion` labels.

- Total images used: 700 (350 Normal / 350 Effusion)
- Split: 80% train / 20% test, stratified by class
  - Train: 560 images (280 Normal / 280 Effusion)
  - Test: 140 images (70 Normal / 70 Effusion)
- Preprocessing: converted to grayscale, resized to 64x64, min-max normalized to [0, 1]

**Note:** the raw images are not included in this repository due to size and licensing. Download the dataset from the link above and update the data paths in the notebook before running it (see [Usage](#usage)).

## Results

Both models were trained for 30 epochs (batch size 32, 20% validation split from the training set).

| Metric | Model A | Model B |
|---|---|---|
| Accuracy | 0.82 | 0.82 |
| AUC-ROC | 0.903 | 0.904 |
| Sensitivity (Recall) | 0.81 | 0.71 |
| Specificity | 0.83 | 0.93 |
| F1 Score | 0.82 | 0.80 |
| False Positives | 12 (9%) | 5 (4%) |
| False Negatives | 13 (9%) | 20 (14%) |

**Takeaway:** both models reach a similar AUC (~0.90) and overall accuracy, but they trade off differently. Model A is more balanced between sensitivity and specificity, while Model B is more conservative — it produces fewer false positives but misses more true effusion cases (lower sensitivity). Which one is preferable depends on the clinical priority: minimizing missed diagnoses (favor Model A) vs. minimizing false alarms (favor Model B).

## Project Structure

```
cnn-xray-classifier/
├── README.md
├── requirements.txt
├── notebook/
│   └── PEC2_Eng.ipynb
└── data/              # not included — see Dataset section
    ├── normal/
    └── effusion/
```

## Usage

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/<MiguelRF02>/cnn-xray-classifier.git
   cd cnn-xray-classifier
   pip install -r requirements.txt
   ```
2. Download the `Normal` and `Effusion` images from NIH ChestX-ray14 and place them under `data/normal/` and `data/effusion/` (or update the paths at the top of the notebook to point to your own location).
3. Open and run `notebook/PEC2_Eng.ipynb` in Jupyter or Colab.

## Tech Stack

- Python, TensorFlow / Keras
- NumPy, OpenCV
- scikit-learn (train/test split, ROC/AUC, classification metrics)
- Matplotlib, Seaborn (visualization)

## Acknowledgements

Model architecture inspired by [this tutorial](https://oak-tree.tech/blog/xray-classification-tensorflow2) on X-ray classification with TensorFlow 2.

## License

This project is released for educational and portfolio purposes. Please check the [NIH ChestX-ray14 dataset license](https://nihcc.app.box.com/v/ChestXray-NIHCC) before redistributing any data.

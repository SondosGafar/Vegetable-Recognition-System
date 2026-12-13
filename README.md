
# Vegetable Recognition System

An end-to-end computer vision and machine learning system for automated vegetable classification using classical image processing, feature extraction, and supervised learning techniques.

The system classifies five vegetable categories and integrates the best-performing model into a Tkinter desktop application for real-time image classification.

## Project Overview

The project implements a complete computer vision pipeline, from raw image acquisition and preprocessing to feature extraction, dimensionality reduction, model training, evaluation, and GUI-based inference.

Four machine learning classifiers were evaluated, with Support Vector Machine (SVM) achieving **91.7% evaluation accuracy** and **90.6% accuracy on an independent test dataset**.

## Dataset

The dataset consists of approximately 5,000 high-resolution images across five vegetable categories:

- Carrot
- Garlic
- Onion
- Potato
- Tomato

The images contain variations in lighting conditions, backgrounds, orientations, and viewing distances.

## System Pipeline

```mermaid
flowchart TD
    A[Image Acquisition] --> B[Image Enhancement]
    B --> C[Image Restoration]
    C --> D[Image Segmentation]
    D --> E[Feature Extraction]
    E --> F[Data Preprocessing]
    F --> G[Model Training]
    G --> H[Model Evaluation]
    H --> I[Best Model Selection - SVM]
    I --> J[Tkinter Desktop Application]
```

## Image Processing

### Image Acquisition

- Automated image loading from class-specific directories using OpenCV.
- Image representation using NumPy arrays.
- Label assignment based on vegetable categories.

### Image Enhancement

- Grayscale conversion to reduce image complexity.
- Contrast Limited Adaptive Histogram Equalization (CLAHE) to improve local contrast and highlight visual features.

### Image Restoration

- Geometric mean filtering for noise reduction and image smoothing while preserving important structural details.

### Image Segmentation

- Classical edge-based image segmentation using Canny Edge Detection.
- Identification of object boundaries and contours to capture relevant shape and structural information.

## Feature Extraction

Multiple feature extraction techniques were combined to capture complementary visual characteristics.

| Technique | Extracted Information |
|---|---|
| Histogram Features | Pixel intensity distribution |
| Local Binary Pattern (LBP) | Local texture patterns |
| Histogram of Oriented Gradients (HOG) | Shape, edges, and gradient orientations |
| Gray-Level Co-occurrence Matrix (GLCM) | Spatial texture relationships |

GLCM features include contrast, dissimilarity, homogeneity, and energy.

## Data Preprocessing

- **Label Encoding:** Converted categorical vegetable labels into numerical representations.
- **Feature Standardization:** Applied StandardScaler to normalize feature scales.
- **Class Balancing:** Used Synthetic Minority Over-sampling Technique (SMOTE) to address class imbalance.
- **Dimensionality Reduction:** Applied Principal Component Analysis (PCA) to reduce feature dimensionality and improve computational efficiency.

## Machine Learning Models

Four supervised learning algorithms were trained and evaluated:

- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Gradient Boosting
- Random Forest

SVM was selected as the best-performing classifier and integrated into the desktop application.

## Model Performance

| Evaluation Metric | SVM Result |
|---|---:|
| Evaluation Accuracy | 91.7% |
| Independent Test Accuracy | 90.6% |
| Macro Precision | 0.92 |
| Macro Recall | 0.92 |
| Macro F1-Score | 0.92 |
| Class-wise ROC-AUC | 0.97–0.99 |

## Model Evaluation

The models were evaluated using multiple classification metrics and visualization techniques:

- Accuracy
- Precision, Recall, and F1-Score
- Confusion Matrix
- Class-wise Confusion Matrices
- ROC Curves and AUC
- Precision-Recall Curves
- Matthews Correlation Coefficient (MCC)
- Cohen's Kappa

An independent test dataset was also used to assess the selected model's performance on unseen images.

## Desktop Application

A Tkinter-based graphical user interface provides an interactive way to use the trained classification model.

### Features

- Upload vegetable images.
- Display the selected image.
- Automatically apply the image preprocessing pipeline.
- Extract and transform image features.
- Predict the vegetable category using the trained SVM model.
- Display classification results.
- Handle invalid inputs and processing errors.

The application reuses the fitted feature standardization and PCA transformations to ensure consistency between model training and inference.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV, Scikit-image |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy |
| Class Balancing | SMOTE, Imbalanced-learn |
| Dimensionality Reduction | PCA |
| Data Visualization | Matplotlib, Seaborn |
| Desktop Application | Tkinter |

## Key Highlights

- End-to-end computer vision and machine learning pipeline.
- Classical image segmentation and image enhancement techniques.
- Multi-method visual feature extraction.
- Feature engineering and dimensionality reduction.
- Comparative evaluation of four machine learning classifiers.
- Independent testing on unseen images.
- Interactive desktop application for image classification.

## Author

**Sondos Mohamed Gafar**

Computer Science Graduate | Artificial Intelligence

- [GitHub](https://github.com/SondosGafar)
- [Portfolio](https://sondosgafar.github.io/)

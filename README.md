# Breast MRI Classification Using Deep Learning

## Project Overview

This project focuses on the classification of breast Magnetic Resonance Imaging (MRI) images into four categories according to the American College of Radiology (ACR) classification:

- **ACR2**
- **ACR3**
- **ACR4**
- **ACR5**

The objective is to develop and evaluate deep learning models capable of classifying breast MRI images, compare different modeling approaches, analyze their performance, and explore model explainability using Grad-CAM.

The project also includes experiment tracking with MLflow and an interactive Streamlit application that allows users to upload MRI images, obtain model predictions, visualize classification scores, and inspect Grad-CAM heatmaps.

> **Important:** This is an academic research project and an experimental machine learning prototype. It is not a medical diagnostic system. Its predictions must not be used for clinical decisions.

---

## Table of Contents

1. [Project Objectives](#project-objectives)
2. [Dataset Description](#dataset-description)
3. [Exploratory Data Analysis](#exploratory-data-analysis)
4. [Data Preprocessing](#data-preprocessing)
5. [Dataset Splitting](#dataset-splitting)
6. [Deep Learning Models](#deep-learning-models)
7. [Training Configuration](#training-configuration)
8. [Model Evaluation](#model-evaluation)
9. [Model Explainability with Grad-CAM](#model-explainability-with-grad-cam)
10. [Experiment Tracking with MLflow](#experiment-tracking-with-mlflow)
11. [Streamlit Application](#streamlit-application)
12. [Project Structure](#project-structure)
13. [Installation and Setup](#installation-and-setup)
14. [Running the Application](#running-the-application)
15. [Technologies Used](#technologies-used)
16. [Reproducibility](#reproducibility)
17. [Limitations and Challenges](#limitations-and-challenges)
18. [Future Improvements](#future-improvements)

---

## Project Objectives

The main objectives of this project are:

- Explore and understand a breast MRI image dataset.
- Analyze the distribution of ACR categories and patient-related information.
- Preprocess MRI images into a consistent format suitable for deep learning.
- Implement a patient-level dataset splitting strategy to reduce data leakage.
- Develop a convolutional neural network (CNN) from scratch.
- Experiment with transfer learning using ResNet18.
- Compare model performance using validation metrics.
- Evaluate the selected model on an independent test set.
- Investigate model predictions using Grad-CAM.
- Track experiments, parameters, metrics, and artifacts using MLflow.
- Develop an interactive Streamlit application for model inference.

---

## Dataset Description

The dataset contains breast MRI images associated with four ACR categories.

### Dataset characteristics

| Property | Description |
|---|---|
| Total images | 12,494 |
| Number of classes | 4 |
| Classes | ACR2, ACR3, ACR4, ACR5 |
| Original image format | JPG |
| Processed image format | PNG |
| Image channels | 1 (grayscale) |
| Processed image dimensions | 192 × 256 pixels |
| Number of MRI phases | 8 |
| MRI phase identifiers | W0 to W7 |

The images are organized according to their ACR categories and contain patient-related identifiers, MRI phase information, and image indices.

### Class distribution

| ACR category | Number of images |
|---|---:|
| ACR2 | 2,263 |
| ACR3 | 2,850 |
| ACR4 | 1,670 |
| ACR5 | 1,322 |
| **Total** | **8,105** |

**Note:** These class counts describe the training split reported during dataset analysis, not the entire dataset. The complete dataset contains 12,494 images.

### Dataset organization

The dataset includes raw JPG images and processed PNG images.

Example paths:

```text
data/
├── raw/
│   ├── ACR3/
│   │   └── ACR3_1_W0_1.jpg
│   └── ACR5/
│       └── ACR5_1_W0_1.jpg
│
└── processed/
    ├── train/
    │   ├── ACR3/
    │   │   └── ACR3_1_W0_1.png
    │   └── ACR5/
    │       └── ACR5_1_W0_1.png
    └── ...
```

### Metadata

A metadata file named `split_metadata.csv` is used to associate each processed image with its corresponding information.

The metadata includes:

| Column | Description |
|---|---|
| filename | Image filename |
| processed_path | Path to the processed image |
| category | ACR category |
| label | Numerical class label |
| patient_id | Patient identifier |
| breast_side | Breast-side information, where available |
| phase | MRI phase |
| image_index | Image index |
| split | Dataset split assignment |

The preprocessing configuration is also saved in:

```text
data/processed/preprocessing_settings.json
```

This file includes the class ordering:

```python
["ACR2", "ACR3", "ACR4", "ACR5"]
```

---

## Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset before training the models.

The analysis focused on:

- Distribution of images across ACR categories.
- Distribution of images across patients.
- MRI phase distribution.
- Image dimensions and formats.
- Visual inspection of MRI images from different categories.
- Patient and category relationships.
- Image counts across MRI phases.

### MRI phases

The dataset contains eight MRI phases:

```text
W0, W1, W2, W3, W4, W5, W6, W7
```

The images from the same patient can therefore represent different MRI phases and image positions.

### Important observation

The ACR category is associated with the breast or patient-level information rather than necessarily describing the appearance of every individual image slice.

Consequently, not every slice from a given breast is guaranteed to contain visible information that clearly distinguishes its ACR category.

This is an important consideration when interpreting image-level classification results.

---

## Data Preprocessing

The preprocessing pipeline prepares the original MRI images for deep learning.

The main operations include:

1. Reading the original JPG images.
2. Converting the images into a consistent grayscale representation.
3. Resizing images to a fixed spatial resolution.
4. Saving processed images in PNG format.
5. Creating and maintaining metadata associated with each image.
6. Preparing the dataset for model training and evaluation.

### Image dimensions

All processed images use:

```text
Height: 256 pixels
Width:  192 pixels
Channels: 1
```

The resulting PyTorch input tensor has the following shape:

```python
[batch_size, 1, 256, 192]
```

### Image transformations

The validation and testing preprocessing uses:

```python
transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((256, 192)),
    transforms.ToTensor()
])
```

`ToTensor()` converts image pixel values into floating-point values in the range [0, 1].

No additional normalization is applied.

### Training augmentation

Data augmentation is applied during training to introduce controlled variations in the input images.

The training augmentation includes:

```python
transforms.RandomAffine(
    degrees=10,
    translate=(0.05, 0.05),
    scale=(0.9, 1.1)
)
```

This introduces:

- Small rotations.
- Small translations.
- Moderate scaling variations.

Augmentation is applied only to training images. Validation and test images use deterministic preprocessing.

---

## Dataset Splitting

To reduce data leakage, the dataset is divided using patient-level grouping rather than randomly assigning individual images.

This is important because images belonging to the same patient may be highly correlated.

### Dataset distribution

| Split | Number of images | Number of patients |
|---|---:|---:|
| Training | 8,105 | 24 |
| Validation | 2,184 | 6 |
| Testing | 2,205 | 6 |
| **Total** | **12,494** | **36** |

The training, validation, and testing sets are separated by patient.

### Test set class distribution

| Category | Number of images |
|---|---:|
| ACR2 | 679 |
| ACR3 | 663 |
| ACR4 | 520 |
| ACR5 | 343 |
| **Total** | **2,205** |

The test set is kept separate from model training and validation.

Validation metrics are used for model selection, while the test set is used for the final evaluation of the selected model.

---

## Deep Learning Models

Three deep learning approaches were investigated.

### 1. CNN from Scratch

A custom Convolutional Neural Network was implemented using PyTorch.

The network contains four convolutional blocks followed by a classification head.

#### Architecture

| Layer | Configuration |
|---|---|
| Input | 1 × 256 × 192 |
| Convolutional Block 1 | 1 → 16 channels |
| Convolutional Block 2 | 16 → 32 channels |
| Convolutional Block 3 | 32 → 64 channels |
| Convolutional Block 4 | 64 → 128 channels |
| Global pooling | Adaptive Average Pooling |
| Flatten | Feature vector |
| Dropout | 0.5 |
| Output | 4 classes |

Each convolutional block consists of:

```text
Convolution
    ↓
Batch Normalization
    ↓
ReLU
    ↓
Max Pooling
```

The classification head consists of:

```text
Adaptive Average Pooling
    ↓
Flatten
    ↓
Dropout (0.5)
    ↓
Fully Connected Layer
    ↓
4 Output Classes
```

The model contains:

**98,148 trainable parameters.**

### 2. ResNet18 — Feature Extraction

A pretrained ResNet18 architecture was investigated using transfer learning.

In this approach, the pretrained feature extractor is used to generate image representations, while the classification layer is adapted to the four ACR categories.

The experiment is tracked under:

```text
ResNet18_Feature_Extraction
```

### 3. ResNet18 — Partial Fine-Tuning

A second ResNet18 experiment investigates partial fine-tuning.

Instead of keeping the entire pretrained feature extractor frozen, selected layers are fine-tuned on the breast MRI dataset.

The experiment is tracked under:

```text
ResNet18_Partial_Fine_Tuning
```

---

## Training Configuration

The CNN from scratch was trained using the following configuration:

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input channels | 1 |
| Input dimensions | 256 × 192 |
| Number of classes | 4 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Weighted Cross Entropy |
| Dropout | 0.5 |
| Maximum epochs | 30 |
| Early stopping patience | 5 |
| Random seed | 42 |
| Model selection criterion | Validation loss |

### Weighted Cross Entropy

Weighted Cross Entropy was used to account for differences in class distribution.

This assigns different importance to the classes during training.

### Early Stopping

Early stopping monitors validation loss and stops training when the monitored metric no longer improves for the specified patience.

The best CNN checkpoint was obtained at:

**Epoch 3.**

The best validation loss was approximately:

```text
2.4630
```

The selected checkpoint is saved as:

```text
models/cnn_scratch.pt
```

---

## Model Evaluation

The models were evaluated using classification metrics.

The main evaluation metrics include:

- Accuracy
- Macro F1-score
- Weighted F1-score
- Per-class F1-score
- Confusion matrix

### Model comparison — Validation set

The following results were obtained during the validation experiments:

| Model | Validation Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| CNN from Scratch | 0.255495 | 0.254409 | 0.191608 |
| ResNet18 Feature Extraction | 0.185897 | 0.156763 | 0.162553 |
| ResNet18 Partial Fine-Tuning | 0.133700 | 0.096885 | 0.114163 |

The CNN from Scratch achieved the highest validation accuracy and macro F1-score among the three investigated approaches.

Therefore, it was selected for the final test evaluation and deployment in the Streamlit application.

### CNN validation per-class F1-score

| Category | F1-score |
|---|---:|
| ACR2 | 0.0000 |
| ACR3 | 0.0000 |
| ACR4 | 0.3446 |
| ACR5 | 0.6730 |

### Final CNN test evaluation

The selected CNN was evaluated on the independent test set containing 2,205 images.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.2286 |
| Macro F1-score | 0.0954 |
| Weighted F1-score | 0.0900 |

The test accuracy corresponds to approximately:

```text
22.86%
```

### Test confusion matrix

Rows represent the true categories, while columns represent the predicted categories.

| Actual / Predicted | ACR2 | ACR3 | ACR4 | ACR5 |
|---|---:|---:|---:|---:|
| ACR2 | 0 | 48 | 611 | 20 |
| ACR3 | 0 | 0 | 663 | 0 |
| ACR4 | 0 | 3 | 504 | 13 |
| ACR5 | 0 | 0 | 343 | 0 |

### Analysis of the test results

The test results reveal an important limitation in the selected CNN.

The model predicts ACR4 for 2,121 out of 2,205 test images:

```text
96.19% of test predictions
```

Only 504 images are correctly classified, and all these correct predictions belong to the ACR4 category.

The model fails to correctly classify ACR2, ACR3, and ACR5 in the test set.

Therefore, although the CNN achieved the best validation performance among the investigated models, its generalization performance on the test set is poor.

This demonstrates why model selection based exclusively on validation performance is not sufficient to establish real-world reliability.

---

## Model Explainability with Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) was implemented to investigate the regions of MRI images that contribute to the CNN's predictions.

The objective is to provide a visual explanation of the model's behavior.

### Implementation

Grad-CAM uses:

- Feature maps from the final convolutional layer.
- Gradients of the selected class score.
- Global average pooling of gradients to calculate feature-map weights.
- A weighted combination of feature maps.
- ReLU activation.
- Heatmap normalization and resizing.

The target convolutional layer is:

```python
model.features[12]
```

### Visualization

The explainability process produces:

1. Original MRI image.
2. Grad-CAM heatmap.
3. Heatmap overlay on the original MRI image.

The overlay makes it possible to visually inspect which regions contributed to the selected class score.

### Examples analyzed

Correctly classified examples:

| Image | Actual | Predicted |
|---|---|---|
| ACR4_14_W2_62.jpg | ACR4 | ACR4 |
| ACR4_14_W4_37.jpg | ACR4 | ACR4 |
| ACR4_14_W7_55.jpg | ACR4 | ACR4 |

Incorrectly classified examples:

| Image | Actual | Predicted |
|---|---|---|
| ACR2_25_W6_16.jpg | ACR2 | ACR4 |
| ACR3_32g_W1_2.jpg | ACR3 | ACR4 |
| ACR5_3_W3_17.jpg | ACR5 | ACR4 |

### Interpretation

The Grad-CAM analysis helps illustrate how the CNN responds to MRI images, including examples of correct and incorrect predictions.

However, Grad-CAM highlights regions that influence the model's output. It does not establish that these regions correspond to actual lesions or clinically meaningful anatomical structures.

The heatmaps are relatively coarse and should be interpreted cautiously.

The limited number of independently represented patients and the poor test performance also restrict the conclusions that can be drawn from the visual explanations.

---

## Experiment Tracking with MLflow

MLflow was integrated to organize and track the deep learning experiments.

The objective was to maintain a structured record of model configurations, evaluation metrics, and trained artifacts.

### MLflow experiment

Experiment name:

```text
Breast MRI Classification
```

Experiment ID:

```text
1
```

### Tracked runs

Three experiments were registered:

```text
CNN_From_Scratch
ResNet18_Feature_Extraction
ResNet18_Partial_Fine_Tuning
```

### Logged metrics

The following validation metrics were recorded:

- Validation accuracy.
- Validation macro F1-score.
- Validation weighted F1-score.

### Logged artifacts

The following artifacts were uploaded:

- CNN checkpoint.
- ResNet18 feature extraction checkpoint.
- ResNet18 partial fine-tuning checkpoint.
- Corresponding validation result JSON files.

Six artifacts were registered across the three runs.

### MLflow storage

The tracking database is stored locally using SQLite:

```text
mlflow.db
```

The tracking URI is configured as:

```python
sqlite:///.../mlflow.db
```

MLflow provides a convenient interface for comparing runs, inspecting logged metrics, and accessing model artifacts.

**Note:** The experiments were registered retrospectively after training. Therefore, their MLflow timestamps represent the registration process rather than necessarily representing the original training dates.

The MLflow integration documents the experiments; it does not improve model performance or guarantee complete reproducibility by itself.

---

## Streamlit Application

An interactive web application was developed using Streamlit to demonstrate the inference capabilities of the selected CNN.

The application uses a healthcare-inspired interface with a clean layout and clear presentation of results.

### Main functionalities

#### 1. MRI image upload

Users can upload an MRI image in one of the supported formats:

```text
JPG
JPEG
PNG
```

#### 2. Image preview

The uploaded image is displayed before classification.

Basic image information is also presented, including:

- Image width.
- Image height.
- Input format.

#### 3. ACR classification

After clicking the **Analyze MRI Image** button, the application:

1. Loads the selected CNN checkpoint.
2. Preprocesses the uploaded image.
3. Performs model inference.
4. Calculates the four class scores.
5. Selects the category with the highest score.

#### 4. Classification scores

The application displays the model scores for:

```text
ACR2
ACR3
ACR4
ACR5
```

The scores are calculated using Softmax:

```python
probabilities = torch.softmax(outputs, dim=1)
```

These values are model-generated scores and are not clinically calibrated probabilities.

#### 5. Grad-CAM visualization

The application generates a Grad-CAM overlay to visualize image regions that influenced the predicted class.

Both the original image and the Grad-CAM overlay are displayed.

#### 6. Model loading optimization

The model is loaded using Streamlit's resource caching:

```python
@st.cache_resource
def get_model():
    return load_model()
```

This avoids reloading the trained model every time the application reruns.

#### 7. Medical disclaimer

The interface explicitly states that the application is an academic prototype and must not be used for medical diagnosis.

---

## Project Structure

The project is organized into separate directories for data, notebooks, models, and application code.

```text
breast-mri-classification/
│
├── app/
│   ├── app.py
│   ├── model.py
│   └── grad.py
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train/
│       ├── validation/
│       ├── test/
│       ├── split_metadata.csv
│       └── preprocessing_settings.json
│
├── models/
│   └── cnn_scratch.pt
│
├── notebooks/
│   ├── 01_...ipynb
│   ├── 02_...ipynb
│   ├── 03_...ipynb
│   ├── 04_...ipynb
│   ├── 05_...ipynb
│   └── 06_...ipynb
│
├── mlruns/
│
├── mlflow.db
│
├── requirements.txt
│
└── README.md
```

The notebook filenames above are illustrative; the actual notebook names should be retained in the repository.

### Main components

| Component | Responsibility |
|---|---|
| `data/raw/` | Original MRI images |
| `data/processed/` | Preprocessed images and metadata |
| `models/` | Saved trained model checkpoints |
| `notebooks/` | Data analysis, preprocessing, training, evaluation, and tracking |
| `app/app.py` | Streamlit user interface |
| `app/model.py` | CNN architecture, checkpoint loading, and prediction |
| `app/grad.py` | Grad-CAM generation |
| `requirements.txt` | Python dependencies |
| `mlflow.db` | MLflow tracking database |

---

## Installation and Setup

### Prerequisites

- Python 3.12
- pip
- Git
- A compatible PyTorch installation
- CUDA-compatible GPU (optional)

The original development environment used Windows and Python 3.12.10.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
```

Navigate into the project directory:

```bash
cd breast-mri-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify PyTorch installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The application automatically uses CUDA when available and falls back to CPU otherwise.

---

## Running the Application

From the project root, activate the virtual environment and execute:

```bash
python -m streamlit run app/app.py
```

Streamlit opens the application in the browser.

### Using the application

1. Open the Streamlit application.
2. Upload a breast MRI image.
3. Inspect the uploaded image.
4. Click **Analyze MRI Image**.
5. View the predicted ACR category.
6. Inspect the scores for all four categories.
7. Examine the Grad-CAM overlay.

The application uses the saved checkpoint:

```text
models/cnn_scratch.pt
```

It does not retrain the CNN when performing inference.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning model development |
| Torchvision | Image transformations and model utilities |
| ResNet18 | Transfer learning experiments |
| NumPy | Numerical operations |
| Pandas | Dataset and metadata manipulation |
| Scikit-learn | Evaluation metrics and dataset utilities |
| Matplotlib | Data visualization |
| OpenCV | Heatmap processing and visualization |
| Pillow | Image loading and manipulation |
| Grad-CAM | Model explainability |
| Streamlit | Interactive web application |
| MLflow | Experiment tracking |
| SQLite | Local MLflow tracking storage |
| Jupyter Notebook | Experimental workflow and analysis |
| Git | Version control |

---

## Reproducibility

Several measures were incorporated to support reproducibility:

- A fixed random seed of 42 was used for the CNN experiment.
- Dataset splits are stored in `split_metadata.csv`.
- Image preprocessing settings are stored in `preprocessing_settings.json`.
- The trained CNN checkpoint is saved for inference.
- Model evaluation results are stored in JSON files.
- MLflow records model configurations, validation metrics, and artifacts.
- Training and inference preprocessing are kept consistent, excluding training-only augmentation.

To reproduce the inference results, the same model checkpoint, class ordering, image dimensions, and preprocessing transformations must be used.

Exact training reproducibility may additionally depend on the software versions, hardware, CUDA environment, and deterministic settings.

---

## Limitations and Challenges

The project revealed several important limitations.

### 1. Limited number of independent patients

Although the dataset contains 12,494 images, the patient-level split contains only 36 patients:

- 24 training patients.
- 6 validation patients.
- 6 test patients.

The number of independent patients is therefore much smaller than the number of image slices.

### 2. Patient-level and image-level labels

ACR classification is associated with breast-level information, while the model receives individual MRI images.

A single image slice may not contain sufficient information to represent the category assigned to the entire breast.

This creates a potential mismatch between the classification target and the information available in an individual image.

### 3. Poor generalization

The selected CNN achieved a validation accuracy of approximately 25.55%, but its independent test accuracy was only 22.86%.

Its test macro F1-score was 0.0954.

### 4. Strong prediction bias toward ACR4

The model predicted ACR4 for approximately 96.19% of test images.

It failed to correctly classify the other three categories.

Consequently, the model does not demonstrate reliable multiclass classification performance.

### 5. Limited Grad-CAM interpretation

Grad-CAM provides visual information about model activations but does not establish clinical relevance or lesion localization.

### 6. Experimental nature of the application

The Streamlit application demonstrates the technical integration of a trained deep learning model into an interactive interface.

It does not establish clinical validity, diagnostic reliability, or suitability for real-world medical use.

---

## Future Improvements

Potential directions for future research include:

- Investigating methods that explicitly account for multiple MRI slices belonging to the same breast.
- Exploring multiple-instance learning (MIL) for breast-level classification.
- Evaluating strategies to improve generalization across independent patients.
- Investigating the impact of class imbalance and patient-level data distribution.
- Exploring alternative model architectures and training strategies.
- Evaluating explainability methods with appropriate medical expertise.
- Increasing the number of independent patients in validation and test datasets.
- Conducting more comprehensive external validation before considering any clinical application.

These improvements would require additional data and careful experimental validation.

---

## Conclusion

This project presents an end-to-end experimental workflow for breast MRI classification using deep learning.

It covers dataset exploration, image preprocessing, patient-level splitting, CNN development, transfer learning experiments, model evaluation, Grad-CAM explainability, MLflow experiment tracking, and Streamlit deployment.

Among the three investigated models, the CNN from scratch achieved the best validation performance and was selected for the final test evaluation and interactive application.

However, the test results revealed substantial limitations, particularly the strong tendency to predict ACR4 and the inability to correctly classify the other categories.

These findings highlight the importance of patient-level evaluation, independent testing, and cautious interpretation of deep learning results in medical imaging.

The project therefore serves as an academic exploration of the complete machine learning lifecycle rather than a clinically validated diagnostic solution.


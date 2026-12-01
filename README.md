# Breast Histopathology Image Classification

**Dual-Backbone Ensemble Learning · Explainable AI · Breast Cancer Research**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.51-FF4B4B?logo=streamlit&logoColor=white)
![Research](https://img.shields.io/badge/Purpose-Academic%20Research-00897B)

## Research Overview

This repository presents a deep learning-based research application for binary classification of breast histopathology images. It integrates two trained convolutional neural networks, **EfficientNetV2S** and **DenseNet121**, through equal-weight probability averaging and provides visual explanations using Grad-CAM++.

The application is developed with Streamlit and TensorFlow, allowing users to upload tissue images, obtain model predictions, explore class scores, visualize explanatory heatmaps, and review reported experimental results through a minimal web interface.

### Thesis Title

**A Dual-Backbone Ensemble Framework with Grad-CAM++-Guided Weak Segmentation for Interpretable Breast Cancer Classification and Tumor Localization on Histopathological Images**

Final Year Design Project (FYDP) — B.Sc. in Computer Science and Engineering  
Department of Computer Science and Engineering  
Daffodil International University, Dhaka, Bangladesh

## Key Features

- Binary classification: benign and malignant breast tissue images.
- Pre-trained EfficientNetV2S and DenseNet121 ensemble with no retraining required for inference.
- Interactive image upload, image preview, and image replacement.
- Circular model score indicator and class score bars.
- Grad-CAM++ explanation overlay with PNG download.
- Performance dashboard with reported evaluation metrics and confusion matrices.
- Cached model loading and CPU-based inference.
- Responsive Streamlit interface with Manrope typography.

## Framework Architecture

```mermaid
flowchart TD
    A[Histopathology Image] --> B[RGB conversion and 224 x 224 resizing]
    B --> C[Normalization: I / 255]
    C --> D[EfficientNetV2S]
    C --> E[DenseNet121]
    D --> F[Equal-weight probability averaging]
    E --> F
    F --> G{Malignant score >= 0.285?}
    G -->|Yes| H[Malignant]
    G -->|No| I[Benign]
    D --> J[Grad-CAM++]
    E --> J
    H --> J
    I --> J
    J --> K[Ensemble explanation overlay]
```

Both backbones were initialized with ImageNet weights during training and fine-tuned using a two-stage training protocol. Their classification heads consist of global average pooling, batch normalization, dropout (0.20), and a two-class softmax layer.

The ensemble malignant score is calculated as:

$$p_{ensemble} = \\frac{p_{EfficientNetV2S} + p_{DenseNet121}}{2}$$

The predicted class is malignant when the ensemble malignant score is greater than or equal to **0.285**; otherwise, it is benign. This threshold was selected using validation-set F1 optimization. A score within 0.10 of the threshold triggers an uncertainty warning.

Grad-CAM++ maps from both models are averaged and normalized to produce an explanation overlay for the predicted class. The thesis additionally investigates weakly supervised U-Net segmentation using Grad-CAM++ pseudo-masks; U-Net inference is not part of this web application.

## Dataset

The models were developed using the **BreaKHis** breast cancer histopathology dataset, containing 7,909 H&E-stained RGB images from 82 patients at four magnification levels: 40×, 100×, 200×, and 400×.

### Patient-Level Data Split

| Partition | Benign | Malignant | Total |
|---|---:|---:|---:|
| Training | 1,475 | 3,230 | 4,705 |
| Validation | 261 | 570 | 831 |
| Testing | 744 | 1,629 | 2,373 |
| **Total** | **2,480** | **5,429** | **7,909** |

The split was performed at patient level, with no shared patients between the training and test sets. Classification and reported performance are image-level, not patient-level diagnoses.

## Experimental Results

**Patient-Level Split · 2,373 Test Images**

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNetV2S | 0.9452 | 0.9783 | 0.9411 | 0.9543 | 0.9593 | 0.9871 |
| DenseNet121 | 0.9600 | 0.9910 | 0.9503 | 0.9812 | 0.9702 | 0.9943 |
| Proposed Ensemble | **0.9701** | 0.9738 | **0.9828** | 0.9422 | **0.9783** | **0.9955** |

### Confusion Matrices

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| EfficientNetV2S | 710 | 34 | 96 | 1,533 |
| DenseNet121 | 730 | 14 | 81 | 1,548 |
| Proposed Ensemble | 701 | 43 | 28 | 1,601 |

The ensemble achieved a reported accuracy of **97.01%**, sensitivity of **98.28%**, and ROC-AUC of **0.9955**. The individual backbones were evaluated at threshold 0.50, while the ensemble used the validation-selected threshold 0.285; this affects direct comparisons of sensitivity and specificity. Results represent one experimental run (seed 42), not an average across repeated trials.

### Ensemble Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Benign | 0.9616 | 0.9422 | 0.9518 |
| Malignant | 0.9738 | 0.9828 | 0.9783 |
| Macro average | 0.9677 | 0.9625 | 0.9651 |
| Weighted average | 0.9700 | 0.9701 | 0.9700 |

All metrics are reproduced from the supplied thesis results, not independently recomputed or externally validated.

## Repository Structure

```text
breast-histopathology-classification/
├── .streamlit/
│   └── config.toml
├── models/
│   ├── efficientnetv2s/
│   │   └── best.weights.h5
│   └── densenet121/
│       └── best.weights.h5
├── sample_images/
│   ├── benign/
│   └── malignant/
├── app.py
├── model.py
├── inference.py
├── run_config.json
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Streamlit interface, image upload, results, heatmap download, performance, and about sections. |
| `model.py` | Reconstruction of the trained classifier architectures. |
| `inference.py` | Preprocessing, model loading, ensemble prediction, and Grad-CAM++ generation. |
| `run_config.json` | Original training configuration. |
| `models/` | Trained HDF5 weight files. |
| `sample_images/` | Labeled demonstration images, provided separately from training data. |
| `.gitattributes` | Git LFS tracking configuration for H5 files. |

## Installation and Local Execution

### Prerequisites

- Python 3.11 recommended
- Git and Git LFS
- Conda or a Python virtual environment
- Both original trained weight files

### 1. Clone the Repository

Replace `YOUR_USERNAME` and `YOUR_REPOSITORY` with the repository's actual GitHub owner and name.

```bash
git lfs install
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
git lfs pull
```

### 2. Create the Environment

```bash
conda create -n breast-ai python=3.11 -y
conda activate breast-ai
python -m pip install -r requirements.txt
```

### 3. Verify the Model Weights

```bash
du -h models/*/*.h5
```

Ensure that both original weight files are present at the paths shown above. These are weights-only files and are loaded into reconstructed model architectures. No retraining or ImageNet download is required.

### 4. Launch the Application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Application Usage

1. Open the **Analysis** tab.
2. Upload a JPG, JPEG, or PNG histopathology image (up to 10 MB).
3. Click **Analyze image** to run ensemble inference.
4. Review the predicted class, model score, and class score bars.
5. View and optionally download the Grad-CAM++ overlay.
6. Select **Change image** to analyze another sample.

The `sample_images/benign/` and `sample_images/malignant/` directories are intended for manual demonstration uploads. The application does not automatically display their contents.

## Deployment on Streamlit Community Cloud

Push the repository to GitHub with the H5 weight files tracked by Git LFS. Then visit [Streamlit Community Cloud](https://share.streamlit.io/), connect the GitHub repository, select the `main` branch and `app.py` as the entry point, and choose Python 3.11 if available.

Cloud deployment is subject to Git LFS storage/bandwidth quotas and Streamlit runtime memory limits. Successful local inference does not guarantee sufficient cloud resources.

**Live application:** _Add the deployed Streamlit URL here._

## Research Team

| Role | Name |
|---|---|
| Student | Abdey Rabby |
| Student | Jannatun Naima Jannat |
| Supervisor | Md Assaduzzaman |
| Co-supervisor | Raja Tariqul Hasan Tusher |

Department of Computer Science and Engineering, Daffodil International University.

## Research Limitations and Responsible Use

- The framework was developed using a single dataset with class imbalance and a single experimental partition; generalization to other institutions, scanners and staining protocols is untested.
- Model scores are not calibrated clinical probabilities.
- Grad-CAM++ heatmaps show model attention, not expert-verified tumor boundaries.
- The framework is an academic research prototype and has not been clinically validated. It is not a medical device and must not be used for diagnosis or treatment decisions.
- Only use images that are appropriately de-identified and authorized for research or redistribution.

## Citation and Licensing

If referencing this work, acknowledge the thesis title and research team listed above. A publication link or DOI has not been supplied.

A repository license has not been specified. Confirm permission to distribute the trained weights, source code, and example images before publishing; dataset images remain subject to their original terms. Public availability does not itself grant reuse rights.

---

<p align="center">© 2026 · Research and educational purposes only.</p>

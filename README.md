# Phishing Website Detection Using Interpretable Logistic Regression

A group cybersecurity project investigating URL-based and webpage-related indicators to classify phishing and legitimate websites using **Binary Logistic Regression**, benchmarked against standard baseline models with statistical significance testing, feature analysis, and probability calibration.

## Overview
Phishing attacks rely on deceptive URLs, domain traits, certificate behavior, and webpage signals to impersonate legitimate services. This project models phishing website detection as a **binary classification** problem using **Logistic Regression** to estimate phishing probabilities while preserving model interpretability through feature coefficients and odds ratios.

## Dataset
- **Dataset:** UCI Machine Learning Repository — *Phishing Websites Dataset* (`https://archive.ics.uci.edu/dataset/327/phishing+websites`)
- **Scale & Structure:** 11,055 website instances with 30 features representing URL structure, domain attributes, HTTPS usage, and webpage characteristics (typically encoded as `-1`, `0`, and `1`, mapped to binary targets for modeling).
- **Duplicate Handling:** The dataset contains duplicate records (e.g., 5,206 duplicates out of 11,055 records). Removing duplicates before splitting helps prevent data leakage between training and test sets (`DROP_DUPLICATES` in `phishing_detection.py` controls this behavior).
- **Citation:** Please cite the original UCI *Phishing Websites Dataset* (UCI ID: `327`) when referencing this dataset in academic reports or papers.

## Methodology & Evaluation Pipeline
- **Exploratory Data Analysis & Preprocessing:** Class distribution check, missing-value and duplicate inspection, stratified `80:20` train-test split, and feature standardization (`StandardScaler`).
- **Feature Selection:** Evaluated using correlation analysis (including pairs above `0.8`), mutual information ranking, and L1-regularized logistic regression.
- **Models & Extensions:**
  - **Main Model:** L2-regularized Logistic Regression
  - **Extensions:** L1 regularization, class-weighted Logistic Regression (`class_weight="balanced"`), URL × HTTPS interaction terms, and probability calibration (`CalibratedClassifierCV` with Brier score and calibration curve)
  - **Baselines:** Majority-class classifier, Decision Tree, Random Forest, and RBF Support Vector Machine (SVM)
- **Validation & Statistical Testing:** 5-fold stratified cross-validation and held-out test set evaluation using Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, False Positive Rate (FPR), and False Negative Rate (FNR), along with **McNemar's test** comparing Logistic Regression and Decision Tree.

## Repository Structure
```text
.
├── Phishing_Project/
│   ├── phishing_detection.py
│   └── results/
│       ├── calibration_curve.png
│       ├── class_distribution.png
│       ├── coefficients.csv
│       ├── confusion_matrix.png
│       ├── correlation_heatmap.png
│       ├── cv_results.csv
│       ├── feature_selection.csv
│       ├── mutual_information.png
│       ├── roc_curves.png
│       ├── test_results.csv
│       └── top_coefficients.png
├── LICENSE
└── README.md

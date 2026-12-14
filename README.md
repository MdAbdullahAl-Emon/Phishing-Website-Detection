<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Cascadia+Code&weight=800&size=38&duration=1800&pause=600&color=FF1E27&center=true&vCenter=true&repeat=true&width=950&height=105&lines=Phishing+Website+Detection;Using+Interpretable+Logistic+Regression;" alt="Phishing Website Detection Using Interpretable Logistic Regression" />
</p>

A group cybersecurity research and implementation project investigating URL-based and webpage-related indicators to classify phishing and legitimate websites using **Binary Logistic Regression**, benchmarked against baseline classifiers with statistical significance testing, feature analysis, and probability calibration.

## Overview
Phishing attacks rely on deceptive URL patterns, domain attributes, SSL/TLS certificate indicators, and webpage behavior to impersonate legitimate services. While ensemble and kernel methods often achieve high accuracy, **Logistic Regression** provides transparent coefficients and odds ratios that help explain *why* a website is flagged as phishing—making it valuable for interpretable cybersecurity analysis.

## Dataset
- **Source:** UCI Machine Learning Repository — *Phishing Websites Dataset* (`https://archive.ics.uci.edu/dataset/327/phishing+websites`)
- **Structure & Scale:** 11,055 website records with 30 indicators spanning URL structure, domain properties, HTTPS usage, and webpage characteristics (typically encoded as `-1`, `0`, and `1`, mapped to binary labels for modeling).
- **Duplicate Records & Data Leakage Prevention:** The raw dataset contains 5,206 duplicate rows out of 11,055 records. Removing duplicates prior to train-test splitting prevents duplicate samples from appearing in both training and testing sets (`DROP_DUPLICATES` in `Phishing_Project/phishing_detection.py` controls whether duplicates are dropped or retained).
- **Citation:** Please cite the original UCI *Phishing Websites Dataset* (UCI ID: `327`) when using this dataset in academic reports or papers.

## Methodology & Evaluation Pipeline
- **Exploratory Data Analysis & Preprocessing:** Class balance inspection, missing-value and duplicate checks, stratified `80:20` train-test split, and feature standardization (`StandardScaler`).
- **Feature Selection:** Evaluated across three complementary approaches:
  - Correlation analysis (identifying highly correlated pairs above `0.8`)
  - Mutual Information scoring (`mutual_info_classif`)
  - L1-regularized Logistic Regression sparsity check
- **Models & Extensions:**
  - **Primary Interpretable Model:** L2-regularized Logistic Regression
  - **Extensions:** L1 regularization, class-weighted Logistic Regression (`class_weight="balanced"`), URL × HTTPS interaction terms, and probability calibration (`CalibratedClassifierCV` with Brier score and reliability/calibration curve)
  - **Baselines:** Majority-class classifier (`DummyClassifier`), Decision Tree, Random Forest, and RBF Support Vector Machine (SVM)
- **Validation & Statistical Testing:** Evaluated via `5-fold` stratified cross-validation and held-out test set performance using Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, False Positive Rate (FPR), and False Negative Rate (FNR), alongside **McNemar's test** comparing Logistic Regression and Decision Tree.

## Key Takeaways from Experiments
- **Model Trade-off:** Logistic Regression achieves roughly **92%** cross-validation accuracy with clear feature interpretability, whereas Random Forest (~**94.7%**) and RBF SVM (~**93.9%**) attain higher accuracy at the cost of lower interpretability.
- **Statistical Comparison:** McNemar's test comparing Logistic Regression and Decision Tree shows no statistically significant difference at the `0.05` significance level (`p ≈ 0.41`).
- **Probability Calibration:** Brier scores remain nearly unchanged between uncalibrated and calibrated predictions (around `0.0590` vs. `0.0589`).
- **Prominent Indicators:** Features such as `Prefix_Suffix`, `URL_of_Anchor`, and `SSLfinal_State` stand out among the key indicators separating phishing and legitimate sites.


## Key Visuals
### Model Comparison (ROC Curves)

<img width="960" height="720" alt="roc_curves" src="https://github.com/user-attachments/assets/26dea033-8622-41a9-a71d-23db40e64b9f" />

Shows ROC curves and AUC scores across evaluated classifiers (`Random Forest` ~ `0.99`, `LogReg L2` ~ `0.98`, `SVM RBF` ~ `0.98`, and `Decision Tree` ~ `0.92`). It illustrates how **Logistic Regression (L2)** maintains strong discrimination while remaining transparent and interpretable compared to ensemble and kernel models.

### Top Feature Coefficients (Logistic Regression)

<img width="1200" height="900" alt="top_coefficients" src="https://github.com/user-attachments/assets/e0dec23d-627d-4716-9b80-8a3d299317a4" />

Displays the most influential positive and negative coefficients from the L2-regularized Logistic Regression model. Red bars indicate indicators pushing predictions toward **Phishing**, while green bars indicate indicators associated with **Legitimate** websites (with indicators such as `Prefix_Suffix`, `URL_of_Anchor`, and `SSLfinal_State` standing out prominently).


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
├── .gitignore
├── LICENSE
└── README.md
---

<h2 align="center">👥 Project Contributors</h2>

<div align="center">

| Contributor | Student ID | Role |
| :---: | :---: | :---: |
| **Md. Abdullah Al Emon** | `2024-3-60-324` | Team Member |
| **Md. Shakib Hossan** | `2024-3-60-676` | Implementation, Repository & Analysis |
| **Meheno Hossain Adif** | `2024-3-60-731` | Team Member |
| **Subaita Reza** | `2024-1-60-142` | Team Member |

</div>

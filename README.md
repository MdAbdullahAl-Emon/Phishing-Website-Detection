<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Cascadia+Code&weight=800&size=38&duration=1800&pause=600&color=FF1E27&center=true&vCenter=true&repeat=true&width=950&height=105&lines=Phishing+Website+Detection;Using+Interpretable+Logistic+Regression;" alt="Phishing Website Detection Using Interpretable Logistic Regression" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Model-Logistic%20Regression-FF1E27?style=for-the-badge" alt="Logistic Regression" />
  <img src="https://img.shields.io/badge/Domain-Cybersecurity-0A66C2?style=for-the-badge" alt="Cybersecurity" />
  <img src="https://img.shields.io/badge/Dataset-UCI%20%23327-2EA44F?style=for-the-badge" alt="UCI Dataset" />
</p>

<p align="center">
  A group cybersecurity research and implementation project that classifies phishing and legitimate websites using <b>Binary Logistic Regression</b>, benchmarked against baseline classifiers with statistical significance testing, feature analysis, and probability calibration.
</p>

---

## 📑 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Methodology & Evaluation Pipeline](#-methodology--evaluation-pipeline)
- [Key Results](#-key-results)
- [Key Visuals](#-key-visuals)
- [Repository Structure](#-repository-structure)
- [How to Run](#-how-to-run)
- [Project Contributors](#-project-contributors)

---

## 🔎 Overview
Phishing attacks rely on deceptive URL patterns, domain attributes, SSL/TLS certificate indicators, and webpage behavior to impersonate legitimate services. While ensemble and kernel methods often achieve high accuracy, **Logistic Regression** provides transparent coefficients and odds ratios that help explain *why* a website is flagged as phishing, which makes it valuable for interpretable cybersecurity analysis.

---

## 🗂 Dataset
| Item | Details |
|---|---|
| **Source** | UCI Machine Learning Repository, *Phishing Websites Dataset* ([link](https://archive.ics.uci.edu/dataset/327/phishing+websites)) |
| **Records** | 11,055 websites |
| **Features** | 30 indicators (URL structure, domain properties, HTTPS usage, webpage characteristics), encoded as `-1`, `0`, `1` |
| **Target** | Phishing vs. Legitimate (mapped to binary labels for modeling) |
| **Duplicates** | 5,206 duplicate rows detected |

> **Data leakage prevention:** Duplicate rows are removed before the train-test split so identical samples never appear in both sets. The `DROP_DUPLICATES` flag in `Phishing_Project/phishing_detection.py` controls whether duplicates are dropped or retained.

> **Citation:** Please cite the original UCI *Phishing Websites Dataset* (UCI ID: `327`) when using this dataset in academic reports or papers.

---

## ⚙️ Methodology & Evaluation Pipeline

| Stage | What we did |
|---|---|
| **EDA & Preprocessing** | Class balance inspection, missing-value and duplicate checks, stratified `80:20` train-test split, feature standardization (`StandardScaler`) |
| **Feature Selection** | Correlation analysis (pairs above `0.8`), Mutual Information (`mutual_info_classif`), L1-regularized Logistic Regression sparsity check |
| **Primary Model** | L2-regularized Logistic Regression |
| **Extensions** | L1 regularization, class-weighted LR (`class_weight="balanced"`), URL × HTTPS interaction terms, probability calibration (`CalibratedClassifierCV`, Brier score, calibration curve) |
| **Baselines** | Majority-class (`DummyClassifier`), Decision Tree, Random Forest, RBF SVM |
| **Validation** | `5-fold` stratified cross-validation and held-out test set |
| **Metrics** | Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, FPR, FNR |
| **Statistical Test** | McNemar's test (Logistic Regression vs. Decision Tree) |

---

## 📊 Key Results

### 5-Fold Cross-Validation (mean on training set)
| Model | Accuracy | F1-score | ROC-AUC |
|---|:---:|:---:|:---:|
| Logistic Regression (L2) | 0.9199 | 0.9218 | 0.9753 |
| Logistic Regression (L1) | 0.9201 | 0.9220 | 0.9753 |
| Logistic Regression (balanced) | 0.9192 | 0.9209 | 0.9753 |
| Logistic Regression (L2 + interactions) | 0.9192 | 0.9209 | 0.9752 |
| Decision Tree | 0.9205 | 0.9225 | 0.9263 |
| SVM (RBF) | 0.9387 | 0.9398 | 0.9824 |
| **Random Forest** | **0.9468** | **0.9482** | **0.9884** |

### Takeaways
- **Model Trade-off:** Logistic Regression reaches roughly **92%** cross-validation accuracy with clear feature interpretability, while Random Forest (~**94.7%**) and RBF SVM (~**93.9%**) achieve higher accuracy at the cost of interpretability.
- **Statistical Comparison:** McNemar's test (Logistic Regression vs. Decision Tree) shows no statistically significant difference at the `0.05` level (`p ≈ 0.41`).
- **Probability Calibration:** Brier scores are nearly unchanged between uncalibrated and calibrated predictions (`0.0590` vs. `0.0589`).
- **Prominent Indicators:** `Prefix_Suffix`, `URL_of_Anchor`, and `SSLfinal_State` are the strongest indicators separating phishing and legitimate sites.

---

## 🖼 Key Visuals

### Model Comparison (ROC Curves)

<p align="center">
  <img width="640" alt="roc_curves" src="https://github.com/user-attachments/assets/26dea033-8622-41a9-a71d-23db40e64b9f" />
</p>

ROC curves and AUC scores across the evaluated classifiers (`Random Forest` ~ `0.99`, `LogReg L2` ~ `0.98`, `SVM RBF` ~ `0.98`, `Decision Tree` ~ `0.92`). **Logistic Regression (L2)** keeps strong discrimination while remaining transparent and interpretable compared to ensemble and kernel models.

### Top Feature Coefficients (Logistic Regression)

<p align="center">
  <img width="720" alt="top_coefficients" src="https://github.com/user-attachments/assets/e0dec23d-627d-4716-9b80-8a3d299317a4" />
</p>

The most influential coefficients from the L2-regularized model. Red bars push predictions toward **Phishing**, green bars toward **Legitimate** websites, with `Prefix_Suffix`, `URL_of_Anchor`, and `SSLfinal_State` standing out prominently.

---

## 📁 Repository Structure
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
```

---

## 🚀 How to Run
```bash
pip install pandas numpy scikit-learn statsmodels seaborn matplotlib scipy ucimlrepo
```
1. Place the dataset file (`Training Dataset.arff` or `phishing.csv`) in the same folder as `phishing_detection.py`. If no file is found, the script tries to download the dataset from UCI automatically.
2. Run the script:
   ```bash
   python Phishing_Project/phishing_detection.py
   ```
3. All tables and figures are saved in the `results/` folder.

---

## 👥 Project Contributors

<div align="center">

| # | Name | Student ID | Role |
|:-:|:-----|:----------:|:----:|
| 1 | **Md. Abdullah Al Emon** | `2024-3-60-324` | Team Member |
| 2 | **Md. Shakib Hossan** | `2024-3-60-676` | Team Member |
| 3 | **Meheno Hossain Adif** | `2024-3-60-731` | Team Member |
| 4 | **Subaita Reza** | `2024-1-60-142` | Team Member |

</div>

<p align="center">
  <i>If you find this project useful, consider giving it a ⭐</i>
</p>

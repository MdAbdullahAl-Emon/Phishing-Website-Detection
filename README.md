<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Cascadia+Code&weight=800&size=38&duration=1800&pause=600&color=FF1E27&center=true&vCenter=true&repeat=true&width=950&height=105&lines=Phishing+Website+Detection;Using+Interpretable+Logistic+Regression;" alt="Phishing Website Detection Using Interpretable Logistic Regression" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Model-Logistic%20Regression-FF1E27?style=for-the-badge" alt="Logistic Regression" />
  <img src="https://img.shields.io/badge/Domain-Cybersecurity-0A66C2?style=for-the-badge" alt="Cybersecurity" />
  <img src="https://img.shields.io/badge/Dataset-UCI%20%23327-2EA44F?style=for-the-badge" alt="UCI Dataset" />
</p>

<p align="center">
  <b>A group cybersecurity research and implementation project</b> that classifies websites as <i>phishing</i> or <i>legitimate</i> using <b>Binary Logistic Regression</b>, benchmarked against baseline classifiers with statistical significance testing, feature analysis, and probability calibration.
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-problem--novelty">Novelty</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-methodology">Methodology</a> •
  <a href="#-results">Results</a> •
  <a href="#-limitations--ethics">Ethics</a> •
  <a href="#-how-to-run">Run</a> •
  <a href="#-project-contributors">Team</a>
</p>

---

## 🔎 Overview
Phishing attacks rely on deceptive URL patterns, domain attributes, SSL/TLS certificate indicators, and webpage behavior to impersonate legitimate services. Ensemble and kernel methods often achieve high accuracy, but **Logistic Regression** offers transparent coefficients and odds ratios that explain *why* a website is flagged as phishing, which makes it valuable for interpretable cybersecurity analysis.

| 🎯 Goal | 🧠 Model | 📦 Data | 📈 Highlight |
|:---:|:---:|:---:|:---:|
| Detect phishing websites | Binary Logistic Regression | UCI Phishing Websites (11,055 records, 30 features) | ~92% CV accuracy with full interpretability |

---

## 💡 Problem & Novelty
The task is to identify whether a website is legitimate or phishing from its URL and webpage-related characteristics. The novelty lies in investigating the **importance of URL-based and webpage-related features** and evaluating the effectiveness of an **interpretable classification model** for cybersecurity applications. The model estimates the probability that a website belongs to the phishing category.

**Regression type:** Binary Logistic Regression (target: phishing vs. legitimate).

---

## 🗂 Dataset
| Item | Details |
|---|---|
| **Source** | UCI Machine Learning Repository, [*Phishing Websites Dataset*](https://archive.ics.uci.edu/dataset/327/phishing+websites) (ID `327`) |
| **Records** | 11,055 websites |
| **Features** | 30 indicators: URL length, IP address usage, URL shortening, redirection, domain registration information, HTTPS usage, and other webpage-related indicators (encoded as `-1`, `0`, `1`) |
| **Target** | Phishing vs. Legitimate, mapped to binary labels |
| **Duplicates** | 5,206 duplicate rows detected |

> **Data leakage prevention:** Duplicate rows are removed before the train-test split so identical samples never appear in both sets. The `DROP_DUPLICATES` flag in `Phishing_Project/phishing_detection.py` controls whether duplicates are dropped or retained.

> **Citation:** Please cite the original UCI *Phishing Websites Dataset* (UCI ID: `327`) when using this data in academic work.

---

## ⚙️ Methodology

```mermaid
flowchart LR
    A[UCI Dataset<br/>11,055 x 30] --> B[EDA &<br/>Preprocessing]
    B --> C[Feature Selection<br/>Corr + MI + L1]
    C --> D[Stratified<br/>80:20 Split]
    D --> E[Logistic Regression<br/>L2 + Extensions]
    D --> F[Baselines<br/>DT, RF, SVM, Majority]
    E --> G[5-Fold CV &<br/>Test Evaluation]
    F --> G
    G --> H[McNemar Test<br/>Calibration<br/>Interpretation]
```

<details open>
<summary><b>🧹 Preprocessing & Feature Selection</b></summary>

- Class distribution, missing-value, and duplicate checks; encoding check of categorical and numerical indicators
- Feature standardization with `StandardScaler`
- Three complementary selection methods:
  - **Correlation analysis**: highly correlated pairs above `0.8` are identified and redundant predictors removed
  - **Mutual Information**: ranking with `mutual_info_classif`
  - **L1-regularized Logistic Regression**: sparsity check of coefficients
</details>

<details open>
<summary><b>🤖 Models & Extensions</b></summary>

| Category | Models |
|---|---|
| **Primary model** | L2-regularized Logistic Regression |
| **Extensions** | L1 regularization, class-weighted LR (`class_weight="balanced"`), URL × HTTPS interaction terms, probability calibration (`CalibratedClassifierCV`, Brier score, calibration curve) |
| **Baselines** | Majority-class (`DummyClassifier`), Decision Tree, Random Forest, RBF Support Vector Machine |
</details>

<details open>
<summary><b>📏 Evaluation</b></summary>

- Stratified `80:20` train-test split and `5-fold` stratified cross-validation
- Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix
- False-positive and false-negative rate analysis
- **McNemar's test** comparing Logistic Regression with Decision Tree
</details>

---

## 📊 Results

### 5-Fold Cross-Validation (mean over training folds)
| Model | Accuracy | F1-score | ROC-AUC |
|:---|:---:|:---:|:---:|
| Logistic Regression (L2) | 0.9199 | 0.9218 | 0.9753 |
| Logistic Regression (L1) | 0.9201 | 0.9220 | 0.9753 |
| Logistic Regression (balanced) | 0.9192 | 0.9209 | 0.9753 |
| Logistic Regression (L2 + interactions) | 0.9192 | 0.9209 | 0.9752 |
| Decision Tree | 0.9205 | 0.9225 | 0.9263 |
| SVM (RBF) | 0.9387 | 0.9398 | 0.9824 |
| **Random Forest** | **0.9468** | **0.9482** | **0.9884** |

### Key Takeaways
| 🔍 Finding | Detail |
|---|---|
| **Model trade-off** | Logistic Regression reaches roughly **92%** CV accuracy with clear interpretability; Random Forest (~**94.7%**) and RBF SVM (~**93.9%**) are more accurate but less interpretable |
| **Statistical test** | McNemar's test (LR vs. Decision Tree) shows no significant difference at `0.05` (`p ≈ 0.41`) |
| **Calibration** | Brier score nearly unchanged: `0.0590` (uncalibrated) vs. `0.0589` (calibrated) |
| **Top indicators** | `Prefix_Suffix`, `URL_of_Anchor`, and `SSLfinal_State` are the strongest phishing indicators |

### 🖼 Key Visuals

<table>
  <tr>
    <td align="center"><b>Model Comparison (ROC Curves)</b></td>
    <td align="center"><b>Top Feature Coefficients</b></td>
  </tr>
  <tr>
    <td><img alt="roc_curves" src="https://github.com/user-attachments/assets/26dea033-8622-41a9-a71d-23db40e64b9f" /></td>
    <td><img alt="top_coefficients" src="https://github.com/user-attachments/assets/e0dec23d-627d-4716-9b80-8a3d299317a4" /></td>
  </tr>
  <tr>
    <td>AUC: Random Forest ~ <code>0.99</code>, LogReg L2 ~ <code>0.98</code>, SVM RBF ~ <code>0.98</code>, Decision Tree ~ <code>0.92</code>. Logistic Regression keeps strong discrimination while staying transparent.</td>
    <td>Red bars push predictions toward <b>Phishing</b>, green bars toward <b>Legitimate</b>. <code>Prefix_Suffix</code>, <code>URL_of_Anchor</code>, and <code>SSLfinal_State</code> stand out.</td>
  </tr>
</table>

---

## ⚠️ Limitations & Ethics
- **Limitations:** Phishing techniques evolve, so a model trained on historical website patterns may not recognize newly developed attacks.
- **Ethics & Privacy:** The project uses an existing academic dataset and does not require interacting with actual phishing websites. It is focused on **defensive cybersecurity research**.

## 🔁 Reproducibility
The original UCI dataset is cited, and the Python code, feature-selection results, preprocessing steps, and evaluation metrics are shared in this repository.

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
python Phishing_Project/phishing_detection.py
```
Place the dataset file (`Training Dataset.arff` or `phishing.csv`) next to the script. If none is found, the script tries to download it from UCI automatically. All tables and figures are saved in the `results/` folder.

---

## 📝 Paper Outline
`Abstract` → `Introduction` → `Related Work` → `Dataset Description` → `Preprocessing & Feature Engineering` → `Logistic Regression Methodology` → `Experimental Evaluation` → `Results & Baseline Comparisons` → `Discussion (important phishing indicators)` → `Conclusion` → `References`

**Target venues:** IEEE International Conference on Cyber Security and Resilience · IEEE International Conference on Cyber Security and Cloud Computing

**Keywords:** `Phishing detection` · `Cybersecurity` · `Logistic regression` · `Website classification`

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

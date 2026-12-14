<p align="center">
  <img src="header.svg" width="100%" alt="Phishing Website Detection" />
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Cascadia+Code&weight=700&size=22&duration=2500&pause=700&color=FF1E27&center=true&vCenter=true&repeat=true&width=800&height=45&lines=Cybersecurity+%2B+Machine+Learning;Explainable+URL+and+Webpage+Analysis;Logistic+Regression+vs.+RF+%7C+SVM+%7C+Decision+Tree" alt="typing" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/NumPy-Math-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Cybersecurity-Research-0A66C2?style=for-the-badge&logo=hackthebox&logoColor=white" alt="Cybersecurity" />
  <img src="https://img.shields.io/badge/Dataset-UCI%20%23327-2EA44F?style=for-the-badge" alt="UCI" />
</p>

<p align="center">
  <b>A group cybersecurity research and implementation project</b> that classifies websites as <i>phishing</i> or <i>legitimate</i> using <b>Binary Logistic Regression</b>, benchmarked against baseline classifiers with statistical significance testing, feature analysis, and probability calibration.
</p>

<p align="center">
  <a href="#-overview"><b>Overview</b></a> &nbsp;•&nbsp;
  <a href="#-problem--novelty"><b>Novelty</b></a> &nbsp;•&nbsp;
  <a href="#-dataset"><b>Dataset</b></a> &nbsp;•&nbsp;
  <a href="#%EF%B8%8F-methodology"><b>Methodology</b></a> &nbsp;•&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;•&nbsp;
  <a href="#-visual-gallery"><b>Gallery</b></a> &nbsp;•&nbsp;
  <a href="#%EF%B8%8F-limitations--ethics"><b>Ethics</b></a> &nbsp;•&nbsp;
  <a href="#-how-to-run"><b>Run</b></a> &nbsp;•&nbsp;
  <a href="#-project-contributors"><b>Team</b></a>
</p>

<br/>

<table align="center">
  <tr>
    <td align="center" width="200"><h1>11,055</h1><sub><b>WEBSITE RECORDS</b></sub></td>
    <td align="center" width="200"><h1>30</h1><sub><b>FEATURES</b></sub></td>
    <td align="center" width="200"><h1>~92%</h1><sub><b>LOGREG CV ACCURACY</b></sub></td>
    <td align="center" width="200"><h1>0.975</h1><sub><b>LOGREG ROC-AUC</b></sub></td>
  </tr>
</table>

<br/>

## 🔎 Overview
Phishing attacks rely on deceptive URL patterns, domain attributes, SSL/TLS certificate indicators, and webpage behavior to impersonate legitimate services. Ensemble and kernel methods often achieve high accuracy, but **Logistic Regression** offers transparent coefficients and odds ratios that explain *why* a website is flagged as phishing, which makes it valuable for interpretable cybersecurity analysis.

<table>
  <tr>
    <td align="center">🎯<br/><b>Goal</b><br/><sub>Detect phishing websites from URL and webpage indicators</sub></td>
    <td align="center">🧠<br/><b>Model</b><br/><sub>Binary Logistic Regression (L2) with extensions</sub></td>
    <td align="center">📊<br/><b>Benchmark</b><br/><sub>Decision Tree, Random Forest, SVM, Majority-class</sub></td>
    <td align="center">🔬<br/><b>Analysis</b><br/><sub>McNemar test, calibration, odds-ratio interpretation</sub></td>
  </tr>
</table>

---

## 💡 Problem & Novelty
The task is to identify whether a website is legitimate or phishing from its URL and webpage-related characteristics. The novelty lies in investigating the **importance of URL-based and webpage-related features** and evaluating the effectiveness of an **interpretable classification model** for cybersecurity applications. The model estimates the probability that a website belongs to the phishing category.

> **Regression type:** Binary Logistic Regression (target: phishing vs. legitimate)

---

## 🗂 Dataset
| Item | Details |
|:---|:---|
| 🏛 **Source** | UCI Machine Learning Repository, [*Phishing Websites Dataset*](https://archive.ics.uci.edu/dataset/327/phishing+websites) (ID `327`) |
| 🌐 **Records** | 11,055 websites |
| 🧩 **Features** | 30 indicators: URL length, IP address usage, URL shortening, redirection, domain registration information, HTTPS usage, and other webpage-related indicators (encoded as `-1`, `0`, `1`) |
| 🎯 **Target** | Phishing vs. Legitimate, mapped to binary labels |
| ♻️ **Duplicates** | 5,206 duplicate rows detected |

> [!IMPORTANT]
> **Data leakage prevention:** Duplicate rows are removed before the train-test split so identical samples never appear in both sets. The `DROP_DUPLICATES` flag in the `Phishing_Project/phishing_detection.ipynb` notebook controls whether duplicates are dropped or retained.

> [!NOTE]
> **Citation:** Please cite the original UCI *Phishing Websites Dataset* (UCI ID: `327`) when using this data in academic work.

---

## ⚙️ Methodology

```mermaid
flowchart LR
    A[UCI Dataset<br/>11,055 x 30] --> B[EDA and<br/>Preprocessing]
    B --> C[Feature Selection<br/>Corr + MI + L1]
    C --> D[Stratified<br/>80:20 Split]
    D --> E[Logistic Regression<br/>L2 + Extensions]
    D --> F[Baselines<br/>DT, RF, SVM, Majority]
    E --> G[5-Fold CV and<br/>Test Evaluation]
    F --> G
    G --> H[McNemar Test<br/>Calibration<br/>Interpretation]
    style A fill:#0A66C2,color:#fff,stroke:none
    style E fill:#FF1E27,color:#fff,stroke:none
    style H fill:#2EA44F,color:#fff,stroke:none
```

<details open>
<summary><b>🧹 Preprocessing & Feature Selection</b></summary>
<br/>

- Class distribution, missing-value, and duplicate checks; encoding check of categorical and numerical indicators
- Feature standardization with `StandardScaler`
- Three complementary selection methods:

| Method | Purpose |
|:---|:---|
| **Correlation analysis** | Identify pairs above `0.8` and remove redundant predictors |
| **Mutual Information** | Rank features with `mutual_info_classif` |
| **L1-regularized LR** | Sparsity check of coefficients |
</details>

<details open>
<summary><b>🤖 Models & Extensions</b></summary>
<br/>

| Category | Models |
|:---|:---|
| 🥇 **Primary model** | L2-regularized Logistic Regression |
| 🧪 **Extensions** | L1 regularization, class-weighted LR (`class_weight="balanced"`), URL × HTTPS interaction terms, probability calibration (`CalibratedClassifierCV`, Brier score, calibration curve) |
| 📏 **Baselines** | Majority-class (`DummyClassifier`), Decision Tree, Random Forest, RBF Support Vector Machine |
</details>

<details open>
<summary><b>📐 Evaluation</b></summary>
<br/>

- Stratified `80:20` train-test split and `5-fold` stratified cross-validation
- Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix
- False-positive and false-negative rate analysis
- **McNemar's test** comparing Logistic Regression with Decision Tree
</details>

---

## 📊 Results

### 🧪 Held-out Test Set (stratified 80:20, n = 1,170)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Majority-class | 0.5162 | 0.5162 | 1.0000 | 0.6809 | 0.5000 | 1.0000 | 0.0000 |
| **Logistic Regression (L2)** | **0.9197** | 0.9264 | 0.9172 | 0.9218 | 0.9773 | 0.0777 | 0.0828 |
| Logistic Regression (L1) | 0.9197 | 0.9279 | 0.9156 | 0.9217 | 0.9773 | 0.0760 | 0.0844 |
| Logistic Regression (balanced) | 0.9197 | 0.9279 | 0.9156 | 0.9217 | 0.9774 | 0.0760 | 0.0844 |
| Logistic Regression (L2 + interactions) | 0.9205 | 0.9309 | 0.9139 | 0.9223 | 0.9781 | 0.0724 | 0.0861 |
| Decision Tree | 0.9111 | 0.9325 | 0.8924 | 0.9120 | 0.9176 | 0.0689 | 0.1076 |
| SVM (RBF) 🥈 | 0.9342 | 0.9474 | 0.9238 | 0.9355 | 0.9841 | 0.0548 | 0.0762 |
| Random Forest 🥇 | 0.9402 | 0.9588 | 0.9238 | 0.9410 | 0.9855 | 0.0424 | 0.0762 |

### 🔁 5-Fold Cross-Validation (mean ± std, training set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Majority-class | 0.5161 ± 0.0002 | 0.5161 ± 0.0002 | 1.0000 ± 0.0000 | 0.6809 ± 0.0002 | 0.5000 ± 0.0000 |
| Logistic Regression (L2) | 0.9199 ± 0.0047 | 0.9287 ± 0.0078 | 0.9151 ± 0.0113 | 0.9218 ± 0.0048 | 0.9753 ± 0.0032 |
| Logistic Regression (L1) | 0.9201 ± 0.0039 | 0.9291 ± 0.0084 | 0.9151 ± 0.0107 | 0.9220 ± 0.0040 | 0.9753 ± 0.0032 |
| Logistic Regression (balanced) | 0.9192 ± 0.0039 | 0.9308 ± 0.0085 | 0.9114 ± 0.0095 | 0.9209 ± 0.0038 | 0.9753 ± 0.0032 |
| Logistic Regression (L2 + interactions) | 0.9192 ± 0.0051 | 0.9307 ± 0.0068 | 0.9114 ± 0.0100 | 0.9209 ± 0.0052 | 0.9752 ± 0.0036 |
| Decision Tree | 0.9205 ± 0.0056 | 0.9277 ± 0.0085 | 0.9176 ± 0.0124 | 0.9225 ± 0.0057 | 0.9263 ± 0.0064 |
| SVM (RBF) | 0.9387 ± 0.0054 | 0.9535 ± 0.0136 | 0.9267 ± 0.0112 | 0.9398 ± 0.0050 | 0.9824 ± 0.0028 |
| **Random Forest** | **0.9468 ± 0.0046** | **0.9533 ± 0.0090** | **0.9433 ± 0.0099** | **0.9482 ± 0.0045** | **0.9884 ± 0.0029** |

### 🔑 Key Takeaways
<table>
  <tr>
    <td width="25%" valign="top"><b>⚖️ Model trade-off</b><br/><sub>Logistic Regression reaches about <b>92%</b> test accuracy with clear interpretability; Random Forest (<b>94.0%</b>) and RBF SVM (<b>93.4%</b>) are more accurate but less interpretable.</sub></td>
    <td width="25%" valign="top"><b>🧮 Statistical test</b><br/><sub>McNemar's test (LR vs. Decision Tree) shows no significant difference at <code>0.05</code> (<code>p ≈ 0.41</code>).</sub></td>
    <td width="25%" valign="top"><b>🚨 Error analysis</b><br/><sub>LogReg (L2): FPR <b>7.77%</b>, FNR <b>8.28%</b>. The FNR (phishing sites missed) is the riskier error in practice.</sub></td>
    <td width="25%" valign="top"><b>🚩 Top indicators</b><br/><sub><code>Prefix_Suffix</code> (OR 0.132), <code>URL_of_Anchor</code> (OR 0.138), and <code>SSLfinal_State</code> (OR 0.238) are the strongest legitimacy signals.</sub></td>
  </tr>
  <tr>
    <td valign="top"><b>🎚 Calibration</b><br/><sub>Brier score nearly unchanged: <code>0.0590</code> vs. <code>0.0589</code>.</sub></td>
    <td valign="top"><b>🧪 Extensions</b><br/><sub>L1, class weighting, and URL × HTTPS interactions changed accuracy by less than 0.1 percentage points.</sub></td>
    <td valign="top"><b>🔗 Redundancy</b><br/><sub>3 features dropped by correlation: <code>double_slash_redirecting</code>, <code>port</code>, <code>popUpWidnow</code>.</sub></td>
    <td valign="top"><b>📐 Odds ratio</b><br/><sub>OR &lt; 1 means a higher feature value lowers the odds of phishing (value <code>-1</code> = phishing, <code>1</code> = legitimate).</sub></td>
  </tr>
</table>

---

## 🖼 Visual Gallery
<table>
  <tr>
    <td width="50%" valign="top" align="center"><b>Class Distribution</b><br/><br/><img src="Phishing_Project/results/class_distribution.png" alt="Class Distribution" /><br/><sub>Raw dataset: 6,157 legitimate vs. 4,898 phishing records (before duplicate removal).</sub></td>
    <td width="50%" valign="top" align="center"><b>Feature Correlation Heatmap</b><br/><br/><img src="Phishing_Project/results/correlation_heatmap.png" alt="Feature Correlation Heatmap" /><br/><sub>Pairs above 0.8 flagged; <code>double_slash_redirecting</code>, <code>port</code>, and <code>popUpWidnow</code> removed as redundant.</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center"><b>Mutual Information Ranking</b><br/><br/><img src="Phishing_Project/results/mutual_information.png" alt="Mutual Information Ranking" /><br/><sub><code>SSLfinal_State</code> and <code>URL_of_Anchor</code> carry by far the most information about the target.</sub></td>
    <td width="50%" valign="top" align="center"><b>Top Feature Coefficients</b><br/><br/><img src="Phishing_Project/results/top_coefficients.png" alt="Top Feature Coefficients" /><br/><sub>Red pushes toward <b>Phishing</b>, green toward <b>Legitimate</b>. <code>Prefix_Suffix</code>, <code>URL_of_Anchor</code>, <code>SSLfinal_State</code> dominate.</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center"><b>Model Comparison (ROC Curves)</b><br/><br/><img src="Phishing_Project/results/roc_curves.png" alt="Model Comparison (ROC Curves)" /><br/><sub>AUC: Random Forest 0.99, LogReg L2 0.98, SVM RBF 0.98, Decision Tree 0.92.</sub></td>
    <td width="50%" valign="top" align="center"><b>Confusion Matrix (LogReg L2)</b><br/><br/><img src="Phishing_Project/results/confusion_matrix.png" alt="Confusion Matrix (LogReg L2)" /><br/><sub>522 TN, 44 FP, 50 FN, 554 TP on the held-out test set (1,170 websites).</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center"><b>Calibration Curve</b><br/><br/><img src="Phishing_Project/results/calibration_curve.png" alt="Calibration Curve" /><br/><sub>Brier score 0.0590 (uncalibrated) vs. 0.0589 (calibrated): probabilities were already well calibrated.</sub></td>
    <td width="50%"></td>
  </tr>
</table>

---

## ⚠️ Limitations & Ethics
> [!WARNING]
> **Limitations:** Phishing techniques evolve, so a model trained on historical website patterns may not recognize newly developed attacks.

> [!TIP]
> **Ethics & Privacy:** The project uses an existing academic dataset and does not require interacting with actual phishing websites. It is focused on **defensive cybersecurity research**.

**🔁 Reproducibility:** The original UCI dataset is cited, and the Google Colab notebook (`.ipynb`), feature-selection results, preprocessing steps, and evaluation metrics are shared in this repository.

---

## 📁 Repository Structure
```text
.
├── Phishing_Project/
│   ├── phishing_detection.ipynb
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
This project was implemented as a Jupyter notebook (`.ipynb`) in **Google Colab**.

1. Open [Google Colab](https://colab.research.google.com/) and upload `Phishing_Project/phishing_detection.ipynb`.
2. Upload the dataset file (`Training Dataset.arff` or `phishing.csv`) from the **Files** panel. If none is found, the notebook tries to download it from UCI automatically.
3. Install the dependencies in a cell:
```python
!pip install pandas numpy scikit-learn statsmodels seaborn matplotlib scipy ucimlrepo
```
4. Select **Runtime → Run all**. All tables and figures are saved in the `results/` folder of the Colab session, so download them before the session ends.

---

## 📝 Paper Outline
`Abstract` ➜ `Introduction` ➜ `Related Work` ➜ `Dataset Description` ➜ `Preprocessing & Feature Engineering` ➜ `Logistic Regression Methodology` ➜ `Experimental Evaluation` ➜ `Results & Baseline Comparisons` ➜ `Discussion` ➜ `Conclusion` ➜ `References`

| | |
|:---|:---|
| 🎤 **Target venues** | IEEE International Conference on Cyber Security and Resilience · IEEE International Conference on Cyber Security and Cloud Computing |
| 🏷 **Keywords** | `Phishing detection` · `Cybersecurity` · `Logistic regression` · `Website classification` |

---

## 👥 Project Contributors

<table align="center">
  <tr>
    <td align="center" width="250">
      <h1>🎓</h1>
      <b>Md. Abdullah Al Emon</b><br/>
      <img src="https://img.shields.io/badge/ID-2024--3--60--324-FF1E27?style=flat-square" alt="ID" /><br/>
      <sub>Team Member</sub>
    </td>
    <td align="center" width="250">
      <h1>🎓</h1>
      <b>Md. Shakib Hossan</b><br/>
      <img src="https://img.shields.io/badge/ID-2024--3--60--676-FF1E27?style=flat-square" alt="ID" /><br/>
      <sub>Team Member</sub>
    </td>
    <td align="center" width="250">
      <h1>🎓</h1>
      <b>Meheno Hossain Adif</b><br/>
      <img src="https://img.shields.io/badge/ID-2024--3--60--731-FF1E27?style=flat-square" alt="ID" /><br/>
      <sub>Team Member</sub>
    </td>
    <td align="center" width="250">
      <h1>🎓</h1>
      <b>Subaita Reza</b><br/>
      <img src="https://img.shields.io/badge/ID-2024--1--60--142-FF1E27?style=flat-square" alt="ID" /><br/>
      <sub>Team Member</sub>
    </td>
  </tr>
</table>

<br/>

<p align="center">
  <i>If you find this project useful, consider giving it a ⭐</i>
</p>

<p align="center">
  <img src="footer.svg" width="100%" alt="Think before you click" />
</p>

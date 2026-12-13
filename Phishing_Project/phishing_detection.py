import glob
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, ConfusionMatrixDisplay, accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings("ignore")
matplotlib.use("Agg")

SEED = 42
DROP_DUPLICATES = True
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)

URL_FEATURES = ["having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
                "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain"]
HTTPS_FEATURES = ["SSLfinal_State", "HTTPS_token"]


def load_data():
    csv_path = os.path.join(BASE_DIR, "phishing.csv")
    arff_files = glob.glob(os.path.join(BASE_DIR, "*.arff"))
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    elif arff_files:
        from scipy.io import arff
        raw, _ = arff.loadarff(arff_files[0])
        df = pd.DataFrame(raw)
        df = df.apply(lambda s: s.str.decode("utf-8") if s.dtype == object else s).astype(int)
    else:
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=327)
        df = pd.concat([data.data.features, data.data.targets], axis=1)
    df = df.drop(columns=[c for c in df.columns if c.lower() == "id"])
    df = df.rename(columns={df.columns[-1]: "Result"})
    df["Result"] = (df["Result"] == -1).astype(int)
    return df


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150)
    plt.close()


def explore(df):
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    counts = df["Result"].value_counts().rename({1: "Phishing", 0: "Legitimate"})
    print(counts)
    counts.plot.bar(title="Class distribution", color=["tab:red", "tab:green"])
    save_fig("class_distribution.png")
    if DROP_DUPLICATES:
        df = df.drop_duplicates()
    return df.reset_index(drop=True)


def select_features(x_train, y_train):
    corr = x_train.corr()
    plt.figure(figsize=(13, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Feature correlation")
    save_fig("correlation_heatmap.png")

    upper = corr.abs().where(np.triu(np.ones(corr.shape), 1).astype(bool))
    pairs = [(a, b, round(upper.loc[a, b], 3)) for a in upper.index for b in upper.columns
             if upper.loc[a, b] > 0.8]
    drop_corr = [c for c in upper.columns if (upper[c] > 0.8).any()]
    print("Highly correlated pairs:", pairs)
    print("Dropped by correlation:", drop_corr)

    mi = pd.Series(mutual_info_classif(x_train, y_train, discrete_features=True, random_state=SEED),
                   index=x_train.columns).sort_values(ascending=False)
    mi.head(15).sort_values().plot.barh(title="Top 15 mutual information scores")
    save_fig("mutual_information.png")

    l1 = logreg("l1", C=0.1)
    l1.fit(x_train, y_train)
    l1_coef = pd.Series(l1[-1].coef_[0], index=x_train.columns)
    print("Zeroed by L1:", list(l1_coef[l1_coef == 0].index))

    table = pd.DataFrame({"mutual_info": mi, "l1_coef": l1_coef,
                          "dropped_by_corr": [c in drop_corr for c in mi.index]})
    table = table.sort_values("mutual_info", ascending=False)
    table.to_csv(os.path.join(OUT_DIR, "feature_selection.csv"))
    print(table.head(15).round(4))
    return [c for c in x_train.columns if c not in drop_corr]


def logreg(kind="l2", C=1.0, **kwargs):
    if kind == "l1":
        try:
            clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000,
                                     random_state=SEED, **kwargs)
        except TypeError:
            clf = LogisticRegression(l1_ratio=1.0, solver="saga", C=C, max_iter=5000,
                                     random_state=SEED, **kwargs)
    else:
        clf = LogisticRegression(C=C, max_iter=5000, random_state=SEED, **kwargs)
    return make_pipeline(StandardScaler(), clf)


def add_interactions(x, features):
    x = x[features].copy()
    url = [c for c in URL_FEATURES if c in features]
    https = [c for c in HTTPS_FEATURES if c in features]
    for u in url:
        for h in https:
            x[f"{u}*{h}"] = x[u] * x[h]
    return x


def evaluate(y_true, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred),
            "F1": f1_score(y_true, pred),
            "ROC_AUC": roc_auc_score(y_true, prob),
            "FPR": fp / (fp + tn),
            "FNR": fn / (fn + tp)}


def cv_summary(model, x, y, cv):
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    scores = cross_validate(model, x, y, cv=cv, scoring=scoring, n_jobs=1)
    return {k: f"{scores['test_' + k].mean():.4f} +/- {scores['test_' + k].std():.4f}" for k in scoring}


def main():
    df = explore(load_data())
    x, y = df.drop(columns="Result"), df["Result"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    features = select_features(x_train, y_train)
    print(f"\nFeatures kept: {len(features)} of {x.shape[1]}")

    models = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "LogReg L2": logreg("l2"),
        "LogReg L1": logreg("l1"),
        "LogReg L2 balanced": logreg("l2", class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "SVM RBF": make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    }

    test_rows, cv_rows, predictions, fitted = {}, {}, {}, {}
    for name, model in models.items():
        model.fit(x_train[features], y_train)
        pred = model.predict(x_test[features])
        prob = model.predict_proba(x_test[features])[:, 1]
        test_rows[name] = evaluate(y_test, pred, prob)
        cv_rows[name] = cv_summary(model, x_train[features], y_train, cv)
        predictions[name], fitted[name] = pred, model

    x_train_i = add_interactions(x_train, features)
    x_test_i = add_interactions(x_test, features)
    inter_name = "LogReg L2 + interactions"
    inter_model = logreg("l2").fit(x_train_i, y_train)
    pred_i = inter_model.predict(x_test_i)
    test_rows[inter_name] = evaluate(y_test, pred_i, inter_model.predict_proba(x_test_i)[:, 1])
    cv_rows[inter_name] = cv_summary(logreg("l2"), x_train_i, y_train, cv)
    predictions[inter_name] = pred_i

    test_table = pd.DataFrame(test_rows).T.round(4)
    cv_table = pd.DataFrame(cv_rows).T
    test_table.to_csv(os.path.join(OUT_DIR, "test_results.csv"))
    cv_table.to_csv(os.path.join(OUT_DIR, "cv_results.csv"))
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\nTest set results")
    print(test_table)
    print("\n5-fold cross-validation (training set)")
    print(cv_table)

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions["LogReg L2"], display_labels=["Legitimate", "Phishing"], cmap="Blues")
    plt.title("Logistic regression (L2) confusion matrix")
    save_fig("confusion_matrix.png")

    fig, ax = plt.subplots()
    for name in ["LogReg L2", "Decision Tree", "Random Forest", "SVM RBF"]:
        RocCurveDisplay.from_estimator(fitted[name], x_test[features], y_test, name=name, ax=ax)
    ax.set_title("ROC curves")
    save_fig("roc_curves.png")

    correct_lr = predictions["LogReg L2"] == y_test.values
    correct_dt = predictions["Decision Tree"] == y_test.values
    table = [[int((correct_lr & correct_dt).sum()), int((correct_lr & ~correct_dt).sum())],
             [int((~correct_lr & correct_dt).sum()), int((~correct_lr & ~correct_dt).sum())]]
    result = mcnemar(table, exact=False, correction=True)
    print("\nMcNemar test: Logistic Regression vs Decision Tree")
    print("Contingency table:", table)
    print(f"chi-square = {result.statistic:.4f}, p-value = {result.pvalue:.4g}")
    print("Significant at 0.05" if result.pvalue < 0.05 else "Not significant at 0.05")

    base = fitted["LogReg L2"]
    calibrated = CalibratedClassifierCV(logreg("l2"), method="isotonic", cv=5)
    calibrated.fit(x_train[features], y_train)
    plt.figure()
    for label, model in [("Uncalibrated", base), ("Calibrated", calibrated)]:
        prob = model.predict_proba(x_test[features])[:, 1]
        frac, mean_pred = calibration_curve(y_test, prob, n_bins=10)
        brier = brier_score_loss(y_test, prob)
        plt.plot(mean_pred, frac, marker="o", label=f"{label} (Brier = {brier:.4f})")
        print(f"{label} Brier score: {brier:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed fraction of phishing")
    plt.title("Calibration curve")
    plt.legend()
    save_fig("calibration_curve.png")

    coef = pd.Series(base[-1].coef_[0], index=features)
    odds = pd.DataFrame({"coefficient": coef, "odds_ratio": np.exp(coef)}).sort_values("coefficient")
    odds.to_csv(os.path.join(OUT_DIR, "coefficients.csv"))
    top = pd.concat([odds.head(8), odds.tail(8)])["coefficient"]
    top.plot.barh(figsize=(8, 6), color=["tab:green" if v < 0 else "tab:red" for v in top],
                  title="Top coefficients (red: phishing, green: legitimate)")
    save_fig("top_coefficients.png")
    print("\nTop 10 features by absolute coefficient")
    print(odds.reindex(odds["coefficient"].abs().sort_values(ascending=False).index).head(10).round(4))

    print(f"\nAll tables and figures saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()

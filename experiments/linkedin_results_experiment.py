"""Reproduces the LinkedIn results graphic: original Random Forest vs tuned SVM,
5-fold CV ROC-AUC on the training set vs ROC-AUC on the held-out test set.

Usage: python experiments/linkedin_results_experiment.py [path/to/water_potability.csv]
(default: water_potability.csv in the repository root)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "water_potability.csv"
df = pd.read_csv(data_path)
y = df["Potability"]
X_num = df.drop(columns="Potability")
idx_tr, idx_te = train_test_split(df.index, test_size=0.25, random_state=42, stratify=y)
y_tr, y_te = y.loc[idx_tr], y.loc[idx_te]


def ph_category(ph):
    if pd.isna(ph):
        return np.nan
    return "acidic" if ph < 6.5 else ("neutral" if ph <= 8.5 else "alkaline")


X_cat = X_num.copy()
X_cat["ph"] = X_cat["ph"].apply(ph_category)


def iqr_cap_outliers(X):
    X = np.asarray(X, dtype=float)
    Xc = X.copy()
    for i in range(X.shape[1]):
        q1, q3 = np.percentile(X[:, i], [25, 75])
        r = q3 - q1
        Xc[:, i] = np.clip(X[:, i], q1 - 1.5 * r, q3 + 1.5 * r)
    return Xc


num_cols = [c for c in X_num.columns if c != "ph"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Original model (as in Final_Exam_ML.ipynb)
num = Pipeline([("imp", SimpleImputer(strategy="median")), ("cap", FunctionTransformer(iqr_cap_outliers)), ("sc", StandardScaler())])
cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))])
orig = Pipeline([("pre", ColumnTransformer([("num", num, num_cols), ("cat", cat, ["ph"])])),
                 ("model", RandomForestClassifier(class_weight="balanced", max_depth=20, min_samples_leaf=2,
                                                  min_samples_split=5, n_estimators=200, random_state=42, n_jobs=-1))])
r = cross_validate(orig, X_cat.loc[idx_tr], y_tr, cv=cv, scoring="roc_auc")
orig_cv, orig_sd = r["test_score"].mean(), r["test_score"].std()
orig.fit(X_cat.loc[idx_tr], y_tr)
orig_test = roc_auc_score(y_te, orig.predict_proba(X_cat.loc[idx_te])[:, 1])

# New candidate: numeric pH + RBF SVM, C and gamma chosen by CV on the training set only
def numeric_pipe(model):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("model", model)])

grid = GridSearchCV(numeric_pipe(SVC(kernel="rbf", random_state=42)),
                    {"model__C": [0.5, 1, 2, 4, 8, 16, 32], "model__gamma": ["scale", 0.05, 0.1, 0.15, 0.2]},
                    cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_num.loc[idx_tr], y_tr)
b = grid.best_params_
svm = numeric_pipe(SVC(kernel="rbf", C=b["model__C"], gamma=b["model__gamma"], probability=True, random_state=42))
r = cross_validate(svm, X_num.loc[idx_tr], y_tr, cv=cv, scoring="roc_auc")
svm_cv, svm_sd = r["test_score"].mean(), r["test_score"].std()
svm.fit(X_num.loc[idx_tr], y_tr)
svm_test = roc_auc_score(y_te, svm.predict_proba(X_num.loc[idx_te])[:, 1])
print("best SVM params:", b)
print(f"original: CV {orig_cv:.3f} ± {orig_sd:.3f}, test {orig_test:.3f}, test acc {accuracy_score(y_te, orig.predict(X_cat.loc[idx_te])):.3f}")
print(f"SVM:      CV {svm_cv:.3f} ± {svm_sd:.3f}, test {svm_test:.3f}, test acc {accuracy_score(y_te, svm.predict(X_num.loc[idx_te])):.3f}")

# Figure
plt.rcParams.update({"font.size": 22, "axes.titlesize": 22, "axes.labelsize": 22, "xtick.labelsize": 17,
                     "ytick.labelsize": 17, "legend.fontsize": 17, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
fig, ax = plt.subplots(figsize=(8, 8))
xs, off = np.array([0, 1]), 0.13
cvm, cvs, tm = [orig_cv, svm_cv], [orig_sd, svm_sd], [orig_test, svm_test]
ax.errorbar(xs - off, cvm, yerr=cvs, fmt="o", ms=16, color="#8A8A8A", capsize=6, lw=2.5,
            label="Cross-validation on training data (5 folds, mean ± SD)")
ax.plot(xs + off, tm, "D", ms=16, color="#1F5FA8", label="Held-out test set (819 samples)")
for x, v in zip(xs - off, cvm):
    ax.text(x - 0.09, v, f"{v:.3f}", ha="right", va="center", fontsize=17, color="#555555")
for x, v in zip(xs + off, tm):
    ax.text(x + 0.09, v, f"{v:.3f}", ha="left", va="center", fontsize=17, color="#1F5FA8")
ax.set_xticks(xs, ["Original\nRandom Forest", "Tuned SVM\n(numeric pH)"])
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(0.60, 0.75)
ax.set_ylabel("ROC-AUC")
ax.set_title("Validation said +4 points.\nThe test set said no.")
ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
fig.savefig(HERE / "linkedin_results.png", dpi=150, bbox_inches="tight")
print("saved", HERE / "linkedin_results.png")

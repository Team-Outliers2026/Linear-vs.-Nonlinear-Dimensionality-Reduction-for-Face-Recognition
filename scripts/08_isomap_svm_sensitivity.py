"""
Sensitivity check for the two SVM classifiers (PCA vs Isomap).

The main pipeline standardises every embedding dimension before the SVMs. For Isomap that
amplifies its tiny, unstable last dimensions (test values there are far larger than in
training), which can collapse SVM accuracy for reasons unrelated to class structure. Here
BOTH methods use one global scale instead (divide all dimensions by the overall training
std), so the relative sizes of the dimensions are kept. Same splits, same K tuning.

Outputs  results/isomap_sensitivity/{accuracy_long.csv, predictions.pkl}
Then:    python scripts/07_analyze_isomap.py --pca-dir results/isomap_sensitivity \
             --iso-dir results/isomap_sensitivity --out-dir results/isomap_sensitivity \
             --classifiers "linear SVM" "RBF SVM"
"""
import importlib.util
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC

sys.path.insert(0, "src")
spec = importlib.util.spec_from_file_location("iso03", "scripts/03_run_isomap.py")
iso03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iso03)

OUT = "results/isomap_sensitivity"
os.makedirs(OUT, exist_ok=True)
D = iso03.D


def svms(Ztr, ytr, Zte):
    s = Ztr.std()
    out = {}
    for name, clf in (("linear SVM", LinearSVC(C=1.0, max_iter=5000)),
                      ("RBF SVM", SVC(kernel="rbf", C=10, gamma="scale"))):
        out[name] = clf.fit(Ztr / s, ytr).predict(Zte / s)
    return out


def fit_predict(X, y, tr, te):
    res = {}
    t0 = time.time()
    pca = PCA(n_components=min(D, len(tr) - 1), svd_solver="full")
    Ztr, Zte = pca.fit_transform(X[tr]), pca.transform(X[te])
    ft = time.time() - t0
    for c, p in svms(Ztr, y[tr], Zte).items():
        res[("pca", c)] = dict(pred=p, fit_time=ft, params="")
    t0 = time.time()
    k = iso03.tune_k(X[tr], y[tr])
    iso, Ztr, d = iso03.fit_isomap(X[tr], k, min(D, len(tr) - 1))
    Zte = iso.transform(X[te])
    ft = time.time() - t0
    for c, p in svms(Ztr, y[tr], Zte).items():
        res[("isomap", c)] = dict(pred=p, fit_time=ft, params=f"K={k}, d={d}")
    return res


iso03.fit_predict = fit_predict
rows, preds = [], {}
for name in ("orl", "yale", "eyb_random", "eyb_light"):
    getattr(iso03, f"run_{name}")(rows, preds)
pd.DataFrame(rows).to_csv(f"{OUT}/accuracy_long.csv", index=False)
with open(f"{OUT}/predictions.pkl", "wb") as f:
    pickle.dump(preds, f)
print("saved", OUT)

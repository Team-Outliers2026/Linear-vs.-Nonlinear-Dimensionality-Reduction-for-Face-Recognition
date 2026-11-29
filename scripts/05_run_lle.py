"""
LLE (Locally Linear Embedding) on every protocol, same data / splits / classifiers as PCA,
Kernel PCA and Isomap, so all methods can be compared directly.

  orl          3-6 train images/person, 10 random splits each        (seeds 0-9)
  yale         leave-one-condition-out (11 folds)
  eyb_random   10/20/30 train images/person, 5 random splits each   (seeds 100-104)
  eyb_light    train on lighting subset 1, test on subsets 2-5

LLE (Roweis and Saul, 2000), see src/lle/core.py:
  1. K nearest TRAINING neighbours of each training face
  2. weights that rebuild each face from its neighbours (rows sum to 1)
  3. d = 60 coordinates that keep the same weights (bottom eigenvectors)
Test faces are placed with the same weights rule against the fixed training embedding.

K is chosen from (6, 12, 24) by 1-NN accuracy on validation folds inside the training set.
If fewer than 60 valid dimensions exist, d is lowered; the d used is stored in `params`.

Outputs  results/lle/accuracy_long.csv  and  results/lle/predictions.pkl
Usage:   python scripts/05_run_lle.py [--only orl yale eyb_random eyb_light]
         (run from the repository root)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from lle import fit_lle, tune_k                                          # noqa: E402
from pca_kpca.core import D, classifiers, load_npz, split_per_person  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results/lle"
os.makedirs(OUT, exist_ok=True)


def fit_predict(X, y, tr, te):
    t0 = time.time()
    k = tune_k(X[tr], y[tr], D)
    lle, Ztr, d_used = fit_lle(X[tr], k, min(D, len(tr) - 2))
    Zte = lle.transform(X[te])
    fit_time = time.time() - t0
    out = {}
    for cname, clf in classifiers().items():
        clf.fit(Ztr, y[tr])
        out[("lle", cname)] = dict(pred=clf.predict(Zte), fit_time=fit_time,
                                   params=f"K={k}, d={d_used}")
    return out


def record(rows, preds, protocol, setting, split, y, tr, te, res):
    for (m, c), r in res.items():
        rows.append(dict(protocol=protocol, setting=setting, split=split, method=m,
                         classifier=c, accuracy=float(np.mean(r["pred"] == y[te])),
                         n_train=len(tr), n_test=len(te),
                         fit_time_s=r["fit_time"], params=r["params"]))
        preds[(protocol, setting, split, m, c)] = dict(pred=r["pred"], truth=y[te])


def run_orl(rows, preds):
    X, y = load_npz("data/processed/orl.npz")
    for n in (3, 4, 5, 6):
        for r in range(10):
            tr, te = split_per_person(y, n, np.random.RandomState(r))
            record(rows, preds, "orl", f"{n}/person", r, y, tr, te, fit_predict(X, y, tr, te))
        print(f"orl {n}/person done", flush=True)


def run_yale(rows, preds):
    z = np.load("data/processed/yale.npz")
    X, y, cond = z["images"].reshape(165, -1).astype(np.float64), z["labels"], z["cond"]
    for k in range(11):
        tr, te = np.where(cond != k)[0], np.where(cond == k)[0]
        record(rows, preds, "yale", "leave-one-condition-out", k, y, tr, te,
               fit_predict(X, y, tr, te))
        print(f"yale fold {k + 1}/11 ({z['cond_names'][k]}) done", flush=True)


def run_eyb_random(rows, preds):
    z = np.load("data/processed/eyb.npz")
    X = z["images"].reshape(len(z["labels"]), -1).astype(np.float64)
    y = z["labels"]
    for n in (10, 20, 30):
        for r in range(5):
            tr, te = split_per_person(y, n, np.random.RandomState(100 + r))
            record(rows, preds, "eyb_random", f"{n}/person", r, y, tr, te,
                   fit_predict(X, y, tr, te))
        print(f"eyb_random {n}/person done", flush=True)


def run_eyb_light(rows, preds):
    z = np.load("data/processed/eyb.npz")
    X = z["images"].reshape(len(z["labels"]), -1).astype(np.float64)
    y, s = z["labels"], z["subset"]
    tr = np.where(s == 1)[0]
    for t in (2, 3, 4, 5):
        te = np.where(s == t)[0]
        record(rows, preds, "eyb_light", f"train S1 -> test S{t}", 0, y, tr, te,
               fit_predict(X, y, tr, te))
    print("eyb_light done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["orl", "yale", "eyb_random", "eyb_light"])
    a = ap.parse_args()
    rows, preds = [], {}
    runners = dict(orl=run_orl, yale=run_yale, eyb_random=run_eyb_random, eyb_light=run_eyb_light)
    for name in a.only:
        runners[name](rows, preds)
        pd.DataFrame(rows).to_csv(f"{OUT}/accuracy_long.csv", index=False)
        with open(f"{OUT}/predictions.pkl", "wb") as f:
            pickle.dump(preds, f)
    print(f"saved {OUT}/accuracy_long.csv and {OUT}/predictions.pkl")

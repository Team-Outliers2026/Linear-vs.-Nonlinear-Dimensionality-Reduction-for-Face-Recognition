"""
Sensitivity check for LLE: a wider choice of K (number of neighbours).

In the main run (scripts/05_run_lle.py) K is chosen from (6, 12, 24), the same grid as
Isomap, and K = 24 (the largest value) was picked most often. Here the grid is widened to
(6, 12, 24, 36, 48) to see whether a larger neighbourhood helps. Everything else is the
same as the main run: data, splits, seeds, d = 60, the 5 classifiers, and K chosen by 1-NN
accuracy on 3 validation folds inside the training set (test faces are never used).

Outputs  results/lle_k_sensitivity/{accuracy_long.csv, predictions.pkl}
Then:    python scripts/09_analyze_lle.py --lle-dir results/lle_k_sensitivity \
             --out-dir results/lle_k_sensitivity
Usage:   python scripts/10_lle_k_sensitivity.py      (run from the repository root)
"""
import importlib.util
import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, "src")
import lle.core  # noqa: E402

K_GRID_WIDE = (6, 12, 24, 36, 48)
lle.core.K_GRID = K_GRID_WIDE          # tune_k reads this grid when it is called

spec = importlib.util.spec_from_file_location("lle05", "scripts/05_run_lle.py")
lle05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lle05)          # same runners and fit_predict as the main run

OUT = "results/lle_k_sensitivity"
os.makedirs(OUT, exist_ok=True)

if __name__ == "__main__":
    rows, preds = [], {}
    for name in ("orl", "yale", "eyb_random", "eyb_light"):
        getattr(lle05, f"run_{name}")(rows, preds)
    pd.DataFrame(rows).to_csv(f"{OUT}/accuracy_long.csv", index=False)
    with open(f"{OUT}/predictions.pkl", "wb") as f:
        pickle.dump(preds, f)
    print(f"saved {OUT}/accuracy_long.csv and {OUT}/predictions.pkl  (K grid {K_GRID_WIDE})")

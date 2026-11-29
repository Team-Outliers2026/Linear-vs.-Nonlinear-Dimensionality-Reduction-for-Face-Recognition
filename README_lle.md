# LLE vs PCA

**Author:** Salma Hasannejad · Team Outliers · CS 7300

Locally Linear Embedding (Roweis and Saul, 2000) run through **the same protocols, splits, seeds,
classifiers and statistics** as PCA / Kernel PCA (`README_pca_kpca.md`) and Isomap (`README_isomap.md`),
so all methods can be compared row by row. Run PCA first, because the comparison reads its output.

```
src/lle/core.py              LLE fit with a safe fallback, and the choice of K on validation folds
scripts/05_run_lle.py        LLE on all four protocols                 (about 2 min)
scripts/09_analyze_lle.py    significance tests: LLE vs PCA (Holm over 60 comparisons)
scripts/10_lle_k_sensitivity.py   extra test: the same run with a wider K grid (see below)
results/lle/                 accuracy_long.csv, summary_table.csv, significance.csv
results/lle_k_sensitivity/   the same files for the wider K grid
```

```bash
python scripts/02_run_pca_kpca.py      # if not already run (it writes results/pca_kpca/predictions.pkl)
python scripts/05_run_lle.py
python scripts/09_analyze_lle.py
python scripts/10_lle_k_sensitivity.py  # optional extra test (about 10-15 min)
python scripts/09_analyze_lle.py --lle-dir results/lle_k_sensitivity --out-dir results/lle_k_sensitivity
```

## How LLE works

1. **Neighbours:** for each training face, find its K nearest training faces.
2. **Weights:** rebuild each face as a weighted mix of those K neighbours, with the weights adding up to 1:
   minimise Σᵢ ‖xᵢ − Σⱼ Wᵢⱼ xⱼ‖². A small regulariser (1e-3) keeps this solvable.
3. **Map:** find d = 60 coordinates that keep **the same weights**: minimise Σᵢ ‖yᵢ − Σⱼ Wᵢⱼ yⱼ‖²
   (bottom eigenvectors of (I − W)ᵀ(I − W)).

**Test faces** are placed with the same rule: their weights are computed from their K nearest
**training** faces, and they go to the same weighted mix of those faces' map points. The training map
never changes, so there is no leakage.

## Setup

* d = 60. K ∈ {6, 12, 24} (the same grid as Isomap), chosen by 1-NN accuracy on 3 stratified
  validation folds inside the training set. The final fits picked K = 24 in 195 of 350 rows, K = 12 in 100
  and K = 6 in 55, and all used d = 60.
* Data: `data/processed/*.npz` (46 × 56, Extended Yale B with the 102 excluded images removed).
* Splits: ORL 3–6 per person × 10 seeds; Yale leave-one-condition-out; Ext. Yale B 10/20/30 per person
  × 5 seeds, plus the lighting test (train subset 1, test subsets 2–5).
* Statistics: corrected resampled t-test for random splits, exact McNemar for fixed splits,
  60 p-values Holm-adjusted together.

## Result

Of 60 comparisons with PCA: **45 no significant difference, 12 worse, 3 better** (Holm, α = 0.05).

| Mean accuracy (%) | PCA 1-NN | LLE 1-NN | PCA LDA | LLE LDA | PCA RBF SVM | LLE RBF SVM |
|---|---|---|---|---|---|---|
| ORL 5/person | 94.3 | 90.2 | 96.3 | 91.9 | 94.6 | 93.4 |
| Yale | 89.1 | 87.3 | 91.5 | 88.5 | 90.9 | 90.3 |
| Ext. Yale B 30/person | 63.7 | **72.2** | 89.6 | 72.3 | 93.5 | 80.0 |

* **Nearest-neighbour classifiers gain on Extended Yale B** (1-NN +9.5, +6.3, +8.5 points at 10/20/30 per
  person). The gain is not significant after the correction (only 5 splits each), but it has the same
  direction as CCA's gain.
* **Significantly better** in 3 lighting cases: soft k-NN on subsets 2 and 3 (+5.3, +11.4) and RBF SVM on subset 4 (+11.7).
* **Significantly worse** in 12 cases, all with LDA or the SVMs on Extended Yale B (up to −29 points).
  PCA + LDA / SVM stays the best overall.
* **LLE is far better than Isomap** under the same protocol (for example Ext. Yale B 30/person 1-NN: 72.2 vs 46.0).
* Fit time: about 1.3 s per split on ORL and Yale, and 3 s on Ext. Yale B.

## Extra test: a wider K grid

In the main run K = 24, the largest value allowed, was picked most often. `10_lle_k_sensitivity.py`
repeats the whole run with K ∈ {6, 12, 24, 36, 48}. Everything else is unchanged (same splits, seeds,
d = 60, classifiers, and K chosen on validation folds only).

| Mean accuracy (%) | PCA 1-NN | LLE 1-NN, K ≤ 24 | LLE 1-NN, K ≤ 48 | PCA RBF SVM | LLE RBF SVM, K ≤ 24 | LLE RBF SVM, K ≤ 48 |
|---|---|---|---|---|---|---|
| ORL 5/person | 94.3 | 90.2 | 91.5 | 94.6 | 93.4 | 94.1 |
| Yale | 89.1 | 87.3 | 87.3 | 90.9 | 90.3 | 89.7 |
| Ext. Yale B 30/person | 63.7 | 72.2 | **78.0** | 93.5 | 80.0 | 85.3 |

* **Extended Yale B gains the most:** +5 to +10 points for every classifier at 10/20/30 per person.
  ORL gains about 1 point, Yale is unchanged, and the lighting test is unchanged (it still picks K = 12).
* Against PCA: **44 no significant difference, 11 worse, 5 better.** The 2 new "better" cases are
  1-NN (+14.3) and soft k-NN (+15.7) on Ext. Yale B 30/person, and RBF SVM at 10/person is no longer
  significantly worse. PCA + LDA / SVM is still the best overall.
* On Ext. Yale B random splits K = 48, again the largest value, was picked in all 15 splits, so the best K
  there may be even larger. Larger neighbourhoods suit this dataset because each person has many
  photos under slowly changing light.
* The main table above keeps K ≤ 24 so LLE stays directly comparable with Isomap.

**SVM scaling check (the one done for Isomap) is not needed for LLE.** Every LLE training coordinate has
exactly the same spread (the map is built from unit-length eigenvectors), so the SVMs' standardising
step only multiplies all coordinates by the same number and cannot blow up small dimensions.

## Limitations

* K was picked at the top of the grid most often, both for K ≤ 24 and for K ≤ 48 on Ext. Yale B
  (see the extra test above).
* The 10-dimension fallback in `fit_lle` was never needed in the final fits (all d = 60).
* `results/lle/predictions.pkl` (per-image predictions for McNemar) is produced by the run but not
  committed, the same as for PCA and Isomap.

## Reference

S. T. Roweis and L. K. Saul, "Nonlinear Dimensionality Reduction by Locally Linear Embedding,"
*Science*, 290(5500):2323–2326, 2000.

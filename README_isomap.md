# Isomap vs PCA

Isomap (Tenenbaum et al., 2000) run through the same protocols, classifiers and statistics as
PCA / Kernel PCA. Run PCA first (`scripts/02_run_pca_kpca.py`), because the comparison reads its output.

```
scripts/03_run_isomap.py               Isomap on all four protocols
scripts/07_analyze_isomap.py           significance tests: Isomap vs PCA (Holm over 60 comparisons)
scripts/08_isomap_svm_sensitivity.py   SVM check with global scaling (see below)
results/isomap/                        accuracy_long.csv, summary_table.csv, significance.csv
results/isomap_sensitivity/            same files for the SVM sensitivity check
```

```bash
python scripts/02_run_pca_kpca.py       # if not already run
python scripts/03_run_isomap.py         # about 2-3 min
python scripts/07_analyze_isomap.py
python scripts/08_isomap_svm_sensitivity.py
python scripts/07_analyze_isomap.py --pca-dir results/isomap_sensitivity --iso-dir results/isomap_sensitivity \
    --out-dir results/isomap_sensitivity --classifiers "linear SVM" "RBF SVM"
```

Setup: d = 60; K in {6, 12, 24} chosen by 1-NN accuracy on 3 validation folds inside the training set;
test faces placed with scikit-learn's out-of-sample extension. Same splits and seeds as PCA.
If fewer than 60 valid dimensions exist during tuning on small folds, d is lowered (final fits all used 60).

## Result
Isomap is significantly worse than PCA in 42 of 60 comparisons and never better; 18 show no
significant difference. It also fits about 3-4x slower.

## SVM caveat
The main pipeline standardises each embedding dimension before the SVMs. Isomap's last dimensions are
tiny in training and far larger on test faces, so standardising amplifies them and SVM accuracy collapses
(e.g. RBF SVM on ORL 3/person: 10.7%, versus 70.7% without it). `08_isomap_svm_sensitivity.py` repeats the SVMs
for both methods with one global scale: Isomap is still significantly worse in 22 of 24 comparisons, with smaller gaps.
Treat the main-table SVM numbers for Isomap as pessimistic and quote the sensitivity numbers.

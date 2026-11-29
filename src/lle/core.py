"""
Locally Linear Embedding (LLE), Roweis and Saul (2000), via scikit-learn.

Idea (three steps, training faces only)
---------------------------------------
1. Neighbours: for every training face x_i, find its K nearest training faces.
2. Weights: rebuild x_i as a weighted mix of those K neighbours,

       minimise  sum_i || x_i - sum_j W_ij x_j ||^2,   with  sum_j W_ij = 1,

   where W_ij = 0 unless j is one of the K neighbours of i. A small regulariser
   (REG) keeps the K x K local system solvable when K is larger than the number
   of pixels that vary locally or when neighbours are almost identical.
3. Embedding: find d = 60 coordinates y_i that keep the SAME weights,

       minimise  sum_i || y_i - sum_j W_ij y_j ||^2,

   which is solved by the bottom eigenvectors of M = (I - W)^T (I - W)
   (the constant eigenvector is skipped).

New (test) faces
----------------
LLE has no explicit formula for new points. scikit-learn's out-of-sample step
finds the K nearest TRAINING faces of each test face, computes its
reconstruction weights from them (step 2), and places it at the same weighted
mix of their embeddings. The training embedding never changes, so test faces
cannot leak into training.

Setting chosen per split
------------------------
K in K_GRID, scored by 1-NN accuracy on validation folds inside the training
set (the same rule used for the kernels and for Isomap).
"""
import numpy as np
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

K_GRID = (6, 12, 24)    # same candidates as Isomap, so the two are comparable
REG = 1e-3              # scikit-learn default regulariser for the local weights


def fit_lle(Xfit, k, d, reg=REG):
    """Fit standard LLE with K = k neighbours and d components on Xfit.

    The dense eigen-solver is used because the training sets are small
    (at most a few hundred faces) and it never fails to converge.
    If the eigen-problem is degenerate for this d (possible on very small
    validation folds), d is lowered in steps of 10 (never below 5).
    Returns (fitted model, training embedding, d actually used).
    """
    k = min(k, len(Xfit) - 1)
    while True:
        try:
            lle = LocallyLinearEmbedding(n_neighbors=k, n_components=d, reg=reg,
                                         method="standard", eigen_solver="dense",
                                         random_state=0)
            Z = lle.fit_transform(Xfit)
            if not np.all(np.isfinite(Z)):
                raise ValueError("non-finite embedding")
            return lle, Z, d
        except (ValueError, np.linalg.LinAlgError):
            if d <= 5:
                raise
            d = max(5, d - 10)


def tune_k(Xtr, ytr, d, n_folds=3, seed=0):
    """Pick K from K_GRID by mean 1-NN accuracy on stratified validation folds
    inside the training set. Test faces are never used."""
    counts = np.bincount(ytr)
    n_folds = max(2, min(n_folds, counts[counts > 0].min()))
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    best, best_acc = K_GRID[0], -1.0
    for k in K_GRID:
        accs = []
        for a, b in skf.split(Xtr, ytr):
            lle, Za, _ = fit_lle(Xtr[a], k, min(d, len(a) - 2))
            Zb = lle.transform(Xtr[b])
            accs.append(KNeighborsClassifier(1).fit(Za, ytr[a]).score(Zb, ytr[b]))
        if np.mean(accs) > best_acc:
            best, best_acc = k, float(np.mean(accs))
    return best

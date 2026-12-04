import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path, connected_components
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding, MDS
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import kneighbors_graph

try:
    from src.cca.core import fit_cca
    HAS_TEAM_CCA = True
except Exception:
    HAS_TEAM_CCA = False

DATASETS = {
    "orl":  ("data/processed/orl.npz",  "ORL Faces"),
    "yale": ("data/processed/yale.npz", "Yale Faces"),
    "eyb":  ("data/processed/eyb.npz",  "Extended Yale B"),
}

DIMS = [2, 5, 10, 20, 30, 40, 50, 60, 70]
N_NEIGHBORS = 12
SEED = 42

def load_train_split(npz_path, seed=42):
    archive = np.load(npz_path, allow_pickle=True)
    for key in ["X", "data", "images", "features"]:
        if key in archive:
            X = archive[key]
            break
    else:
        X = archive[archive.files[0]]

    y = None
    for y_key in ["y", "labels", "target", "subjects"]:
        if y_key in archive:
            y = archive[y_key]
            break

    X = np.asarray(X, dtype=np.float32)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)

    if y is not None and len(np.unique(y)) > 1:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=0.7, random_state=seed)
        train_idx, _ = next(sss.split(X, y))
        X_train = X[train_idx]
    else:
        rng = np.random.RandomState(seed)
        n_train = int(0.7 * X.shape[0])
        X_train = X[rng.choice(X.shape[0], size=n_train, replace=False)]

    if X_train.shape[0] > 700:
        rng = np.random.RandomState(seed)
        X_train = X_train[rng.choice(X_train.shape[0], size=700, replace=False)]

    X_train = X_train - X_train.mean(axis=0)
    return X_train

def residual_variance(D_ref, X_embed):
    D_out = pdist(X_embed, metric="euclidean")
    if np.std(D_out) == 0 or np.std(D_ref) == 0:
        return 1.0
    r = np.corrcoef(D_ref, D_out)[0, 1]
    return float(np.clip(1.0 - (r ** 2), 0.0, 1.0))

def fit_autoencoder_embedding(X_train, d, seed=42):
    hidden = max(128, d * 2)
    ae = MLPRegressor(
        hidden_layer_sizes=(hidden, d, hidden),
        activation="tanh",
        max_iter=120,
        random_state=seed,
        early_stopping=True,
        n_iter_no_change=10,
    )
    ae.fit(X_train, X_train)
    h1 = np.tanh(X_train @ ae.coefs_[0] + ae.intercepts_[0])
    z = np.tanh(h1 @ ae.coefs_[1] + ae.intercepts_[1])
    return z

def run_all_methods_gauge(code_name, npz_path, title):
    X_train = load_train_split(npz_path, seed=SEED)
    dims = [d for d in DIMS if d < min(X_train.shape)]

    D_euclid = pdist(X_train, metric="euclidean")
    knn_graph = kneighbors_graph(X_train, n_neighbors=N_NEIGHBORS, mode="distance", include_self=False)
    n_comp, _ = connected_components(knn_graph, directed=False)
    graph_connected = (n_comp == 1)

    D_geo_mat = shortest_path(knn_graph, directed=False)
    finite_max = np.nanmax(D_geo_mat[np.isfinite(D_geo_mat)])
    D_geo_mat[~np.isfinite(D_geo_mat)] = finite_max * 1.5
    D_geo = squareform(D_geo_mat, checks=False)

    methods = {
        "PCA (Baseline)":    {"ref": D_euclid, "color": "#1f4e78", "style": "-o"},
        "Isomap":            {"ref": D_geo,    "color": "#c55a11", "style": "-s"},
        "KPCA (Poly)":       {"ref": D_euclid, "color": "#548235", "style": "--v"},
        "KPCA (RBF)":        {"ref": D_euclid, "color": "#2e75b6", "style": "--^"},
        "LLE":               {"ref": D_geo,    "color": "#7030a0", "style": "-d"},
        "CCA":               {"ref": D_euclid, "color": "#bf9000", "style": ":p"},
        "Autoencoder":       {"ref": D_euclid, "color": "#c00000", "style": "-.x"},
    }

    rv_curves = {m: [] for m in methods}
    rows = []

    print(f"\n{'='*76}\n{title} (Training Split: {X_train.shape[0]}x{X_train.shape[1]} | Graph Connected: {graph_connected})\n{'='*76}")

    for d in dims:
        Z_pca = PCA(n_components=d, random_state=SEED).fit_transform(X_train)
        rv_pca = residual_variance(D_euclid, Z_pca)
        rv_curves["PCA (Baseline)"].append(rv_pca)

        t0 = time.time()
        Z_iso = Isomap(n_neighbors=N_NEIGHBORS, n_components=d).fit_transform(X_train)
        rv_iso = residual_variance(D_geo, Z_iso)
        rv_curves["Isomap"].append(rv_iso)
        iso_sec = time.time() - t0

        Z_kpca_p = KernelPCA(n_components=d, kernel="poly", degree=2, random_state=SEED).fit_transform(X_train)
        rv_kpca_p = residual_variance(D_euclid, Z_kpca_p)
        rv_curves["KPCA (Poly)"].append(rv_kpca_p)

        Z_kpca_r = KernelPCA(n_components=d, kernel="rbf", gamma=1.0 / X_train.shape[1], random_state=SEED).fit_transform(X_train)
        rv_kpca_r = residual_variance(D_euclid, Z_kpca_r)
        rv_curves["KPCA (RBF)"].append(rv_kpca_r)

        Z_lle = LocallyLinearEmbedding(n_neighbors=N_NEIGHBORS, n_components=d, random_state=SEED).fit_transform(X_train)
        rv_lle = residual_variance(D_geo, Z_lle)
        rv_curves["LLE"].append(rv_lle)

        if HAS_TEAM_CCA:
            Z_cca = fit_cca(X_train, n_components=d, random_state=SEED)
        else:
            Z_cca = MDS(n_components=d, normalized_stress="auto", random_state=SEED).fit_transform(X_train)
        rv_cca = residual_variance(D_euclid, Z_cca)
        rv_curves["CCA"].append(rv_cca)

        Z_ae = fit_autoencoder_embedding(X_train, d=d, seed=SEED)
        rv_ae = residual_variance(D_euclid, Z_ae)
        rv_curves["Autoencoder"].append(rv_ae)

        for m_name in methods:
            if m_name == "PCA (Baseline)":
                continue
            rv_m = rv_curves[m_name][-1]
            rows.append({
                "dataset": code_name,
                "method": m_name,
                "seed": SEED,
                "d": d,
                "n_neighbors": N_NEIGHBORS,
                "rv_pca": rv_pca,
                "rv_method": rv_m,
                "abs_gap": abs(rv_pca - rv_m),
                "graph_connected": graph_connected,
                "isomap_fit_seconds": round(iso_sec, 4),
            })

    csv_path = f"{code_name}_all_methods_gauge.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    rv_pca_arr = np.array(rv_curves["PCA (Baseline)"])
    print(f"{'Method':<18} | {'RV(d=2)':<8} | {'RV(max d)':<9} | {'Max Gap G vs PCA':<18} | {'d at Max G':<10}")
    print("-" * 76)

    summary_gaps = {}
    for m_name, rv_list in rv_curves.items():
        rv_arr = np.array(rv_list)
        gaps = np.abs(rv_pca_arr - rv_arr)
        max_idx = int(np.argmax(gaps))
        G = float(gaps[max_idx])
        best_d = dims[max_idx]
        summary_gaps[m_name] = (G, best_d)
        print(f"{m_name:<18} | {rv_arr[0]:<8.4f} | {rv_arr[-1]:<9.4f} | {G:<18.4f} | {best_d:<10}")

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.45, 1])

    ax_main = fig.add_subplot(gs[0, :])
    for m_name, meta in methods.items():
        lw = 3.0 if m_name in ["PCA (Baseline)", "Isomap"] else 1.8
        ax_main.plot(dims, rv_curves[m_name], meta["style"], color=meta["color"],
                     linewidth=lw, markersize=5, label=m_name)

    ax_main.set_title(f"Residual Variance RV(d): All 6 Nonlinear Methods vs. PCA — {title} (Train Split)",
                      fontweight="bold", fontsize=12)
    ax_main.set_xlabel("d = embedding dimensions kept ->")
    ax_main.set_ylabel("Residual Variance RV(d) (Lower = Better)")
    ax_main.legend(ncol=4, loc="upper right")
    ax_main.grid(alpha=0.25)

    nonlinear_methods = [m for m in methods if m != "PCA (Baseline)"]
    zones = [
        (120, 180, "#4caf50"),
        (60, 120,  "#ffc107"),
        (0, 60,    "#f44336"),
    ]

    for idx, m_name in enumerate(nonlinear_methods):
        ax = fig.add_subplot(gs[1, idx])
        ax.set_aspect("equal")
        ax.axis("off")

        for theta1, theta2, color in zones:
            ax.add_patch(Wedge((0, 0), 1.0, theta1, theta2, width=0.32, facecolor=color, edgecolor="white", linewidth=1.5))

        G, best_d = summary_gaps[m_name]
        g_clamped = min(max(G, 0.0), 0.5)
        angle_rad = np.deg2rad(180 - (g_clamped / 0.5) * 180)
        ax.plot([0, 0.84 * np.cos(angle_rad)], [0, 0.84 * np.sin(angle_rad)], color="black", linewidth=2.6)
        ax.add_patch(plt.Circle((0, 0), 0.07, color="black"))

        ax.set_title(f"{m_name}\nG = {G:.3f} (d={best_d})", fontweight="bold", fontsize=9)
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-0.2, 1.15)

    out_png = f"{code_name}_all_methods_gauge.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png} and {csv_path}")

for code_name, (npz_path, title) in DATASETS.items():
    run_all_methods_gauge(code_name, npz_path, title)

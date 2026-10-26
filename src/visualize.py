"""Evaluation & EDA figure generators. All plots are saved at high resolution to
``reports/figures`` and closed immediately (safe for headless servers / CI)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from . import config  # noqa: E402

sns.set_theme(style="whitegrid", palette="deep", context="talk")
PALETTE = {0: "#2a9d8f", 1: "#e76f51"}
CLASS_NAMES = ["Normal", "Attack"]


def _save(fig, name: str, out_dir: Path = config.FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _subsample(n: int, size: int = config.PLOT_SAMPLE_SIZE, seed: int = config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    return np.arange(n) if n <= size else rng.choice(n, size, replace=False)


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
def plot_class_distribution(y, title: str, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    counts = pd.Series(np.asarray(y)).map(dict(enumerate(CLASS_NAMES))).value_counts()
    counts = counts.reindex(CLASS_NAMES).fillna(0)
    bars = ax.bar(counts.index, counts.values, color=[PALETTE[0], PALETTE[1]])
    ax.bar_label(bars, labels=[f"{int(v):,}" for v in counts.values], padding=3)
    ax.set_title(f"Class Distribution - {title}")
    ax.set_ylabel("Flows")
    return _save(fig, name)


def plot_attack_categories(df: pd.DataFrame, name: str = "eda_attack_categories.png") -> Optional[Path]:
    if "attack_cat" not in df.columns:
        return None
    fig, ax = plt.subplots(figsize=(10, 7))
    vc = df["attack_cat"].fillna("Unknown").astype(str).str.strip().value_counts()
    sns.barplot(x=vc.values, y=vc.index, ax=ax, color="#264653")
    ax.set_xscale("log")
    ax.set_title("UNSW-NB15 Attack Categories (train, log scale)")
    ax.set_xlabel("Flows")
    return _save(fig, name)


def plot_correlation_heatmap(X: pd.DataFrame, y, top_n: int = 15,
                             name: str = "eda_correlation_heatmap.png") -> Path:
    num = X.select_dtypes(include=np.number).copy()
    num["label"] = np.asarray(y)
    top = num.corr()["label"].abs().drop("label").nlargest(top_n).index.tolist()
    corr = num[top + ["label"]].corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f",
                annot_kws={"size": 8}, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f"Top {top_n} Features Correlated with Label")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# Model internals
# --------------------------------------------------------------------------- #
def plot_clusters(X: np.ndarray, clusters: np.ndarray, y=None, name: str = "clusters_pca.png") -> Path:
    idx = _subsample(len(X))
    Xp = PCA(n_components=2, random_state=config.RANDOM_STATE).fit_transform(X[idx])
    ncols = 2 if y is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(9 * ncols, 7), squeeze=False)
    sns.scatterplot(x=Xp[:, 0], y=Xp[:, 1], hue=clusters[idx], palette="viridis",
                    s=8, alpha=0.6, linewidth=0, ax=axes[0, 0])
    axes[0, 0].set_title("K-Means Profiles (PCA projection)")
    axes[0, 0].legend(title="Cluster", markerscale=3)
    if y is not None:
        lab = pd.Series(np.asarray(y)[idx]).map(dict(enumerate(CLASS_NAMES)))
        sns.scatterplot(x=Xp[:, 0], y=Xp[:, 1], hue=lab, palette=[PALETTE[0], PALETTE[1]],
                        hue_order=CLASS_NAMES, s=8, alpha=0.6, linewidth=0, ax=axes[0, 1])
        axes[0, 1].set_title("Ground Truth (PCA projection)")
        axes[0, 1].legend(markerscale=3)
    for ax in axes.ravel():
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    return _save(fig, name)


def plot_anomaly_scores(scores, y_true, name: str = "anomaly_score_distribution.png",
                        title: str = "Isolation Forest Anomaly Score") -> Path:
    scores, y_true = np.asarray(scores), np.asarray(y_true)
    idx = _subsample(len(scores))
    fig, ax = plt.subplots(figsize=(10, 6))
    for cls in (0, 1):
        s = scores[idx][y_true[idx] == cls]
        if len(s) > 1:
            sns.kdeplot(s, fill=True, alpha=0.45, color=PALETTE[cls],
                        label=CLASS_NAMES[cls], ax=ax, warn_singular=False)
    ax.set_title(title)
    ax.set_xlabel("Anomaly score (higher = more anomalous)")
    ax.legend()
    return _save(fig, name)


def plot_feature_importance(importances: np.ndarray, feature_names: Sequence[str],
                            top_n: int = 20, name: str = "feature_importance.png") -> Path:
    order = np.argsort(importances)[-top_n:]
    names = [feature_names[i] for i in order]
    colors = ["#e76f51" if n in ("iforest_anomaly_score", "centroid_distance") else "#264653"
              for n in names]
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.barh(range(len(order)), importances[order], color=colors)
    ax.set_yticks(range(len(order)), names)
    ax.set_title(f"Top {top_n} Random Forest Feature Importances\n(orange = hybrid unsupervised features)")
    ax.set_xlabel("Mean decrease in impurity")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(y_true, y_pred, name: str, title: str = "Confusion Matrix") -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, norm, sub in zip(axes, (None, "true"), ("Counts", "Row-normalised")):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize=norm)
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format=".2%" if norm else ",d")
        ax.set_title(f"{title} - {sub}")
        ax.grid(False)
    return _save(fig, name)


def plot_roc_curve(y_true, y_proba, name: str, title: str = "ROC Curve") -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax, name="Hybrid model",
                                     curve_kwargs={"color": "#e76f51", "lw": 2.5},
                                     plot_chance_level=True)
    ax.set_title(title)
    return _save(fig, name)


def plot_precision_recall(y_true, y_proba, name: str, title: str = "Precision-Recall Curve") -> Path:
    """Fixed version: draws onto an explicit ``ax``. The original notebook called
    ``plt.figure()`` and then ``PrecisionRecallDisplay.from_predictions`` which
    opened a *second* figure, so the saved PNG was blank."""
    fig, ax = plt.subplots(figsize=(8, 7))
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, ax=ax, name="Hybrid model",
                                            color="#264653", plot_chance_level=True)
    ax.set_title(title)
    return _save(fig, name)


def plot_model_comparison(results: dict[str, dict[str, float]],
                          metrics: Sequence[str] = ("accuracy", "precision", "recall", "f1", "roc_auc"),
                          name: str = "model_comparison.png") -> Path:
    rows = [{"model": m, "metric": k, "value": v[k]}
            for m, v in results.items() for k in metrics if k in v and v[k] is not None]
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.barplot(df, x="metric", y="value", hue="model", ax=ax, palette="mako")
    ax.set_ylim(0, 1.05)
    ax.set_title("UNSW-NB15 Test Set - Model Comparison")
    ax.legend(loc="lower right", fontsize=11)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
    return _save(fig, name)

"""End-to-end training pipeline.

    python -m src.train                 # full run
    python -m src.train --fast          # quick smoke run (sub-sampled, fewer trees)
    python -m src.train --skip-baselines --no-cic

Outputs
-------
artifacts/preprocessor.joblib, artifacts/hybrid_model.joblib
reports/metrics.json, reports/figures/*.png
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from . import __version__, config
from . import visualize as viz
from .model import HybridAnomalyDetector
from .preprocessing import (
    NetworkPreprocessor,
    bridge_cicids2017,
    load_cicids2017,
    load_unsw,
    split_xy,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("train")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    y_true = np.asarray(y_true)
    m = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
        "pr_auc": None,
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        m["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        m["pr_auc"] = float(average_precision_score(y_true, y_proba))
    return m


def bootstrap_f1_ci(y_true, y_pred, n_boot: int = 300, seed: int = config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    stats = [f1_score(y_true[i], y_pred[i], zero_division=0)
             for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n_boot))]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def _log_metrics(name: str, m: dict) -> None:
    auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
    logger.info("%-22s acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f  roc_auc=%s",
                name, m["accuracy"], m["precision"], m["recall"], m["f1"], auc)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run(fast: bool = False, skip_baselines: bool = False, use_cic: bool = True) -> dict:
    t0 = time.time()
    config.ensure_dirs()

    train_path = config.find_data_file(config.UNSW_TRAIN_FILE)
    test_path = config.find_data_file(config.UNSW_TEST_FILE)
    if not train_path or not test_path:
        raise FileNotFoundError(
            f"UNSW-NB15 CSVs not found in {[str(d) for d in config.DATA_SEARCH_DIRS]}. "
            "Run `python -m src.download_data` first."
        )
    logger.info("Train file: %s", train_path)
    logger.info("Test  file: %s", test_path)

    train_df, test_df = load_unsw(train_path), load_unsw(test_path)
    if fast:
        train_df = train_df.sample(min(30_000, len(train_df)), random_state=config.RANDOM_STATE)
        test_df = test_df.sample(min(30_000, len(test_df)), random_state=config.RANDOM_STATE)
    logger.info("Loaded train=%s test=%s", train_df.shape, test_df.shape)

    # ---------------- EDA (raw training data only) ----------------
    viz.plot_attack_categories(train_df)
    X_full, y_full = split_xy(train_df)
    X_test_raw, y_test = split_xy(test_df)
    viz.plot_class_distribution(y_full, "UNSW-NB15 train", "eda_class_distribution_train.png")
    viz.plot_correlation_heatmap(X_full, y_full)

    # ---------------- Split BEFORE fitting anything ----------------
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_full, y_full, test_size=config.VALIDATION_SIZE,
        stratify=y_full, random_state=config.RANDOM_STATE)

    pre = NetworkPreprocessor().fit(X_tr_raw)
    X_tr, X_val, X_te = pre.transform(X_tr_raw), pre.transform(X_val_raw), pre.transform(X_test_raw)
    feat_names = pre.feature_names_out
    y_tr, y_val, y_test = y_tr.to_numpy(), y_val.to_numpy(), y_test.to_numpy()

    rf_params = dict(config.RF_PARAMS)
    if fast:
        rf_params["n_estimators"] = 60

    results: dict[str, dict] = {}

    # ---------------- Baselines ----------------
    if not skip_baselines:
        baselines = {
            "Majority class": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "Random Forest only": RandomForestClassifier(**rf_params),
        }
        for name, clf in baselines.items():
            ts = time.time()
            clf.fit(X_tr, y_tr)
            proba = clf.predict_proba(X_te)[:, 1]
            m = compute_metrics(y_test, clf.predict(X_te), proba)
            m["train_seconds"] = round(time.time() - ts, 2)
            results[name] = m
            _log_metrics(name, m)

    # ---------------- Hybrid model ----------------
    ts = time.time()
    model = HybridAnomalyDetector(rf_params=rf_params).fit(X_tr, y_tr, feature_names=feat_names)
    model.tune_threshold(X_val, y_val)
    train_seconds = round(time.time() - ts, 2)

    proba_te = model.predict_proba(X_te)
    pred_te = (proba_te >= model.threshold).astype(int)
    hm = compute_metrics(y_test, pred_te, proba_te)
    hm["f1_95ci"] = bootstrap_f1_ci(y_test, pred_te)
    hm["threshold"] = model.threshold
    hm["train_seconds"] = train_seconds
    results["Hybrid (KMeans+IF+RF)"] = hm
    _log_metrics("Hybrid (KMeans+IF+RF)", hm)
    print("\nUNSW-NB15 test - classification report (hybrid):")
    print(classification_report(y_test, pred_te, target_names=viz.CLASS_NAMES, digits=4))

    val_metrics = compute_metrics(y_val, model.predict(X_val), model.predict_proba(X_val))

    # ---------------- Figures ----------------
    scores_te, clusters_te = model.hybrid_features(X_te)
    viz.plot_clusters(X_te, clusters_te, y_test, "clusters_pca.png")
    viz.plot_anomaly_scores(scores_te[:, 0], y_test, "anomaly_score_distribution.png",
                            "Per-cluster Isolation Forest score - UNSW test")
    viz.plot_feature_importance(model.feature_importances_, model.feature_names)
    viz.plot_confusion_matrix(y_test, pred_te, "unsw_confusion_matrix.png", "UNSW-NB15")
    viz.plot_roc_curve(y_test, proba_te, "unsw_roc_curve.png", "ROC - UNSW-NB15 test")
    viz.plot_precision_recall(y_test, proba_te, "unsw_precision_recall.png", "PR - UNSW-NB15 test")
    if len(results) > 1:
        viz.plot_model_comparison(results)

    # ---------------- Cross-dataset: CIC-IDS2017 ----------------
    cic_metrics = None
    cic_path = config.find_data_file(*config.CIC_FILES) if use_cic else None
    if cic_path:
        logger.info("Cross-dataset evaluation on %s", cic_path)
        X_cic_raw, y_cic = bridge_cicids2017(load_cicids2017(cic_path))
        if fast:
            idx = np.random.default_rng(config.RANDOM_STATE).choice(
                len(X_cic_raw), min(50_000, len(X_cic_raw)), replace=False)
            X_cic_raw, y_cic = X_cic_raw.iloc[idx], y_cic.iloc[idx]
        X_cic = pre.transform(X_cic_raw)
        y_cic = y_cic.to_numpy()
        proba_cic = model.predict_proba(X_cic)
        pred_cic = (proba_cic >= model.threshold).astype(int)
        cic_metrics = compute_metrics(y_cic, pred_cic, proba_cic)
        cic_metrics["bridged_features"] = sorted(X_cic_raw.columns.tolist())
        _log_metrics("CIC-IDS2017 (zero-shot)", cic_metrics)
        viz.plot_class_distribution(y_cic, "CIC-IDS2017 DoS-Wednesday", "cic_class_distribution.png")
        viz.plot_confusion_matrix(y_cic, pred_cic, "cic_confusion_matrix.png", "CIC-IDS2017")
        viz.plot_roc_curve(y_cic, proba_cic, "cic_roc_curve.png", "ROC - CIC-IDS2017 (zero-shot)")
        viz.plot_precision_recall(y_cic, proba_cic, "cic_precision_recall.png",
                                  "PR - CIC-IDS2017 (zero-shot)")
        viz.plot_anomaly_scores(model.anomaly_score(X_cic), y_cic, "cic_anomaly_score_distribution.png",
                                "Per-cluster Isolation Forest score - CIC-IDS2017")
    elif use_cic:
        logger.warning("CIC-IDS2017 file not found (%s) - skipping cross-dataset test.",
                       ", ".join(config.CIC_FILES))

    # ---------------- Persist ----------------
    joblib.dump(pre, config.PREPROCESSOR_PATH, compress=3)
    model.save(config.MODEL_PATH)

    report = {
        "project_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fast_mode": fast,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "data": {"train_rows": int(len(y_tr)), "val_rows": int(len(y_val)),
                 "test_rows": int(len(y_test)), "n_features": len(feat_names)},
        "unsw_validation": val_metrics,
        "unsw_test": results,
        "cicids2017_zero_shot": cic_metrics,
        "total_seconds": round(time.time() - t0, 1),
    }
    config.METRICS_PATH.write_text(json.dumps(report, indent=2))
    logger.info("Artifacts -> %s | metrics -> %s | %.1fs total",
                config.ARTIFACTS_DIR, config.METRICS_PATH, report["total_seconds"])
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Train the hybrid network anomaly detector.")
    p.add_argument("--fast", action="store_true", help="Sub-sample data & trees for a quick smoke test.")
    p.add_argument("--skip-baselines", action="store_true", help="Skip baseline model comparison.")
    p.add_argument("--no-cic", action="store_true", help="Skip CIC-IDS2017 cross-dataset evaluation.")
    a = p.parse_args()
    run(fast=a.fast, skip_baselines=a.skip_baselines, use_cic=not a.no_cic)


if __name__ == "__main__":
    main()

"""Hybrid K-Means + Isolation Forest + Random Forest detector.

Pipeline
--------
1. **K-Means** partitions (preprocessed) traffic into behavioural profiles.
2. One **Isolation Forest per cluster** learns what "typical" looks like inside
   that profile. Training is *label-free*, so it cannot leak the target.
3. Each flow is scored by **its own cluster's** forest (the original notebook
   used per-cluster scores on train but an average over all forests on test –
   a train/serve skew that is fixed here). Distance to the assigned centroid is
   added as a second unsupervised signal.
4. A **Random Forest** consumes ``[features, iforest_score, centroid_distance]``
   (SMOTE-balanced) and outputs an attack probability. The decision threshold is
   tuned on a held-out validation split to maximise F1.
"""
from __future__ import annotations

import logging
from typing import Optional

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import precision_recall_curve

from . import config

logger = logging.getLogger(__name__)

HYBRID_FEATURE_NAMES = ["iforest_anomaly_score", "centroid_distance"]


class HybridAnomalyDetector:
    def __init__(
        self,
        kmeans_params: Optional[dict] = None,
        iforest_params: Optional[dict] = None,
        rf_params: Optional[dict] = None,
        use_smote: bool = config.USE_SMOTE,
    ):
        self.kmeans_params = kmeans_params or dict(config.KMEANS_PARAMS)
        self.iforest_params = iforest_params or dict(config.IFOREST_PARAMS)
        self.rf_params = rf_params or dict(config.RF_PARAMS)
        self.use_smote = use_smote

        self.kmeans: Optional[KMeans] = None
        self.iforests: list[IsolationForest] = []
        self.classifier: Optional[RandomForestClassifier] = None
        self.threshold: float = 0.5
        self.feature_names: list[str] = []

    # ------------------------------------------------------------------ #
    # Unsupervised stage
    # ------------------------------------------------------------------ #
    def _fit_unsupervised(self, X: np.ndarray) -> None:
        self.kmeans = KMeans(**self.kmeans_params).fit(X)
        labels = self.kmeans.labels_
        self.iforests = []
        for c in range(self.kmeans.n_clusters):
            members = X[labels == c]
            forest = IsolationForest(**self.iforest_params)
            # Degenerate tiny clusters fall back to the global distribution
            forest.fit(members if len(members) >= 50 else X)
            self.iforests.append(forest)
            logger.info("  cluster %d: %d samples", c, len(members))

    def cluster_assign(self, X: np.ndarray) -> np.ndarray:
        return self.kmeans.predict(X)

    def hybrid_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (n,2) unsupervised features and cluster ids."""
        clusters = self.kmeans.predict(X)
        dists = self.kmeans.transform(X)[np.arange(len(X)), clusters]
        scores = np.empty(len(X), dtype=np.float64)
        for c, forest in enumerate(self.iforests):
            mask = clusters == c
            if mask.any():
                # Higher = more anomalous
                scores[mask] = -forest.decision_function(X[mask])
        return np.column_stack([scores, dists]), clusters

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        return self.hybrid_features(X)[0][:, 0]

    def _augment(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([X, self.hybrid_features(X)[0]]).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Full model
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[list[str]] = None):
        y = np.asarray(y).astype(int)
        logger.info("Fitting K-Means (%d clusters) + per-cluster Isolation Forests ...",
                    self.kmeans_params["n_clusters"])
        self._fit_unsupervised(X)
        X_aug = self._augment(X)
        self.feature_names = list(feature_names or [f"f{i}" for i in range(X.shape[1])])
        self.feature_names += HYBRID_FEATURE_NAMES

        if self.use_smote:
            from imblearn.over_sampling import SMOTE

            X_aug, y = SMOTE(**config.SMOTE_PARAMS).fit_resample(X_aug, y)
            logger.info("SMOTE balanced training set -> %d rows (%s)",
                        len(y), np.bincount(y).tolist())

        logger.info("Fitting Random Forest on %d x %d ...", *X_aug.shape)
        self.classifier = RandomForestClassifier(**self.rf_params).fit(X_aug, y)
        return self

    def tune_threshold(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        proba = self.predict_proba(X_val)
        precision, recall, thresholds = precision_recall_curve(y_val, proba)
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
        best = int(np.nanargmax(f1[:-1]))
        self.threshold = float(thresholds[best])
        logger.info("Validation-tuned threshold = %.4f (F1=%.4f)", self.threshold, f1[best])
        return self.threshold

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.classifier.predict_proba(self._augment(X))[:, 1]

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        t = self.threshold if threshold is None else threshold
        return (self.predict_proba(X) >= t).astype(int)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.classifier.feature_importances_

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path=config.MODEL_PATH) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=config.MODEL_PATH) -> "HybridAnomalyDetector":
        return joblib.load(path)

"""Leakage-free preprocessing for UNSW-NB15 and a semantic bridge for CIC-IDS2017.

Design rules
------------
* Every statistic (medians, category vocabularies, scaler moments) is learned on
  the **training split only** and re-used verbatim for validation / test / CIC /
  live API traffic.
* ``id`` and ``attack_cat`` are dropped (``attack_cat`` is a re-encoding of the
  target and was the main source of leakage in the original notebook).
* Unknown categories at inference time are mapped to the "infrequent" bucket
  instead of crashing (``OneHotEncoder(handle_unknown="infrequent_if_exist")``).
"""
from __future__ import annotations

import logging
import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config

logger = logging.getLogger(__name__)

# Ratio features: (name, numerator, denominator)
RATIO_FEATURES: list[tuple[str, str, str]] = [
    ("sbytes_dbytes_ratio", "sbytes", "dbytes"),
    ("sttl_dttl_ratio", "sttl", "dttl"),
    ("sload_dload_ratio", "sload", "dload"),
    ("spkts_dpkts_ratio", "spkts", "dpkts"),
    ("smean_dmean_ratio", "smean", "dmean"),
]


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def signed_log1p(x):
    """Compress heavy-tailed traffic counters while preserving sign."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append directional ratio features. ``+1`` in the denominator keeps them bounded."""
    df = df.copy()
    for name, num, den in RATIO_FEATURES:
        if num in df.columns and den in df.columns:
            n = pd.to_numeric(df[num], errors="coerce")
            d = pd.to_numeric(df[den], errors="coerce")
            df[name] = n / (d.abs() + 1.0)
    return df


def load_unsw(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    before = len(df)
    df = df.dropna(subset=[config.TARGET_COL])
    if len(df) != before:
        logger.warning("Dropped %d rows without a label from %s", before - len(df), path)
    df[config.TARGET_COL] = df[config.TARGET_COL].astype(int)
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = df[config.TARGET_COL].astype(int)
    X = df.drop(columns=[config.TARGET_COL, *[c for c in config.DROP_COLS if c in df.columns]])
    return X, y


# --------------------------------------------------------------------------- #
# Preprocessor
# --------------------------------------------------------------------------- #
class NetworkPreprocessor:
    """Imputation + ratio engineering + log/scale + one-hot, fitted on train only."""

    def __init__(self, categorical_cols: Iterable[str] = config.CATEGORICAL_COLS):
        self.categorical_cols = list(categorical_cols)
        self.numeric_cols: list[str] = []
        self.raw_columns: list[str] = []
        self.numeric_medians: dict[str, float] = {}
        self.column_transformer: Optional[ColumnTransformer] = None

    # ---- internal --------------------------------------------------------- #
    def _clean(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # Make sure every expected raw column exists (API / CIC may omit some)
        for col in self.raw_columns:
            if col not in X.columns:
                X[col] = np.nan
        X = X[self.raw_columns]
        for col in self.categorical_cols:
            X[col] = X[col].astype("string").str.strip().str.lower().fillna("missing")
            X[col] = X[col].replace({"": "missing"}).astype(object)
        base_numeric = [c for c in self.raw_columns if c not in self.categorical_cols]
        for col in base_numeric:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        X[base_numeric] = X[base_numeric].replace([np.inf, -np.inf], np.nan)
        if self.numeric_medians:
            X[base_numeric] = X[base_numeric].fillna(
                {c: self.numeric_medians[c] for c in base_numeric}
            )
        X = add_ratio_features(X)
        return X

    # ---- public API ------------------------------------------------------- #
    def fit(self, X: pd.DataFrame) -> "NetworkPreprocessor":
        self.raw_columns = list(X.columns)
        self.categorical_cols = [c for c in self.categorical_cols if c in self.raw_columns]
        base_numeric = [c for c in self.raw_columns if c not in self.categorical_cols]

        numeric = X[base_numeric].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        missing = numeric.isna().sum()
        if missing.any():
            logger.info("Missing numeric values (imputed with train median):\n%s",
                        missing[missing > 0])
        self.numeric_medians = numeric.median().fillna(0.0).to_dict()

        Xc = self._clean(X)
        self.numeric_cols = [c for c in Xc.columns if c not in self.categorical_cols]

        numeric_pipe = Pipeline([
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
        cat_pipe = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=config.OHE_MIN_FREQUENCY,
            sparse_output=False,
        )
        self.column_transformer = ColumnTransformer(
            [("num", numeric_pipe, self.numeric_cols),
             ("cat", cat_pipe, self.categorical_cols)],
            verbose_feature_names_out=False,
        )
        self.column_transformer.fit(Xc)
        logger.info("Preprocessor fitted: %d raw cols -> %d model features",
                    len(self.raw_columns), len(self.feature_names_out))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.column_transformer is None:
            raise RuntimeError("NetworkPreprocessor must be fitted before transform().")
        out = self.column_transformer.transform(self._clean(X))
        return np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def feature_names_out(self) -> list[str]:
        return list(self.column_transformer.get_feature_names_out())


# --------------------------------------------------------------------------- #
# CIC-IDS2017 -> UNSW-NB15 semantic bridge
# --------------------------------------------------------------------------- #
def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# Canonical CIC concept -> possible column names (CICFlowMeter CSV + dhoogla parquet)
_CIC_ALIASES: dict[str, list[str]] = {
    "duration_us": ["Flow Duration"],
    "fwd_pkts": ["Total Fwd Packets", "Total Fwd Packet"],
    "bwd_pkts": ["Total Backward Packets", "Total Bwd packets", "Total Bwd Packets"],
    "fwd_bytes": ["Total Length of Fwd Packets", "Fwd Packets Length Total",
                  "Total Length of Fwd Packet"],
    "bwd_bytes": ["Total Length of Bwd Packets", "Bwd Packets Length Total",
                  "Total Length of Bwd Packet"],
    "fwd_len_mean": ["Fwd Packet Length Mean"],
    "bwd_len_mean": ["Bwd Packet Length Mean"],
    "fwd_iat_mean": ["Fwd IAT Mean"],
    "bwd_iat_mean": ["Bwd IAT Mean"],
    "fwd_iat_std": ["Fwd IAT Std"],
    "bwd_iat_std": ["Bwd IAT Std"],
    "flow_pkts_s": ["Flow Packets/s"],
    "protocol": ["Protocol"],
    "dst_port": ["Destination Port", "Dst Port"],
    "fin_flags": ["FIN Flag Count"],
    "rst_flags": ["RST Flag Count"],
    "syn_flags": ["SYN Flag Count"],
    "label": ["Label"],
}

_PROTO_MAP = {6: "tcp", 17: "udp", 1: "icmp", 0: "hopopt"}
_PORT_SERVICE = {80: "http", 8080: "http", 443: "ssl", 21: "ftp", 20: "ftp-data",
                 22: "ssh", 25: "smtp", 53: "dns", 110: "pop3", 161: "snmp",
                 194: "irc", 1812: "radius", 67: "dhcp"}


def _resolve(df: pd.DataFrame) -> dict[str, str]:
    lookup = {_norm(c): c for c in df.columns}
    found = {}
    for key, aliases in _CIC_ALIASES.items():
        for alias in aliases:
            if _norm(alias) in lookup:
                found[key] = lookup[_norm(alias)]
                break
    return found


def bridge_cicids2017(cic_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Translate CICFlowMeter flows into the UNSW-NB15 raw feature schema.

    Units are harmonised (µs -> s, µs -> ms, bytes -> bits/s). Features that have
    no semantic equivalent in CIC-IDS2017 (TTL, TCP sequence numbers, ``ct_*``
    connection counters, ...) are left as NaN and later imputed with the
    *UNSW training medians* by :class:`NetworkPreprocessor`.
    """
    cols = _resolve(cic_df)
    if "label" not in cols:
        raise ValueError("CIC-IDS2017 frame has no 'Label' column.")
    get = lambda k: pd.to_numeric(cic_df[cols[k]], errors="coerce") if k in cols else None  # noqa: E731

    y = (~cic_df[cols["label"]].astype(str).str.upper().str.contains("BENIGN")).astype(int)
    out = pd.DataFrame(index=cic_df.index)

    dur_s = get("duration_us") / 1e6 if "duration_us" in cols else None
    if dur_s is not None:
        out["dur"] = dur_s.clip(lower=0)
    if "fwd_pkts" in cols:
        out["spkts"] = get("fwd_pkts")
    if "bwd_pkts" in cols:
        out["dpkts"] = get("bwd_pkts")
    if "fwd_bytes" in cols:
        out["sbytes"] = get("fwd_bytes")
    if "bwd_bytes" in cols:
        out["dbytes"] = get("bwd_bytes")

    safe_dur = None if dur_s is None else dur_s.where(dur_s > 0)
    if "flow_pkts_s" in cols:
        out["rate"] = get("flow_pkts_s")
    elif safe_dur is not None and {"spkts", "dpkts"} <= set(out.columns):
        out["rate"] = (out["spkts"] + out["dpkts"]) / safe_dur
    if safe_dur is not None:
        if "sbytes" in out:
            out["sload"] = out["sbytes"] * 8 / safe_dur
        if "dbytes" in out:
            out["dload"] = out["dbytes"] * 8 / safe_dur

    # Inter-arrival times & jitter: CIC in µs, UNSW in ms
    for unsw_col, key in (("sinpkt", "fwd_iat_mean"), ("dinpkt", "bwd_iat_mean"),
                          ("sjit", "fwd_iat_std"), ("djit", "bwd_iat_std")):
        if key in cols:
            out[unsw_col] = get(key) / 1e3
    if "fwd_len_mean" in cols:
        out["smean"] = get("fwd_len_mean")
    if "bwd_len_mean" in cols:
        out["dmean"] = get("bwd_len_mean")

    if "protocol" in cols:
        out["proto"] = get("protocol").map(_PROTO_MAP).fillna("other")
    else:
        out["proto"] = "tcp"  # DoS-Wednesday traffic is overwhelmingly TCP
    if "dst_port" in cols:
        out["service"] = get("dst_port").map(_PORT_SERVICE).fillna("-")
    else:
        out["service"] = "-"
    # Approximate UNSW (Argus) connection state from TCP flags / reply traffic
    has_reply = out["dpkts"].fillna(0) > 0 if "dpkts" in out else pd.Series(False, index=out.index)
    state = np.where(has_reply, "con", "int").astype(object)
    is_tcp = (out["proto"] == "tcp").to_numpy()
    if "syn_flags" in cols:
        state[is_tcp & (get("syn_flags").fillna(0) > 0).to_numpy() & ~has_reply.to_numpy()] = "req"
    if "rst_flags" in cols:
        state[is_tcp & (get("rst_flags").fillna(0) > 0).to_numpy()] = "rst"
    if "fin_flags" in cols:
        state[is_tcp & (get("fin_flags").fillna(0) > 0).to_numpy()] = "fin"
    out["state"] = state

    out = out.replace([np.inf, -np.inf], np.nan)
    logger.info("CIC bridge mapped %d UNSW features from %d CIC columns",
                out.shape[1], len(cols) - 1)
    return out.reset_index(drop=True), y.reset_index(drop=True)


def load_cicids2017(path) -> pd.DataFrame:
    path = str(path)
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, low_memory=False)

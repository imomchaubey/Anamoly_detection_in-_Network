"""FastAPI real-time network-flow anomaly inference service.

    uvicorn app:app --reload --port 8000
    # docs: http://127.0.0.1:8000/docs

Any UNSW-NB15 flow feature may be omitted - missing values are imputed with the
training medians stored in the preprocessor, so partial telemetry still works.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src import __version__, config
from src.model import HybridAnomalyDetector  # noqa: F401  (needed to unpickle)

logger = logging.getLogger("uvicorn.error")
STATE: dict = {}


def _load_artifacts() -> None:
    if not (config.MODEL_PATH.exists() and config.PREPROCESSOR_PATH.exists()):
        raise RuntimeError("Model artifacts missing - run `python -m src.train` first.")
    STATE["preprocessor"] = joblib.load(config.PREPROCESSOR_PATH)
    STATE["model"] = joblib.load(config.MODEL_PATH)
    STATE["metrics"] = (json.loads(config.METRICS_PATH.read_text())
                        if config.METRICS_PATH.exists() else None)
    logger.info("Loaded model (threshold=%.4f)", STATE["model"].threshold)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        _load_artifacts()
    except RuntimeError as exc:
        logger.error(str(exc))
    yield
    STATE.clear()


app = FastAPI(
    title="Network Flow Anomaly Detection API",
    description="Hybrid K-Means + Isolation Forest + Random Forest IDS trained on UNSW-NB15.",
    version=__version__,
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class NetworkFlow(BaseModel):
    """A single flow record using UNSW-NB15 feature names (all optional)."""

    model_config = ConfigDict(extra="ignore", json_schema_extra={"example": {
        "dur": 0.121478, "proto": "tcp", "service": "-", "state": "FIN",
        "spkts": 6, "dpkts": 4, "sbytes": 258, "dbytes": 172, "rate": 74.08749,
        "sttl": 252, "dttl": 254, "sload": 14158.94, "dload": 8495.365,
        "sinpkt": 24.2956, "dinpkt": 8.375, "smean": 43, "dmean": 43,
        "ct_srv_src": 1, "ct_state_ttl": 0, "ct_dst_ltm": 1, "ct_src_ltm": 1, "ct_srv_dst": 1,
    }})

    dur: Optional[float] = Field(None, description="Flow duration (s)")
    proto: Optional[str] = Field(None, description="Transport protocol, e.g. tcp/udp")
    service: Optional[str] = Field(None, description="Application service, '-' if none")
    state: Optional[str] = Field(None, description="Connection state, e.g. FIN/INT/CON")
    spkts: Optional[float] = None
    dpkts: Optional[float] = None
    sbytes: Optional[float] = None
    dbytes: Optional[float] = None
    rate: Optional[float] = None
    sttl: Optional[float] = None
    dttl: Optional[float] = None
    sload: Optional[float] = None
    dload: Optional[float] = None
    sloss: Optional[float] = None
    dloss: Optional[float] = None
    sinpkt: Optional[float] = None
    dinpkt: Optional[float] = None
    sjit: Optional[float] = None
    djit: Optional[float] = None
    swin: Optional[float] = None
    stcpb: Optional[float] = None
    dtcpb: Optional[float] = None
    dwin: Optional[float] = None
    tcprtt: Optional[float] = None
    synack: Optional[float] = None
    ackdat: Optional[float] = None
    smean: Optional[float] = None
    dmean: Optional[float] = None
    trans_depth: Optional[float] = None
    response_body_len: Optional[float] = None
    ct_srv_src: Optional[float] = None
    ct_state_ttl: Optional[float] = None
    ct_dst_ltm: Optional[float] = None
    ct_src_dport_ltm: Optional[float] = None
    ct_dst_sport_ltm: Optional[float] = None
    ct_dst_src_ltm: Optional[float] = None
    is_ftp_login: Optional[float] = None
    ct_ftp_cmd: Optional[float] = None
    ct_flw_http_mthd: Optional[float] = None
    ct_src_ltm: Optional[float] = None
    ct_srv_dst: Optional[float] = None
    is_sm_ips_ports: Optional[float] = None


class Prediction(BaseModel):
    is_anomaly: bool
    label: str
    attack_probability: float
    anomaly_score: float = Field(..., description="Per-cluster Isolation Forest score (higher = stranger)")
    cluster: int
    threshold: float


class BatchRequest(BaseModel):
    flows: list[NetworkFlow] = Field(..., min_length=1, max_length=10_000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n_anomalies: int
    latency_ms: float


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def _infer(flows: list[NetworkFlow]) -> list[Prediction]:
    if "model" not in STATE:
        raise HTTPException(503, "Model not loaded - train the model first.")
    pre, model = STATE["preprocessor"], STATE["model"]
    df = pd.DataFrame([f.model_dump() for f in flows])
    X = pre.transform(df)
    proba = model.predict_proba(X)
    hyb, clusters = model.hybrid_features(X)
    out = []
    for p, s, c in zip(proba, hyb[:, 0], clusters):
        flag = bool(p >= model.threshold)
        out.append(Prediction(is_anomaly=flag, label="Attack" if flag else "Normal",
                              attack_probability=round(float(p), 6),
                              anomaly_score=round(float(s), 6), cluster=int(c),
                              threshold=round(model.threshold, 6)))
    return out


@app.get("/", tags=["meta"])
def root():
    return {"service": app.title, "version": __version__, "docs": "/docs"}


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok" if "model" in STATE else "model_not_loaded",
            "model_loaded": "model" in STATE}


@app.get("/model/info", tags=["meta"])
def model_info():
    if "model" not in STATE:
        raise HTTPException(503, "Model not loaded.")
    m: HybridAnomalyDetector = STATE["model"]
    metrics = STATE.get("metrics") or {}
    return {
        "threshold": m.threshold,
        "n_clusters": m.kmeans.n_clusters,
        "n_model_features": len(m.feature_names),
        "raw_input_features": STATE["preprocessor"].raw_columns,
        "unsw_test_metrics": (metrics.get("unsw_test") or {}).get("Hybrid (KMeans+IF+RF)"),
        "cicids2017_zero_shot": metrics.get("cicids2017_zero_shot"),
    }


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(flow: NetworkFlow):
    return _infer([flow])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["inference"])
def predict_batch(req: BatchRequest):
    t = time.perf_counter()
    preds = _infer(req.flows)
    return BatchResponse(predictions=preds, n_anomalies=int(np.sum([p.is_anomaly for p in preds])),
                         latency_ms=round((time.perf_counter() - t) * 1e3, 2))

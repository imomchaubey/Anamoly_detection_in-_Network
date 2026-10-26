# 🛡️ Hybrid Network Anomaly Detection — UNSW-NB15 → CIC-IDS2017

A modular intrusion detection system with a FastAPI inference service. It **stacks
unsupervised anomaly signals (K-Means + per-cluster Isolation Forest) under a
supervised Random Forest**. It is trained on **UNSW-NB15** and stress-tested
zero-shot on **CIC-IDS2017** through a semantic feature bridge that converts units between the two datasets.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-inference-009688)

---

## 📈 Results (UNSW-NB15 official test split, 175,341 flows)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority class (baseline) | 0.681 | 0.681 | 1.000 | 0.810 | 0.500 |
| Logistic Regression | 0.886 | 0.988 | 0.843 | 0.910 | 0.982 |
| Random Forest only | 0.905 | 0.988 | 0.871 | 0.926 | 0.986 |
| **Hybrid (K-Means + IF + RF)** | **0.907** | **0.987** | **0.874** | **0.927** | **0.986** |

* Hybrid F1 95% bootstrap CI: **[0.926, 0.928]**. PR-AUC: **0.993**.
* The decision threshold (0.466) is tuned on a stratified validation split taken from the training data. The test set is never used for tuning.
* Validation F1 is 0.979 and test F1 is 0.927. The gap comes from the known distribution shift between the official UNSW train and test files.

### Cross-dataset generalisation (CIC-IDS2017 DoS-Wednesday, 584,991 flows, zero-shot)

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.402 | 0.349 | 0.930 | 0.507 | 0.435 |

> [!IMPORTANT]
> **The model does not transfer to CIC-IDS2017.** Only 17 of the 42 UNSW features can be mapped from CICFlowMeter output. The top predictors (TTL, `ct_*` connection counters) have no CIC equivalent and are filled with training medians. A ROC-AUC below 0.5 means the learned decision rules do not apply to the new network. Fixing this would take domain adaptation, a shared feature set, or fine-tuning on target data. This project reports the failure honestly instead of hiding it.

> [!NOTE]
> **Why are these numbers lower than the old notebook's "95% accuracy / 1.00 precision"?**
> The original pipeline had several sources of data leakage. These have now been removed:
> 1. `attack_cat` (a re-encoding of the label) and the row `id` were used as features.
> 2. Label encoders were fitted on train **and** test data combined.
> 3. Training anomaly scores came from per-cluster forests, but test scores averaged *all* forests (train/serve skew).
> 4. No validation split, so thresholds and evaluation used the same data.

---

## 🧠 Architecture

```mermaid
flowchart LR
    A[Raw flow<br/>42 UNSW features] --> B[NetworkPreprocessor<br/>median impute · ratio features<br/>signed-log · scale · one-hot]
    B --> C[K-Means<br/>5 traffic profiles]
    C --> D[Isolation Forest<br/>per cluster]
    B --> E
    C -- centroid distance --> E[Random Forest<br/>SMOTE-balanced]
    D -- anomaly score --> E
    E --> F[P attack ≥ tuned threshold]
```

| Stage | Purpose |
|---|---|
| **Preprocessing** | Learned on the training split only. It adds 5 directional ratio features (`sbytes/dbytes`, `smean/dmean`, …), a signed log transform for heavy-tailed counters, and one-hot encoding with an *infrequent* bucket so unseen protocols don't crash inference. |
| **K-Means** | Groups traffic into behavioural profiles. |
| **Isolation Forest / cluster** | Label-free novelty score within each profile. Each flow is scored by **its own** cluster's forest. |
| **Random Forest** | Uses the features plus `iforest_anomaly_score` and `centroid_distance`. Classes are balanced with SMOTE. |

---

## 📁 Project structure

```text
.
├── data/                  # datasets (.csv / .parquet) – gitignored
├── artifacts/             # preprocessor.joblib, hybrid_model.joblib – gitignored
├── reports/
│   ├── metrics.json       # full metrics of the last training run
│   └── figures/           # 300-dpi evaluation & EDA plots
├── src/
│   ├── config.py          # paths, data search dirs, hyperparameters
│   ├── download_data.py   # kagglehub downloader
│   ├── preprocessing.py   # leakage-free preprocessor + CIC-IDS2017 bridge
│   ├── model.py           # HybridAnomalyDetector
│   ├── visualize.py       # EDA / evaluation plots
│   └── train.py           # end-to-end training & evaluation
├── app.py                 # FastAPI inference service
└── requirements.txt
```

---

## 🚀 Quick start

```bash
# 1. Environment
uv venv && .venv\Scripts\activate          # or: python -m venv .venv
uv pip install -r requirements.txt

# 2. Data (needs Kaggle credentials; existing files in data/ or ../dataset are reused)
python -m src.download_data

# 3. Train + evaluate (~1 min on a laptop)
python -m src.train                 # full run
python -m src.train --fast          # quick smoke test

# 4. Serve
uvicorn app:app --reload --port 8000   # → http://127.0.0.1:8000/docs
```

Datasets are looked up in `$ANOMALY_DATA_DIR`, then `./data`, then `../dataset`.

| Dataset | Kaggle handle | Files |
|---|---|---|
| UNSW-NB15 | `mrwellsdavid/unsw-nb15` | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` |
| CIC-IDS2017 | `dhoogla/cicids2017` | `DoS-Wednesday-no-metadata.parquet` |

---

## 🌐 API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness + model-loaded flag |
| GET | `/model/info` | Threshold, features, stored test metrics |
| POST | `/predict` | Score one flow |
| POST | `/predict/batch` | Score up to 10,000 flows |

Every feature is optional. Missing fields are filled with training medians, so partial telemetry still gets scored.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"dur":0.12,"proto":"tcp","service":"-","state":"FIN","spkts":6,"dpkts":4,"sbytes":258,"dbytes":172,"sttl":252,"dttl":254}'
```

```json
{"is_anomaly": true, "label": "Attack", "attack_probability": 0.7654,
 "anomaly_score": 0.0554, "cluster": 1, "threshold": 0.4661}
```

---

## 🖼️ Selected figures

| | |
|---|---|
| ![Model comparison](reports/figures/model_comparison.png) | ![Feature importance](reports/figures/feature_importance.png) |
| ![Confusion matrix](reports/figures/unsw_confusion_matrix.png) | ![PR curve](reports/figures/unsw_precision_recall.png) |
| ![Clusters](reports/figures/clusters_pca.png) | ![CIC confusion](reports/figures/cic_confusion_matrix.png) |

All figures live in [`reports/figures`](reports/figures).

---

## 🔭 Future work
* Domain adaptation and a shared, CICFlowMeter-native feature set for cross-network transfer.
* Multi-class attack-category classification.
* Docker image, CI tests, and drift monitoring on live traffic.

---

**Author:** Om Prakash Chaubey · [GitHub](https://github.com/imomchaubey)

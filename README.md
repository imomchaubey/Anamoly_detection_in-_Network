# Network Anomaly Detection System

A robust, machine-learning-based intrusion detection system (IDS) that combines unsupervised clustering with supervised classification. This project demonstrates high-performance anomaly detection and evaluates model generalizability across different network traffic distributions.

## 🚀 Overview
Traditional IDS often struggle with evolving attack patterns. This system implements a **hybrid pipeline**:
1.  **Clustering (K-Means)**: Groups similar network traffic profiles.
2.  **Anomaly Scoring (Isolation Forest)**: Generates local anomaly scores within each cluster.
3.  **Final Classification (Random Forest)**: Uses original features + anomaly scores to perform high-accuracy binary classification (Normal vs. Attack).

## 📊 Datasets
The model is trained and cross-validated using two industry-standard datasets:
* **UNSW-NB15**: Primary dataset for training and validation.
* **CIC-IDS2017**: Used for "Wild" testing (specifically the DoS-Wednesday subset) to evaluate cross-dataset performance.

## 🛠️ Key Features
* **SMOTE Oversampling**: Handles class imbalance to ensure the model doesn't ignore minority attack classes.
* **Feature Engineering**: Calculates custom ratios (e.g., `sbytes_dbytes_ratio`, `sload_dload_ratio`) to capture protocol-specific behaviors.
* **Hybrid Modeling**: Integrates `Isolation Forest` decision functions as a new feature into a `Random Forest` classifier.
* **Visual Analytics**: Generates PCA cluster visualizations, ROC curves, Confusion Matrices, and Feature Importance plots.

## 📈 Performance Results
### UNSW-NB15 Evaluation:
* **Accuracy**: 95%
* **F1-Score (Attack)**: 0.96
* **Precision (Attack)**: 1.00 (Zero False Positives in primary testing)

### CIC-IDS2017 Cross-Testing:
The model demonstrates the challenges of **domain adaptation**, showing how feature alignment impacts accuracy when moving from UNSW to CIC-IDS environments.

## 📁 Project Structure
```text
├── ANOMALY_DETECTION_IN_NETWORK.ipynb  # Main Python Notebook
├── UNSW_NB15_training-set.csv         # Training Data (Required)
├── UNSW_NB15_testing-set.csv          # Testing Data (Required)
├── DoS-Wednesday-no-metadata.parquet  # Cross-testing Data
└── plots/                             # Generated visualizations

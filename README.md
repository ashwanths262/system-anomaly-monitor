# System Resource & Process Anomaly Monitor

A real-time host telemetry and unsupervised anomaly detection dashboard built with **Python**, **Streamlit**, **psutil**, **Pandas**, **NumPy**, and **scikit-learn**.

## Problem & Motivation
Standard OS task managers show instantaneous resource usage and require manual scanning to spot abnormal behavior. This tool continuously tracks system and process telemetry, learns a baseline over a rolling observation window using **Isolation Forest**, attributes anomalies to the most deviated feature, and highlights the highest-resource process for operator review.

## Architecture & Pipeline
1. **Telemetry Collector (`psutil`):** Samples CPU percentage, RAM percentage, incremental disk write volume (`KB`), incremental outbound network volume (`KB`), process count, and highest combined CPU/RAM process (`name` + `PID`) into a rolling session buffer (`MAX_HISTORY = 300`).
2. **Feature Normalization (`StandardScaler`):** Standardizes telemetry features so high-magnitude byte counters do not dominate percentage metrics.
3. **Anomaly Scoring (`IsolationForest`):** Once `MIN_SAMPLES` (`20`) baseline snapshots are gathered, fits an Isolation Forest model using the configured `contamination` rate to flag anomalies (`-1`) and compute continuous anomaly scores.
4. **Root-Cause & Process Attribution:** Uses absolute standardized feature values (`|z|`) to report the primary deviating metric (`root_cause`) alongside the top active process (`top_process`) at that snapshot.
5. **Interactive Dashboard (`Streamlit`):** Displays live KPIs, time-series charts, a reverse-chronological anomaly log, real-time parameter controls, and safe process termination (`psutil.Process.terminate()`).

## Setup & Run (Windows PowerShell / Linux)
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py

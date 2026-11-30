# System Resource & Process Anomaly Monitor

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-IsolationForest-F7931E.svg)](https://scikit-learn.org/)

A real-time host telemetry and unsupervised anomaly detection dashboard for monitoring system resource utilization and high-impact processes using **Python**, **Streamlit**, **psutil**, **NumPy**, **Pandas**, and **scikit-learn**.

---

## Problem Statement
Standard operating system task managers present instantaneous snapshots and rely on manual inspection or rigid static thresholds. Static thresholds frequently miss multi-metric shifts or gradual resource drift, while manual monitoring does not scale during active workloads. This application continuously collects host telemetry, learns a rolling baseline without labeled data, flags anomalous snapshots, attributes deviations to the highest-variance feature, and identifies the top resource-consuming process.

---

## Methodology & System Architecture

```text
[Host OS via psutil]
        │
        ▼
[Rolling Snapshot Buffer]  ──▶ cpu_pct, ram_pct, disk_write_kb, net_sent_kb, proc_count
        │
        ▼
[StandardScaler]           ──▶ Zero-mean, unit-variance normalization
        │
        ▼
[IsolationForest]          ──▶ Anomaly label (-1 / 1) + decision_function score
        │
        ▼
[Attribution & UI]         ──▶ Max |z| root_cause + top process + Streamlit dashboard

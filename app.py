"""System Resource & Process Anomaly Monitor.

Real-time host telemetry collector, unsupervised anomaly detector
(StandardScaler + IsolationForest), feature-level root-cause attribution,
and interactive process inspection/termination dashboard built with Streamlit.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import psutil
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURES: list[str] = [
    "cpu_pct",
    "ram_pct",
    "disk_write_kb",
    "net_sent_kb",
    "proc_count",
]
MAX_HISTORY: int = 300
MIN_SAMPLES: int = 20


def init_session_state() -> None:
    """Initialize rolling telemetry history and baseline I/O counters."""
    if "history" not in st.session_state:
        st.session_state.history: list[dict[str, Any]] = []
    if "prev_net" not in st.session_state:
        st.session_state.prev_net = psutil.net_io_counters()
    if "prev_disk" not in st.session_state:
        st.session_state.prev_disk = psutil.disk_io_counters()


def get_top_process() -> tuple[str, int]:
    """Identify the process with the highest combined CPU and memory share."""
    candidates: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
        try:
            info = proc.info
            if info.get("pid") is not None:
                candidates.append(info)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    if not candidates:
        return "Unavailable", 0

    top = max(
        candidates,
        key=lambda item: float(item.get("cpu_percent") or 0.0)
        + float(item.get("memory_percent") or 0.0),
    )
    proc_name = str(top.get("name") or "unknown")
    proc_pid = int(top["pid"])
    return f"{proc_name} (PID {proc_pid})", proc_pid


def collect_snapshot() -> dict[str, Any]:
    """Collect a single telemetry snapshot including delta disk and network I/O."""
    net_now = psutil.net_io_counters()
    disk_now = psutil.disk_io_counters()

    prev_net = st.session_state.prev_net
    prev_disk = st.session_state.prev_disk

    disk_write_kb = 0.0
    if disk_now is not None and prev_disk is not None:
        disk_write_kb = max(0.0, (disk_now.write_bytes - prev_disk.write_bytes) / 1024.0)

    net_sent_kb = 0.0
    if net_now is not None and prev_net is not None:
        net_sent_kb = max(0.0, (net_now.bytes_sent - prev_net.bytes_sent) / 1024.0)

    if disk_now is not None:
        st.session_state.prev_disk = disk_now
    if net_now is not None:
        st.session_state.prev_net = net_now

    top_label, top_pid = get_top_process()

    return {
        "timestamp": pd.Timestamp.now().strftime("%H:%M:%S"),
        "cpu_pct": float(psutil.cpu_percent(interval=None)),
        "ram_pct": float(psutil.virtual_memory().percent),
        "disk_write_kb": round(disk_write_kb, 2),
        "net_sent_kb": round(net_sent_kb, 2),
        "proc_count": int(len(psutil.pids())),
        "top_process": top_label,
        "top_pid": int(top_pid),
    }


def detect_anomalies(df: pd.DataFrame, contamination: float) -> pd.DataFrame:
    """Scale telemetry features, fit IsolationForest, and compute top Z-score cause."""
    result = df.copy()
    if len(result) < MIN_SAMPLES:
        result["anomaly"] = 1
        result["score"] = 0.0
        result["root_cause"] = "Warming up..."
        return result

    scaler = StandardScaler()
    scaled = scaler.fit_transform(result[FEATURES].to_numpy(dtype=float))

    model = IsolationForest(contamination=contamination, random_state=42)
    result["anomaly"] = model.fit_predict(scaled)
    result["score"] = model.decision_function(scaled)

    abs_z = pd.DataFrame(np.abs(scaled), columns=FEATURES, index=result.index)
    result["root_cause"] = abs_z.idxmax(axis=1)
    return result


def main() -> None:
    """Render the Streamlit dashboard and run the live monitoring loop."""
    st.set_page_config(
        page_title="System Resource & Process Anomaly Monitor",
        layout="wide",
    )
    st.title("System Resource & Process Anomaly Monitor")
    st.caption(
        "Real-time OS telemetry, Isolation Forest anomaly detection, "
        "root-cause metric attribution, and process control."
    )

    init_session_state()

    st.sidebar.header("Controls")
    poll_sec = st.sidebar.slider("Poll Interval (sec)", min_value=1, max_value=5, value=2)
    contamination = st.sidebar.slider(
        "Contamination (Expected Anomaly Share)",
        min_value=0.01,
        max_value=0.15,
        value=0.05,
        step=0.01,
    )
    running = st.sidebar.toggle("Live Monitoring", value=True)

    if st.sidebar.button("Clear History"):
        st.session_state.history = []
        st.rerun()

    snapshot = collect_snapshot()
    st.session_state.history.append(snapshot)
    st.session_state.history = st.session_state.history[-MAX_HISTORY:]

    raw_df = pd.DataFrame(st.session_state.history)
    df = detect_anomalies(raw_df, contamination=contamination)
    latest = df.iloc[-1]

    if len(df) < MIN_SAMPLES:
        status = "WARMUP"
    elif int(latest["anomaly"]) == -1:
        status = "ANOMALY"
    else:
        status = "NORMAL"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("CPU Usage", f"{latest['cpu_pct']:.1f}%")
    k2.metric("RAM Usage", f"{latest['ram_pct']:.1f}%")
    k3.metric("Disk Write Delta", f"{latest['disk_write_kb']:.1f} KB")
    k4.metric("Status", status, f"{len(df)}/{MIN_SAMPLES} baseline samples")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("CPU & RAM Utilization (%)")
        st.line_chart(df.set_index("timestamp")[["cpu_pct", "ram_pct"]])
    with c2:
        st.subheader("Anomaly Score (Lower = More Anomalous)")
        st.line_chart(df.set_index("timestamp")[["score"]])

    st.subheader("Detected Anomalies & Suspect Processes")
    anomalies = df[df["anomaly"] == -1].iloc[::-1]

    if len(df) < MIN_SAMPLES:
        remaining = MIN_SAMPLES - len(df)
        st.info(
            f"Collecting baseline snapshots: {remaining} remaining "
            f"(~{remaining * poll_sec}s at current poll interval)."
        )
    elif anomalies.empty:
        st.success("No anomalies detected in the current rolling window.")
    else:
        cols = [
            "timestamp",
            "cpu_pct",
            "ram_pct",
            "disk_write_kb",
            "net_sent_kb",
            "proc_count",
            "root_cause",
            "top_process",
        ]
        st.dataframe(anomalies[cols], use_container_width=True)

        suspect_pid = int(anomalies.iloc[0]["top_pid"])
        suspect_label = str(anomalies.iloc[0]["top_process"])
        if suspect_pid > 0 and st.button(f"Terminate Suspect Process ({suspect_label})"):
            try:
                psutil.Process(suspect_pid).terminate()
                st.warning(f"Sent termination signal to {suspect_label}.")
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess) as exc:
                st.error(f"Could not terminate PID {suspect_pid}: {exc}")

    if running:
        time.sleep(poll_sec)
        st.rerun()


if __name__ == "__main__":
    main()

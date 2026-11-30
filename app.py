"""Real-time System Resource & Process Anomaly Monitor.

Detects whether the runtime is a local host machine or a cloud/container
environment, collects rolling system and process telemetry via `psutil`,
standardizes features with `StandardScaler`, fits `IsolationForest` on
baseline milestones to avoid refitting every poll tick, attributes primary
deviations via standardized feature magnitudes, and renders a Streamlit UI.
"""

from __future__ import annotations

import os
import sys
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
RETRAIN_STEP: int = 10


def detect_runtime_environment() -> tuple[str, bool]:
    """Return runtime scope label and whether metrics come from a cloud/container."""
    has_container_marker = (
        os.path.exists("/.dockerenv")
        or os.path.exists("/run/.containerenv")
        or os.path.exists("/mount/src")
    )
    has_linux_cgroup = False
    if sys.platform.startswith("linux") and os.path.exists("/proc/1/cgroup"):
        try:
            with open("/proc/1/cgroup", "r", encoding="utf-8", errors="ignore") as f:
                cgroup_text = f.read()
            has_linux_cgroup = any(
                token in cgroup_text
                for token in ("docker", "kubepods", "containerd", "lxc")
            )
        except OSError:
            has_linux_cgroup = False

    has_cloud_env = any(
        bool(os.environ.get(var))
        for var in (
            "STREAMLIT_SHARING_MODE",
            "STREAMLIT_SERVER_HEADLESS",
            "HOSTNAME",
            "DYNO",
            "KUBERNETES_SERVICE_HOST",
            "RENDER",
            "RAILWAY_ENVIRONMENT",
        )
    )
    if has_container_marker or has_linux_cgroup or has_cloud_env:
        return "Cloud / Container Scope (container OS metrics)", True
    return "Local Host Scope (host machine OS metrics)", False


def initialize_state() -> None:
    """Initialize session state keys for history, I/O baselines, and cached model."""
    if "history" not in st.session_state:
        st.session_state.history: list[dict[str, Any]] = []
    if "prev_net" not in st.session_state:
        st.session_state.prev_net = psutil.net_io_counters()
    if "prev_disk" not in st.session_state:
        st.session_state.prev_disk = psutil.disk_io_counters()
    if "model_bundle" not in st.session_state:
        st.session_state.model_bundle: dict[str, Any] | None = None


def get_top_process() -> tuple[str, int]:
    """Return formatted name/PID and PID of the highest combined CPU and memory consumer."""
    snapshots: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
        try:
            info = proc.info
            if info.get("pid") is not None:
                snapshots.append(info)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    if not snapshots:
        return "Unavailable", 0

    top = max(
        snapshots,
        key=lambda item: float(item.get("cpu_percent") or 0.0)
        + float(item.get("memory_percent") or 0.0),
    )
    name = str(top.get("name") or "unknown")
    pid = int(top["pid"])
    return f"{name} (PID {pid})", pid


def collect_telemetry_snapshot() -> dict[str, Any]:
    """Capture a single system telemetry observation with interval I/O deltas."""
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


def evaluate_anomalies(df: pd.DataFrame, contamination: float) -> pd.DataFrame:
    """Score telemetry using cached scaler/detector and retrain only at milestones."""
    scored = df.copy()
    if len(scored) < MIN_SAMPLES:
        scored["anomaly"] = 1
        scored["score"] = 0.0
        scored["root_cause"] = "Warming up..."
        return scored

    bundle: dict[str, Any] | None = st.session_state.get("model_bundle")
    needs_fit = (
        bundle is None
        or bundle.get("contamination") != contamination
        or (len(scored) - int(bundle.get("trained_count", 0))) >= RETRAIN_STEP
    )

    if needs_fit:
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(scored[FEATURES].to_numpy(dtype=float))
        detector = IsolationForest(contamination=contamination, random_state=42)
        detector.fit(scaled_features)
        st.session_state.model_bundle = {
            "scaler": scaler,
            "detector": detector,
            "contamination": contamination,
            "trained_count": len(scored),
        }
    else:
        scaler = bundle["scaler"]
        detector = bundle["detector"]
        scaled_features = scaler.transform(scored[FEATURES].to_numpy(dtype=float))

    scored["anomaly"] = detector.predict(scaled_features)
    scored["score"] = detector.decision_function(scaled_features)

    magnitude_df = pd.DataFrame(
        np.abs(scaled_features),
        columns=FEATURES,
        index=scored.index,
    )
    scored["root_cause"] = magnitude_df.idxmax(axis=1)
    return scored


def main() -> None:
    """Configure page layout, run telemetry/scoring cycle, and render dashboard views."""
    st.set_page_config(
        page_title="System Resource & Process Anomaly Monitor",
        layout="wide",
    )
    st.title("System Resource & Process Anomaly Monitor")

    env_label, is_cloud = detect_runtime_environment()
    st.caption(
        f"{env_label} | Unsupervised Isolation Forest anomaly detection, "
        "feature deviation attribution, and process inspection."
    )

    if is_cloud:
        st.info(
            "Cloud/Container Mode: Displayed CPU, RAM, disk, network, and process metrics "
            "reflect the cloud container environment rather than your personal computer. "
            "Run locally with `python -m streamlit run app.py` to monitor your PC directly."
        )

    initialize_state()

    st.sidebar.header("Configuration")
    st.sidebar.caption(f"Environment: {env_label}")
    poll_sec = st.sidebar.slider("Sampling Interval (sec)", min_value=1, max_value=5, value=2)
    contamination = st.sidebar.slider(
        "Contamination Rate",
        min_value=0.01,
        max_value=0.15,
        value=0.05,
        step=0.01,
    )
    live_monitoring = st.sidebar.toggle("Live Monitoring", value=True)

    if st.sidebar.button("Reset Buffer"):
        st.session_state.history = []
        st.session_state.model_bundle = None
        st.rerun()

    snapshot = collect_telemetry_snapshot()
    st.session_state.history.append(snapshot)
    st.session_state.history = st.session_state.history[-MAX_HISTORY:]

    raw_df = pd.DataFrame(st.session_state.history)
    df = evaluate_anomalies(raw_df, contamination=contamination)
    latest = df.iloc[-1]

    if len(df) < MIN_SAMPLES:
        status = "WARMUP"
    elif int(latest["anomaly"]) == -1:
        status = "ANOMALY"
    else:
        status = "NORMAL"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("CPU Utilization", f"{latest['cpu_pct']:.1f}%")
    col2.metric("Memory Utilization", f"{latest['ram_pct']:.1f}%")
    col3.metric("Disk Write Delta", f"{latest['disk_write_kb']:.1f} KB")
    col4.metric("Monitor Status", status, f"{len(df)}/{MIN_SAMPLES} baseline samples")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("CPU & Memory Utilization (%)")
        st.line_chart(df.set_index("timestamp")[["cpu_pct", "ram_pct"]])
    with chart_right:
        st.subheader("Anomaly Score (Lower = More Anomalous)")
        st.line_chart(df.set_index("timestamp")[["score"]])

    st.subheader("Anomaly Event Log")
    anomalies = df[df["anomaly"] == -1].iloc[::-1]

    if len(df) < MIN_SAMPLES:
        remaining = MIN_SAMPLES - len(df)
        st.info(
            f"Collecting baseline samples: {remaining} remaining "
            f"(~{remaining * poll_sec}s at current interval)."
        )
    elif anomalies.empty:
        st.success("No anomalous telemetry snapshots detected in the current window.")
    else:
        visible_columns = [
            "timestamp",
            "cpu_pct",
            "ram_pct",
            "disk_write_kb",
            "net_sent_kb",
            "proc_count",
            "root_cause",
            "top_process",
        ]
        st.dataframe(anomalies[visible_columns], use_container_width=True)

        suspect_pid = int(anomalies.iloc[0]["top_pid"])
        suspect_label = str(anomalies.iloc[0]["top_process"])
        if suspect_pid > 0 and st.button(f"Terminate Suspect Process ({suspect_label})"):
            try:
                psutil.Process(suspect_pid).terminate()
                st.warning(f"Sent termination signal to {suspect_label}.")
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess) as exc:
                st.error(f"Could not terminate PID {suspect_pid}: {exc}")

    if live_monitoring:
        time.sleep(poll_sec)
        st.rerun()


if __name__ == "__main__":
    main()

import time
import psutil
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="System Anomaly Monitor", layout="wide")
st.title("System Resource & Process Anomaly Monitor")

if "history" not in st.session_state:
    st.session_state.history = []
if "prev_net" not in st.session_state:
    st.session_state.prev_net = psutil.net_io_counters()
if "prev_disk" not in st.session_state:
    st.session_state.prev_disk = psutil.disk_io_counters()

FEATURES = ["cpu_pct", "ram_pct", "disk_write_kb", "net_sent_kb", "proc_count"]


def get_top_process():
    procs = []
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
        try:
            procs.append(p.info)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if not procs:
        return "N/A", 0
    top = max(procs, key=lambda x: (x["cpu_percent"] or 0) + (x["memory_percent"] or 0))
    return f"{top['name']} (PID {top['pid']})", top["pid"]


def collect_snapshot():
    net_now = psutil.net_io_counters()
    disk_now = psutil.disk_io_counters()

    disk_write_kb = max(0.0, (disk_now.write_bytes - st.session_state.prev_disk.write_bytes) / 1024)
    net_sent_kb = max(0.0, (net_now.bytes_sent - st.session_state.prev_net.bytes_sent) / 1024)

    st.session_state.prev_disk = disk_now
    st.session_state.prev_net = net_now

    top_label, top_pid = get_top_process()

    return {
        "timestamp": pd.Timestamp.now().strftime("%H:%M:%S"),
        "cpu_pct": psutil.cpu_percent(interval=None),
        "ram_pct": psutil.virtual_memory().percent,
        "disk_write_kb": round(disk_write_kb, 2),
        "net_sent_kb": round(net_sent_kb, 2),
        "proc_count": len(psutil.pids()),
        "top_process": top_label,
        "top_pid": top_pid,
    }


poll_sec = st.sidebar.slider("Poll Interval (sec)", 1, 5, 2)
contamination = st.sidebar.slider("Sensitivity", 0.01, 0.15, 0.05)
running = st.sidebar.toggle("Live Monitoring", value=True)

if st.sidebar.button("Clear History"):
    st.session_state.history = []
    st.rerun()

snap = collect_snapshot()
st.session_state.history.append(snap)
st.session_state.history = st.session_state.history[-300:]
df = pd.DataFrame(st.session_state.history)

MIN_SAMPLES = 20

if len(df) >= MIN_SAMPLES:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    model = IsolationForest(contamination=contamination, random_state=42)
    df["anomaly"] = model.fit_predict(X_scaled)
    df["score"] = model.decision_function(X_scaled)

    z_df = pd.DataFrame(X_scaled, columns=FEATURES)
    df["root_cause"] = z_df.abs().idxmax(axis=1)
else:
    df["anomaly"] = 1
    df["score"] = 0.0
    df["root_cause"] = "Warming up..."

latest = df.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("CPU Usage", f"{latest['cpu_pct']:.1f}%")
c2.metric("RAM Usage", f"{latest['ram_pct']:.1f}%")
c3.metric("Disk Write", f"{latest['disk_write_kb']:.1f} KB")
status = "ANOMALY" if latest["anomaly"] == -1 else ("WARMUP" if len(df) < MIN_SAMPLES else "NORMAL")
c4.metric("Status", status, f"{len(df)}/{MIN_SAMPLES} samples")

g1, g2 = st.columns(2)
with g1:
    st.subheader("CPU & RAM (%)")
    st.line_chart(df.set_index("timestamp")[["cpu_pct", "ram_pct"]])
with g2:
    st.subheader("Anomaly Score")
    st.line_chart(df.set_index("timestamp")[["score"]])

st.subheader("Anomaly Log")
anomalies = df[df["anomaly"] == -1].iloc[::-1]

if len(df) < MIN_SAMPLES:
    st.info(f"Collecting baseline... {MIN_SAMPLES - len(df)} samples left.")
elif anomalies.empty:
    st.success("No anomalies detected.")
else:
    st.dataframe(
        anomalies[["timestamp", "cpu_pct", "ram_pct", "disk_write_kb", "root_cause", "top_process"]],
        use_container_width=True,
    )
    suspect_pid = int(anomalies.iloc[0]["top_pid"])
    if st.button(f"Terminate Suspect Process (PID {suspect_pid})"):
        try:
            psutil.Process(suspect_pid).terminate()
            st.warning(f"Terminated PID {suspect_pid}.")
        except Exception as e:
            st.error(f"Failed for PID {suspect_pid}: {e}")

if running:
    time.sleep(poll_sec)
    st.rerun()

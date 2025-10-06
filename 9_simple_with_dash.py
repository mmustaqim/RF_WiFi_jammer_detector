import os, time, numpy as np, subprocess, threading
import pandas as pd
from datetime import datetime
from sklearn.ensemble import IsolationForest
from dash import Dash, dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go

# ==== CONFIGURATION ====
START_FREQ = 2400e6
STOP_FREQ  = 2500e6
STEP_FREQ  = 10e6
SAMPLE_RATE = 8e6
NUM_SAMPLES = 2**17
TEMP_FILE = "capture.iq"
SCAN_INTERVAL = 2.0   # seconds between scans
LOCKOUT_WINDOW = 30
RETRAIN_INTERVAL = 50

# ==== MACHINE LEARNING ====
ML_MODEL = IsolationForest(contamination=0.02, random_state=42)
ml_trained = False
since_last_anomaly = LOCKOUT_WINDOW
baseline = None

# ==== DATA STORAGE ====
spectra_log = []  # each element: {"freq": ..., "features": ..., "psd": ..., "timestamp": ...}
lock = threading.Lock()

# ==== HACKRF FUNCTION ====
def capture_iq(freq_hz):
    """Capture samples from HackRF at given frequency."""
    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)
    cmd = [
        "hackrf_transfer", "-r", TEMP_FILE,
        "-f", str(int(freq_hz)),
        "-s", str(int(SAMPLE_RATE)),
        "-n", str(int(NUM_SAMPLES))
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw = np.fromfile(TEMP_FILE, dtype=np.int8)
    if raw.size == 0:
        raise RuntimeError("No data captured.")
    return raw.astype(np.float32).view(np.complex64)

def compute_features(psd):
    """Extract spectral features for ML."""
    mean = np.mean(psd)
    std = np.std(psd)
    kurt = np.mean((psd - mean)**4) / (std**4 + 1e-9)
    skew = np.mean(((psd - mean)/ (std+1e-9))**3)
    maxp = np.max(psd)
    bw = np.sum(psd > (mean + std)) / len(psd)
    return np.array([mean, std, kurt, skew, maxp, bw])

def scan_loop():
    """Continuously capture spectra and update log."""
    global baseline, ml_trained, since_last_anomaly

    freqs = np.arange(START_FREQ, STOP_FREQ, STEP_FREQ)
    scan_counter = 0

    while True:
        powers, feats, all_psd = [], [], []
        timestamp = datetime.now().strftime("%H:%M:%S")

        for freq in freqs:
            iq = capture_iq(freq)
            window = np.hanning(len(iq))
            psd = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq*window)))+1e-6)
            psd = psd - np.max(psd)  # normalize
            avg_power = np.mean(psd)
            all_psd.append(psd)
            powers.append(avg_power)
            feats.append(compute_features(psd))

        feats = np.array(feats)
        mean_power = np.mean(powers)
        std_power = np.std(powers)
        threshold = mean_power + 3 * std_power

        # --- Detection ---
        noise_flags = [p > threshold for p in powers]
        anomaly_flags = np.zeros(len(freqs), dtype=bool)
        confidence = np.zeros(len(freqs))

        if ml_trained:
            scores = ML_MODEL.decision_function(feats)
            preds = ML_MODEL.predict(feats)
            anomaly_flags = preds == -1
            confidence = -scores  # higher means more anomalous

        statuses = []
        for n,a in zip(noise_flags, anomaly_flags):
            if n and a:
                statuses.append("NOISE+ANOMALY")
            elif n:
                statuses.append("NOISE")
            elif a:
                statuses.append("ANOMALY")
            else:
                statuses.append("NORMAL")

        if "NOISE" in statuses or "ANOMALY" in statuses:
            since_last_anomaly = 0
        else:
            since_last_anomaly += 1

        # Retrain only if stable
        scan_counter += 1
        if scan_counter % RETRAIN_INTERVAL == 0 and since_last_anomaly > LOCKOUT_WINDOW:
            ML_MODEL.fit(feats)
            ml_trained = True
            print("✅ ML retrained on stable data.")

        # Store for dashboard
        with lock:
            spectra_log.append({
                "timestamp": timestamp,
                "freqs": freqs/1e6,
                "powers": powers,
                "status": statuses,
                "psd": np.mean(all_psd, axis=0),
                "confidence": confidence
            })
            if len(spectra_log) > 100:
                spectra_log.pop(0)

        time.sleep(SCAN_INTERVAL)

# ==== DASH APP ====
app = Dash(__name__, external_stylesheets=["https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css"])
app.title = "Wi-Fi 2.4 GHz Noise & Anomaly Dashboard"

app.layout = html.Div([
    html.H2("📡 Real-Time Wi-Fi Band Noise & Anomaly Monitor", style={"textAlign": "center", "marginTop": "10px"}),

    html.Div([
        dcc.Graph(id="spectrum-plot", style={"height": "400px"}),
        dcc.Graph(id="waterfall-plot", style={"height": "400px"}),
        dcc.Graph(id="confidence-plot", style={"height": "200px"}),
        html.Div(id="event-log", style={
            "overflowY": "scroll", "height": "200px", "background": "#111", "color": "white", "padding": "10px",
            "fontFamily": "monospace", "fontSize": "12px"
        }),
    ], style={"width": "90%", "margin": "auto", "overflowY": "auto"}),

    dcc.Interval(id="update-interval", interval=2000, n_intervals=0)
])

@app.callback(
    Output("spectrum-plot", "figure"),
    Output("waterfall-plot", "figure"),
    Output("confidence-plot", "figure"),
    Output("event-log", "children"),
    Input("update-interval", "n_intervals")
)
def update_dashboard(_):
    with lock:
        if not spectra_log:
            return go.Figure(), go.Figure(), go.Figure(), "Waiting for data..."
        data = spectra_log[-1]
        history = spectra_log[-40:]

    freqs = data["freqs"]
    powers = data["powers"]
    statuses = data["status"]
    confidence = data["confidence"]

    color_map = {"NORMAL": "blue", "NOISE": "red", "ANOMALY": "orange", "NOISE+ANOMALY": "magenta"}
    colors = [color_map.get(s, "gray") for s in statuses]

    # --- Spectrum plot ---
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(x=freqs, y=powers, marker_color=colors))
    fig1.update_layout(title="Current Spectrum (Average Power per Frequency)",
                       xaxis_title="Frequency (MHz)", yaxis_title="Power (dB)",
                       template="plotly_dark", margin=dict(l=40, r=20, t=50, b=40))

    # --- Waterfall plot ---
    z = np.array([h["powers"] for h in history])
    fig2 = go.Figure(data=go.Heatmap(
        z=z, x=freqs, y=list(range(len(history))), colorscale="Viridis"))
    fig2.update_layout(title="Rolling Waterfall (Recent Spectra)",
                       xaxis_title="Frequency (MHz)", yaxis_title="Recent Scans",
                       template="plotly_dark")

    # --- Confidence plot ---
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=freqs, y=confidence, mode="lines+markers", line=dict(color="cyan")))
    fig3.update_layout(title="Anomaly Confidence (Higher = More Unusual)",
                       xaxis_title="Frequency (MHz)", yaxis_title="Confidence Score",
                       template="plotly_dark")

    # --- Event log ---
    log_lines = [
        f"[{h['timestamp']}]  mean_power={np.mean(h['powers']):.2f}  → {set(h['status'])}"
        for h in history[::-1]
    ]
    log_text = "<br>".join(log_lines)

    return fig1, fig2, fig3, log_text

# ==== START THREAD + APP ====
threading.Thread(target=scan_loop, daemon=True).start()
app.run_server(host="0.0.0.0", port=8050, debug=False)

import os, time, numpy as np, pandas as pd, subprocess, matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from datetime import datetime
from collections import deque

# ===== CONFIG =====
START_FREQ = 2400e6
STOP_FREQ  = 2500e6
STEP_FREQ  = 10e6
SAMPLE_RATE = 8e6
NUM_SAMPLES = 2**17
TEMP_FILE = "capture.iq"
LOG_FILE = "wifi_noise_log.csv"
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# ===== DETECTOR SETTINGS =====
EMA_ALPHA = 0.02          # slower adaptation
THRESH_FACTOR = 3.0
RETRAIN_INTERVAL = 50
LOCKOUT_WINDOW = 30       # scans after anomaly before retraining
ML_MODEL = IsolationForest(contamination=0.02, random_state=42)
ml_trained = False
since_last_anomaly = LOCKOUT_WINDOW

# ===== HELPERS =====
def capture_iq(freq_hz):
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

def compute_spectrum(iq):
    window = np.hanning(len(iq))
    spectrum = np.fft.fftshift(np.fft.fft(iq * window))
    psd = 20*np.log10(np.abs(spectrum)+1e-6)
    return psd

def compute_avg_power(psd):
    return np.mean(psd)

def log_event(timestamp, freq, avg_power, status):
    pd.DataFrame({
        "timestamp":[timestamp],
        "center_freq_MHz":[freq/1e6],
        "avg_power_dB":[avg_power],
        "status":[status]
    }).to_csv(LOG_FILE,mode='a',index=False,header=not os.path.exists(LOG_FILE))

def save_screenshot(fig, freq_mhz):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(SCREENSHOT_DIR, f"spectrum_{int(freq_mhz)}MHz_{timestamp}.png")
    fig.savefig(path,dpi=150)
    print(f"📸 Screenshot saved: {path}")

# ===== DASHBOARD =====
plt.ion()
fig = plt.figure(figsize=(11,10))
gs = fig.add_gridspec(4, 1, height_ratios=[2.5, 1.5, 1, 1])
ax1 = fig.add_subplot(gs[0])  # spectrum
ax2 = fig.add_subplot(gs[1])  # baseline
ax3 = fig.add_subplot(gs[2])  # event log
ax4 = fig.add_subplot(gs[3])  # waterfall

ax1.set_title("Average Power per Frequency")
ax2.set_title("Baseline Trend")
ax3.set_title("Recent Events (Live Log)")
ax4.set_title("Rolling Waterfall View (Spectral History)")

ax1.grid(True)
ax2.grid(True)
ax3.axis("off")

powers, freqs, baseline = [], [], None
scan_counter = 0
event_log = deque(maxlen=10)
waterfall = deque(maxlen=100)  # 100-line rolling waterfall

print("=== Wi-Fi Band Noise + Anomaly Monitor (with Waterfall & Lockout) ===")
freqs_to_scan = np.arange(START_FREQ, STOP_FREQ, STEP_FREQ)

while True:
    for freq in freqs_to_scan:
        iq = capture_iq(freq)
        psd = compute_spectrum(iq)
        avg_power = compute_avg_power(psd)
        powers.append(avg_power)
        freqs.append(freq)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if baseline is None:
            baseline = avg_power
        mean_base = baseline
        std_base = np.std(powers[-20:]) if len(powers) > 20 else 1
        threshold = mean_base + THRESH_FACTOR * std_base

        # ---- Detection logic ----
        noise_flag = avg_power > threshold
        anomaly_flag = ml_trained and (ML_MODEL.predict([[avg_power]]) == -1)

        if noise_flag and anomaly_flag:
            status = "NOISE+ANOMALY"
        elif noise_flag:
            status = "NOISE"
        elif anomaly_flag:
            status = "ANOMALY"
        else:
            status = "NORMAL"

        # ---- Adaptive baseline and training ----
        if status == "NORMAL":
            baseline = (1 - EMA_ALPHA) * baseline + EMA_ALPHA * avg_power
            since_last_anomaly += 1
        else:
            since_last_anomaly = 0

        scan_counter += 1
        if scan_counter % RETRAIN_INTERVAL == 0 and status == "NORMAL" and since_last_anomaly > LOCKOUT_WINDOW:
            X = np.array(powers[-200:]).reshape(-1, 1)
            ML_MODEL.fit(X)
            ml_trained = True
            print("✅ ML model retrained on clean data (after lockout).")

        # ---- Update event log ----
        log_line = f"[{timestamp}] {freq/1e6:.2f} MHz → {status} ({avg_power:.2f} dB)"
        event_log.append(log_line)
        print(log_line)
        log_event(timestamp, freq, avg_power, status)

        # ---- Dashboard updates ----
        colors = {
            "NORMAL": "blue",
            "NOISE": "red",
            "ANOMALY": "orange",
            "NOISE+ANOMALY": "magenta"
        }

        # 1. Spectrum plot
        ax1.clear()
        ax1.plot(np.array(freqs)/1e6, powers, '-o', color=colors.get(status, "blue"), label=status)
        ax1.axhline(threshold, color='red', ls='--', label='Threshold')
        ax1.legend()
        ax1.set_xlabel("Frequency (MHz)")
        ax1.set_ylabel("Avg Power (dB)")
        ax1.set_title(f"@ {freq/1e6:.2f} MHz | Status: {status}")

        # 2. Baseline trend
        ax2.clear()
        ax2.plot(powers[-50:], color='green', label='Recent Power')
        ax2.axhline(baseline, color='black', ls='--', label='Baseline')
        ax2.legend()
        ax2.set_xlabel("Recent Scans")
        ax2.set_ylabel("Power (dB)")

        # 3. Event log
        ax3.clear()
        ax3.axis("off")
        ax3.text(0.01, 0.95, "\n".join(list(event_log)[::-1]),
                 va='top', ha='left', fontsize=9,
                 family='monospace',
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray'))

        # 4. Waterfall update
        waterfall.append(psd)
        ax4.clear()
        ax4.imshow(np.array(waterfall), aspect='auto', cmap='viridis',
                   extent=[freqs_to_scan[0]/1e6, freqs_to_scan[-1]/1e6, 0, len(waterfall)])
        ax4.set_ylabel("Time (recent scans)")
        ax4.set_xlabel("Frequency (MHz)")

        plt.pause(0.05)

        if status != "NORMAL":
            save_screenshot(fig, freq/1e6)

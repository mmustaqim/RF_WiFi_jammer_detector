import os
import time
import numpy as np
import pandas as pd
import subprocess
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from datetime import datetime

# ===== CONFIG =====
START_FREQ = 2400e6
STOP_FREQ  = 2500e6
STEP_FREQ  = 10e6       # Wider step to smooth averages
SAMPLE_RATE = 8e6
NUM_SAMPLES = 2**17
TEMP_FILE = "capture.iq"
LOG_FILE = "wifi_noise_log.csv"
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# ===== DETECTOR SETTINGS =====
ROLLING_WINDOW = 15
THRESH_FACTOR = 3.0
ML_MODEL = IsolationForest(contamination=0.02, random_state=42)
ml_trained = False

# ===== FUNCTIONS =====
def capture_iq(freq_hz):
    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)
    cmd = [
        "hackrf_transfer",
        "-r", TEMP_FILE,
        "-f", str(int(freq_hz)),
        "-s", str(int(SAMPLE_RATE)),
        "-n", str(NUM_SAMPLES)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw = np.fromfile(TEMP_FILE, dtype=np.int8)
    if raw.size == 0:
        raise RuntimeError("No data captured.")
    iq = raw.astype(np.float32).view(np.complex64)
    return iq

def compute_avg_power(iq):
    window = np.hanning(len(iq))
    spectrum = np.fft.fftshift(np.fft.fft(iq * window))
    psd = 20 * np.log10(np.abs(spectrum) + 1e-6)
    return np.mean(psd)

def save_screenshot(fig, freq_mhz):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(SCREENSHOT_DIR, f"spectrum_{int(freq_mhz)}MHz_{timestamp}.png")
    fig.savefig(path, dpi=150)
    print(f"📸 Screenshot saved: {path}")

def log_event(timestamp, freq, avg_power, status):
    df = pd.DataFrame({
        "timestamp": [timestamp],
        "center_freq_MHz": [freq / 1e6],
        "avg_power_dB": [avg_power],
        "status": [status]
    })
    df.to_csv(LOG_FILE, mode='a', index=False, header=not os.path.exists(LOG_FILE))

# ===== DASHBOARD =====
plt.ion()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.set_title("Average Power per Frequency")
ax1.set_xlabel("Center Frequency (MHz)")
ax1.set_ylabel("Power (dB)")
ax1.grid(True)

ax2.set_title("Rolling Noise Baseline")
ax2.set_xlabel("Scan Count")
ax2.set_ylabel("Average Power (dB)")
ax2.grid(True)

# ===== MAIN =====
powers, freqs, baseline = [], [], []

print("=== Stable HackRF Wi-Fi Noise Monitor (Reduced False Positives) ===")

freqs_to_scan = np.arange(START_FREQ, STOP_FREQ, STEP_FREQ)
scan_counter = 0

while True:
    for freq in freqs_to_scan:
        iq = capture_iq(freq)
        avg_power = compute_avg_power(iq)
        powers.append(avg_power)
        freqs.append(freq)
        baseline.append(avg_power)
        if len(baseline) > ROLLING_WINDOW:
            baseline.pop(0)
        mean_base = np.mean(baseline)
        std_base = np.std(baseline)
        threshold = mean_base + THRESH_FACTOR * std_base

        # ===== DETECTION LOGIC =====
        status = "NORMAL"
        if avg_power > threshold:
            status = "NOISE"
        elif ml_trained:
            pred = ML_MODEL.predict(np.array(avg_power).reshape(-1, 1))
            if pred == -1:
                status = "ANOMALY"

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {freq/1e6:.2f} MHz | Power: {avg_power:.2f} dB | Status: {status}")
        log_event(timestamp, freq, avg_power, status)

        # ===== DASHBOARD UPDATE =====
        ax1.clear()
        ax1.plot(np.array(freqs) / 1e6, powers, "-o", color="blue", label="Avg Power")
        ax1.axhline(threshold, color="red", linestyle="--", label="Dynamic Threshold")
        ax1.legend()
        ax1.grid(True)
        ax1.set_xlabel("Frequency (MHz)")
        ax1.set_ylabel("Power (dB)")
        ax1.set_title(f"Wi-Fi Band Power (last freq: {freq/1e6:.2f} MHz)")

        ax2.clear()
        ax2.plot(baseline, color="green", label="Rolling Baseline")
        ax2.axhline(mean_base, color="black", linestyle="--", label="Mean")
        ax2.legend()
        ax2.grid(True)
        plt.pause(0.05)

        if status in ("NOISE", "ANOMALY"):
            save_screenshot(fig, freq / 1e6)

        scan_counter += 1

        # Periodically retrain ML baseline
        if scan_counter % 30 == 0 and len(powers) > 30:
            X = np.array(powers).reshape(-1, 1)
            ML_MODEL.fit(X)
            ml_trained = True
            print("✅ ML model retrained on updated baseline data.")

    print("Cycle complete — rescanning...")

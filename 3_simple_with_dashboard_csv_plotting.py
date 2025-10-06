import os
import time
import numpy as np
import pandas as pd
import subprocess
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from datetime import datetime

# ===== CONFIGURATION =====
START_FREQ = 2400e6
STOP_FREQ  = 2500e6
STEP_FREQ  = 5e6
SAMPLE_RATE = 8e6
NUM_SAMPLES = 2**17
TEMP_FILE = "capture.iq"

# ML model
ML_MODEL = IsolationForest(contamination=0.05, random_state=42)
baseline_data = []

# logging
LOG_FILE = "wifi_noise_log.csv"
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# ===== HELPER FUNCTIONS =====
def capture_iq(freq_hz):
    """Capture IQ samples using hackrf_transfer"""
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
    if not os.path.exists(TEMP_FILE):
        raise RuntimeError("No IQ file captured!")
    raw = np.fromfile(TEMP_FILE, dtype=np.int8)
    iq = raw.astype(np.float32).view(np.complex64)
    return iq

def compute_power_spectrum(iq):
    """Compute FFT-based power spectrum"""
    window = np.hanning(len(iq))
    spectrum = np.fft.fftshift(np.fft.fft(iq * window))
    psd = 20 * np.log10(np.abs(spectrum) + 1e-6)
    return psd

def detect_anomalies(powers):
    """Detect anomalies using Isolation Forest"""
    reshaped = powers.reshape(-1, 1)
    preds = ML_MODEL.predict(reshaped)
    anomalies = np.where(preds == -1)[0]
    return anomalies

def log_anomaly(timestamp, center_freq, anomaly_freqs, powers):
    """Log anomaly event to CSV"""
    df = pd.DataFrame({
        "timestamp": [timestamp] * len(anomaly_freqs),
        "center_freq_MHz": [center_freq / 1e6] * len(anomaly_freqs),
        "anomaly_freq_MHz": anomaly_freqs / 1e6,
        "power_dB": powers
    })
    df.to_csv(LOG_FILE, mode='a', index=False, header=not os.path.exists(LOG_FILE))

def save_screenshot(fig, freq_mhz):
    """Save current dashboard view as PNG"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(SCREENSHOT_DIR, f"spectrum_{int(freq_mhz)}MHz_{timestamp}.png")
    fig.savefig(path, dpi=150)
    print(f"📸 Screenshot saved: {path}")

# ===== DASHBOARD =====
plt.ion()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.set_title("Real-Time Spectrum (2.4 GHz Wi-Fi Band)")
ax1.set_xlabel("Frequency (MHz)")
ax1.set_ylabel("Power (dB)")
ax1.grid(True)

ax2.set_title("Noise Level History")
ax2.set_xlabel("Scan Count")
ax2.set_ylabel("Average Power (dB)")
ax2.grid(True)

noise_history = []

# ===== MAIN LOOP =====
print("=== HackRF Wi-Fi Noise Detector + ML Dashboard + Logging ===")

freqs_to_scan = np.arange(START_FREQ, STOP_FREQ, STEP_FREQ)
scan_count = 0

for freq in freqs_to_scan:
    print(f"\nScanning {freq/1e6:.2f} MHz ...")
    iq = capture_iq(freq)
    psd = compute_power_spectrum(iq)
    freq_axis = np.linspace(freq - SAMPLE_RATE/2, freq + SAMPLE_RATE/2, len(psd))
    avg_power = np.mean(psd)
    noise_history.append(avg_power)
    scan_count += 1

    # Build ML baseline
    if len(baseline_data) < 10:
        baseline_data.append(psd)
        if len(baseline_data) == 10:
            X = np.concatenate(baseline_data).reshape(-1, 1)
            ML_MODEL.fit(X)
            print("✅ ML baseline model trained on normal Wi-Fi band data.")
        continue

    anomalies = detect_anomalies(psd)

    # ====== UPDATE DASHBOARD ======
    ax1.clear()
    ax1.plot(freq_axis / 1e6, psd, color="blue", label="Power Spectrum")
    if len(anomalies) > 0:
        ax1.scatter(freq_axis[anomalies] / 1e6, psd[anomalies],
                    color="red", label="Anomalies", s=10)
    ax1.set_title(f"Spectrum @ {freq/1e6:.2f} MHz")
    ax1.set_xlabel("Frequency (MHz)")
    ax1.set_ylabel("Power (dB)")
    ax1.legend()
    ax1.grid(True)

    ax2.clear()
    ax2.plot(noise_history, label="Average Noise Power", color="green")
    ax2.set_title("Average Noise History")
    ax2.set_xlabel("Scan #")
    ax2.set_ylabel("Power (dB)")
    ax2.grid(True)
    ax2.legend()

    plt.pause(0.1)

    # ====== LOGGING ======
    if len(anomalies) > 0:
        anomaly_freqs = freq_axis[anomalies]
        anomaly_powers = psd[anomalies]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"⚠️  Unusual noise detected near {freq/1e6:.2f} MHz ({len(anomalies)} bins)")
        log_anomaly(timestamp, freq, anomaly_freqs, anomaly_powers)
        save_screenshot(fig, freq / 1e6)

plt.ioff()
plt.show()
print("\nScan completed ✅")

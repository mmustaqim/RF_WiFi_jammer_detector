import os, time, numpy as np, pandas as pd, subprocess, matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from datetime import datetime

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
EMA_ALPHA = 0.1           # baseline learning rate
THRESH_FACTOR = 3.0       # threshold multiplier
RETRAIN_INTERVAL = 50     # retrain ML after N scans
ML_MODEL = IsolationForest(contamination=0.02, random_state=42)
ml_trained = False

# ===== HELPERS =====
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
    return raw.astype(np.float32).view(np.complex64)

def compute_avg_power(iq):
    window = np.hanning(len(iq))
    spectrum = np.fft.fftshift(np.fft.fft(iq * window))
    psd = 20*np.log10(np.abs(spectrum)+1e-6)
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
fig,(ax1,ax2)=plt.subplots(2,1,figsize=(10,7))
ax1.set_title("Average Power per Frequency"); ax1.grid(True)
ax2.set_title("Baseline Trend"); ax2.grid(True)

powers,freqs,baseline=[],[],None
scan_counter=0

print("=== Wi-Fi Band Noise + Anomaly Monitor (3-Level Detection) ===")
freqs_to_scan=np.arange(START_FREQ,STOP_FREQ,STEP_FREQ)

while True:
    for freq in freqs_to_scan:
        iq=capture_iq(freq)
        avg_power=compute_avg_power(iq)
        powers.append(avg_power); freqs.append(freq)
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if baseline is None:
            baseline=avg_power
        mean_base=baseline
        std_base=np.std(powers[-20:]) if len(powers)>20 else 1
        threshold=mean_base+THRESH_FACTOR*std_base

        # ---- detection logic ----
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

        # ---- baseline and retraining rules ----
        if status == "NORMAL":
            baseline = (1 - EMA_ALPHA) * baseline + EMA_ALPHA * avg_power

        scan_counter += 1
        if scan_counter % RETRAIN_INTERVAL == 0 and status == "NORMAL":
            X = np.array(powers[-100:]).reshape(-1, 1)
            ML_MODEL.fit(X)
            ml_trained = True
            print("✅ ML model retrained on stable data.")

        # ---- DASHBOARD ----
        ax1.clear()
        colors = {
            "NORMAL": "blue",
            "NOISE": "red",
            "ANOMALY": "orange",
            "NOISE+ANOMALY": "magenta"
        }
        ax1.plot(np.array(freqs)/1e6, powers, '-o', color=colors.get(status, "blue"), label=status)
        ax1.axhline(threshold, color='red', ls='--', label='Threshold')
        ax1.legend()
        ax1.set_xlabel("Frequency (MHz)")
        ax1.set_ylabel("Avg Power (dB)")
        ax1.set_title(f"@ {freq/1e6:.2f} MHz | Status: {status}")

        ax2.clear()
        ax2.plot(powers[-50:], color='green', label='Recent Power')
        ax2.axhline(baseline, color='black', ls='--', label='Baseline')
        ax2.legend()
        ax2.set_xlabel("Recent Scans")
        ax2.set_ylabel("Power (dB)")
        plt.pause(0.05)

        log_event(timestamp, freq, avg_power, status)

        if status != "NORMAL":
            save_screenshot(fig, freq/1e6)
            print(f"⚠️  {status} at {freq/1e6:.2f} MHz (Power={avg_power:.2f} dB)")

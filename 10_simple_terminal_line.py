import os, time, numpy as np, pandas as pd, subprocess, matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from datetime import datetime
from collections import deque

# ========== CONFIG ==========
START_FREQ = 2400e6
STOP_FREQ  = 2500e6
STEP_FREQ  = 10e6
SAMPLE_RATE = 8e6
NUM_SAMPLES = 2**17
TEMP_FILE = "capture.iq"

THRESH_FACTOR = 3.0
EMA_ALPHA = 0.02
RETRAIN_INTERVAL = 50
LOCKOUT_WINDOW = 30

# ML Model
ML_MODEL = IsolationForest(contamination=0.02, random_state=42)
ml_trained = False
since_last_anomaly = LOCKOUT_WINDOW

# ========== HELPERS ==========
def capture_iq(freq_hz):
    """Capture samples from HackRF"""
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
    win = np.hanning(len(iq))
    psd = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq * win))) + 1e-6)
    return psd - np.max(psd)

def compute_features(psd):
    mean = np.mean(psd)
    std = np.std(psd)
    kurt = np.mean((psd - mean)**4)/(std**4 + 1e-9)
    skew = np.mean(((psd - mean)/(std+1e-9))**3)
    maxp = np.max(psd)
    bw = np.sum(psd > (mean+std))/len(psd)
    return np.array([mean, std, kurt, skew, maxp, bw])

# ========== INITIALIZE ==========
freqs = np.arange(START_FREQ, STOP_FREQ, STEP_FREQ)
powers, baseline = [], None
scan_counter = 0
since_last_anomaly = LOCKOUT_WINDOW
waterfall = deque(maxlen=50)
confidence_hist = deque(maxlen=100)

plt.ion()
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9,9))
plt.subplots_adjust(hspace=0.5)

print("=== Wi-Fi Band Noise & Anomaly Detector ===")

while True:
    all_psd, feats, avg_powers = [], [], []
    for freq in freqs:
        iq = capture_iq(freq)
        psd = compute_spectrum(iq)
        feat = compute_features(psd)
        feats.append(feat)
        all_psd.append(psd)
        avg_powers.append(np.mean(psd))
    feats = np.array(feats)
    avg_powers = np.array(avg_powers)
    mean_power = np.mean(avg_powers)
    std_power = np.std(avg_powers)
    threshold = mean_power + THRESH_FACTOR * std_power

    # ----- Detection -----
    noise_flags = avg_powers > threshold
    anomaly_flags = np.zeros_like(noise_flags, dtype=bool)
    confidence = np.zeros_like(avg_powers)

    if ml_trained:
        scores = ML_MODEL.decision_function(feats)
        preds = ML_MODEL.predict(feats)
        anomaly_flags = preds == -1
        confidence = -scores

    statuses = []
    for n, a in zip(noise_flags, anomaly_flags):
        if n and a:
            statuses.append("NOISE+ANOMALY")
        elif n:
            statuses.append("NOISE")
        elif a:
            statuses.append("ANOMALY")
        else:
            statuses.append("NORMAL")

    # Update baseline & ML
    if "NOISE" in statuses or "ANOMALY" in statuses:
        since_last_anomaly = 0
    else:
        since_last_anomaly += 1

    scan_counter += 1
    if scan_counter % RETRAIN_INTERVAL == 0 and since_last_anomaly > LOCKOUT_WINDOW:
        ML_MODEL.fit(feats)
        ml_trained = True
        print("✅ ML retrained on clean data.")

    # ----- Terminal Output -----
    dominant = set(statuses)
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] Mean={mean_power:.2f} dB | Status={dominant}")

    # ----- Visualization -----
    ax1.clear()
    colors = {"NORMAL":"blue","NOISE":"red","ANOMALY":"orange","NOISE+ANOMALY":"magenta"}
    bar_colors = [colors.get(s,"gray") for s in statuses]
    ax1.bar(freqs/1e6, avg_powers, color=bar_colors)
    ax1.axhline(threshold, color='red', ls='--')
    ax1.set_title("Current Spectrum")
    ax1.set_xlabel("Frequency (MHz)")
    ax1.set_ylabel("Avg Power (dB)")

    # Waterfall
    waterfall.append(avg_powers)
    ax2.clear()
    ax2.imshow(np.array(waterfall), aspect='auto', cmap='viridis',
               extent=[freqs[0]/1e6, freqs[-1]/1e6, 0, len(waterfall)])
    ax2.set_title("Rolling Waterfall View")
    ax2.set_xlabel("Frequency (MHz)")
    ax2.set_ylabel("Recent Scans")

    # Confidence
    mean_conf = np.mean(confidence)
    confidence_hist.append(mean_conf)
    ax3.clear()
    ax3.plot(confidence_hist, color='cyan')
    ax3.set_title("Anomaly Confidence (↑ = More Unusual)")
    ax3.set_xlabel("Scan Index")
    ax3.set_ylabel("Confidence")

    plt.pause(0.05)

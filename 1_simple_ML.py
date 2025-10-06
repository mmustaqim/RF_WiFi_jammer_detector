#!/usr/bin/env python3
"""
hackrf_wifi_ml_detector.py

- Uses hackrf_transfer to capture signed int8 I/Q chunks at WiFi channel centers.
- Uses system Wi-Fi scan (iw / nmcli) to obtain AP RSSI and channel info (if available).
- Calibration phase: collects paired (expected_power_from_wifi_scan, measured_power_from_hackrf)
  and trains a small Ridge regression model (features: [expected_rssi_db, channel_index]).
- Runtime: predict expected hackrf-reading per channel, compute residual = measured - predicted.
  If residual > threshold (learned from calibration residuals), flag anomaly.
- If no Wi-Fi scanning available, falls back to median+MAD detector.

Notes:
- Passive monitoring only. Do NOT attempt to decode user payloads or transmit.
- Scanning Wi-Fi with 'iw' may be slow; calibration may take several minutes depending on sample counts.
"""

import os
import subprocess
import time
import tempfile
import csv
from collections import defaultdict
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import NotFittedError

# -------- CONFIG ----------
CHANNELS = {
    1: 2412000000, 2: 2417000000, 3: 2422000000, 4: 2427000000,
    5: 2432000000, 6: 2437000000, 7: 2442000000, 8: 2447000000,
    9: 2452000000, 10: 2457000000, 11: 2462000000, 12: 2467000000, 13: 2472000000
}
CHANNEL_ORDER = list(CHANNELS.keys())

SAMPLE_RATE = 4_000_000       # 4 MSPS for hackrf_transfer
NUM_SAMPLES = 2**17           # 131072 samples
TEMP_IQ = "tmp_capture.iq"
CAPTURE_TIMEOUT = 10          # seconds (hackrf_transfer runs blocking so OS-level control)
CALIBRATION_CYCLES = 20      # # of full sweeps to collect for calibration (adjust)
MAD_MULT = 6.0               # fallback threshold multiplier
RESIDUAL_MULT = 6.0          # threshold multiplier for residuals after training
CSV_LOG = "detections_log.csv"
QUIET = False                # set True to reduce prints
# ---------------------------

def debug_print(*a, **k):
    if not QUIET:
        print(*a, **k)

# --------- Utilities: hackrf capture & IQ conversion ----------
def capture_iq_at_freq(center_hz, sample_rate=SAMPLE_RATE, num_samples=NUM_SAMPLES, out_file=TEMP_IQ):
    """Calls hackrf_transfer to capture int8 I/Q samples at center frequency.
       Returns complex64 numpy array of samples (may be shorter if file truncated).
    """
    # remove old file
    try:
        if os.path.exists(out_file):
            os.remove(out_file)
    except Exception:
        pass

    cmd = [
        "hackrf_transfer",
        "-r", out_file,
        "-f", str(int(center_hz)),
        "-s", str(int(sample_rate)),
        "-n", str(int(num_samples)),
        "-q", "1"   # quiet some output
    ]
    debug_print("Running:", " ".join(cmd))
    # run blocking; output suppressed
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if p.returncode != 0:
        debug_print("hackrf_transfer returned error code", p.returncode)
    if not os.path.exists(out_file):
        raise RuntimeError("hackrf_transfer did not produce IQ file.")

    # read raw int8 interleaved I,Q
    raw = np.fromfile(out_file, dtype=np.int8)
    if raw.size < 2:
        return np.empty(0, dtype=np.complex64)
    I = raw[0::2].astype(np.float32)
    Q = raw[1::2].astype(np.float32)
    # scale int8 -> roughly [-1,1]
    complex_samples = (I + 1j * Q) / 128.0
    return complex_samples

def measured_power_db_from_iq(iq_samples):
    """Compute simple average power in dB from complex IQ samples (10*log10 of mean |x|^2)."""
    if iq_samples is None or len(iq_samples) == 0:
        return -200.0
    p_lin = np.mean(np.abs(iq_samples)**2)
    return 10.0 * np.log10(p_lin + 1e-30)

# ------- Utilities: Wi-Fi scanning (tries multiple tools) ----------
def find_wireless_interface():
    """Try to find a wireless interface name using 'iw dev'."""
    try:
        out = subprocess.check_output(["iw", "dev"], stderr=subprocess.DEVNULL, text=True)
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("Interface"):
                return line.split()[1]
    except Exception:
        pass
    # fallback: try nmcli to list devices
    try:
        out = subprocess.check_output(["nmcli", "-t", "-f", "DEVICE,TYPE", "device"], stderr=subprocess.DEVNULL, text=True)
        for ln in out.splitlines():
            dev, typ = ln.split(":")
            if typ == "wifi":
                return dev
    except Exception:
        pass
    return None

def parse_iw_scan_output(iw_output):
    """Parse 'iw dev <iface> scan' output to (channel -> list of rssi_dBm)."""
    ch_to_rssis = defaultdict(list)
    current_freq = None
    current_signal = None
    for line in iw_output.splitlines():
        line = line.strip()
        if line.startswith("freq:"):
            # e.g., "freq: 2412"
            try:
                current_freq = float(line.split()[1])  # in MHz
            except Exception:
                current_freq = None
        elif line.startswith("signal:"):
            # e.g., "signal: -48.00 dBm"
            try:
                parts = line.split()
                val = float(parts[1])
                current_signal = val
            except Exception:
                current_signal = None
        elif line.startswith("SSID:") or line.startswith("BSS"):
            # beginning of new record - if we have both, store
            if current_freq is not None and current_signal is not None:
                # convert freq -> channel (2.4 GHz formula)
                ch = freq_to_channel_mhz(current_freq*1e6)  # convert MHz->Hz inside helper expects Hz
                if ch is not None:
                    ch_to_rssis[ch].append(current_signal)
                current_freq = None
                current_signal = None
    # final store if left
    if current_freq is not None and current_signal is not None:
        ch = freq_to_channel_mhz(current_freq*1e6)
        if ch is not None:
            ch_to_rssis[ch].append(current_signal)
    return ch_to_rssis

def freq_to_channel_mhz(freq_hz):
    """Return nearest 2.4GHz WiFi channel for given freq in Hz, or None."""
    freq_mhz = freq_hz / 1e6
    # Standard channels: channel_number -> 2407 + 5*chan
    for ch, f0 in CHANNELS.items():
        if abs(freq_hz - f0) <= 12e6:  # within 12 MHz
            return ch
    # fallback compute for 2.4GHz
    if 2400 <= freq_mhz <= 2500:
        # channel = (freqMHz - 2407) / 5
        chf = (freq_mhz - 2407.0) / 5.0
        ch = int(round(chf))
        if 1 <= ch <= 14:
            return ch
    return None

def get_wifi_scan_rssis():
    """
    Attempt to perform Wi-Fi scan and return dict: channel->list of RSSI (dBm).
    Tries 'iw' first, then 'nmcli' parsing if available.
    """
    iface = find_wireless_interface()
    if iface:
        try:
            # require root for iw scan on some systems; will still sometimes work
            out = subprocess.check_output(["iw", "dev", iface, "scan"], stderr=subprocess.DEVNULL, text=True, timeout=8)
            parsed = parse_iw_scan_output(out)
            if parsed:
                return parsed
        except Exception:
            pass

    # Try nmcli - returns SIGNAL as percentage; parsing will produce approximate dBm via heuristic if needed
    try:
        out = subprocess.check_output(["nmcli", "-t", "-f", "SSID,BSSID,CHAN,SIGNAL", "device", "wifi", "list"], stderr=subprocess.DEVNULL, text=True, timeout=8)
        ch_to = defaultdict(list)
        for ln in out.splitlines():
            parts = ln.split(":")
            if len(parts) >= 4:
                chan_str = parts[2]
                sig_str = parts[3]
                try:
                    ch = int(chan_str)
                    # nmcli SIGNAL is a percentage (0-100); approximate convert to dBm using heuristic:
                    # percent 100 -> -30 dBm approx, percent 0 -> -100 dBm approx
                    perc = float(sig_str)
                    rssi_db = (perc / 100.0) * 70.0 - 100.0  # maps [0,100] -> [-100,-30]
                    ch_to[ch].append(rssi_db)
                except Exception:
                    continue
        if ch_to:
            return ch_to
    except Exception:
        pass

    return {}  # no scan data

# ------ Expected-power aggregator ----------
def expected_power_by_channel_from_scan(ch_to_rssis):
    """
    Convert scanned per-AP RSSIs into expected per-channel aggregate power (dBm).
    We convert each RSSI_dBm -> mW, sum across APs on that channel, then convert back to dBm.
    If no APs on a channel, return a very low number (-120 dBm).
    Returns dict channel->expected_dBm
    """
    ch_expected = {}
    for ch in CHANNEL_ORDER:
        rssis = ch_to_rssis.get(ch, [])
        if not rssis:
            ch_expected[ch] = -120.0
        else:
            sum_mw = 0.0
            for r in rssis:
                sum_mw += 10.0 ** (r / 10.0)
            ch_expected[ch] = 10.0 * np.log10(sum_mw + 1e-30)
    return ch_expected

# ----- Calibration build data -------
def collect_calibration_data(cycles=CALIBRATION_CYCLES):
    """Perform calibration: cycles of (wifi scan -> sweep hackrf channels) collecting pairs."""
    X = []
    y = []
    debug_print("Calibration start: collecting {} cycles.".format(cycles))
    for c in range(cycles):
        debug_print(f"Calibration cycle {c+1}/{cycles}: performing Wi-Fi scan...")
        ch_to_rssis = get_wifi_scan_rssis()
        expected = expected_power_by_channel_from_scan(ch_to_rssis)
        debug_print("Scanning HackRF across channels and measuring power (may take time)...")
        for ch in CHANNEL_ORDER:
            cf = CHANNELS[ch]
            try:
                iq = capture_iq_at_freq(cf)
                meas = measured_power_db_from_iq(iq)
            except Exception as e:
                debug_print("Capture error on channel", ch, e)
                meas = -200.0
            # feature: [expected_dBm, channel_index]
            feat = [expected.get(ch, -120.0), float(ch)]
            X.append(feat)
            y.append(meas)
        debug_print(f"Cycle {c+1} done.")
    X = np.array(X)   # shape (cycles*13, 2)
    y = np.array(y)   # shape (cycles*13,)
    return X, y

# ----- Fallback median+MAD baseline (if no wifi scans) -----
def baseline_median_mad_detector(samples_matrix):
    """Accept matrix shape (n_samples, n_channels) of measured dB; return medians and MADs."""
    med = np.median(samples_matrix, axis=0)
    mad = np.median(np.abs(samples_matrix - med), axis=0)
    mad = np.where(mad < 1e-6, 1.0, mad)
    lower = med - MAD_MULT * mad
    upper = med + MAD_MULT * mad
    return med, mad, lower, upper

# ---------- Main -------------
def main():
    debug_print("=== HackRF Wi-Fi ML-based Noise Detector ===")
    # 1) Attempt to collect calibration data if we can scan Wi-Fi
    ch_to_rssis = get_wifi_scan_rssis()
    if ch_to_rssis:
        debug_print("Wi-Fi scan available; performing ML calibration.")
        Xcal, ycal = collect_calibration_data(cycles=CALIBRATION_CYCLES)
        debug_print("Calibration data collected. Building model...")
        # Some cleanup: filter out any degenerate rows where ycal is extreme -200 which indicates capture failed
        good_mask = ycal > -180.0
        if np.sum(good_mask) < 10:
            debug_print("Insufficient good calibration samples; falling back to median+MAD.")
            use_ml = False
        else:
            Xcal = Xcal[good_mask]
            ycal = ycal[good_mask]
            # scale features and train simple Ridge regression
            scaler = StandardScaler()
            Xs = scaler.fit_transform(Xcal)
            model = Ridge(alpha=1.0)
            model.fit(Xs, ycal)
            # compute residuals on calibration set to set detection threshold
            preds = model.predict(Xs)
            residuals = ycal - preds
            resid_med = np.median(residuals)
            resid_mad = np.median(np.abs(residuals - resid_med))
            resid_mad = resid_mad if resid_mad > 1e-6 else 1.0
            resid_threshold = resid_med + RESIDUAL_MULT * resid_mad
            debug_print(f"Model trained. residual median={resid_med:.3f} dB, MAD={resid_mad:.3f} => threshold={resid_threshold:.3f} dB")
            use_ml = True
    else:
        debug_print("No Wi-Fi scan available; using baseline median+MAD detector (no ML).")
        use_ml = False

    # If fallback: build baseline by collecting measured-only sweeps
    if not use_ml:
        debug_print("Collecting baseline measured sweeps to compute median+MAD...")
        baseline_matrix = []
        sweeps = max(8, int(CALIBRATION_CYCLES/2))
        for s in range(sweeps):
            row = []
            debug_print(f"Baseline sweep {s+1}/{sweeps}")
            for ch in CHANNEL_ORDER:
                try:
                    iq = capture_iq_at_freq(CHANNELS[ch])
                    meas = measured_power_db_from_iq(iq)
                except Exception as e:
                    debug_print("Capture error:", e)
                    meas = -200.0
                row.append(meas)
            baseline_matrix.append(row)
        baseline_matrix = np.array(baseline_matrix)  # shape (sweeps, n_channels)
        med, mad, lower, upper = baseline_median_mad_detector(baseline_matrix)
        debug_print("Baseline medians (dB):", med)
        debug_print("Baseline MADs:", mad)

    # Prepare CSV log
    with open(CSV_LOG, "a", newline="") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["timestamp", "channel", "measured_db", "predicted_db_or_na", "residual_db", "flag"])

    # Runtime monitoring loop
    debug_print("Entering monitoring loop. Ctrl-C to stop.")
    try:
        while True:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            if use_ml:
                # get current Wi-Fi scan -> expected per channel
                ch_to_rssis = get_wifi_scan_rssis()
                expected = expected_power_by_channel_from_scan(ch_to_rssis)
                # for each channel capture measured, predict, compute residual
                for ch in CHANNEL_ORDER:
                    cf = CHANNELS[ch]
                    try:
                        iq = capture_iq_at_freq(cf)
                        meas = measured_power_db_from_iq(iq)
                    except Exception as e:
                        debug_print("Capture error:", e)
                        meas = -200.0
                    feat = np.array([[expected.get(ch, -120.0), float(ch)]])
                    try:
                        Xs = scaler.transform(feat)
                        pred = float(model.predict(Xs)[0])
                    except Exception:
                        pred = float(np.nan)
                    residual = meas - pred
                    flag = (residual > resid_threshold)
                    if flag:
                        debug_print(f"{timestamp} ANOMALY CH{ch}: measured={meas:.1f} dB predicted={pred:.1f} dB residual={residual:.2f} dB")
                    else:
                        debug_print(f"{timestamp} OK     CH{ch}: measured={meas:.1f} dB predicted={pred:.1f} dB residual={residual:.2f} dB")
                    # log
                    with open(CSV_LOG, "a", newline="") as csvf:
                        writer = csv.writer(csvf)
                        writer.writerow([timestamp, ch, f"{meas:.3f}", f"{pred:.3f}", f"{residual:.3f}", int(flag)])
                # small sleep before next sweep
                time.sleep(0.5)
            else:
                # fallback: median+MAD on per-channel measured values
                for ch_idx, ch in enumerate(CHANNEL_ORDER):
                    try:
                        iq = capture_iq_at_freq(CHANNELS[ch])
                        meas = measured_power_db_from_iq(iq)
                    except Exception as e:
                        debug_print("Capture error:", e)
                        meas = -200.0
                    flag = (meas < lower[ch_idx]) or (meas > upper[ch_idx])
                    if flag:
                        debug_print(f"{timestamp} ANOMALY CH{ch}: measured={meas:.1f} dB outside [{lower[ch_idx]:.1f},{upper[ch_idx]:.1f}]")
                    else:
                        debug_print(f"{timestamp} OK     CH{ch}: measured={meas:.1f} dB")
                    with open(CSV_LOG, "a", newline="") as csvf:
                        writer = csv.writer(csvf)
                        writer.writerow([timestamp, ch, f"{meas:.3f}", "NA", f"{meas - med[ch_idx]:.3f}", int(flag)])
                time.sleep(0.5)

    except KeyboardInterrupt:
        debug_print("Interrupted by user; exiting.")
    except Exception as e:
        debug_print("Fatal error in main loop:", e)

if __name__ == "__main__":
    main()

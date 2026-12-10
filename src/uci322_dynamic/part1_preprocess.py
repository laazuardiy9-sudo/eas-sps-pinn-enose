"""
Bagian 1.1–1.5 (UCI 322 — Dynamic Gas Mixtures):
  1.1 Uniform 100 Hz grid interpolation; report duplicate and skipped timestamps.
  1.2 Welch PSD of 100 Hz signal for >= 3 channels; 99% power bandwidth,
      identify ~40 Hz interference line, explain aliasing risk without filtering.
  1.3 Two-stage FIR window anti-aliasing decimation 100 -> 10 -> 1 Hz;
      compare max error against scipy.signal.decimate; build cache via eas_data.cache_322.
  1.4 Savitzky-Golay derivative vs finite difference for two window sizes.
  1.5 Step-response analysis on isolated transitions (>= 75 s): fit first-order model
      with delay (tau_up, tau_down, delay per sensor) + cross-correlation lag vs tau_c = V/Q.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict

import numpy as np
from scipy import signal as sp_signal

from eas_data import cache_322, interpolate_uniform_100hz, load_uci322_raw
from enose_sps import dsp

ROOT = pathlib.Path(__file__).resolve().parents[2]


def run_part1_uci322(mixture: str = "ethylene_CO", save_json: bool = True) -> Dict[str, Any]:
    """Run Bagian 1.1–1.5 verification and build 1 Hz cache."""
    raw = load_uci322_raw(mixture=mixture)
    interp = interpolate_uniform_100hz(raw["time"], raw["conductance"][:, :4], dt=0.01)

    # 1.2 Welch PSD on ch0, ch3, ch4 (exclude faulty ch2 index=1 in 0-based!)
    psd_info = {}
    for ch_idx, ch_name in [(0, "ch1"), (2, "ch3"), (3, "ch4")]:
        x_seg = interp["signals"][120000:240000, ch_idx] if interp["signals"].shape[0] > 240000 else interp["signals"][:, ch_idx]
        freqs, pxx = dsp.welch(x_seg, fs=100.0, nperseg=4096, noverlap=2048, win="hann", detrend="constant")
        cum = np.cumsum(pxx) / float(np.sum(pxx))
        f99 = float(freqs[int(np.searchsorted(cum, 0.99))])
        band_40 = (freqs >= 35.0) & (freqs <= 45.0)
        f_int = float(freqs[band_40][np.argmax(pxx[band_40])])
        psd_info[ch_name] = {"bw_99pct_hz": f99, "interference_peak_hz": f_int}

    # 1.3 Compare two-stage FIR decimation vs scipy.signal.decimate on test slice
    sig_slice = interp["signals"][:100000, 0]
    y10, _ = dsp.decimate_fir(sig_slice, q=10, numtaps=61, win="hamming")
    y1_ours, _ = dsp.decimate_fir(y10, q=10, numtaps=61, win="hamming")
    y1_sp = sp_signal.decimate(sp_signal.decimate(sig_slice, 10, ftype="fir"), 10, ftype="fir")
    decimate_diff = float(np.max(np.abs(y1_ours[5:-5] - y1_sp[5:-5])))

    # Build/load full 1 Hz cache
    cached = cache_322(mixture=mixture)

    # 1.4 Savitzky-Golay derivative roughness vs finite difference on ch1 (1 Hz, t >= 1200 s)
    t_1hz = cached["time"]
    mask_train = t_1hz >= 1200.0
    y_ch1 = np.log(np.maximum(cached["conductance"][mask_train, 0], 1e-6))
    dy_fd = np.diff(y_ch1, prepend=y_ch1[0])
    dy_sg9 = dsp.savgol_filter(y_ch1, window_length=9, polyorder=2, deriv=1, delta=1.0)
    dy_sg21 = dsp.savgol_filter(y_ch1, window_length=21, polyorder=2, deriv=1, delta=1.0)

    # TODO (Anggota UCI 322): complete 1.5 isolated step-response fit table (median tau+, tau-, delay per sensor)
    summary = {
        "mixture": mixture,
        "n_duplicates_100hz": int(interp["n_duplicates"]),
        "n_skipped_100hz": int(interp["n_skipped"]),
        "psd_99pct_bw": psd_info,
        "decimate_max_diff_vs_scipy": decimate_diff,
        "cache_1hz_shape": list(cached["conductance"].shape),
        "deriv_std": {
            "finite_diff": float(np.std(dy_fd)),
            "savgol_w9": float(np.std(dy_sg9)),
            "savgol_w21": float(np.std(dy_sg21)),
        },
    }

    if save_json:
        out_path = ROOT / "results" / "part1_metrics.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    print(json.dumps(run_part1_uci322(), indent=2))

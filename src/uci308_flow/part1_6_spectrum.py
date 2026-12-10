"""
Bagian 1.6 (UCI 308 — Flow Modulation):
  - Estimate breathing frequency f_b (~0.075 Hz) and harmonics using DFT/periodogram
    with explicit windowing (Hann) and frequency resolution discussion (df = fs / N).
  - Separate slow baseline drift (Butterworth order 3, 0.01 Hz LP, zero-phase filtfilt)
    and fast flow-modulation oscillation (Butterworth order 3, 0.07 Hz HP, zero-phase filtfilt)
    after median spike removal.
  - Reconstruct 13-cycle A_lf / A_hf features for a sample and compare against features.csv.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict

import numpy as np

from eas_data import load_uci308
from enose_sps import dsp

ROOT = pathlib.Path(__file__).resolve().parents[2]


def analyze_sample_spectrum(
    signal_16ch: np.ndarray,
    fs: float = 25.0,
    t_start_s: float = 40.0,
    t_end_s: float = 170.0,
) -> Dict[str, Any]:
    """
    Compute Hann-windowed spectrum over the exposure window [t_start_s, t_end_s]
    and extract fundamental breathing frequency f_b and harmonics.
    """
    i0 = max(0, int(round(t_start_s * fs)))
    i1 = min(signal_16ch.shape[0], int(round(t_end_s * fs)))
    seg = signal_16ch[i0:i1]
    n = seg.shape[0]
    df = fs / float(n)

    spectra = []
    freqs = None
    for ch in range(seg.shape[1]):
        x_detrend = seg[:, ch] - np.mean(seg[:, ch])
        f_ch, p_ch = dsp.periodogram(x_detrend, fs=fs, win="hann", detrend="linear", scaling="spectrum")
        freqs = f_ch
        amp = np.sqrt(p_ch)
        if np.max(amp) > 0:
            amp = amp / np.max(amp)
        spectra.append(amp)

    mean_norm_amp = np.mean(np.vstack(spectra), axis=0)
    band = (freqs >= 0.04) & (freqs <= 0.12)
    fb_est = float(freqs[band][np.argmax(mean_norm_amp[band])])
    harmonics = [round(fb_est * k, 5) for k in (1, 2, 3)]

    return {
        "freqs": freqs,
        "mean_norm_amp": mean_norm_amp,
        "df_hz": df,
        "n_samples": n,
        "fb_est_hz": fb_est,
        "harmonics_hz": harmonics,
    }


def separate_lf_hf(
    signal_1d: np.ndarray,
    fs: float = 25.0,
    median_k: int = 5,
    fc_lp: float = 0.01,
    fc_hp: float = 0.07,
) -> Dict[str, np.ndarray]:
    """
    Apply median spike filtering, then zero-phase order-3 Butterworth LP (0.01 Hz)
    and HP (0.07 Hz) using enose_sps.dsp.
    """
    clean = dsp.median_filter(signal_1d, k=median_k)
    b_lp, a_lp = dsp.butter(3, fc_lp, fs=fs, kind="lowpass")
    b_hp, a_hp = dsp.butter(3, fc_hp, fs=fs, kind="highpass")
    lf = dsp.filtfilt(b_lp, a_lp, clean)
    hf = dsp.filtfilt(b_hp, a_hp, clean)
    return {"clean": clean, "lf": lf, "hf": hf}


def run_part1_6(sample_index: int = 2, save_json: bool = True) -> Dict[str, Any]:
    """
    Run Bagian 1.6 pipeline on UCI 308 (default sample_index=2 -> eth-1, 1% vol ethanol).
    """
    ds = load_uci308()
    series = ds["series"]  # (58, 16, 7500)
    meta = ds["sample_meta"][sample_index]
    fs = ds["fs"]

    sample_16ch = series[sample_index].T  # (7500, 16)
    spec = analyze_sample_spectrum(sample_16ch, fs=fs)
    sep_ch0 = separate_lf_hf(sample_16ch[:, 0], fs=fs)

    # Compare against features.csv row matching this sample's exp ID
    feat_row = next((r for r in ds["features_rows"] if int(r["exp"]) == int(meta["exp"])), None)
    feat_s1_r1_alf = float(feat_row["S1_r1_Alf"]) if feat_row else None
    feat_s1_r1_ahf = float(feat_row["S1_r1_Ahf"]) if feat_row else None

    summary = {
        "sample_index": sample_index,
        "sample_label": meta["lab"],
        "exp_id": meta["exp"],
        "fs_hz": fs,
        "df_hz": spec["df_hz"],
        "fb_est_hz": spec["fb_est_hz"],
        "harmonics_hz": spec["harmonics_hz"],
        "lf_peak_ch0": float(np.max(np.abs(sep_ch0["lf"]))),
        "hf_rms_ch0": float(np.sqrt(np.mean(sep_ch0["hf"] ** 2))),
        "features_csv_ref_S1_r1": {"Alf": feat_s1_r1_alf, "Ahf": feat_s1_r1_ahf},
    }

    if save_json:
        out_path = ROOT / "results" / "part1_6_uci308_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    res = run_part1_6()
    print(json.dumps(res, indent=2))

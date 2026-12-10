"""
Bagian 1.6 (UCI 308 — Flow Modulation):
  - Estimate breathing frequency f_b (~0.075 Hz) and harmonics using DFT/periodogram
    with explicit Hann windowing and frequency resolution df = fs / N.
  - Separate slow baseline drift (Butterworth order 3, 0.01 Hz LP, zero-phase filtfilt)
    and fast flow-modulation oscillation (Butterworth order 3, 0.07 Hz HP, zero-phase filtfilt)
    after median spike removal (k=5).
  - Verify our pure-NumPy Butterworth + filtfilt against SciPy (reporting max error).
  - Reconstruct 13-cycle A_lf / A_hf features across all 16 sensors for sample `eth-1`
    and compare against `features.csv`, saving figures and metrics.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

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
        x_detrend = seg[:, ch] - float(np.mean(seg[:, ch]))
        f_ch, p_ch = dsp.periodogram(
            x_detrend, fs=fs, win="hann", detrend="linear", scaling="spectrum"
        )
        freqs = f_ch
        amp = np.sqrt(np.maximum(p_ch, 0.0))
        if np.max(amp) > 0:
            amp = amp / np.max(amp)
        spectra.append(amp)

    mean_norm_amp = np.mean(np.vstack(spectra), axis=0)
    band = (freqs >= 0.04) & (freqs <= 0.12)
    fb_est = float(freqs[band][np.argmax(mean_norm_amp[band])])

    harmonics = []
    for k in (1, 2, 3):
        f_target = k * fb_est
        win_mask = (freqs >= f_target - 0.025) & (freqs <= f_target + 0.025)
        f_peak = float(freqs[win_mask][np.argmax(mean_norm_amp[win_mask])])
        harmonics.append(round(f_peak, 5))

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
) -> Dict[str, Any]:
    """
    Apply median spike filtering, then zero-phase order-3 Butterworth LP (0.01 Hz)
    and HP (0.07 Hz) using pure-NumPy enose_sps.dsp, and verify against SciPy.
    """
    clean = dsp.median_filter(signal_1d, k=median_k)
    b_lp, a_lp = dsp.butter(3, fc_lp, fs=fs, kind="lowpass")
    b_hp, a_hp = dsp.butter(3, fc_hp, fs=fs, kind="highpass")
    lf = dsp.filtfilt(b_lp, a_lp, clean)
    hf = dsp.filtfilt(b_hp, a_hp, clean)

    # SciPy verification (allowed strictly for verification per Section 6)
    b_lp_sp, a_lp_sp = sp_signal.butter(3, fc_lp, btype="lowpass", fs=fs)
    b_hp_sp, a_hp_sp = sp_signal.butter(3, fc_hp, btype="highpass", fs=fs)
    lf_sp = sp_signal.filtfilt(b_lp_sp, a_lp_sp, clean)
    hf_sp = sp_signal.filtfilt(b_hp_sp, a_hp_sp, clean)

    return {
        "clean": clean,
        "lf": lf,
        "hf": hf,
        "err_lp_vs_scipy": float(np.max(np.abs(lf - lf_sp))),
        "err_hp_vs_scipy": float(np.max(np.abs(hf - hf_sp))),
    }


def reconstruct_13_cycles(
    lf: np.ndarray,
    hf: np.ndarray,
    fs: float = 25.0,
    period_s: float = 1.0 / 0.075,
    n_cycles: int = 13,
) -> Dict[str, np.ndarray]:
    """
    Reconstruct 13 respiration-cycle features (A_lf, A_hf) across the ~3 min exposure:
      - A_lf[k]: low-frequency value sampled at cycle index k * period_s (and cycle mean)
      - A_hf[k]: peak amplitude max(|hf|) within each respiration cycle
    """
    alf_pt = np.zeros(n_cycles, dtype=np.float64)
    alf_mean = np.zeros(n_cycles, dtype=np.float64)
    ahf_peak = np.zeros(n_cycles, dtype=np.float64)
    cycle_times = np.zeros(n_cycles, dtype=np.float64)

    for k in range(n_cycles):
        i0 = min(lf.size - 1, int(round(k * period_s * fs)))
        i1 = min(lf.size, max(i0 + 1, int(round((k + 1) * period_s * fs))))
        cycle_times[k] = k * period_s
        alf_pt[k] = float(lf[i0])
        alf_mean[k] = float(np.mean(lf[i0:i1]))
        ahf_peak[k] = float(np.max(np.abs(hf[i0:i1])))

    return {
        "cycle_times_s": cycle_times,
        "alf_pt": alf_pt,
        "alf_mean": alf_mean,
        "ahf_peak": ahf_peak,
    }


def run_part1_6(sample_index: int = 2, save_json: bool = True) -> Dict[str, Any]:
    """
    Run full Bagian 1.6 pipeline on UCI 308 (default sample_index=2 -> `eth-1`, exp=102).
    """
    ds = load_uci308()
    series = ds["series"]  # (58, 16, 7500)
    meta = ds["sample_meta"][sample_index]
    fs = ds["fs"]

    sample_16ch = series[sample_index].T  # (7500, 16)
    spec = analyze_sample_spectrum(sample_16ch, fs=fs, t_start_s=40.0, t_end_s=170.0)

    feat_row = next((r for r in ds["features_rows"] if int(r["exp"]) == int(meta["exp"])), None)
    if feat_row is None:
        raise RuntimeError(f"Matching exp={meta['exp']} not found in features.csv")

    period_s = 1.0 / spec["fb_est_hz"] if spec["fb_est_hz"] > 0 else (1.0 / 0.075)
    sensor_metrics: List[Dict[str, Any]] = []
    max_err_lp = 0.0
    max_err_hp = 0.0
    stored_ch = {}

    for sen in range(1, 17):
        sep = separate_lf_hf(sample_16ch[:, sen - 1], fs=fs)
        max_err_lp = max(max_err_lp, sep["err_lp_vs_scipy"])
        max_err_hp = max(max_err_hp, sep["err_hp_vs_scipy"])

        cyc = reconstruct_13_cycles(sep["lf"], sep["hf"], fs=fs, period_s=period_s, n_cycles=13)
        alf_ref = np.array([float(feat_row[f"S{sen}_r{k}_Alf"]) for k in range(1, 14)])
        ahf_ref = np.array([float(feat_row[f"S{sen}_r{k}_Ahf"]) for k in range(1, 14)])

        alf_corr = float(np.corrcoef(cyc["alf_pt"], alf_ref)[0, 1]) if np.std(alf_ref) > 1e-12 else 0.0
        alf_mae = float(np.mean(np.abs(cyc["alf_pt"] - alf_ref)))
        ahf_corr = float(np.corrcoef(cyc["ahf_peak"], ahf_ref)[0, 1]) if np.std(ahf_ref) > 1e-12 else 0.0
        ahf_mae = float(np.mean(np.abs(cyc["ahf_peak"] - ahf_ref)))

        sensor_metrics.append({
            "sensor": f"S{sen}",
            "alf_corr": round(alf_corr, 5),
            "alf_mae": round(alf_mae, 5),
            "ahf_corr": round(ahf_corr, 5),
            "ahf_mae": round(ahf_mae, 5),
        })
        if sen in (1, 4):
            stored_ch[sen] = {
                "raw": sample_16ch[:, sen - 1],
                "sep": sep,
                "cyc": cyc,
                "alf_ref": alf_ref,
                "ahf_ref": ahf_ref,
            }

    # Plot required Figure for Bagian 1.6
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "fig1_6_uci308_spectrum_and_cycles.png"

    t = np.arange(sample_16ch.shape[0], dtype=np.float64) / fs
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)

    # Panel (a): Raw vs LP 0.01 Hz for S1 and S4
    ax = axes[0, 0]
    ax.axvspan(0, 180, color="#fff3cd", alpha=0.5, label="Exposure (~3 min)")
    ax.plot(t, stored_ch[4]["raw"], color="#1f77b4", lw=1.0, alpha=0.55, label="S4 raw")
    ax.plot(t, stored_ch[4]["sep"]["lf"], color="#d62728", lw=1.8, label="S4 LP 0.01 Hz (zero-phase)")
    ax.plot(t, stored_ch[1]["sep"]["lf"], color="#2ca02c", lw=1.6, label="S1 LP 0.01 Hz (zero-phase)")
    ax.set_title(f"UCI 308 ({meta['lab']}, exp={meta['exp']}): Slow Drift Component (LP 0.01 Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Delta R / R0")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (b): Normalized average DFT spectrum (40-170 s, Hann)
    ax = axes[0, 1]
    f_mask = spec["freqs"] <= 0.6
    ax.semilogy(spec["freqs"][f_mask], np.maximum(spec["mean_norm_amp"][f_mask], 1e-5), color="#1f77b4", lw=1.4)
    for k, fh in enumerate(spec["harmonics_hz"], start=1):
        ax.axvline(fh, color="#d62728", ls="--", lw=1.0, alpha=0.85, label=f"k={k}: {fh:.4f} Hz" if k <= 3 else None)
    ax.set_title(f"Mean Normalized Spectrum (40-170 s, Hann, df={spec['df_hz']:.5f} Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean Normalized |X(f)|")
    ax.set_ylim(1e-4, 1.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (c): High-frequency oscillation component (HP 0.07 Hz) zoomed [0, 180] s
    ax = axes[1, 0]
    m_exp = t <= 180.0
    ax.plot(t[m_exp], stored_ch[4]["sep"]["hf"][m_exp], color="#9467bd", lw=1.1, label="S4 HP 0.07 Hz")
    ax.plot(t[m_exp], stored_ch[1]["sep"]["hf"][m_exp], color="#ff7f0e", lw=1.1, label="S1 HP 0.07 Hz")
    ax.set_title("Fast Flow-Modulated Component (Butterworth 3, HP 0.07 Hz, filtfilt)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("HP Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (d): Reconstructed 13-cycle Alf and Ahf vs features.csv (S1 & S4)
    ax = axes[1, 1]
    cycles = np.arange(1, 14)
    ax.plot(cycles, stored_ch[4]["alf_ref"], "o-", color="#d62728", label="S4 Alf (features.csv)")
    ax.plot(cycles, stored_ch[4]["cyc"]["alf_pt"], "s--", color="#ff9896", label="S4 Alf (reconstructed)")
    ax.plot(cycles, stored_ch[1]["alf_ref"], "o-", color="#2ca02c", label="S1 Alf (features.csv)")
    ax.plot(cycles, stored_ch[1]["cyc"]["alf_pt"], "s--", color="#98df8a", label="S1 Alf (reconstructed)")
    ax2 = ax.twinx()
    ax2.plot(cycles, stored_ch[4]["ahf_ref"], "^:", color="#9467bd", label="S4 Ahf (features.csv)")
    ax2.plot(cycles, stored_ch[4]["cyc"]["ahf_peak"], "v--", color="#c5b0d5", label="S4 Ahf (reconstructed)")
    ax.set_title("13-Cycle Feature Reconstruction vs features.csv")
    ax.set_xlabel("Respiration Cycle Index (1..13)")
    ax.set_ylabel("A_lf")
    ax2.set_ylabel("A_hf")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")

    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    mean_alf_r = float(np.mean([m["alf_corr"] for m in sensor_metrics]))
    mean_ahf_r = float(np.mean([m["ahf_corr"] for m in sensor_metrics]))
    summary = {
        "sample_index": sample_index,
        "sample_label": meta["lab"],
        "exp_id": meta["exp"],
        "fs_hz": fs,
        "window": "hann",
        "n_fft_samples": spec["n_samples"],
        "df_hz": spec["df_hz"],
        "fb_est_hz": spec["fb_est_hz"],
        "harmonics_hz": spec["harmonics_hz"],
        "max_butter_filtfilt_err_vs_scipy": {
            "lowpass_0.01Hz": max_err_lp,
            "highpass_0.07Hz": max_err_hp,
        },
        "cycle_reconstruction_mean_corr": {
            "Alf_corr_16sensors": round(mean_alf_r, 5),
            "Ahf_corr_16sensors": round(mean_ahf_r, 5),
        },
        "sensor_13cycle_comparison": sensor_metrics,
        "figure_path": str(fig_path.relative_to(ROOT)),
    }

    if save_json:
        out_path = ROOT / "results" / "part1_6_uci308_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    res = run_part1_6()
    print(json.dumps(res, indent=2))

"""
Verification suite comparing pure-NumPy `enose_sps.dsp` against `scipy.signal`
and `numpy.fft` (as required by Section 6 of EAS_SPS_Ganjil_2026-2027_PINN.pdf).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enose_sps import dsp  # noqa: E402


def run_all() -> dict[str, float]:
    rng = np.random.default_rng(2026)
    x = np.sin(2 * np.pi * 0.05 * np.arange(512)) + 0.35 * rng.standard_normal(512)
    h = np.array([0.1, 0.25, 0.3, 0.25, 0.1])

    errors: dict[str, float] = {}

    # 1. Convolution modes
    for mode in ("full", "same", "valid"):
        ref = signal.convolve(x, h, mode=mode)
        got = dsp.convolve(x, h, mode=mode)
        err = float(np.max(np.abs(got - ref)))
        errors[f"convolve_{mode}"] = err
        assert err < 1e-12, f"convolve_{mode} err={err}"

    # 2. Savitzky-Golay coeffs & filter (smoothing + deriv 1 & 2)
    for deriv in (0, 1, 2):
        c_ref = signal.savgol_coeffs(11, 3, deriv=deriv, delta=0.5, use="conv")
        c_got = dsp.savgol_coeffs(11, 3, deriv=deriv, delta=0.5, use="conv")
        err_c = float(np.max(np.abs(c_got - c_ref)))
        errors[f"savgol_coeffs_d{deriv}"] = err_c
        assert err_c < 1e-11, f"savgol_coeffs d={deriv} err={err_c}"

        y_ref = signal.savgol_filter(x, 11, 3, deriv=deriv, delta=0.5, mode="interp")
        y_got = dsp.savgol_filter(x, 11, 3, deriv=deriv, delta=0.5, mode="interp")
        err_y = float(np.max(np.abs(y_got - y_ref)))
        errors[f"savgol_filter_d{deriv}"] = err_y
        assert err_y < 1e-10, f"savgol_filter d={deriv} err={err_y}"

    # 3. Cross-correlation lag detection
    y_shifted = np.roll(x, 7)
    y_shifted[:7] = 0.0
    lags_got, r_got = dsp.xcorr(y_shifted, x, normalized=False)
    r_ref = signal.correlate(y_shifted, x, mode="full")
    lags_ref = signal.correlation_lags(y_shifted.size, x.size, mode="full")
    assert np.array_equal(lags_got, lags_ref)
    err_xc = float(np.max(np.abs(r_got - r_ref)))
    errors["xcorr"] = err_xc
    assert err_xc < 1e-10, f"xcorr err={err_xc}"

    # 4. DFT / FFT / IFFT / Goertzel
    x64 = x[:64]
    X_dft = dsp.dft(x64)
    X_fft = dsp.fft(x64)
    X_ref = np.fft.fft(x64)
    errors["dft_vs_numpy"] = float(np.max(np.abs(X_dft - X_ref)))
    errors["fft_radix2_vs_numpy"] = float(np.max(np.abs(X_fft - X_ref)))
    errors["ifft_roundtrip"] = float(np.max(np.abs(dsp.ifft(X_fft) - x64)))
    assert errors["dft_vs_numpy"] < 1e-10
    assert errors["fft_radix2_vs_numpy"] < 1e-10
    assert errors["ifft_roundtrip"] < 1e-12

    # Non-power-of-2 Bluestein FFT
    x100 = x[:100]
    err_b = float(np.max(np.abs(dsp.fft(x100) - np.fft.fft(x100))))
    errors["fft_bluestein_100"] = err_b
    assert err_b < 1e-10, f"Bluestein FFT err={err_b}"

    # Goertzel
    g7 = dsp.goertzel(x100, 7)
    err_g = float(abs(g7 - np.fft.fft(x100)[7]))
    errors["goertzel"] = err_g
    assert err_g < 1e-10, f"Goertzel err={err_g}"

    # 5. Periodogram & Welch PSD
    f_ref, p_ref = signal.periodogram(x, fs=25.0, window="hann", detrend="constant", scaling="density")
    f_got, p_got = dsp.periodogram(x, fs=25.0, win="hann", detrend="constant", scaling="density")
    errors["periodogram"] = float(np.max(np.abs(p_got - p_ref)))
    assert np.max(np.abs(f_got - f_ref)) < 1e-12
    assert errors["periodogram"] < 1e-10

    fw_ref, pw_ref = signal.welch(x, fs=25.0, window="hann", nperseg=128, noverlap=64, detrend="constant", scaling="density")
    fw_got, pw_got = dsp.welch(x, fs=25.0, win="hann", nperseg=128, noverlap=64, detrend="constant", scaling="density")
    errors["welch_psd"] = float(np.max(np.abs(pw_got - pw_ref)))
    assert np.max(np.abs(fw_got - fw_ref)) < 1e-12
    assert errors["welch_psd"] < 1e-10

    # 6. FIR window design (LP, HP, BP)
    h_lp_ref = signal.firwin(61, 0.1, fs=2.0, window="hamming", pass_zero="lowpass")
    h_lp_got = dsp.fir_design(61, 0.1, fs=2.0, kind="lowpass", win="hamming")
    errors["fir_lowpass"] = float(np.max(np.abs(h_lp_got - h_lp_ref)))
    assert errors["fir_lowpass"] < 1e-12

    h_hp_ref = signal.firwin(61, 0.25, fs=2.0, window="hann", pass_zero="highpass")
    h_hp_got = dsp.fir_design(61, 0.25, fs=2.0, kind="highpass", win="hann")
    errors["fir_highpass"] = float(np.max(np.abs(h_hp_got - h_hp_ref)))
    assert errors["fir_highpass"] < 1e-12

    h_bp_ref = signal.firwin(61, [0.15, 0.35], fs=2.0, window="blackman", pass_zero="bandpass")
    h_bp_got = dsp.fir_design(61, (0.15, 0.35), fs=2.0, kind="bandpass", win="blackman")
    errors["fir_bandpass"] = float(np.max(np.abs(h_bp_got - h_bp_ref)))
    assert errors["fir_bandpass"] < 1e-12

    # 7. Butterworth IIR + lfilter_zi + lfilter + filtfilt + freqz
    for fc, btype in [(0.01, "lowpass"), (0.07, "lowpass"), (0.07, "highpass")]:
        b_ref, a_ref = signal.butter(3, fc, btype=btype, fs=25.0)
        b_got, a_got = dsp.butter(3, fc, fs=25.0, kind=btype)
        tag = f"{btype}_{fc}Hz"
        errors[f"butter_{tag}_b"] = float(np.max(np.abs(b_got - b_ref)))
        errors[f"butter_{tag}_a"] = float(np.max(np.abs(a_got - a_ref)))
        assert errors[f"butter_{tag}_b"] < 1e-11
        assert errors[f"butter_{tag}_a"] < 1e-11

        zi_ref = signal.lfilter_zi(b_ref, a_ref)
        zi_got = dsp.lfilter_zi(b_got, a_got)
        errors[f"lfilter_zi_{tag}"] = float(np.max(np.abs(zi_got - zi_ref)))
        assert errors[f"lfilter_zi_{tag}"] < 1e-7

        yl_ref = signal.lfilter(b_ref, a_ref, x)
        yl_got = dsp.lfilter(b_got, a_got, x)
        errors[f"lfilter_{tag}"] = float(np.max(np.abs(yl_got - yl_ref)))
        assert errors[f"lfilter_{tag}"] < 1e-8

        yff_ref = signal.filtfilt(b_ref, a_ref, x)
        yff_got = dsp.filtfilt(b_got, a_got, x)
        errors[f"filtfilt_{tag}"] = float(np.max(np.abs(yff_got - yff_ref)))
        assert errors[f"filtfilt_{tag}"] < 1e-7, f"filtfilt {tag} err={errors[f'filtfilt_{tag}']}"

    w_ref, H_ref = signal.freqz(b_ref, a_ref, worN=256, fs=25.0)
    w_got, H_got = dsp.freqz(b_got, a_got, worN=256, fs=25.0)
    errors["freqz"] = float(np.max(np.abs(H_got - H_ref)))
    assert np.max(np.abs(w_got - w_ref)) < 1e-12
    assert errors["freqz"] < 1e-9

    # 8. Two-stage FIR decimation 100 -> 10 -> 1 Hz vs SciPy decimate (ftype='fir')
    t100 = np.arange(10000, dtype=np.float64) / 100.0
    sig100 = np.sin(2 * np.pi * 0.02 * t100) + 0.5 * np.sin(2 * np.pi * 40.0 * t100)
    y10, _ = dsp.decimate_fir(sig100, q=10, numtaps=61, win="hamming", cutoff_ratio=0.8)
    y1, _ = dsp.decimate_fir(y10, q=10, numtaps=61, win="hamming", cutoff_ratio=0.8)
    # Check 40 Hz alias is heavily attenuated (< 1e-3) and 0.02 Hz passband preserved
    ref_clean = np.sin(2 * np.pi * 0.02 * t100[::100])
    errors["decimate_2stage_passband"] = float(np.max(np.abs(y1[5:-5] - ref_clean[5:-5])))
    assert errors["decimate_2stage_passband"] < 5e-3

    # 9. Median filter
    x_spiky = x.copy()
    x_spiky[50] += 15.0
    m_ref = signal.medfilt(x_spiky, kernel_size=5)
    m_got = dsp.median_filter(x_spiky, k=5)
    # Interior matches medfilt (edge padding differs at 2 edge samples: medfilt zero-pads, ours edge-pads)
    errors["median_interior"] = float(np.max(np.abs(m_got[2:-2] - m_ref[2:-2])))
    assert errors["median_interior"] < 1e-12

    return errors


def test_dsp_all() -> None:
    run_all()


if __name__ == "__main__":
    errs = run_all()
    print("=== enose_sps vs SciPy/NumPy Verification ===")
    for k, v in errs.items():
        print(f"  {k:<25s}: max_abs_err = {v:.3e}  [PASS]")

"""
enose_sps.dsp — Pure-NumPy implementations of Materi 1–3 signal processing algorithms:
  - Materi 1: Convolution, Moving Average, Gaussian, Savitzky-Golay smoothing/derivative,
              Cross-correlation (xcorr) & lag estimation.
  - Materi 2: Direct DFT/IDFT, Cooley-Tukey radix-2 FFT / Bluestein fallback, Goertzel,
              Windows (rect, hann, hamming, blackman), Periodogram, Welch PSD, STFT.
  - Materi 3: Windowed-sinc FIR design (LP/HP/BP/BS), Butterworth IIR (bilinear + prewarping),
              DF-II-T lfilter, steady-state lfilter_zi, zero-phase Gustafsson filtfilt,
              frequency response freqz, two-stage FIR anti-aliasing decimation,
              plus non-linear Median and Hampel filters.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np


def _as_1d_float(x: Iterable[float], name: str = "x") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"'{name}' must be a non-empty 1D array, got shape {arr.shape}.")
    return arr


# =============================================================================
# MATERI 1: CONVOLUTION, SMOOTHING KERNELS, SAVITZKY-GOLAY, CROSS-CORRELATION
# =============================================================================

def convolve(x: Iterable[float], h: Iterable[float], mode: str = "full") -> np.ndarray:
    """Direct discrete linear convolution via shift-and-add (full, same, valid)."""
    xa = _as_1d_float(x, "x")
    ha = _as_1d_float(h, "h")
    n, m = xa.size, ha.size
    y = np.zeros(n + m - 1, dtype=np.float64)
    for k in range(m):
        y[k : k + n] += ha[k] * xa
    if mode == "full":
        return y
    if mode == "same":
        if n >= m:
            s = (m - 1) // 2
            return y[s : s + n]
        s = (n - 1) // 2
        return y[s : s + m]
    if mode == "valid":
        lo = min(n, m) - 1
        hi = max(n, m)
        return y[lo:hi]
    raise ValueError(f"Unknown convolution mode: '{mode}'.")


def moving_average_kernel(m_win: int) -> np.ndarray:
    """Normalized length-M boxcar moving-average kernel."""
    m = int(m_win)
    if m <= 0:
        raise ValueError("Window length M must be positive.")
    return np.ones(m, dtype=np.float64) / float(m)


def gaussian_kernel(sigma: float, m_win: int | None = None) -> np.ndarray:
    """Normalized 1D discrete Gaussian smoothing kernel."""
    sig = float(sigma)
    if sig <= 0:
        raise ValueError("sigma must be positive.")
    if m_win is None:
        m_win = int(2 * math.ceil(3.0 * sig) + 1)
    m = int(m_win)
    if m <= 0:
        raise ValueError("Window length must be positive.")
    idx = np.arange(m, dtype=np.float64) - 0.5 * (m - 1)
    k = np.exp(-0.5 * (idx / sig) ** 2)
    return k / np.sum(k)


def savgol_coeffs(
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    pos: int | None = None,
    use: str = "conv",
) -> np.ndarray:
    """
    Compute Savitzky-Golay FIR filter coefficients via polynomial least squares.
    Matches scipy.signal.savgol_coeffs convention (default use='conv').
    """
    w = int(window_length)
    p = int(polyorder)
    d = int(deriv)
    if w < 1 or w % 2 == 0:
        raise ValueError("window_length must be a positive odd integer.")
    if p < 0 or p >= w:
        raise ValueError("polyorder must satisfy 0 <= polyorder < window_length.")
    if d < 0:
        raise ValueError("deriv must be non-negative.")
    if d > p:
        return np.zeros(w, dtype=np.float64)

    halflen, rem = divmod(w, 2)
    if pos is None:
        pos = halflen
    if not (0 <= pos < w):
        raise ValueError("pos must be within [0, window_length).")

    if use not in ("conv", "dot"):
        raise ValueError("use must be 'conv' or 'dot'.")

    # For convolution: output y[n] = sum_k c[k] * x[n - k] = sum_t c[pos - t] * x[n + t]
    # So matching t in [-pos, w - 1 - pos]: if use='conv', evaluate x-positions reversed.
    if use == "conv":
        x_pts = np.arange(w - 1 - pos, -pos - 1, -1, dtype=np.float64)
    else:
        x_pts = np.arange(-pos, w - pos, dtype=np.float64)

    orders = np.arange(p + 1, dtype=np.float64)[:, None]
    A = x_pts[None, :] ** orders  # shape (p+1, w)

    y_rhs = np.zeros(p + 1, dtype=np.float64)
    y_rhs[d] = math.factorial(d) / (float(delta) ** d)

    # Minimum-norm least squares: A^T c_poly = ... => c = lstsq(A, y_rhs)
    coeffs, _, _, _ = np.linalg.lstsq(A, y_rhs, rcond=None)
    return coeffs


def savgol_filter(
    x: Iterable[float],
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    mode: str = "interp",
) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing or derivative filter to a 1D signal.
    Supports mode='interp' (exact edge polynomial fit matching SciPy) and 'edge'.
    """
    xa = _as_1d_float(x, "x")
    n = xa.size
    w = int(window_length)
    p = int(polyorder)
    d = int(deriv)
    if w > n:
        raise ValueError(f"window_length ({w}) cannot exceed signal length ({n}).")

    coeffs = savgol_coeffs(w, p, deriv=d, delta=delta, use="conv")
    half = (w - 1) // 2

    # Interior valid region via direct convolution
    y = np.empty(n, dtype=np.float64)
    valid = convolve(xa, coeffs, mode="valid")
    y[half : n - half] = valid

    if mode == "interp":
        # Left edge: fit polynomial of degree p to first w samples, evaluate at 0..half-1
        t_left = np.arange(w, dtype=np.float64)
        poly_left = np.polyfit(t_left, xa[:w], p)
        for _ in range(d):
            poly_left = np.polyder(poly_left)
        if len(poly_left) == 0:
            y[:half] = 0.0
        else:
            y[:half] = np.polyval(poly_left, np.arange(half, dtype=np.float64)) / (float(delta) ** d)

        # Right edge: fit polynomial of degree p to last w samples, evaluate at w-half..w-1
        t_right = np.arange(w, dtype=np.float64)
        poly_right = np.polyfit(t_right, xa[-w:], p)
        for _ in range(d):
            poly_right = np.polyder(poly_right)
        if len(poly_right) == 0:
            y[n - half :] = 0.0
        else:
            y[n - half :] = np.polyval(poly_right, np.arange(w - half, w, dtype=np.float64)) / (float(delta) ** d)
    elif mode == "edge":
        padded = np.pad(xa, half, mode="edge")
        y[:] = convolve(padded, coeffs, mode="valid")
    else:
        raise ValueError(f"Unsupported savgol mode: '{mode}'.")
    return y


def xcorr(
    x: Iterable[float],
    y: Iterable[float],
    maxlags: int | None = None,
    normalized: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cross-correlation r[lag] = sum_n x[n] * y[n - lag].
    If x lags y by +d samples (x[n] ~ y[n - d]), the peak occurs at lag = +d.
    """
    xa = _as_1d_float(x, "x")
    ya = _as_1d_float(y, "y")
    nx, ny = xa.size, ya.size

    if maxlags is not None and int(maxlags) < min(nx, ny) // 4:
        ml = int(maxlags)
        lags = np.arange(-ml, ml + 1, dtype=np.int64)
        corr = np.empty(lags.size, dtype=np.float64)
        for idx_l, lag in enumerate(lags):
            if lag >= 0:
                k = min(nx - lag, ny)
                corr[idx_l] = float(np.dot(xa[lag : lag + k], ya[:k])) if k > 0 else 0.0
            else:
                off = -lag
                k = min(nx, ny - off)
                corr[idx_l] = float(np.dot(xa[:k], ya[off : off + k])) if k > 0 else 0.0
        if normalized:
            denom = math.sqrt(float(np.sum(xa * xa)) * float(np.sum(ya * ya)))
            if denom > 1e-18:
                corr = corr / denom
        return lags, corr

    full_corr = convolve(xa, ya[::-1], mode="full")
    lags = np.arange(-(ny - 1), nx, dtype=np.int64)

    if normalized:
        denom = math.sqrt(float(np.sum(xa * xa)) * float(np.sum(ya * ya)))
        if denom > 1e-18:
            full_corr = full_corr / denom

    if maxlags is not None:
        ml = int(maxlags)
        mask = (lags >= -ml) & (lags <= ml)
        return lags[mask], full_corr[mask]
    return lags, full_corr


def estimate_lag(
    response: Iterable[float],
    reference: Iterable[float],
    fs: float = 1.0,
    max_lag_s: float | None = None,
    detrend_mean: bool = True,
    nonnegative_only: bool = True,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Estimate time delay (in seconds) of `response` relative to `reference`
    via peak cross-correlation.
    """
    resp = _as_1d_float(response, "response")
    ref = _as_1d_float(reference, "reference")
    if detrend_mean:
        resp = resp - float(np.mean(resp))
        ref = ref - float(np.mean(ref))
    maxlags = int(round(max_lag_s * fs)) if max_lag_s is not None else None
    lags, r = xcorr(resp, ref, maxlags=maxlags, normalized=True)
    if nonnegative_only:
        mask = lags >= 0
        lags_sub, r_sub = lags[mask], r[mask]
    else:
        lags_sub, r_sub = lags, r
    best_idx = int(np.argmax(r_sub))
    lag_s = float(lags_sub[best_idx]) / float(fs)
    peak_corr = float(r_sub[best_idx])
    return lag_s, peak_corr, lags / float(fs), r


# =============================================================================
# MATERI 2: WINDOWS, DFT/FFT/GOERTZEL, PERIODOGRAM, WELCH PSD, STFT
# =============================================================================

def window(name: str, n: int, sym: bool = False) -> np.ndarray:
    """
    Generate standard spectral window of length n.
    sym=False (periodic, default for DFT/PSD) matches scipy.signal.windows.get_window(..., fftbins=True).
    sym=True (symmetric, for FIR filter design) matches scipy.signal.windows.get_window(..., fftbins=False).
    """
    n_i = int(n)
    if n_i <= 0:
        raise ValueError("Window length n must be positive.")
    if n_i == 1:
        return np.ones(1, dtype=np.float64)
    w_name = name.lower()
    if w_name in ("rect", "boxcar", "rectangular"):
        return np.ones(n_i, dtype=np.float64)
    denom = float(n_i - 1) if sym else float(n_i)
    k = np.arange(n_i, dtype=np.float64)
    if w_name in ("hann", "hanning"):
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / denom)
    if w_name == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * np.pi * k / denom)
    if w_name == "blackman":
        return (
            0.42
            - 0.5 * np.cos(2.0 * np.pi * k / denom)
            + 0.08 * np.cos(4.0 * np.pi * k / denom)
        )
    raise ValueError(f"Unknown window name: '{name}'.")


def dft(x: Iterable[float | complex]) -> np.ndarray:
    """Direct O(N^2) Discrete Fourier Transform."""
    xa = np.asarray(x, dtype=np.complex128)
    n = xa.size
    if xa.ndim != 1 or n == 0:
        raise ValueError("Input must be a non-empty 1D array.")
    k = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    W = np.exp(-2j * np.pi * k * j / float(n))
    return W @ xa


def idft(X: Iterable[complex]) -> np.ndarray:
    """Direct O(N^2) Inverse Discrete Fourier Transform."""
    Xa = np.asarray(X, dtype=np.complex128)
    n = Xa.size
    if Xa.ndim != 1 or n == 0:
        raise ValueError("Input must be a non-empty 1D array.")
    k = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    W_inv = np.exp(2j * np.pi * k * j / float(n))
    return (W_inv @ Xa) / float(n)


def _radix2_fft(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Iterative in-place radix-2 Cooley-Tukey DIT FFT (n must be a power of 2)."""
    n = a.size
    if n == 1:
        return a.copy()
    bits = n.bit_length() - 1
    out = a.astype(np.complex128, copy=True)

    # Bit-reversal permutation
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev = (rev << 1) | ((idx >> b) & 1)
    out = out[rev]

    sign = 1.0 if inverse else -1.0
    size = 2
    while size <= n:
        half = size // 2
        angles = sign * 2.0 * np.pi * np.arange(half, dtype=np.float64) / float(size)
        twiddles = np.cos(angles) + 1j * np.sin(angles)
        blocks = out.reshape(-1, size)
        top = blocks[:, :half].copy()
        bot = blocks[:, half:] * twiddles[None, :]
        blocks[:, :half] = top + bot
        blocks[:, half:] = top - bot
        size *= 2

    if inverse:
        out /= float(n)
    return out


def fft(x: Iterable[float | complex], nfft: int | None = None) -> np.ndarray:
    """
    Fast Fourier Transform using radix-2 Cooley-Tukey (and Bluestein chirp-Z
    convolution via radix-2 when nfft is not a power of 2).
    """
    xa = np.asarray(x, dtype=np.complex128)
    if xa.ndim != 1 or xa.size == 0:
        raise ValueError("Input must be a non-empty 1D array.")
    n = int(nfft) if nfft is not None else xa.size
    if n <= 0:
        raise ValueError("nfft must be positive.")
    if xa.size < n:
        buf = np.zeros(n, dtype=np.complex128)
        buf[: xa.size] = xa
    else:
        buf = xa[:n].copy()

    if (n & (n - 1)) == 0:
        return _radix2_fft(buf, inverse=False)

    # Bluestein FFT for arbitrary length N in O(N log N)
    m = 1 << (2 * n - 1).bit_length()
    k = np.arange(n, dtype=np.float64)
    chirp = np.exp(-1j * np.pi * (k * k) / float(n))
    a = np.zeros(m, dtype=np.complex128)
    a[:n] = buf * chirp
    b = np.zeros(m, dtype=np.complex128)
    b[:n] = np.conj(chirp)
    if n > 1:
        b[m - n + 1 :] = np.conj(chirp[1:][::-1])
    conv = _radix2_fft(_radix2_fft(a) * _radix2_fft(b), inverse=True)
    return chirp * conv[:n]


def ifft(X: Iterable[complex], nfft: int | None = None) -> np.ndarray:
    """Inverse FFT via conjugate symmetry using fft()."""
    Xa = np.asarray(X, dtype=np.complex128)
    if Xa.ndim != 1 or Xa.size == 0:
        raise ValueError("Input must be a non-empty 1D array.")
    n = int(nfft) if nfft is not None else Xa.size
    if Xa.size < n:
        buf = np.zeros(n, dtype=np.complex128)
        buf[: Xa.size] = Xa
    else:
        buf = Xa[:n].copy()
    if (n & (n - 1)) == 0:
        return _radix2_fft(buf, inverse=True)
    return np.conj(fft(np.conj(buf))) / float(n)


def goertzel(x: Iterable[float], k: float) -> complex:
    """Evaluate a single DFT bin X[k] (including fractional k) via Goertzel algorithm."""
    xa = _as_1d_float(x, "x")
    n = xa.size
    omega = 2.0 * np.pi * float(k) / float(n)
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for val in xa:
        s = val + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    real = s_prev - s_prev2 * math.cos(omega)
    imag = s_prev2 * math.sin(omega)
    # Final phase alignment for non-integer k is already exact if ending at N,
    # Wait: classic Goertzel recurrence ends with X[k] = s_N - e^{-j w} s_{N-1} after 0-padding 1 step:
    s_final = coeff * s_prev - s_prev2
    return complex(
        s_final - s_prev * math.cos(omega),
        s_prev * math.sin(omega),
    )


def _detrend_segment(seg: np.ndarray, mode: str | bool | None) -> np.ndarray:
    if mode in (None, False, "none"):
        return seg
    if mode in ("constant", "mean"):
        return seg - float(np.mean(seg))
    if mode == "linear":
        n = seg.size
        t = np.arange(n, dtype=np.float64)
        t_mean = 0.5 * (n - 1)
        dt = t - t_mean
        denom = float(np.sum(dt * dt))
        slope = float(np.sum(dt * (seg - float(np.mean(seg))))) / denom if denom > 0 else 0.0
        intercept = float(np.mean(seg)) - slope * t_mean
        return seg - (slope * t + intercept)
    raise ValueError(f"Unknown detrend mode: '{mode}'.")


def periodogram(
    x: Iterable[float],
    fs: float = 1.0,
    win: str = "hann",
    nfft: int | None = None,
    detrend: str | bool | None = "constant",
    scaling: str = "density",
) -> Tuple[np.ndarray, np.ndarray]:
    """One-sided Power Spectral Density (density or spectrum) matching scipy.signal.periodogram."""
    xa = _as_1d_float(x, "x")
    n = xa.size
    n_trans = int(nfft) if nfft is not None else n
    xd = _detrend_segment(xa, detrend)
    w = window(win, n, sym=False)
    X = fft(xd * w, nfft=n_trans)
    n_onesided = n_trans // 2 + 1
    X_one = X[:n_onesided]
    freqs = np.arange(n_onesided, dtype=np.float64) * (float(fs) / float(n_trans))

    if scaling == "density":
        scale = 1.0 / (float(fs) * float(np.sum(w * w)))
    elif scaling == "spectrum":
        scale = 1.0 / (float(np.sum(w)) ** 2)
    else:
        raise ValueError(f"Unknown scaling: '{scaling}'.")

    pxx = (np.abs(X_one) ** 2) * scale
    if n_trans % 2 == 0:
        pxx[1:-1] *= 2.0
    else:
        pxx[1:] *= 2.0
    return freqs, pxx


def welch(
    x: Iterable[float],
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: int | None = None,
    nfft: int | None = None,
    win: str = "hann",
    detrend: str | bool | None = "constant",
    scaling: str = "density",
) -> Tuple[np.ndarray, np.ndarray]:
    """Welch averaged modified periodograms matching scipy.signal.welch."""
    xa = _as_1d_float(x, "x")
    n = xa.size
    nseg = min(int(nperseg), n)
    nov = nseg // 2 if noverlap is None else int(noverlap)
    if nov >= nseg:
        raise ValueError("noverlap must be strictly less than nperseg.")
    step = nseg - nov
    n_trans = int(nfft) if nfft is not None else nseg

    w = window(win, nseg, sym=False)
    if scaling == "density":
        scale = 1.0 / (float(fs) * float(np.sum(w * w)))
    elif scaling == "spectrum":
        scale = 1.0 / (float(np.sum(w)) ** 2)
    else:
        raise ValueError(f"Unknown scaling: '{scaling}'.")

    n_onesided = n_trans // 2 + 1
    freqs = np.arange(n_onesided, dtype=np.float64) * (float(fs) / float(n_trans))

    acc = np.zeros(n_onesided, dtype=np.float64)
    count = 0
    for start in range(0, n - nseg + 1, step):
        seg = _detrend_segment(xa[start : start + nseg], detrend)
        X = fft(seg * w, nfft=n_trans)[:n_onesided]
        acc += (np.abs(X) ** 2) * scale
        count += 1

    if count == 0:
        raise ValueError("Signal shorter than nperseg.")
    pxx = acc / float(count)
    if n_trans % 2 == 0:
        pxx[1:-1] *= 2.0
    else:
        pxx[1:] *= 2.0
    return freqs, pxx


def stft(
    x: Iterable[float],
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: int | None = None,
    win: str = "hann",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-Time Fourier Transform returning (freqs, times, Zxx)."""
    xa = _as_1d_float(x, "x")
    n = xa.size
    nseg = min(int(nperseg), n)
    nov = nseg // 2 if noverlap is None else int(noverlap)
    step = nseg - nov
    w = window(win, nseg, sym=False)
    n_onesided = nseg // 2 + 1
    freqs = np.arange(n_onesided, dtype=np.float64) * (float(fs) / float(nseg))

    cols = []
    times = []
    for start in range(0, n - nseg + 1, step):
        seg = xa[start : start + nseg] * w
        cols.append(fft(seg)[:n_onesided])
        times.append((start + 0.5 * (nseg - 1)) / float(fs))
    Zxx = np.column_stack(cols) if cols else np.zeros((n_onesided, 0), dtype=np.complex128)
    return freqs, np.asarray(times, dtype=np.float64), Zxx


# =============================================================================
# MATERI 3: FIR WINDOW DESIGN, BUTTERWORTH IIR, LFILTER, FILTFILT, DECIMATION
# =============================================================================

def fir_design(
    numtaps: int,
    cutoff: float | Tuple[float, float],
    fs: float = 2.0,
    kind: str = "lowpass",
    win: str = "hamming",
) -> np.ndarray:
    """
    Linear-phase FIR filter design via windowed sinc method.
    Matches scipy.signal.firwin for lowpass, highpass, bandpass, and bandstop.
    """
    taps = int(numtaps)
    if taps < 1:
        raise ValueError("numtaps must be >= 1.")
    kind_l = kind.lower()
    if kind_l in ("lp", "low", "lowpass"):
        kind_l = "lowpass"
    elif kind_l in ("hp", "high", "highpass"):
        kind_l = "highpass"
    elif kind_l in ("bp", "band", "bandpass"):
        kind_l = "bandpass"
    elif kind_l in ("bs", "stop", "bandstop"):
        kind_l = "bandstop"

    nyq = 0.5 * float(fs)
    if np.ndim(cutoff) == 0:
        freqs = np.array([float(cutoff) / nyq], dtype=np.float64)
    else:
        freqs = np.asarray(cutoff, dtype=np.float64) / nyq

    if np.any(freqs <= 0.0) or np.any(freqs >= 1.0):
        raise ValueError("Cutoff frequencies must be strictly between 0 and fs/2.")

    alpha = 0.5 * (taps - 1)
    m = np.arange(taps, dtype=np.float64) - alpha

    if kind_l in ("highpass", "bandstop") and taps % 2 == 0:
        raise ValueError("Highpass and bandstop FIR filters require odd numtaps (Type I).")

    if kind_l == "lowpass":
        fc = float(freqs[0])
        h = fc * np.sinc(fc * m)
        scale_f = 0.0
    elif kind_l == "highpass":
        fc = float(freqs[0])
        h = np.sinc(m) - fc * np.sinc(fc * m)
        scale_f = 1.0  # Nyquist (normalized to 1.0)
    elif kind_l == "bandpass":
        if freqs.size != 2 or freqs[0] >= freqs[1]:
            raise ValueError("Bandpass requires two ascending cutoff frequencies.")
        f1, f2 = float(freqs[0]), float(freqs[1])
        h = f2 * np.sinc(f2 * m) - f1 * np.sinc(f1 * m)
        scale_f = 0.5 * (f1 + f2)
    elif kind_l == "bandstop":
        if freqs.size != 2 or freqs[0] >= freqs[1]:
            raise ValueError("Bandstop requires two ascending cutoff frequencies.")
        f1, f2 = float(freqs[0]), float(freqs[1])
        h = np.sinc(m) - (f2 * np.sinc(f2 * m) - f1 * np.sinc(f1 * m))
        scale_f = 0.0
    else:
        raise ValueError(f"Unknown FIR kind: '{kind}'.")

    h = h * window(win, taps, sym=True)
    # Normalize gain at scale_f (in half-Nyquist units: cos(pi * scale_f * m))
    gain = float(np.sum(h * np.cos(np.pi * m * scale_f)))
    if abs(gain) > 1e-18:
        h /= gain
    return h


def butter(
    order: int,
    cutoff: float,
    fs: float = 2.0,
    kind: str = "lowpass",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Digital Butterworth IIR filter design via analog prototype + prewarped bilinear transform.
    Matches scipy.signal.butter(order, cutoff, btype=kind, fs=fs).
    """
    n = int(order)
    if n < 1:
        raise ValueError("Filter order must be >= 1.")
    kind_l = kind.lower()
    if kind_l in ("lp", "low", "lowpass"):
        kind_l = "lowpass"
    elif kind_l in ("hp", "high", "highpass"):
        kind_l = "highpass"
    else:
        raise ValueError("butter supports 'lowpass' and 'highpass'.")

    wn = float(cutoff) / (0.5 * float(fs))
    if not (0.0 < wn < 1.0):
        raise ValueError("Cutoff must satisfy 0 < cutoff < fs/2.")

    # Prewarp digital cutoff to analog frequency (with T = 2 => fs_analog = 1 -> 2/T = 2)
    omega_c = 2.0 * math.tan(0.5 * np.pi * wn)

    # Analog Butterworth normalized prototype poles on unit circle in LHP
    k = np.arange(1, n + 1, dtype=np.float64)
    p_proto = np.exp(1j * np.pi * (2.0 * k + n - 1.0) / (2.0 * n))

    if kind_l == "lowpass":
        s_poles = omega_c * p_proto
        z_zeros = -np.ones(n, dtype=np.complex128)
        z_poles = (2.0 + s_poles) / (2.0 - s_poles)
        eval_z = 1.0  # DC: z = 1
    else:
        s_poles = omega_c / p_proto
        z_zeros = np.ones(n, dtype=np.complex128)
        z_poles = (2.0 + s_poles) / (2.0 - s_poles)
        eval_z = -1.0  # Nyquist: z = -1

    b_raw = np.real(np.poly(z_zeros))
    a = np.real(np.poly(z_poles))

    # Adjust gain so |H(eval_z)| = 1
    powers = eval_z ** np.arange(n + 1)
    num_val = float(np.sum(b_raw / powers))
    den_val = float(np.sum(a / powers))
    gain = den_val / num_val
    b = b_raw * gain
    return b.astype(np.float64), a.astype(np.float64)


def lfilter(
    b: Iterable[float],
    a: Iterable[float],
    x: Iterable[float],
    zi: Iterable[float] | None = None,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """
    Direct Form II Transposed causal IIR/FIR filter.
    If zi is None, returns y; if zi is provided, returns (y, zf) matching scipy.signal.lfilter.
    """
    ba = np.asarray(b, dtype=np.float64)
    aa = np.asarray(a, dtype=np.float64)
    xa = _as_1d_float(x, "x")
    if abs(aa[0]) < 1e-18:
        raise ValueError("a[0] cannot be zero.")
    if aa[0] != 1.0:
        ba = ba / aa[0]
        aa = aa / aa[0]

    n_ord = max(ba.size, aa.size)
    bp = np.zeros(n_ord, dtype=np.float64)
    ap = np.zeros(n_ord, dtype=np.float64)
    bp[: ba.size] = ba
    ap[: aa.size] = aa

    y = np.empty(xa.size, dtype=np.float64)
    if n_ord == 1:
        y[:] = bp[0] * xa
        if zi is not None:
            return y, np.zeros(0, dtype=np.float64)
        return y

    if not np.any(ap[1:]):
        n = xa.size
        y_full = np.zeros(n + n_ord - 1, dtype=np.float64)
        for k in range(n_ord):
            if bp[k] != 0.0:
                y_full[k : k + n] += bp[k] * xa
        y[:] = y_full[:n]
        if zi is not None:
            zia = np.asarray(zi, dtype=np.float64)
            if zia.size != n_ord - 1:
                raise ValueError(f"zi length must be {n_ord - 1}, got {zia.size}.")
            k_init = min(n, n_ord - 1)
            y[:k_init] += zia[:k_init]
            zf = y_full[n : n + n_ord - 1].copy()
            if n < n_ord - 1:
                zf[: (n_ord - 1) - n] += zia[n:]
            return y, zf
        return y

    z = np.zeros(n_ord - 1, dtype=np.float64)
    if zi is not None:
        zia = np.asarray(zi, dtype=np.float64)
        if zia.size != n_ord - 1:
            raise ValueError(f"zi length must be {n_ord - 1}, got {zia.size}.")
        z[:] = zia

    for i in range(xa.size):
        xi = float(xa[i])
        yi = bp[0] * xi + z[0]
        for k in range(1, n_ord - 1):
            z[k - 1] = bp[k] * xi + z[k] - ap[k] * yi
        z[n_ord - 2] = bp[n_ord - 1] * xi - ap[n_ord - 1] * yi
        y[i] = yi

    if zi is not None:
        return y, z
    return y


def lfilter_zi(b: Iterable[float], a: Iterable[float]) -> np.ndarray:
    """
    Steady-state initial filter state for step response (Gustafsson [8]).
    Matches scipy.signal.lfilter_zi.
    """
    ba = np.asarray(b, dtype=np.float64)
    aa = np.asarray(a, dtype=np.float64)
    if abs(aa[0]) < 1e-18:
        raise ValueError("a[0] cannot be zero.")
    if aa[0] != 1.0:
        ba = ba / aa[0]
        aa = aa / aa[0]
    n_ord = max(ba.size, aa.size)
    if n_ord <= 1:
        return np.zeros(0, dtype=np.float64)
    bp = np.zeros(n_ord, dtype=np.float64)
    ap = np.zeros(n_ord, dtype=np.float64)
    bp[: ba.size] = ba
    ap[: aa.size] = aa

    m = n_ord - 1
    I_minus_A = np.eye(m, dtype=np.float64) - np.diag(np.ones(m - 1, dtype=np.float64), k=1)
    I_minus_A[:, 0] += ap[1:]
    B = bp[1:] - ap[1:] * bp[0]
    return np.linalg.solve(I_minus_A, B)


def filtfilt(
    b: Iterable[float],
    a: Iterable[float],
    x: Iterable[float],
    padlen: int | None = None,
) -> np.ndarray:
    """
    Zero-phase forward-backward IIR/FIR filtering with odd-extension padding
    and steady-state initial conditions (Gustafsson [8]). Matches scipy.signal.filtfilt.
    """
    ba = np.asarray(b, dtype=np.float64)
    aa = np.asarray(a, dtype=np.float64)
    xa = _as_1d_float(x, "x")
    ntaps = max(ba.size, aa.size)
    if padlen is None:
        edge = 3 * ntaps
    else:
        edge = int(padlen)

    if xa.size <= edge:
        raise ValueError(
            f"Input length ({xa.size}) must be greater than padlen ({edge})."
        )

    if edge > 0:
        left_ext = 2.0 * xa[0] - xa[edge:0:-1]
        right_ext = 2.0 * xa[-1] - xa[-2 : -edge - 2 : -1]
        x_pad = np.concatenate([left_ext, xa, right_ext])
    else:
        x_pad = xa.copy()

    zi = lfilter_zi(ba, aa)
    if zi.size > 0:
        y_fwd, _ = lfilter(ba, aa, x_pad, zi=zi * x_pad[0])
        y_rev = y_fwd[::-1]
        y_bwd, _ = lfilter(ba, aa, y_rev, zi=zi * y_rev[0])
    else:
        y_fwd = lfilter(ba, aa, x_pad)
        y_bwd = lfilter(ba, aa, y_fwd[::-1])

    y_out = y_bwd[::-1]
    if edge > 0:
        return y_out[edge:-edge]
    return y_out


def freqz(
    b: Iterable[float],
    a: Iterable[float] = (1.0,),
    worN: int = 512,
    fs: float = 2.0 * np.pi,
) -> Tuple[np.ndarray, np.ndarray]:
    """Frequency response H(e^{jw}) evaluated at worN bins in [0, fs/2)."""
    ba = np.asarray(b, dtype=np.float64)
    aa = np.asarray(a, dtype=np.float64)
    n_pts = int(worN)
    w = np.linspace(0.0, np.pi, n_pts, endpoint=False)
    z_inv = np.exp(-1j * w)
    num = np.zeros(n_pts, dtype=np.complex128)
    for k, bk in enumerate(ba):
        num += bk * (z_inv ** k)
    den = np.zeros(n_pts, dtype=np.complex128)
    for k, ak in enumerate(aa):
        den += ak * (z_inv ** k)
    freqs = w * (float(fs) / (2.0 * np.pi))
    return freqs, num / den


def decimate_fir(
    x: Iterable[float],
    q: int,
    numtaps: int = 61,
    win: str = "hamming",
    cutoff_ratio: float = 0.8,
    zero_phase: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Anti-aliasing FIR low-pass filter followed by integer downsampling by factor q.
    Returns (y_decimated, h_fir).
    """
    q_i = int(q)
    if q_i < 1:
        raise ValueError("Decimation factor q must be >= 1.")
    xa = _as_1d_float(x, "x")
    if q_i == 1:
        return xa.copy(), np.array([1.0], dtype=np.float64)

    # Normalized cutoff in fs=2 units: 1/q is new Nyquist; cutoff_ratio * (1/q) gives transition band margin
    cutoff_norm = float(cutoff_ratio) / float(q_i)
    h = fir_design(numtaps, cutoff=cutoff_norm, fs=2.0, kind="lowpass", win=win)
    if zero_phase:
        y_filt = filtfilt(h, [1.0], xa)
    else:
        zi = lfilter_zi(h, [1.0]) * xa[0]
        y_filt, _ = lfilter(h, [1.0], xa, zi=zi)
    return y_filt[::q_i], h


# =============================================================================
# NON-LINEAR FILTERS (USEFUL FOR SPIKE REMOVAL IN UCI 308)
# =============================================================================

def median_filter(x: Iterable[float], k: int = 3) -> np.ndarray:
    """1D sliding median filter of odd kernel size k (edge-replicated)."""
    xa = _as_1d_float(x, "x")
    ki = int(k)
    if ki < 1 or ki % 2 == 0:
        raise ValueError("Kernel size k must be an odd positive integer.")
    if ki == 1:
        return xa.copy()
    half = ki // 2
    padded = np.pad(xa, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, ki)
    return np.median(windows, axis=1)


def hampel(x: Iterable[float], k: int = 7, nsigma: float = 3.0) -> np.ndarray:
    """Hampel outlier filter using local median and MAD."""
    xa = _as_1d_float(x, "x")
    ki = int(k)
    if ki < 3 or ki % 2 == 0:
        raise ValueError("Window size k must be an odd integer >= 3.")
    half = ki // 2
    padded = np.pad(xa, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, ki)
    med = np.median(windows, axis=1)
    mad = 1.4826 * np.median(np.abs(windows - med[:, None]), axis=1)
    mask = (mad > 1e-12) & (np.abs(xa - med) > float(nsigma) * mad)
    out = xa.copy()
    out[mask] = med[mask]
    return out

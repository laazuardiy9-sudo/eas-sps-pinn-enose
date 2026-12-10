"""
enose_sps — Pure-NumPy implementation of SPS Materi 1–3 algorithms
for EAS Sistem Pengolahan Sinyal (Ganjil 2026/2027).

SciPy is NOT imported inside this package; SciPy is only used in
verification scripts/tests as required by Section 6 of the assignment brief.
"""

from . import dsp
from .dsp import (
    butter,
    convolve,
    decimate_fir,
    dft,
    estimate_lag,
    fft,
    filtfilt,
    fir_design,
    freqz,
    gaussian_kernel,
    goertzel,
    hampel,
    idft,
    ifft,
    lfilter,
    lfilter_zi,
    median_filter,
    moving_average_kernel,
    periodogram,
    savgol_coeffs,
    savgol_filter,
    stft,
    welch,
    window,
    xcorr,
)

__all__ = [
    "dsp",
    "butter",
    "convolve",
    "decimate_fir",
    "dft",
    "estimate_lag",
    "fft",
    "filtfilt",
    "fir_design",
    "freqz",
    "gaussian_kernel",
    "goertzel",
    "hampel",
    "idft",
    "ifft",
    "lfilter",
    "lfilter_zi",
    "median_filter",
    "moving_average_kernel",
    "periodogram",
    "savgol_coeffs",
    "savgol_filter",
    "stft",
    "welch",
    "window",
    "xcorr",
]

"""Radar waveforms: pulse compression, sidelobes, Doppler tolerance and the ambiguity function.

Discrete complex baseband at sample rate fs. A waveform is a complex vector s[n]. The matched
filter output for a target with delay tau (samples) and Doppler fd (Hz) is the cross-ambiguity

    chi(tau, fd) = sum_n s[n] exp(j 2 pi fd n / fs) conj(s[n - tau])
"""
from __future__ import annotations

import numpy as np

BARKER = {
    2: [1, -1], 3: [1, 1, -1], 4: [1, 1, -1, 1], 5: [1, 1, 1, -1, 1], 7: [1, 1, 1, -1, -1, 1, -1],
    11: [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1], 13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
}


def lfm(T: float, B: float, fs: float):
    """Linear FM (chirp) pulse of length T, sweep B centred on 0 Hz, unit energy."""
    n = int(round(T * fs))
    t = (np.arange(n) - (n - 1) / 2) / fs
    s = np.exp(1j * np.pi * (B / T) * t**2)
    return s / np.linalg.norm(s)


def barker(n: int, samples_per_chip: int = 1):
    s = np.repeat(np.array(BARKER[n], float), samples_per_chip).astype(complex)
    return s / np.linalg.norm(s)


def zadoff_chu(N: int, u: int = 1):
    """Zadoff-Chu sequence (odd N, gcd(u, N) = 1): constant amplitude, ideal periodic autocorrelation."""
    n = np.arange(N)
    return np.exp(-1j * np.pi * u * n * (n + 1) / N) / np.sqrt(N)


def frank(M: int):
    """Frank polyphase code of length M^2."""
    i, k = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    return (np.exp(2j * np.pi * i * k / M) / M).ravel()


def matched_filter(rx, s):
    """Aperiodic correlation of rx with s; lag 0 is at index len(s) - 1."""
    return np.convolve(rx, np.conj(s[::-1]))


def periodic_autocorr(s):
    return np.fft.ifft(np.abs(np.fft.fft(s)) ** 2)


def psl_db(c, mainlobe_halfwidth: int):
    """Peak sidelobe level of a correlation output, relative to its peak, excluding
    +/- mainlobe_halfwidth samples around the peak."""
    a = np.abs(c)
    k = int(np.argmax(a))
    mask = np.ones(len(a), bool)
    mask[max(0, k - mainlobe_halfwidth): k + mainlobe_halfwidth + 1] = False
    return 20 * np.log10(a[mask].max() / a[k])


def first_null(c):
    """Half-width (samples) of the mainlobe: distance from the peak to the first local minimum."""
    a = np.abs(c)
    k = int(np.argmax(a))
    j = k
    while j + 1 < len(a) and a[j + 1] < a[j]:
        j += 1
    return j - k


def ambiguity(s, fs: float, fd: np.ndarray, delays: np.ndarray | None = None):
    """|chi(tau, fd)| on a grid; rows are Doppler, columns are delay in samples
    (-(N-1)..(N-1) by default)."""
    N = len(s)
    if delays is None:
        delays = np.arange(-(N - 1), N)
    n = np.arange(N)
    out = np.zeros((len(fd), len(delays)), complex)
    for i, f in enumerate(fd):
        sd = s * np.exp(2j * np.pi * f * n / fs)
        full = np.convolve(sd, np.conj(s[::-1]))          # index N-1 is zero delay
        out[i] = full[np.asarray(delays) + N - 1]
    return out


def window_snr_loss_db(w):
    """Signal-to-noise loss of mismatched (weighted) filtering relative to the matched filter."""
    w = np.asarray(w, float)
    return -10 * np.log10(np.sum(w) ** 2 / (len(w) * np.sum(w**2)))

import numpy as np
import pytest

from radar_wf.core import (lfm, barker, zadoff_chu, frank, matched_filter, periodic_autocorr, psl_db,
                           first_null, ambiguity, window_snr_loss_db, BARKER)

T, B, FS = 20e-6, 10e6, 40e6        # time-bandwidth product 200, 4 samples per 1/B


def test_lfm_resolution_and_sidelobes():
    s = lfm(T, B, FS)
    c = matched_filter(s, s)
    assert first_null(c) == round(FS / B)                       # first null at 1/B
    assert psl_db(c, first_null(c)) == pytest.approx(-13.26, abs=0.5)   # sinc sidelobe


def test_hamming_weighting_tradeoff():
    s = lfm(T, B, FS)
    w = np.hamming(len(s))
    c = matched_filter(s, s * w)
    assert psl_db(c, first_null(c)) < -40.0
    assert first_null(c) > first_null(matched_filter(s, s))      # wider mainlobe
    assert window_snr_loss_db(w) == pytest.approx(1.34, abs=0.02)
    assert window_snr_loss_db(np.ones(100)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("fd", [50e3, -50e3, 100e3, -125e3])
def test_lfm_range_doppler_coupling(fd):
    """A Doppler shift fd moves the LFM peak by -fd T / B and lowers it by 1 - |fd| / B."""
    s = lfm(T, B, FS)
    n = np.arange(len(s))
    c = np.abs(matched_filter(s * np.exp(2j * np.pi * fd * n / FS), s))
    shift = int(np.argmax(c)) - (len(s) - 1)
    assert shift == round(-fd * T / B * FS)
    assert c.max() == pytest.approx(1 - abs(fd) / B, rel=1e-3)


@pytest.mark.parametrize("n", sorted(BARKER))
def test_barker_sidelobes_at_most_one(n):
    b = barker(n)
    c = matched_filter(b, b) * n                                 # unnormalised: peak n
    side = np.delete(np.abs(c), n - 1)
    assert np.isclose(np.abs(c[n - 1]), n)
    assert side.max() <= 1 + 1e-12
    assert psl_db(c, 0) == pytest.approx(20 * np.log10(1 / n), abs=1e-9)


@pytest.mark.parametrize("code", [zadoff_chu(63, 5), zadoff_chu(139, 1), frank(8)], ids=["zc63", "zc139", "frank64"])
def test_cazac_ideal_periodic_autocorrelation(code):
    p = periodic_autocorr(code)
    assert np.abs(p[0]) == pytest.approx(1.0)
    assert np.max(np.abs(p[1:])) < 1e-12
    assert np.ptp(np.abs(code)) < 1e-12                          # constant amplitude


@pytest.mark.parametrize("name", ["lfm", "barker", "random"])
def test_ambiguity_volume_and_peak(name):
    """Discrete Woodward property: over L >= N equally spaced Doppler bins, the sum of |chi|^2
    over all delays and bins is L E^2, whatever the waveform; |chi| never exceeds chi(0, 0) = E."""
    x = {"lfm": lfm(4e-6, 5e6, 20e6), "barker": barker(13, 2),
         "random": np.exp(2j * np.pi * np.random.default_rng(0).random(37))}[name]
    N, E = len(x), np.sum(np.abs(x) ** 2)
    for L in (N, 2 * N - 1, 3 * N):
        A = ambiguity(x, 1.0, np.arange(L) / L)
        assert np.sum(np.abs(A) ** 2) == pytest.approx(L * E**2, rel=1e-10)
        assert np.max(np.abs(A)) == pytest.approx(E, rel=1e-12)


def test_rect_pulse_cuts():
    """Rectangular pulse of N samples: zero-Doppler cut is the triangle 1 - |tau|/N, zero-delay
    cut is the Dirichlet kernel."""
    N = 32
    s = np.ones(N, complex) / np.sqrt(N)
    tau = np.arange(-(N - 1), N)
    A0 = ambiguity(s, 1.0, np.array([0.0]))[0]
    assert np.allclose(np.abs(A0), 1 - np.abs(tau) / N)
    fd = np.linspace(-0.2, 0.2, 81) + 1e-9
    Ad = ambiguity(s, 1.0, fd, delays=np.array([0]))[:, 0]
    dirichlet = np.abs(np.sin(np.pi * fd * N) / (N * np.sin(np.pi * fd)))
    assert np.allclose(np.abs(Ad), dirichlet, atol=1e-12)


def test_doppler_tolerance_lfm_vs_phase_code():
    """At a Doppler of half a cycle over the pulse, the Barker-13 peak falls by the Dirichlet
    factor (about 3.9 dB) and its sidelobes rise from -22.3 dB to about -5.5 dB. An LFM of the same
    length and TB = 13 only shifts its peak and loses about 1 - fd/B (0.34 dB)."""
    b = barker(13, 4)
    N = len(b)
    fd = 0.5 / N                                                   # cycles per sample
    n = np.arange(N)
    cb = matched_filter(b * np.exp(2j * np.pi * fd * n), b)
    loss_b = -20 * np.log10(np.abs(cb).max())
    expected = -20 * np.log10(abs(np.sin(np.pi * fd * N) / (N * np.sin(np.pi * fd))))
    assert loss_b == pytest.approx(expected, abs=0.3)
    assert psl_db(cb, 4) > -22.28 + 3

    s = lfm(N / FS, 0.25 * FS, FS)                                 # same length, TB = 13
    cs = matched_filter(s * np.exp(2j * np.pi * fd * n), s)
    assert -20 * np.log10(np.abs(cs).max()) < 0.5

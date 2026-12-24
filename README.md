# Radar waveforms

[![checks](https://github.com/VedaMahi321/radar-waveforms/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/radar-waveforms/actions/workflows/checks.yml)

What a radar pulse can and cannot resolve: pulse compression of linear FM chirps, phase codes (Barker, Frank,
Zadoff-Chu), window weighting, range-Doppler coupling and the ambiguity function. Each property is derived and
checked numerically, in Python ([radar_wf/core.py](radar_wf/core.py), [tests/test_waveforms.py](tests/test_waveforms.py))
and independently in base MATLAB ([matlab/check_waveforms.m](matlab/check_waveforms.m)).

Discrete complex baseband at sample rate fs. For a waveform s[n] the (cross-)ambiguity function is

    chi(tau, fd) = sum_n s[n] exp(j 2 pi fd n / fs) conj(s[n - tau])

which is the matched-filter output for a target at delay tau and Doppler fd.

## Install

```
pip install git+https://github.com/VedaMahi321/radar-waveforms
```

Then `import radar_wf`. To run the tests from a clone: `pip install -e .[test]` and `python -m pytest`.

## 1. Linear FM: resolution 1/B, sidelobes -13.3 dB

A chirp of length T and sweep B compresses to a sinc-like peak whose first null is at 1/B, so range resolution is
c / (2B) whatever the pulse length. Its first sidelobe is the sinc's, -13.26 dB.

**Checked:** T = 20 us, B = 10 MHz (TB = 200), fs = 40 MHz: first null at exactly 4 samples (= fs/B), peak sidelobe
-13.47 dB (Fresnel ripple of a finite TB moves it slightly off -13.26).

## 2. Weighting: lower sidelobes for SNR and resolution

A Hamming-weighted reference trades mainlobe width and SNR for sidelobes. The SNR loss of a mismatched filter with
weights w is (sum w)^2 / (N sum w^2), 1.34 dB for Hamming.

**Checked:** peak sidelobe -42.6 dB, mainlobe half-width 8 samples (from 4), loss 1.348 dB at N = 800 (1.345 dB at
N = 4000; the large-N value is 1.34 dB).

## 3. Range-Doppler coupling

Writing the chirp as exp(j pi k t^2) with k = B/T, a Doppler shift completes the square:

    exp(j pi k t^2 + j 2 pi fd t) = exp(j pi k (t + fd/k)^2) * const

so the echo is the chirp advanced by fd/k: the peak moves by -fd T / B and keeps a fraction 1 - |fd|/B of its
height (the overlap that remains). A chirp is Doppler tolerant but its range reading is biased by Doppler.

**Checked:** fd = +-50, 100, -125 kHz: peak shift equals -fd T B^-1 fs exactly (-4, +4, -8, +10 samples) and the
peak height equals 1 - |fd|/B to 1e-3.

## 4. Phase codes

**Barker codes** (lengths 2, 3, 4, 5, 7, 11, 13) have aperiodic autocorrelation sidelobes of magnitude at most 1
against a peak of N, so Barker-13 reaches 20 log10(1/13) = -22.28 dB. **Checked** for all seven lengths.

**Zadoff-Chu** (odd N, root coprime to N) and **Frank** codes are constant amplitude with zero periodic
autocorrelation sidelobes (CAZAC). **Checked:** ZC 63 (root 5), ZC 139, Frank 64: sidelobes below 1e-12.

**Doppler tolerance.** With a Doppler of half a cycle across the pulse, the Barker-13 peak falls by the Dirichlet
factor |sin(pi fd N) / (N sin(pi fd))| (3.92 dB) and its sidelobes rise from -22.3 to about -5.5 dB. An LFM pulse of
the same length (TB = 13) loses only 0.34 dB, as section 3 predicts. **Checked** in the test.

## 5. The ambiguity function cannot be beaten

Woodward's volume property says the total ambiguity volume is fixed; a waveform only moves it around. In discrete
form: for L >= N equally spaced Doppler bins,

    sum_k sum_tau |chi(tau, k fs / L)|^2 = L E^2,   E = sum |s|^2

Proof: for fixed tau, a_n = s[n] conj(s[n - tau]) has length at most N <= L, so Parseval over L bins gives
sum_k |sum_n a_n exp(j 2 pi k n / L)|^2 = L sum_n |a_n|^2; summing over tau gives sum_n |s_n|^2 sum_m |s_m|^2 = E^2.
And |chi| <= chi(0, 0) = E by Cauchy-Schwarz.

**Checked** for an LFM pulse, a Barker code with 2 samples per chip and a random-phase sequence, at L = N, 2N - 1
and 3N: the sums equal L E^2 to 1e-10, the peak equals E to 1e-12.

**Rectangular pulse:** the zero-Doppler cut is the triangle 1 - |tau|/N and the zero-delay cut is the Dirichlet
kernel. **Checked** exactly (1e-12).

## References

- P. M. Woodward, *Probability and Information Theory, with Applications to Radar*, 1953.
- N. Levanon, E. Mozeson, *Radar Signals*, Wiley, 2004.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., ch. 4.
- D. C. Chu, "Polyphase codes with good periodic correlation properties," IEEE Trans. Inf. Theory, 1972.

## License

MIT

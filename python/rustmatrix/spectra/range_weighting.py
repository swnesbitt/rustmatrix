"""Range weighting and pulse-compression range sidelobes.

Angular sidelobes (:mod:`rustmatrix.spectra.beam`) leak power between
*directions*; range sidelobes leak power between *range gates*. After
matched filtering, the received power from a point target at range
offset ``Δr`` from the gate center is weighted by the range weighting
function ``W(Δr) = |A(Δr)|²``, where ``A`` is the compressed-pulse
amplitude response. For a simple rectangular pulse ``A`` is a triangle
(no sidelobes); for an unweighted LFM chirp it is a sinc with **−13.3
dB** peak sidelobes, and spectral windowing (Hann, Hamming, Blackman)
trades mainlobe width for lower sidelobes. A strong echo (bright band,
surface, convective core) therefore contaminates the Doppler spectra of
nearby gates in proportion to ``W``.

This module provides range-weighting models and
:func:`apply_range_sidelobes`, which convolves a profile of per-gate
:class:`~rustmatrix.spectra.SpectralResult` objects along range:

    S̃_k(v) = Σ_j  W(r_j − r_k) · S_j(v)  /  Σ_j W(r_j − r_k)

Spectral S and Z matrices are linear functionals of the (statistically
independent) scatterer populations in each gate, so power-weighted
summation is the correct incoherent recipe — the same linearity
argument as :class:`~rustmatrix.hd_mix.HydroMix`. Derived observables
are rebuilt with the same code path as
:class:`~rustmatrix.spectra.SpectralIntegrator`, so a profile with a
delta-function weighting round-trips exactly.

Conventions
-----------
``power_weight(dr)`` is the **two-way power** range weighting,
peak-normalized to 1 at ``dr = 0``; dB levels are ``10 log₁₀`` of it.
``window`` in :class:`CompressedPulse` is the spectral amplitude taper
of the combined compression chain (typically applied on receive):
``A(Δr) = FT{window(f)}``. Peak range-sidelobe levels: rectangular
−13.3 dB, Hann −31.5 dB, Hamming −42.7 dB, Blackman −58 dB.

References
----------
Doviak, R. J. & Zrnić, D. S. (1993). *Doppler Radar and Weather
Observations*, 2nd ed., §4.4 (range weighting).

Mudukutore, A. S., Chandrasekar, V., & Keeler, R. J. (1998). Pulse
compression for weather radars. *IEEE Trans. Geosci. Remote Sens.*,
36, 125–142.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class RangeWeighting:
    """Base class for two-way power range-weighting functions.

    Subclasses implement :meth:`power_weight`, the peak-normalized
    two-way power response ``W(Δr)`` with ``W(0) = 1``.

    Attributes
    ----------
    resolution_m : float
        Half-power (−3 dB) full width of ``W`` [m].
    """

    resolution_m: float

    def power_weight(self, dr):
        raise NotImplementedError

    def peak_sidelobe_db(
        self, span_m: Optional[float] = None, n_scan: int = 20000
    ) -> float:
        """Peak range-sidelobe level [dB], found numerically.

        Scans ``W(Δr)`` from 0 out to ``span_m`` (default
        ``20 × resolution_m``), locates the first null and returns
        ``10 log₁₀`` of the maximum beyond it (``-inf`` if there are
        no sidelobes).
        """
        if span_m is None:
            span_m = 20.0 * self.resolution_m
        dr = np.linspace(0.0, span_m, n_scan)[1:]
        w = np.asarray(self.power_weight(dr), dtype=float)
        rising = np.where(np.diff(w) > 0)[0]
        if rising.size == 0:
            return float("-inf")
        return float(10.0 * np.log10(np.max(w[rising[0]:])))

    def __repr__(self):
        return f"{type(self).__name__}(resolution_m={self.resolution_m:.4g})"


class RectangularPulse(RangeWeighting):
    """Unmodulated rectangular pulse with matched (boxcar) filtering.

    The amplitude response is the autocorrelation triangle
    ``A(Δr) = max(0, 1 − |Δr| / L)`` with ``L = gate_length_m`` (the
    pulse length in range units, ``c τ / 2``); the power weighting is
    its square. **No range sidelobes** — the baseline model.

    Parameters
    ----------
    gate_length_m : float
        Pulse length in range units ``c τ / 2`` [m].
    """

    def __init__(self, gate_length_m: float):
        if gate_length_m <= 0:
            raise ValueError("gate_length_m must be positive.")
        self.gate_length_m = float(gate_length_m)
        # tri² = 0.5  ⇒  |Δr| = L (1 − 2^-1/2) ... solve (1−x)² = 0.5.
        self.resolution_m = 2.0 * self.gate_length_m * (1.0 - 2.0 ** -0.5)

    def power_weight(self, dr):
        dr = np.abs(np.asarray(dr, dtype=float))
        a = np.maximum(0.0, 1.0 - dr / self.gate_length_m)
        return a ** 2


class CompressedPulse(RangeWeighting):
    """Pulse-compression range weighting with optional spectral window.

    Built numerically: the compressed amplitude response is the Fourier
    transform of the spectral amplitude taper (``window``) over the
    swept band, evaluated on a fine range axis and rescaled so the
    half-power full width of the **power** response equals
    ``resolution_m``.

    Parameters
    ----------
    resolution_m : float
        Half-power (−3 dB) full width of the two-way power response [m].
    window : {None, "hann", "hamming", "blackman"}
        Spectral amplitude taper. ``None`` (rectangular) gives the sinc
        response with −13.3 dB peak sidelobes; Hann −31.5 dB, Hamming
        −42.7 dB, Blackman −58 dB, at the cost of a wider mainlobe for
        the same bandwidth (the mainlobe-width cost is *not* modelled
        here — ``resolution_m`` always refers to the realized width).
    span_resolutions : float
        Extent of the internal lookup table in units of
        ``resolution_m``. Contributions beyond it are treated as zero.
        Default 200.
    """

    _WINDOWS = {
        None: lambda n: np.ones(n),
        "hann": np.hanning,
        "hamming": np.hamming,
        "blackman": np.blackman,
    }

    def __init__(
        self,
        resolution_m: float,
        window: Optional[str] = None,
        span_resolutions: float = 200.0,
    ):
        if resolution_m <= 0:
            raise ValueError("resolution_m must be positive.")
        if window is not None:
            window = window.lower()
        if window not in self._WINDOWS:
            raise ValueError(
                f"window must be one of {sorted(k or 'None' for k in self._WINDOWS)}."
            )
        self.resolution_m = float(resolution_m)
        self.window = window

        n_win = 2048
        pad = 16  # zero-pad factor → response sampled 16× per nominal δr
        win = self._WINDOWS[window](n_win)
        A = np.abs(np.fft.fftshift(np.fft.fft(win, n_win * pad)))
        P = (A / A.max()) ** 2
        # Range axis in units of the *nominal* resolution c/(2B): the
        # delay sample spacing after an n_win-point band split is
        # 1/(pad) of it.
        x = (np.arange(P.size) - P.size // 2) / pad
        # Realized half-power width on that axis, with the 0.5 crossing
        # linearly interpolated between FFT samples:
        pos = x >= 0
        xp, Pp = x[pos], P[pos]
        i = int(np.where(Pp >= 0.5)[0].max())
        if i + 1 < Pp.size and Pp[i] != Pp[i + 1]:
            frac = (Pp[i] - 0.5) / (Pp[i] - Pp[i + 1])
            hw_nominal = xp[i] + frac * (xp[i + 1] - xp[i])
        else:
            hw_nominal = xp[i]
        scale = (0.5 * self.resolution_m) / hw_nominal
        self._dr = x * scale
        self._P = P
        self._max_dr = min(self._dr.max(), span_resolutions * self.resolution_m)

    def power_weight(self, dr):
        dr = np.abs(np.asarray(dr, dtype=float))
        out = np.interp(dr, self._dr[self._dr >= 0], self._P[self._dr >= 0],
                        right=0.0)
        return np.where(dr <= self._max_dr, out, 0.0)


class TabulatedRangeWeighting(RangeWeighting):
    """Range weighting interpolated from a measured/user-supplied table.

    Parameters
    ----------
    dr : array_like
        Range offsets [m], strictly increasing, starting at 0. The
        weighting is assumed symmetric in ``Δr``.
    power_weight : array_like
        Two-way power weighting at those offsets; ``power_weight[0]``
        is taken as the peak and the table is renormalized to it.
    resolution_m : float, optional
        Advertised −3 dB full width [m]; inferred from the table if
        omitted.
    """

    def __init__(self, dr, power_weight, resolution_m: Optional[float] = None):
        dr = np.asarray(dr, dtype=float).ravel()
        pw = np.asarray(power_weight, dtype=float).ravel()
        if dr.shape != pw.shape:
            raise ValueError("dr and power_weight must have the same length.")
        if dr[0] != 0.0 or np.any(np.diff(dr) <= 0):
            raise ValueError("dr must start at 0 and be strictly increasing.")
        if pw[0] <= 0:
            raise ValueError("power_weight[0] must be positive (the peak).")
        self._dr = dr
        self._pw = pw / pw[0]
        if resolution_m is None:
            below = np.where(self._pw < 0.5)[0]
            if below.size == 0:
                raise ValueError(
                    "Cannot infer resolution — table never crosses 0.5."
                )
            i = below[0]
            frac = (0.5 - self._pw[i - 1]) / (self._pw[i] - self._pw[i - 1])
            resolution_m = 2.0 * (dr[i - 1] + frac * (dr[i] - dr[i - 1]))
        self.resolution_m = float(resolution_m)

    def power_weight(self, dr):
        dr = np.abs(np.asarray(dr, dtype=float))
        return np.interp(dr, self._dr, self._pw, right=0.0)


def apply_range_sidelobes(
    results: Sequence,
    ranges,
    weighting: RangeWeighting,
):
    """Convolve a profile of per-gate spectra with a range weighting.

    Parameters
    ----------
    results : sequence of SpectralResult
        Per-gate spectra (e.g. one
        :class:`~rustmatrix.spectra.SpectralIntegrator` run per gate),
        all on the **same** velocity grid, same wavelength and |K_w|².
        The stored S/Z matrices are signal-only; each gate's own noise
        totals are re-applied after mixing.
    ranges : array_like
        Gate-center ranges [m], same length as ``results``.
    weighting : RangeWeighting
        Two-way power range weighting. Weights are normalized per
        output gate (``Σ_j W(r_j − r_k) = 1``), so a weighting much
        narrower than the gate spacing returns the input unchanged and
        a uniform profile stays uniform regardless of the model.

    Returns
    -------
    list of SpectralResult
        Range-sidelobe-contaminated spectra, one per input gate, with
        all derived observables rebuilt consistently.
    """
    from . import SpectralResult, _derive_observables  # deferred: circular

    ranges = np.asarray(ranges, dtype=float).ravel()
    n = len(results)
    if ranges.size != n:
        raise ValueError("`results` and `ranges` must have the same length.")
    if n == 0:
        return []
    v0 = results[0].v
    for r in results[1:]:
        if r.v.shape != v0.shape or not np.allclose(r.v, v0):
            raise ValueError("All results must share the same velocity grid.")
        if r.wavelength != results[0].wavelength or r.Kw_sqr != results[0].Kw_sqr:
            raise ValueError("All results must share wavelength and Kw_sqr.")

    W = weighting.power_weight(ranges[None, :] - ranges[:, None])  # (j, k)
    W = np.asarray(W, dtype=float)
    col = W.sum(axis=0)
    col[col <= 0] = 1.0
    Wn = W / col[None, :]

    S_stack = np.stack([r.S_spec for r in results])  # (n, 2, 2, M)
    Z_stack = np.stack([r.Z_spec for r in results])  # (n, 4, 4, M)
    has_fwd = all(r._S_spec_forward is not None for r in results)
    if has_fwd:
        F_stack = np.stack([r._S_spec_forward for r in results])

    out = []
    for k in range(n):
        wk = Wn[:, k]
        S_mix = np.einsum("j,jpqm->pqm", wk, S_stack)
        Z_mix = np.einsum("j,jpqm->pqm", wk, Z_stack)
        F_mix = np.einsum("j,jpqm->pqm", wk, F_stack) if has_fwd else None
        out.append(
            _derive_observables(
                v0.copy(),
                S_mix,
                Z_mix,
                F_mix,
                results[k].wavelength,
                results[k].Kw_sqr,
                results[k].noise_h,
                results[k].noise_v,
            )
        )
    return out


__all__ = [
    "RangeWeighting",
    "RectangularPulse",
    "CompressedPulse",
    "TabulatedRangeWeighting",
    "apply_range_sidelobes",
]

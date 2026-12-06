"""Tutorial 15 — Antenna and range sidelobes for a 915 MHz wind profiler.

Physics question
----------------
A 915 MHz boundary-layer wind profiler (λ ≈ 327.6 mm) observing rain
with a vertically pointing beam is contaminated by two sidelobe
mechanisms that a Gaussian-mainlobe model cannot represent:

* **Antenna (angular) sidelobes.** The coaxial-collinear phased
  arrays used by UHF profilers have an unweighted-aperture pattern
  close to ``(sin x / x)²`` in the principal planes — first sidelobe
  only **−13.3 dB** (one-way) off a wide ~9° main lobe. A horizontal
  wind ``u_h`` projects onto a sidelobe at ``θ_s`` as
  ``u_h sin θ_s cos φ``, so sidelobes paint power into parts of the
  Doppler spectrum the main lobe never reaches — skirts that an
  automated moments routine happily integrates.
* **Range sidelobes.** Profilers that use pulse compression leak
  power between range gates through the compressed-pulse response —
  −13.3 dB peak sidelobes for an unweighted chirp, suppressed to
  −42.7 dB by Hamming spectral weighting. A strong gate (e.g. the
  radar bright band) contaminates its quiet neighbours.

This tutorial quantifies both for a realistic profiler (9° one-way
HPBW, 210 m gates), in three steps:

1. **Pattern comparison** — the Doppler spectrum of the same rain
   under a Gaussian beam, the sinc² array pattern, and a −25 dB
   sidelobe-floor envelope, at ``u_h`` = 15 m/s. Shows the sidelobe
   skirts and their effect on the first/second moments.
2. **Sidelobe-level sweep** — spectral-width bias vs floor level
   (−40 → −15 dB) at several wind speeds: how good does an antenna
   have to be before moments are mainlobe-limited?
3. **Range-sidelobe demo** — a 20-gate profile with a bright-band-like
   enhancement, convolved with unweighted vs Hamming-weighted
   compression (``spectra.range_weighting``).

Conventions
-----------
Positive Doppler velocity = toward a *down-looking* radar = fall
direction; for the up-looking profiler simply read the signs flipped
(the kernels are even, so this is presentation-only). ``gain`` is the
one-way power pattern; the spectral weighting is two-way (``G²``), so
the −13.3 dB sinc² sidelobe enters at −26.5 dB.

At 915 MHz all raindrops are deep-Rayleigh scatterers: the water
refractive index below is the 10 °C Debye value, ``m ≈ 9.1 + 0.41j``,
with the UHF/S-band ``|K_w|² = 0.93``.
"""

from __future__ import annotations

import numpy as np

from rustmatrix import Scatterer, SpectralIntegrator
from rustmatrix.psd import ExponentialPSD, PSDIntegrator
from rustmatrix.spectra import GaussianTurbulence, fall_speed
from rustmatrix.spectra.beam import (
    GaussianBeam,
    SidelobeFloorBeam,
    SincSquaredBeam,
    sidelobe_theta_grid,
)
from rustmatrix.spectra.range_weighting import (
    CompressedPulse,
    apply_range_sidelobes,
)
from rustmatrix.tmatrix_aux import dsr_thurai_2007, geom_vert_back

# --- configuration ----------------------------------------------------------

WL_915 = 327.6                       # [mm] 915 MHz
M_W_UHF = complex(9.12, 0.41)        # water, 10 °C, Debye extrapolation
KW_SQR = 0.93

HPBW = np.deg2rad(9.0)               # one-way HPBW of the profiler array
U_H = 15.0                           # [m/s] horizontal wind for step 1
SIGMA_T = np.sqrt(0.3)               # [m/s] modest turbulence
GATE_M = 210.0                       # range-gate spacing / resolution
V_MIN, V_MAX, N_BINS = -20.0, 30.0, 640
SIGMA_BEAM_DENOM = 4.0 * np.sqrt(np.log(2.0))

EXTENT = np.deg2rad(60.0)            # outer cone for sidelobe sampling
GRID = sidelobe_theta_grid(HPBW, EXTENT, n_mainlobe=48, pts_per_lobe=10)


# --- scatterer setup --------------------------------------------------------

def build_rain_uhf() -> Scatterer:
    s = Scatterer(wavelength=WL_915, m=M_W_UHF, Kw_sqr=KW_SQR,
                  ddelt=1e-4, ndgs=2)
    integ = PSDIntegrator()
    integ.D_max = 6.0
    integ.num_points = 48
    integ.axis_ratio_func = lambda D: 1.0 / dsr_thurai_2007(D)
    integ.geometries = (geom_vert_back,)
    s.psd_integrator = integ
    s.psd_integrator.init_scatter_table(s)
    s.psd = ExponentialPSD(N0=8000.0, Lambda=2.2, D_max=6.0)
    return s


def moments(res):
    p = np.clip(res.sZ_h, 0.0, None)
    m0 = np.trapezoid(p, res.v)
    mu = np.trapezoid(res.v * p, res.v) / m0
    sig = np.sqrt(np.trapezoid((res.v - mu) ** 2 * p, res.v) / m0)
    return m0, mu, sig


def run_beam(rain, beam, sampling=None, u_h=U_H):
    return SpectralIntegrator(
        rain,
        fall_speed=fall_speed.atlas_srivastava_sekhon_1973,
        turbulence=GaussianTurbulence(SIGMA_T),
        v_min=V_MIN, v_max=V_MAX, n_bins=N_BINS,
        u_h=u_h,
        beam=beam,
        beam_sampling=sampling or {},
    ).run()


# --- step 1: pattern comparison ---------------------------------------------

def step1_pattern_comparison(rain):
    print("=" * 72)
    print("Step 1 — same rain, same wind (u_h = %.0f m/s), three patterns"
          % U_H)
    print("=" * 72)
    beams = {
        "Gaussian (no sidelobes)": (GaussianBeam(HPBW), {}),
        "sinc^2 array (-13.3 dB)": (
            SincSquaredBeam(HPBW),
            dict(n_phi=24, theta_grid=GRID),
        ),
        "floor -25 dB to 60 deg": (
            SidelobeFloorBeam(HPBW, floor_db=-25.0, extent=EXTENT),
            dict(n_phi=24, theta_grid=GRID),
        ),
    }
    sigma_beam_cf = U_H * HPBW / SIGMA_BEAM_DENOM
    print(f"closed-form mainlobe sigma_beam = {sigma_beam_cf:5.2f} m/s\n")
    header = (f"{'pattern':<26}  {'m0 ratio':>8}  {'mu':>6}  {'sigma':>6}"
              f"  {'skirt %':>8}")
    print(header)
    print("-" * len(header))
    results = {}
    m0_ref = None
    for label, (beam, sampling) in beams.items():
        res = run_beam(rain, beam, sampling)
        m0, mu, sig = moments(res)
        if m0_ref is None:
            m0_ref = m0
        # Power at v < -2 m/s: with w = 0 every drop falls (v >= 0) and
        # mainlobe wind projections stay small, so this upward-motion
        # region is reachable only through sidelobes.
        far = res.v < -2.0
        skirt = 100.0 * np.trapezoid(
            np.clip(res.sZ_h, 0, None)[far], res.v[far]
        ) / m0
        print(f"{label:<26}  {m0 / m0_ref:8.4f}  {mu:6.2f}  {sig:6.2f}"
              f"  {skirt:8.2f}")
        results[label] = res
    print(
        "\nAll three conserve total power (m0 ratio ~ 1). The moment bias\n"
        "is modest against rain's intrinsic fall-speed spread, but the\n"
        "skirt column is the tell: it counts power at v < -2 m/s, i.e.\n"
        "apparent *upward* motion that no falling drop seen through the\n"
        "main lobe can produce. The sidelobe patterns put real power\n"
        "there — a spurious updraft signature, and a contamination floor\n"
        "for clear-air/precipitation separation.\n"
    )
    return results


# --- step 2: floor-level sweep ----------------------------------------------

def step2_floor_sweep(rain):
    print("=" * 72)
    print("Step 2 — spectral-width bias vs one-way sidelobe floor")
    print("=" * 72)
    floors = (-40.0, -35.0, -30.0, -25.0, -20.0, -15.0)
    winds = (5.0, 10.0, 20.0)
    header = f"{'floor dB':>8} | " + "  ".join(
        f"u_h={u:4.0f}" for u in winds
    )
    print(header)
    print("-" * len(header))
    base = {
        u: moments(run_beam(rain, GaussianBeam(HPBW), u_h=u))[2]
        for u in winds
    }
    for fl in floors:
        row = []
        for u in winds:
            beam = SidelobeFloorBeam(HPBW, floor_db=fl, extent=EXTENT)
            res = run_beam(
                rain, beam, dict(n_phi=24, theta_grid=GRID), u_h=u
            )
            sig = moments(res)[2]
            row.append(f"{sig - base[u]:+7.2f}")
        print(f"{fl:8.0f} | " + "  ".join(row))
    print(
        "\n(Entries: spectral-width excess [m/s] over the sidelobe-free\n"
        "Gaussian beam. One-way floors below about -35 dB are moment-\n"
        "negligible even at 20 m/s; a -15 dB floor is catastrophic.)\n"
    )


# --- step 3: range sidelobes through a bright band --------------------------

def step3_range_sidelobes(rain):
    print("=" * 72)
    print("Step 3 — range sidelobes: 20 gates, bright-band enhancement")
    print("=" * 72)
    n_gates = 20
    ranges = GATE_M * np.arange(n_gates)
    # Bright-band-like Z enhancement at gate 10: x30 in linear Z via Nw.
    enhance = np.ones(n_gates)
    enhance[10] = 30.0
    profile = []
    for k in range(n_gates):
        rain.psd = ExponentialPSD(
            N0=8000.0 * enhance[k], Lambda=2.2, D_max=6.0
        )
        profile.append(
            SpectralIntegrator(
                rain,
                fall_speed=fall_speed.atlas_srivastava_sekhon_1973,
                turbulence=GaussianTurbulence(SIGMA_T),
                v_min=V_MIN, v_max=V_MAX, n_bins=N_BINS,
            ).run()
        )
    rain.psd = ExponentialPSD(N0=8000.0, Lambda=2.2, D_max=6.0)

    rect = CompressedPulse(GATE_M, window=None)      # -13.3 dB range SLs
    hamm = CompressedPulse(GATE_M, window="hamming")  # -42.7 dB
    out_rect = apply_range_sidelobes(profile, ranges, rect)
    out_hamm = apply_range_sidelobes(profile, ranges, hamm)

    print(f"{'gate':>4}  {'Z_true dB':>9}  {'Z_rect dB':>9}  {'Z_hamm dB':>9}")
    print("-" * 38)
    for k in range(5, 16):
        z = [10.0 * np.log10(moments(r)[0])
             for r in (profile[k], out_rect[k], out_hamm[k])]
        mark = "  <- bright band" if k == 10 else ""
        print(f"{k:4d}  {z[0]:9.2f}  {z[1]:9.2f}  {z[2]:9.2f}{mark}")
    print(
        "\nTwo distinct effects, both real:\n"
        "* Unweighted compression leaks through its -13.3 dB *sidelobes*\n"
        "  into every gate within several resolution lengths (the slow\n"
        "  ~1 dB enhancement at gates 5-9 and 11-15).\n"
        "* Hamming weighting kills that far leakage outright (gates +-2\n"
        "  and beyond are clean to < 0.01 dB) but, at equal *realised*\n"
        "  resolution, its wider mainlobe skirt couples the immediately\n"
        "  adjacent gates more strongly (gates 9 and 11).\n"
        "In hardware the comparison is usually at equal chirp bandwidth\n"
        "instead, where Hamming also costs ~1.5x in resolution; either\n"
        "way the sidelobe suppression is what protects the rest of the\n"
        "profile from the bright band.\n"
    )


if __name__ == "__main__":
    rain = build_rain_uhf()
    step1_pattern_comparison(rain)
    step2_floor_sweep(rain)
    step3_range_sidelobes(rain)

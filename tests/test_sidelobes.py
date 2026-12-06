"""Tests for the sidelobe capability.

Covers:

* First-sidelobe levels of the analytic beam patterns against textbook
  values (Airy −17.6, sinc² −13.3, parabolic −24.6/−30.6, Taylor at
  design level, floor model at its floor).
* HPBW calibration: every pattern crosses half power at hpbw/2.
* Sampling: weights normalize on uniform and non-uniform θ grids.
* ``SpectralIntegrator(beam=...)``: Gaussian pattern reproduces the
  closed-form Doviak–Zrnić σ_beam; a −∞-floor SidelobeFloorBeam
  matches GaussianBeam; bulk-sum identity holds with sidelobes; a
  strong sidelobe floor plus horizontal wind produces spectral skirts.
* Range weighting: peak-sidelobe levels of the compression models,
  realised resolution, and :func:`apply_range_sidelobes` identity /
  leakage behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest

from rustmatrix import Scatterer, SpectralIntegrator, radar
from rustmatrix.psd import GammaPSD, PSDIntegrator
from rustmatrix.refractive import m_w_10C
from rustmatrix.spectra import GaussianTurbulence, _derive_observables
from rustmatrix.spectra.beam import (
    AiryBeam,
    GaussianBeam,
    ParabolicTaperBeam,
    Scene,
    SidelobeFloorBeam,
    SincSquaredBeam,
    TaylorBeam,
    sidelobe_theta_grid,
)
from rustmatrix.spectra.range_weighting import (
    CompressedPulse,
    RectangularPulse,
    TabulatedRangeWeighting,
    apply_range_sidelobes,
)
from rustmatrix.tmatrix_aux import (
    K_w_sqr,
    dsr_thurai_2007,
    geom_vert_back,
    wl_X,
)

HPBW = np.deg2rad(1.0)


# ---------- beam-pattern levels ----------

@pytest.mark.parametrize(
    "beam, expected_db, tol_db",
    [
        (AiryBeam(HPBW), -17.57, 0.3),
        (SincSquaredBeam(HPBW), -13.26, 0.3),
        (ParabolicTaperBeam(HPBW, p=1), -24.6, 0.4),
        (ParabolicTaperBeam(HPBW, p=2), -30.6, 0.5),
    ],
)
def test_first_sidelobe_levels(beam, expected_db, tol_db):
    assert beam.first_sidelobe_db() == pytest.approx(expected_db, abs=tol_db)


def test_taylor_design_level():
    for sll in (-25.0, -30.0):
        b = TaylorBeam(HPBW, sll_db=sll, nbar=5)
        assert b.first_sidelobe_db() == pytest.approx(sll, abs=1.5)


def test_taylor_rejects_inconsistent_nbar():
    with pytest.raises(ValueError):
        TaylorBeam(HPBW, sll_db=-40.0, nbar=2)


def test_gaussian_has_no_sidelobes():
    assert GaussianBeam(HPBW).first_sidelobe_db() == float("-inf")


def test_floor_beam_reports_floor():
    b = SidelobeFloorBeam(HPBW, floor_db=-35.0)
    assert b.first_sidelobe_db() == -35.0
    # Floor present in the gain, zero beyond extent.
    assert b.gain(np.array([5.0 * HPBW]))[0] == pytest.approx(10 ** -3.5)
    assert b.gain(np.array([b.extent * 1.01]))[0] == 0.0


@pytest.mark.parametrize(
    "beam",
    [
        GaussianBeam(HPBW),
        AiryBeam(HPBW),
        SincSquaredBeam(HPBW),
        ParabolicTaperBeam(HPBW, p=1),
        ParabolicTaperBeam(HPBW, p=2),
        TaylorBeam(HPBW, sll_db=-28.0, nbar=4),
        SidelobeFloorBeam(HPBW, floor_db=-40.0),
    ],
)
def test_hpbw_calibration(beam):
    g = beam.gain(np.array([HPBW / 2.0]))[0]
    assert g == pytest.approx(0.5, abs=1e-3)
    assert beam.gain(np.array([0.0]))[0] == pytest.approx(1.0)


def test_sample_weights_normalised_nonuniform():
    b = TaylorBeam(HPBW, sll_db=-28.0, nbar=4)
    grid = sidelobe_theta_grid(HPBW, 12.0 * HPBW)
    th, ph, w = b.sample(n_phi=16, theta_grid=grid)
    assert w.sum() == pytest.approx(1.0)
    assert th.max() == pytest.approx(12.0 * HPBW)
    assert np.all(np.diff(grid) > 0)


# ---------- SpectralIntegrator beam= ----------

@pytest.fixture(scope="module")
def rain():
    s = Scatterer(
        wavelength=wl_X,
        m=m_w_10C[wl_X],
        Kw_sqr=K_w_sqr[wl_X],
        ddelt=1e-4,
        ndgs=2,
    )
    integ = PSDIntegrator()
    integ.D_max = 6.0
    integ.num_points = 32
    integ.axis_ratio_func = lambda D: 1.0 / dsr_thurai_2007(D)
    integ.geometries = (geom_vert_back,)
    s.psd_integrator = integ
    s.psd_integrator.init_scatter_table(s)
    s.psd = GammaPSD(D0=1.5, Nw=8e3, mu=4, D_max=6.0)
    return s


def _moments(res):
    p = res.sZ_h
    m0 = np.trapezoid(p, res.v) if hasattr(np, "trapezoid") else np.trapz(p, res.v)
    mean = (np.trapezoid(res.v * p, res.v) if hasattr(np, "trapezoid")
            else np.trapz(res.v * p, res.v)) / m0
    var = (np.trapezoid((res.v - mean) ** 2 * p, res.v) if hasattr(np, "trapezoid")
           else np.trapz((res.v - mean) ** 2 * p, res.v)) / m0
    return m0, mean, np.sqrt(var)


def _run(rain, **kw):
    kw.setdefault("v_min", -5.0)
    kw.setdefault("v_max", 15.0)
    kw.setdefault("n_bins", 256)
    return SpectralIntegrator(
        rain,
        fall_speed=lambda D: 3.8 * np.ones_like(np.atleast_1d(D)),
        turbulence=GaussianTurbulence(0.4),
        **kw,
    ).run()


def test_gaussian_beam_matches_closed_form(rain):
    """beam=GaussianBeam reproduces the Doviak–Zrnić σ_beam broadening."""
    hpbw = np.deg2rad(3.0)
    u_h = 15.0
    ref = _run(rain, u_h=u_h, beamwidth=hpbw)
    pat = _run(rain, u_h=u_h, beam=GaussianBeam(hpbw),
               beam_sampling=dict(n_theta=64, n_phi=32))
    m0_r, mu_r, sd_r = _moments(ref)
    m0_p, mu_p, sd_p = _moments(pat)
    assert m0_p == pytest.approx(m0_r, rel=1e-3)
    assert mu_p == pytest.approx(mu_r, abs=0.02)
    # σ_beam adds ~0.55 m/s here; widths should agree to a few %.
    assert sd_p == pytest.approx(sd_r, rel=0.03)


def test_floor_beam_zero_floor_limit(rain):
    """A SidelobeFloorBeam with a negligible floor equals GaussianBeam."""
    hpbw = np.deg2rad(3.0)
    kw = dict(u_h=10.0, beam_sampling=dict(n_theta=64, n_phi=24))
    a = _run(rain, beam=GaussianBeam(hpbw), **kw)
    b = _run(rain, beam=SidelobeFloorBeam(hpbw, floor_db=-300.0,
                                          extent=3.0 * hpbw), **kw)
    np.testing.assert_allclose(b.sZ_h, a.sZ_h, rtol=1e-6, atol=1e-12)


def test_beam_bulk_sum_identity(rain):
    """∫ sZ_h dv must equal the bulk reflectivity even with sidelobes."""
    rain.set_geometry(geom_vert_back)
    Z_bulk = radar.refl(rain)
    hpbw = np.deg2rad(3.0)
    res = _run(
        rain,
        u_h=8.0,
        beam=SidelobeFloorBeam(hpbw, floor_db=-25.0, extent=np.deg2rad(30.0)),
        beam_sampling=dict(
            n_phi=24,
            theta_grid=sidelobe_theta_grid(hpbw, np.deg2rad(30.0)),
        ),
        v_min=-15.0,
        v_max=20.0,
        n_bins=384,
    )
    m0, _, _ = _moments(res)
    assert m0 == pytest.approx(Z_bulk, rel=5e-3)


def test_sidelobe_floor_adds_skirts(rain):
    """A strong floor + horizontal wind puts power far from the fall line."""
    hpbw = np.deg2rad(3.0)
    u_h = 15.0
    extent = np.deg2rad(30.0)
    kw = dict(u_h=u_h, v_min=-15.0, v_max=20.0, n_bins=384)
    clean = _run(rain, beam=GaussianBeam(hpbw), **kw)
    dirty = _run(
        rain,
        beam=SidelobeFloorBeam(hpbw, floor_db=-20.0, extent=extent),
        beam_sampling=dict(
            n_phi=24, theta_grid=sidelobe_theta_grid(hpbw, extent)
        ),
        **kw,
    )
    # Window well away from the mainlobe spectrum (fall line ≈ 3.8 m/s,
    # mainlobe broadening ≪ 2 m/s) but inside u_h·sin(extent) ≈ 7.5 m/s.
    skirt = (dirty.v < -2.0) & (dirty.v > -7.0)
    assert dirty.sZ_h[skirt].sum() > 10.0 * clean.sZ_h[skirt].sum()
    # ...while the total power is unchanged.
    assert _moments(dirty)[0] == pytest.approx(_moments(clean)[0], rel=5e-3)


def test_beam_and_beamwidth_mutually_exclusive(rain):
    with pytest.raises(ValueError):
        _run(rain, beamwidth=0.01, beam=GaussianBeam(0.01))


def test_scene_homogeneous():
    sc = Scene.homogeneous(Z_dBZ=30.0, w=1.0, u_h=5.0)
    x = np.linspace(-100, 100, 7)
    Z, w, u, phiw = sc.evaluate(x, x, x)
    assert np.all(Z == 30.0) and np.all(w == 1.0) and np.all(u == 5.0)
    assert np.all(phiw == 0.0)


# ---------- range weighting ----------

def test_rectangular_pulse_no_sidelobes():
    rw = RectangularPulse(150.0)
    assert rw.peak_sidelobe_db() == float("-inf")
    assert rw.power_weight(np.array([0.0]))[0] == 1.0
    assert rw.power_weight(np.array([150.1]))[0] == 0.0


@pytest.mark.parametrize(
    "window, expected_db, tol_db",
    [
        (None, -13.26, 0.3),
        ("hann", -31.5, 0.6),
        ("hamming", -42.7, 0.8),
    ],
)
def test_compressed_pulse_sidelobe_levels(window, expected_db, tol_db):
    rw = CompressedPulse(30.0, window=window)
    assert rw.peak_sidelobe_db() == pytest.approx(expected_db, abs=tol_db)


def test_compressed_pulse_blackman_low():
    assert CompressedPulse(30.0, window="blackman").peak_sidelobe_db() < -55.0


@pytest.mark.parametrize("window", [None, "hann", "hamming", "blackman"])
def test_compressed_pulse_resolution(window):
    res_m = 30.0
    rw = CompressedPulse(res_m, window=window)
    dr = np.linspace(0, 3 * res_m, 20001)
    w = rw.power_weight(dr)
    half_width = dr[w >= 0.5].max()
    assert 2.0 * half_width == pytest.approx(res_m, rel=1e-2)


def _synthetic_result(scale, n_bins=64):
    v = np.linspace(-5, 5, n_bins)
    S = np.zeros((2, 2, n_bins), dtype=complex)
    Z = np.zeros((4, 4, n_bins), dtype=float)
    bump = scale * np.exp(-0.5 * ((v - 1.0) / 0.8) ** 2)
    Z[0, 0] = bump
    Z[1, 1] = 0.5 * bump
    Z[2, 2] = 0.4 * bump
    Z[3, 3] = 0.4 * bump
    S[0, 0] = bump * (1 + 1j)
    return _derive_observables(v, S, Z, None, 33.3, 0.93)


def test_apply_range_sidelobes_identity():
    """A weighting that truncates inside the gate spacing changes nothing."""
    profile = [_synthetic_result(s) for s in (1.0, 5.0, 2.0)]
    ranges = [0.0, 1000.0, 2000.0]
    out = apply_range_sidelobes(profile, ranges, RectangularPulse(150.0))
    for a, b in zip(out, profile):
        np.testing.assert_allclose(a.sZ_h, b.sZ_h, rtol=1e-9, atol=1e-30)


def test_apply_range_sidelobes_uniform_invariant():
    profile = [_synthetic_result(3.0) for _ in range(5)]
    ranges = np.arange(5) * 100.0
    out = apply_range_sidelobes(profile, ranges, CompressedPulse(150.0))
    for a in out:
        np.testing.assert_allclose(a.sZ_h, profile[0].sZ_h, rtol=1e-9)


def test_apply_range_sidelobes_leakage():
    """A strong gate contaminates a weak neighbour at the expected level."""
    weak, strong = 1e-6, 1.0
    profile = [_synthetic_result(weak), _synthetic_result(strong)]
    ranges = np.array([0.0, 300.0])
    rw = TabulatedRangeWeighting(
        dr=np.array([0.0, 150.0, 300.0, 450.0]),
        power_weight=np.array([1.0, 0.3, 1e-3, 0.0]),
    )
    out = apply_range_sidelobes(profile, ranges, rw)
    # Gate 0 output ≈ (W(0)·weak + W(300)·strong) / (W(0)+W(300)).
    expected_ratio = (weak + 1e-3 * strong) / (1.0 + 1e-3)
    got = out[0].sZ_h.max() / profile[1].sZ_h.max()
    assert got == pytest.approx(expected_ratio / strong, rel=1e-6)

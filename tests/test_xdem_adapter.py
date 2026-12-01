"""Tests for the xdem adapter (``gdc.adapters.xdem``).

Unit tests need only NumPy/SciPy: they drive ``compass_minimizer`` with a
synthetic residual function in xdem's convention (parameter vector in,
residual vector out) and check it recovers a known shift.

The end-to-end test needs xdem installed and is skipped otherwise; it runs
GDC's compass search inside xdem's own ``LZD`` on synthetic DEMs.
"""

import importlib.util
import subprocess
import sys

import numpy as np
import pytest

from gdc.adapters.xdem import compass_minimizer
from gdc.core.stats import compute_nmad

XDEM_INSTALLED = importlib.util.find_spec("xdem") is not None


def _make_residual_func(truth, n=2000, seed=0):
    """Residuals whose NMAD is minimised at ``truth``.

    dh(p) = noise + slopes @ (p - truth), with random per-point slopes
    (the local terrain gradient effect) and Gaussian noise. At p == truth
    the residuals are pure noise, so any robust loss is minimised there.
    """
    rng = np.random.default_rng(seed)
    truth = np.asarray(truth, dtype=np.float64)
    slopes = rng.normal(0, 1.0, size=(n, truth.size))
    noise = rng.normal(0, 0.05, size=n)

    def fit_func(p):
        p = np.asarray(p, dtype=np.float64).ravel()
        return noise + slopes @ (p - truth)

    return fit_func


def test_recovers_known_shift_3d_nmad():
    truth = np.array([1.2, -0.7, 0.16])
    result = compass_minimizer(_make_residual_func(truth), x0=np.zeros(3))
    assert np.allclose(result.x, truth, atol=0.1)
    assert np.isfinite(result.fun)
    assert result.fun < 0.1  # NMAD of the pure-noise residuals


def test_recovers_known_shift_linear_loss():
    truth = np.array([1.2, -0.7, 0.16])
    result = compass_minimizer(
        _make_residual_func(truth), x0=np.zeros(3), loss="linear"
    )
    assert np.allclose(result.x, truth, atol=0.1)


def test_recovers_known_shift_callable_loss():
    truth = np.array([1.2, -0.7, 0.16])
    result = compass_minimizer(
        _make_residual_func(truth), x0=np.zeros(3), loss=compute_nmad
    )
    assert np.allclose(result.x, truth, atol=0.1)


def test_recovers_known_shift_2d():
    # Horizontal-only fit (vertical handled separately by the caller,
    # as in the former xdem DhMinimize).
    truth = np.array([1.2, -0.7])
    result = compass_minimizer(_make_residual_func(truth), x0=np.zeros(2))
    assert np.allclose(result.x, truth, atol=0.1)


def test_scalar_fit_func_passed_through():
    # DhMinimize convention: fit_func already returns a scalar loss
    # (loss applied inside by the caller), so the adapter must not apply
    # a loss a second time — it would collapse a single value to NMAD 0.
    truth = np.array([1.2, -0.7])

    def fit_func(p):
        p = np.asarray(p, dtype=np.float64).ravel()
        return np.array([float(np.sum((p - truth) ** 2))])

    result = compass_minimizer(fit_func, x0=np.zeros(2))
    assert np.allclose(result.x, truth, atol=0.1)


def test_result_carries_evaluation_count():
    truth = np.array([1.2, -0.7, 0.16])
    result = compass_minimizer(_make_residual_func(truth), x0=np.zeros(3))
    assert result.nfev > 0
    assert result.nfev < 1000  # compass terminates in tens of evaluations
    assert result.optimizer_name == "compass_search"


def test_invalid_loss_string_raises():
    with pytest.raises(ValueError, match="Unsupported loss"):
        compass_minimizer(
            _make_residual_func([1.2, -0.7, 0.16]),
            x0=np.zeros(3),
            loss="huber",
        )


def test_invalid_loss_type_raises():
    with pytest.raises(TypeError, match="Unsupported loss"):
        compass_minimizer(
            _make_residual_func([1.2, -0.7, 0.16]),
            x0=np.zeros(3),
            loss=123,
        )


def test_six_parameters_raise():
    # Rotation (radians) and translation (metres) need different step
    # sizes; compass search uses a single delta, so refuse explicitly.
    with pytest.raises(ValueError, match="translation-only"):
        compass_minimizer(
            _make_residual_func([0.0] * 6), x0=np.zeros(6)
        )


def test_adapter_import_does_not_import_xdem():
    # The adapter only depends on the minimizer calling convention, never
    # on xdem itself. Verify in a fresh interpreter.
    code = (
        "import sys; import gdc.adapters.xdem; "
        "assert 'xdem' not in sys.modules, 'adapter imported xdem'; "
        "print('ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def _synthetic_dem_pair():
    """A pair of synthetic DEMs with a known displacement.

    The surface is an analytic function of geographic coordinates,
    evaluated at cell centres with plain NumPy — no sampler involved, so
    no pixel-convention (Area vs Point) offset leaks into the truth.
    tba holds the reference surface displaced by (+12, -7) m in space plus
    a +0.16 m bias; in xdem's convention (the fitted transform maps tba
    onto ref) the true shifts are (+12, -7, -0.16).
    """
    import geoutils as gu

    rng = np.random.default_rng(7)
    nx = ny = 200
    x_centers = 500000.0 + (np.arange(nx) + 0.5) * 10.0
    y_centers = 6800000.0 - (np.arange(ny) + 0.5) * 10.0
    xc, yc = np.meshgrid(x_centers, y_centers)

    def surf(X, Y):
        u = (X - 500000.0) / 2000.0 * 4 * np.pi
        v = (6800000.0 - Y) / 2000.0 * 4 * np.pi
        return 100 * np.sin(u / 2) + 50 * np.cos(v / 3) + 20 * np.sin((u + v) / 5)

    ref_grid = surf(xc, yc)
    tba_grid = surf(xc + 12.0, yc - 7.0) + 0.16 + rng.normal(0, 0.05, size=ref_grid.shape)
    rio_transform = (10.0, 0.0, 500000.0, 0.0, -10.0, 6800000.0)
    ref = gu.Raster.from_array(
        ref_grid, transform=rio_transform, crs="EPSG:32633", nodata=None
    )
    tba = gu.Raster.from_array(
        tba_grid, transform=rio_transform, crs="EPSG:32633", nodata=None
    )
    return ref, tba


@pytest.mark.skipif(not XDEM_INSTALLED, reason="xdem not installed")
def test_lzd_with_compass_nmad_recovers_horizontal_shift():
    """LZD + compass + NMAD recovers the horizontal shift.

    The vertical shift is NOT recovered with NMAD, and that is expected:
    NMAD is invariant to a constant offset, so the linearised residuals'
    NMAD does not depend on t3 at all — compass leaves it at its initial
    value 0. Use loss="linear" (next test) or DhMinimize (median dz) when
    the vertical shift is needed.
    """
    from xdem import coreg

    ref, tba = _synthetic_dem_pair()
    method = coreg.LZD(
        only_translation=True,
        fit_minimizer=compass_minimizer,
        fit_loss_func="nmad",
    )
    method.fit(ref, tba)
    affine = method.meta["outputs"]["affine"]
    assert abs(float(affine["shift_x"]) - 12.0) < 1.0
    assert abs(float(affine["shift_y"]) + 7.0) < 1.0
    assert abs(float(affine["shift_z"])) < 0.05  # undetermined by NMAD, stays at 0


@pytest.mark.skipif(not XDEM_INSTALLED, reason="xdem not installed")
def test_lzd_with_compass_linear_recovers_full_shift():
    from xdem import coreg

    ref, tba = _synthetic_dem_pair()
    method = coreg.LZD(
        only_translation=True,
        fit_minimizer=compass_minimizer,
        fit_loss_func="linear",
    )
    method.fit(ref, tba)
    affine = method.meta["outputs"]["affine"]
    assert abs(float(affine["shift_x"]) - 12.0) < 1.0
    assert abs(float(affine["shift_y"]) + 7.0) < 1.0
    assert abs(float(affine["shift_z"]) + 0.16) < 0.1


@pytest.mark.skipif(not XDEM_INSTALLED, reason="xdem not installed")
def test_dhminimize_with_compass_recovers_shift():
    """DhMinimize + compass recovers the full shift (dz via median)."""
    from xdem import coreg

    ref, tba = _synthetic_dem_pair()
    method = coreg.DhMinimize(fit_minimizer=compass_minimizer)
    method.fit(ref, tba)
    affine = method.meta["outputs"]["affine"]
    assert abs(float(affine["shift_x"]) - 12.0) < 1.0
    assert abs(float(affine["shift_y"]) + 7.0) < 1.0
    assert abs(float(affine["shift_z"]) + 0.16) < 0.1

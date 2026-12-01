"""Adapter for using GDC inside xdem (GlacioHack/xdem).

xdem owns the coregistration loop; this module exposes GDC's compass search
as a minimizer that plugs into xdem's public ``fit_minimizer`` hook — the same
scipy-style minimizer protocol (``minimizer(fun, x0, loss=..., **kwargs)``,
returning an object with an ``.x`` attribute) that xdem's ``LZD`` accepts.
No xdem import is needed in this module: the adapter only depends on the
calling convention, so ``import gdc`` stays light and xdem remains an
optional extra (``pip install .[xdem]``).

Usage — inside xdem, next to its built-in methods (works with released
xdem 0.2.3 as well as main)::

    from xdem import coreg
    from gdc.adapters.xdem import compass_minimizer

    method = coreg.LZD(
        only_translation=True,
        fit_minimizer=compass_minimizer,
        fit_loss_func="nmad",
    )
    method.fit(ref_dem, tba_dem)  # then method.apply_matrix(...) as usual

The same minimizer also plugs into ``DhMinimize`` (the class this method
was first contributed to xdem as), whose fitting function already returns a
scalar loss — the adapter detects that convention and passes the value
through unchanged::

    method = coreg.DhMinimize(fit_minimizer=compass_minimizer)

Note on the vertical shift with LZD: NMAD is invariant to a constant
offset, so with ``fit_loss_func="nmad"`` the loss cannot see the vertical
translation at all — compass leaves ``shift_z`` at its initial value 0.
If the vertical shift matters, use ``fit_loss_func="linear"`` (RMSE, which
does see it) or ``DhMinimize``, which estimates dz as the median residual
after the horizontal fit. This is the same reason GDC's own core computes
dz as a median rather than optimising it.

Honest boundary: what travels into xdem is the compass optimiser plus the
loss (NMAD by default). GDC's QC tiers, stochastic error control, mini-batch
objectives and footprint statistics do not travel — inside xdem, LZD owns
iteration, subsampling and the vertical shift. In other words: GDC in xdem
is "compass optimiser + NMAD loss inside LZD's iteration", not full GDC.

Two things to know about the seam:

- xdem's LZD hands the minimizer a *residual vector* (dh array), while
  compass search minimises a *scalar* objective. This adapter composes the
  two: scalar = loss(residuals). (DhMinimize instead hands over a scalar
  already — see above.)
- On xdem's main branch, the nonlinear LZD residual function zero-fills
  invalid samples (``np.where(valid, dh, 0.0)``) so that finite-difference
  Jacobians keep their shape. A 0.0 there means "invalid here", not
  "perfect fit". The adapter cannot tell the two apart from the residual
  vector alone; NMAD is robust to a modest fraction of such zeros, and the
  effect is negligible while candidate shifts keep points inside the grid.
  Released xdem (0.2.3, linearised LZD) pre-filters to valid samples, so
  this does not apply there. If a large share of points sits on the grid
  edge, verify the result against GDC's native ``coreg_points_to_dem``,
  which filters invalid samples instead of zero-filling them.
"""

from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from gdc.core.optimizers import OptimizerResult, minimize_compass
from gdc.core.stats import compute_nmad, compute_rmse

__all__ = ["compass_minimizer"]


def _resolve_loss(loss: Any) -> Callable[[np.ndarray], float]:
    """Map an xdem-style loss specification to a scalar loss on residuals.

    - ``None``: NMAD (the GDC default).
    - callable: used as-is; must take a residual array and return a finite float.
    - ``"nmad"``: GDC's NMAD (``compute_nmad``).
    - ``"linear"``: RMSE — the same minimiser as least squares, in the
      residual's own units. This is what LZD passes when its
      ``fit_loss_func`` is left at the default ``"linear"``.
    """
    if loss is None:
        return compute_nmad
    if callable(loss):
        return loss
    if isinstance(loss, str):
        name = loss.strip().lower()
        if name == "nmad":
            return compute_nmad
        if name == "linear":
            return compute_rmse
        raise ValueError(
            f"Unsupported loss {loss!r}. Supported: a callable "
            "loss(residuals) -> float, 'nmad', 'linear', or None "
            "(defaults to NMAD)."
        )
    raise TypeError(
        f"Unsupported loss of type {type(loss).__name__}. Expected a callable, "
        "'nmad', 'linear', or None."
    )


def compass_minimizer(
    fit_func: Callable[[np.ndarray], np.ndarray],
    x0: Sequence[float],
    loss: Any = None,
    **kwargs: Any,
) -> OptimizerResult:
    """GDC compass search as a scipy-style minimizer for xdem's LZD.

    Parameters
    ----------
    fit_func : callable
        Residual function in xdem's convention: ``fit_func(x)`` returns the
        elevation-difference vector (dh) for candidate parameters ``x``
        (LZD), or a scalar loss already (DhMinimize — detected automatically
        and passed through unchanged).
    x0 : sequence of float
        Initial parameters. Only translation fits are supported: 2 parameters
        (horizontal only, the vertical shift being estimated separately by
        the caller, as in the former ``DhMinimize``) or 3 parameters
        (dx, dy, dz). A 6-parameter fit (translation + rotation) is
        rejected: rotations are in radians while translations are in metres,
        and compass search uses a single step size that cannot serve both.
    loss : callable, str, or None, default None
        How the residual vector is reduced to a scalar objective (see
        :func:`_resolve_loss`). ``None`` means NMAD.
    **kwargs : Any
        Extra options forwarded to :func:`gdc.core.optimizers.minimize_compass`
        (``deltainit``, ``deltatol``, ``feps``, ``errorcontrol``, ``disp``, ...).
        ``deltainit`` defaults to 1.0, in the same units as ``x0`` — metres
        for the translations LZD fits.

    Returns
    -------
    OptimizerResult
        GDC's result object. xdem only reads its ``.x`` attribute; ``.fun``
        (final loss) and ``.nfev`` (evaluation count) are carried along for
        inspection.
    """
    x0_arr = np.asarray(x0, dtype=np.float64).ravel()
    n_dim = int(x0_arr.size)
    if n_dim not in (2, 3):
        raise ValueError(
            f"compass_minimizer supports translation-only fits with 2 or 3 "
            f"parameters, got {n_dim}. A 6-parameter fit (translation + "
            "rotation) mixes units — metres for translations, radians for "
            "rotations — and compass search uses a single step size that "
            "cannot serve both. Use LZD's linearized path for rotations, or "
            "fit translations only."
        )

    loss_fn = _resolve_loss(loss)

    def scalar_objective(x: np.ndarray) -> float:
        residuals = np.asarray(fit_func(x), dtype=np.float64).ravel()
        if residuals.size == 0:
            return 1e12
        if residuals.size == 1:
            # DhMinimize convention: the fitting function already returns a
            # scalar loss (loss applied inside), so pass it through.
            value = float(residuals[0])
            return value if np.isfinite(value) else 1e12
        try:
            value = float(loss_fn(residuals))
        except Exception:
            return 1e12
        return value if np.isfinite(value) else 1e12

    return minimize_compass(func=scalar_objective, x0=x0_arr, **kwargs)

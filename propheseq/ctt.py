"""Pure classical-test-theory (CTT) math for detection-ceiling analysis.

No pandas, no I/O -- every function maps floats/arrays to floats/arrays so the
decision-driving math can be unit-tested against closed-form identities.

Notation (see docs/propheseq_framework.tex):
  r        reliability = Var(true) / Var(observed); estimable by split-half correlation
  m        coverage-scaling multiplier (measurement length in units of single reads)
  r1       single-read reliability (m = 1); the quantity we fit and extrapolate from
  sqrt(r)  the attenuation ceiling: max correlation any model can reach with the truth
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

_EPS = 1e-9


def _as_scalar(a):
    """Return a Python float for 0-d results, else the array unchanged."""
    a = np.asarray(a, dtype=float)
    return float(a) if a.ndim == 0 else a


def spearman_brown(r, m):
    """Reliability after scaling measurement length by ``m`` (Spearman-Brown prophecy).

        r_m = m * r / (1 + (m - 1) * r)

    ``m = 1`` returns ``r``; ``m = 2`` upgrades a half-split to full coverage. ``r`` is clipped
    to [0, 1] (r <= 0 => no recoverable signal). Accepts scalars or arrays for either argument.
    """
    r = np.clip(np.asarray(r, dtype=float), 0.0, 1.0)
    m = np.asarray(m, dtype=float)
    return _as_scalar(m * r / (1.0 + (m - 1.0) * r))


def spearman_brown_inverse(r_m, m):
    """Invert Spearman-Brown: single-unit reliability ``r1`` given reliability ``r_m`` at scale ``m``.

        r1 = r_m / (m - (m - 1) * r_m)

    The exact inverse of :func:`spearman_brown`. Returns NaN where the denominator is non-positive.
    """
    r_m = np.clip(np.asarray(r_m, dtype=float), 0.0, 1.0)
    m = np.asarray(m, dtype=float)
    denom = m - (m - 1.0) * r_m
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(denom > 0, r_m / denom, np.nan)
    return _as_scalar(r1)


def attenuation_ceiling(r):
    """``sqrt(clip(r, 0, 1))`` -- the hard ceiling on the correlation between a measurement of
    reliability ``r`` and the (noiseless) truth."""
    return _as_scalar(np.sqrt(np.clip(np.asarray(r, dtype=float), 0.0, 1.0)))


def predict_ceiling(r1, coverage):
    """Attenuation ceiling at a given ``coverage`` (reads/site), from single-read reliability ``r1``.

    Convenience wrapper: ``attenuation_ceiling(spearman_brown(r1, coverage))``.
    """
    return attenuation_ceiling(spearman_brown(r1, coverage))


def coverage_for_target(r1, target_ceiling):
    """Reads/site ``m`` needed for the attenuation ceiling to reach ``target_ceiling``.

    Solves ``sqrt(spearman_brown(r1, m)) = target_ceiling``:

        m = rt * (1 - r1) / (r1 * (1 - rt)),   rt = target_ceiling ** 2

    Returns ``inf`` if unreachable (``r1 <= 0`` or ``target_ceiling >= 1``). May return ``m < 1``,
    meaning a single read already exceeds the target.
    """
    r1 = float(r1)
    rt = float(target_ceiling) ** 2
    if r1 <= 0.0 or rt >= 1.0:
        return float("inf")
    return rt * (1.0 - r1) / (r1 * (1.0 - rt))


@dataclass
class Fit:
    """Result of fitting single-read reliability ``r1`` across a coverage sweep.

    Attributes
    ----------
    r1 : fitted single-read reliability (from the zero-intercept slope).
    slope : zero-intercept slope ``b = 1/r1 - 1`` of ``(1/r - 1)`` vs ``1/coverage``.
    residual_rmse : RMSE of the zero-intercept fit on the linearized scale.
    intercept_free, slope_free : coefficients of the UNconstrained (with-intercept) fit; a
        near-zero ``intercept_free`` supports within-site read exchangeability.
    n_points : number of coverage points used.
    """

    r1: float
    slope: float
    residual_rmse: float
    intercept_free: float
    slope_free: float
    n_points: int

    def is_exchangeable(self, atol: float = 0.05) -> bool:
        """Heuristic exchangeability check for the Spearman-Brown model.

        SB linearizes to a line **through the origin**; a materially non-zero free-fit intercept
        means the points do not pass through the origin, so the model is mis-specified and
        extrapolation should not be trusted. Compares ``|intercept_free|`` against ``atol``.
        Requires >= 2 coverage points (returns ``False`` otherwise -- cannot assess).
        """
        return bool(np.isfinite(self.intercept_free) and abs(self.intercept_free) <= atol)


def fit_single_read_reliability(coverage, reliability, weights=None) -> Fit:
    """Fit single-read reliability ``r1`` from a coverage sweep via the Spearman-Brown linearization.

    Spearman-Brown rearranges exactly to a straight line **through the origin**::

        y = (1/r1 - 1) * x        with   y = 1/r - 1,   x = 1/coverage

    so ``r1`` is recovered from the zero-intercept slope using *all* coverage points at once. A
    separate unconstrained fit yields ``intercept_free`` as an exchangeability diagnostic (should be
    ~0 if within-site reads behave like interchangeable CTT items).

    Parameters
    ----------
    coverage : array-like of reads/site at which each reliability was measured.
    reliability : array-like of measured reliabilities ``r`` (same shape as ``coverage``).
    weights : optional array-like (e.g. site counts) weighting each point.
    """
    coverage = np.asarray(coverage, dtype=float)
    reliability = np.asarray(reliability, dtype=float)
    if coverage.shape != reliability.shape:
        raise ValueError("coverage and reliability must have the same shape")
    n = coverage.size
    if n == 0:
        raise ValueError("need at least one (coverage, reliability) point")

    x = 1.0 / coverage
    r = np.clip(reliability, _EPS, 1.0 - _EPS)
    y = 1.0 / r - 1.0
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != x.shape:
        raise ValueError("weights must match coverage shape")

    # zero-intercept weighted slope: y ~= b * x  ->  b = 1/r1 - 1  ->  r1 = 1/(1 + b)
    b0 = float(np.sum(w * x * y) / np.sum(w * x * x))
    r1 = float(np.clip(1.0 / (1.0 + b0), _EPS, 1.0))
    resid = y - b0 * x
    residual_rmse = float(np.sqrt(np.sum(w * resid * resid) / np.sum(w)))

    # unconstrained (with-intercept) fit: intercept ~ 0 supports exchangeability
    if n >= 2:
        design = np.column_stack([np.ones(n), x])
        sqw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(design * sqw[:, None], y * sqw, rcond=None)
        intercept_free, slope_free = float(coef[0]), float(coef[1])
    else:
        intercept_free = slope_free = float("nan")

    fit = Fit(r1=r1, slope=b0, residual_rmse=residual_rmse,
              intercept_free=intercept_free, slope_free=slope_free, n_points=n)
    logger.info(
        "fit r1=%.4f from %d point(s) | zero-int slope=%.4f rmse=%.3g | free-intercept=%.3g exchangeable=%s",
        r1, n, b0, residual_rmse, intercept_free, fit.is_exchangeable(),
    )
    return fit

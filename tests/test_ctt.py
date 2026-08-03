"""Closed-form identity tests for the pure CTT math in propheseq.ctt."""
import numpy as np
import pytest

from propheseq import ctt


def test_spearman_brown_identity_at_m1():
    for r in [0.0, 0.1, 0.5, 0.9, 1.0]:
        assert ctt.spearman_brown(r, 1) == pytest.approx(r, abs=1e-12)


def test_spearman_brown_monotonic_increasing_in_m():
    r = 0.3
    vals = [ctt.spearman_brown(r, m) for m in [1, 2, 5, 10, 50]]
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    assert vals[-1] < 1.0


def test_spearman_brown_clips_nonpositive_reliability():
    assert ctt.spearman_brown(-0.2, 5) == 0.0


def test_spearman_brown_inverse_is_exact_inverse():
    for r1 in [0.05, 0.2, 0.5, 0.8]:
        for m in [2, 3, 10, 25]:
            r_m = ctt.spearman_brown(r1, m)
            assert ctt.spearman_brown_inverse(r_m, m) == pytest.approx(r1, rel=1e-9)


def test_attenuation_ceiling_matches_sqrt_and_clips():
    for r in [0.0, 0.25, 0.81, 1.0]:
        assert ctt.attenuation_ceiling(r) == pytest.approx(np.sqrt(r))
    assert ctt.attenuation_ceiling(-0.2) == 0.0
    assert ctt.attenuation_ceiling(1.5) == pytest.approx(1.0)


def test_coverage_for_target_inverts_predict_ceiling():
    r1 = 0.15
    for target in [0.5, 0.7, 0.9]:
        m = ctt.coverage_for_target(r1, target)
        assert np.isfinite(m)
        assert ctt.predict_ceiling(r1, m) == pytest.approx(target, rel=1e-9)


def test_coverage_for_target_unreachable_returns_inf():
    assert ctt.coverage_for_target(0.0, 0.5) == np.inf
    assert ctt.coverage_for_target(0.3, 1.0) == np.inf


def test_coverage_for_target_already_met_returns_below_one():
    # single-read ceiling is sqrt(0.5) ~= 0.707; a 0.6 target needs < 1 read
    assert ctt.coverage_for_target(0.5, 0.6) < 1.0


def test_fit_recovers_planted_r1_on_exact_sb_curve():
    r1_true = 0.12
    coverage = np.array([1, 2, 5, 10, 20, 50], dtype=float)
    reliability = ctt.spearman_brown(r1_true, coverage)  # exact Spearman-Brown curve
    fit = ctt.fit_single_read_reliability(coverage, reliability)
    assert fit.r1 == pytest.approx(r1_true, rel=1e-6)
    assert fit.intercept_free == pytest.approx(0.0, abs=1e-8)
    assert fit.residual_rmse < 1e-8
    assert fit.is_exchangeable()


def test_fit_flags_nonexchangeable_when_offset_from_origin():
    r1_true = 0.2
    coverage = np.array([2, 5, 10, 20, 50], dtype=float)
    # shift the linearized points off the origin -> violates the through-origin SB model
    y = 1.0 / ctt.spearman_brown(r1_true, coverage) - 1.0 + 0.5
    reliability = 1.0 / (1.0 + y)
    fit = ctt.fit_single_read_reliability(coverage, reliability)
    assert abs(fit.intercept_free) > 0.1
    assert not fit.is_exchangeable()


def test_spearman_brown_is_vectorized_over_m():
    out = ctt.spearman_brown(0.3, np.array([1, 2, 4]))
    assert isinstance(out, np.ndarray) and out.shape == (3,)
    assert out[0] == pytest.approx(0.3)


def test_spearman_brown_sb_curve_matches_at_2x_from_half():
    # the property the synthetic reliability tests will lean on: SB(r_half, 2) == r at 2x
    r1 = 0.1
    for k in [1, 3, 10]:
        r_half = ctt.spearman_brown(r1, k)      # reliability at k reads
        r_full = ctt.spearman_brown(r_half, 2)  # SB upgrade to 2k
        assert r_full == pytest.approx(ctt.spearman_brown(r1, 2 * k), rel=1e-12)

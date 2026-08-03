"""PropheSeq: model-free detection-ceiling analysis for sequencing.

Split-half reliability -> sqrt(r) attenuation ceiling -> Spearman-Brown coverage
extrapolation. Standard classical test theory applied to per-read sequencing data.

Public API is re-exported here; see the submodules for detail:
  ctt         pure classical-test-theory math (no I/O)
  reliability data -> split-half reliability (added incrementally)
  ceiling     calculate_ceiling / CeilingResult (added incrementally)
  prevalence  noisy-call prevalence correction (added incrementally)
  latent_class Hui-Walter two-assay estimation (added incrementally)
  plotting    ceiling-vs-coverage figure (added incrementally)
"""
from __future__ import annotations

__version__ = "0.1.0"

from .ctt import (
    Fit,
    attenuation_ceiling,
    coverage_for_target,
    fit_single_read_reliability,
    predict_ceiling,
    spearman_brown,
    spearman_brown_inverse,
)

__all__ = [
    "__version__",
    # ctt
    "spearman_brown",
    "spearman_brown_inverse",
    "attenuation_ceiling",
    "predict_ceiling",
    "coverage_for_target",
    "fit_single_read_reliability",
    "Fit",
]

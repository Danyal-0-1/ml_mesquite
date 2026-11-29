"""Figures of the learned models' results (docs/step_3/results/figures/): training curves, comparisons with the
baselines, per pod, per joint type and per stratum, error distributions, calibration and selective risk.

Every function takes tables or arrays that :mod:`mesqsim.learn.evaluation` or the training history produced, writes
one PNG and returns its path. ``scripts/make_results_models.py`` calls them all. The style is the repository's
(:mod:`mesqsim.plotstyle`).
"""

from .calibration import kappa_vs_error, reliability_diagram, selective_risk
from .results import contrasts_forest, error_cdf, joint_types, per_pod, strata_panels
from .training import training_curves, validation_comparison

__all__ = ["training_curves", "validation_comparison", "error_cdf", "per_pod", "joint_types", "strata_panels",
           "contrasts_forest", "reliability_diagram", "selective_risk", "kappa_vs_error"]

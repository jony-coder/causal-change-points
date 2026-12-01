"""causal-change-points: learning causal representations from interventions
in multivariate time series, with change points treated as interventions."""

from .data import SCMConfig, generate
from .metrics import mcc, r2_linear, intervention_target_accuracy

__all__ = ["SCMConfig", "generate", "mcc", "r2_linear", "intervention_target_accuracy"]
__version__ = "0.1.0"

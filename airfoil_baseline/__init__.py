"""Reusable performance-conditioned airfoil Flow Matching baseline."""

from importlib import import_module

from .primitives import geometry, thickness_matrix

__all__ = ["COEFF", "ConditionalFlow", "Surrogate", "run_trajectory",
           "geometry", "thickness_matrix"]


def __getattr__(name):
    if name in {"COEFF", "ConditionalFlow", "Surrogate", "run_trajectory"}:
        return getattr(import_module(".train", __name__), name)
    raise AttributeError(name)

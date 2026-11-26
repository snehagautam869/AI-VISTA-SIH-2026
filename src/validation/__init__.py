"""
AI-VISTA: Validation Package
Exposes geometric validation tools for verifying world-to-sensor projections.
"""

from src.validation.geometric_validation import GeometricValidator, run_geometric_validation

__all__ = ["GeometricValidator", "run_geometric_validation"]

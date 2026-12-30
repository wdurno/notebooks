"""Crosswind numerics, with no game, training, artifact or renderer dependency."""

from .diffusion import SDEPaths, brownian_increments, coarsen_brownian, simulate_sde
from .endpoint import (
    EndpointChart,
    PredictionJacobian,
    PredictionSVD,
    build_endpoint_chart,
    categorical_feature,
    prediction_svd,
    projection_diagnostics,
)
from .exact import FixedBankGeometry, LiftTable
from .tracking import (
    ArchiveStep,
    FitResult,
    TeacherBatch,
    TrackingResult,
    fit_teacher_batch,
    lagged_fisher,
    sample_teacher_batch,
    spiral,
    track_teacher,
)

__all__ = [
    "ArchiveStep", "EndpointChart", "FitResult", "FixedBankGeometry", "LiftTable",
    "PredictionJacobian", "PredictionSVD", "SDEPaths", "TeacherBatch", "TrackingResult",
    "brownian_increments", "build_endpoint_chart", "categorical_feature",
    "coarsen_brownian", "fit_teacher_batch", "lagged_fisher", "prediction_svd",
    "projection_diagnostics", "sample_teacher_batch", "simulate_sde", "spiral",
    "track_teacher",
]

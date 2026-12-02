"""Differentiable losses with explicit reduction and masking semantics."""

from lambdatrain.losses.base import (
    Loss,
    Reduction,
    ReductionStats,
    observed_values,
    reduce_observations,
)
from lambdatrain.losses.classification import (
    BinaryCrossEntropyWithLogitsLoss,
    BinaryFocalLoss,
    CrossEntropyLoss,
    MulticlassFocalLoss,
)
from lambdatrain.losses.regression import (
    HuberLoss,
    MeanAbsoluteErrorLoss,
    MeanSquaredErrorLoss,
    SmoothL1Loss,
)
from lambdatrain.losses.representation import (
    ContrastiveLoss,
    InfoNCELoss,
    TripletMarginLoss,
    VariationalAutoEncoderLoss,
)
from lambdatrain.losses.segmentation import DiceLoss, TverskyLoss

__all__ = [
    "BinaryCrossEntropyWithLogitsLoss",
    "BinaryFocalLoss",
    "ContrastiveLoss",
    "CrossEntropyLoss",
    "DiceLoss",
    "HuberLoss",
    "InfoNCELoss",
    "Loss",
    "MeanAbsoluteErrorLoss",
    "MeanSquaredErrorLoss",
    "MulticlassFocalLoss",
    "Reduction",
    "ReductionStats",
    "SmoothL1Loss",
    "TripletMarginLoss",
    "TverskyLoss",
    "VariationalAutoEncoderLoss",
    "observed_values",
    "reduce_observations",
]

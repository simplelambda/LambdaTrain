"""Experimental splitting, cross-validation, nested CV, and neutral execution contracts."""

from lambdatrain.evaluation.cross_validation import (
    CVResult,
    FoldFit,
    cross_validate,
    cross_validate_procedure,
)
from lambdatrain.evaluation.execution import (
    ExecutableUnit,
    LocalExecutor,
    PortableUnitDescriptor,
    UnitResult,
    associate_unit_results,
)
from lambdatrain.evaluation.nested_cv import (
    CandidateSelectionPolicy,
    CandidateSpec,
    NestedCVResult,
    OuterFoldResult,
    nested_cross_validate,
    nested_cross_validate_procedure,
)
from lambdatrain.evaluation.splitting import (
    SPLIT_PLAN_SCHEMA_VERSION,
    Fold,
    SplitPlan,
    plan_folds,
    plan_holdout,
)

__all__ = [
    "CVResult",
    "CandidateSelectionPolicy",
    "CandidateSpec",
    "ExecutableUnit",
    "Fold",
    "FoldFit",
    "LocalExecutor",
    "NestedCVResult",
    "OuterFoldResult",
    "PortableUnitDescriptor",
    "SPLIT_PLAN_SCHEMA_VERSION",
    "SplitPlan",
    "UnitResult",
    "associate_unit_results",
    "cross_validate",
    "cross_validate_procedure",
    "nested_cross_validate",
    "nested_cross_validate_procedure",
    "plan_folds",
    "plan_holdout",
]

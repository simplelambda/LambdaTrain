"""Sparse MILP group-to-fold assignment solver (migrated from LambdaForge)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.core.lazy import require_dependency


@dataclass(frozen=True)
class AssignmentResult:
    """Verified group-to-fold assignment from the MILP solver."""

    group_folds: tuple[int, ...]
    shortages: int
    fold_sizes: tuple[int, ...]


def solve_assignment(
    group_sizes: np.ndarray,
    *,
    n_splits: int,
    strata_counts: np.ndarray | None = None,
    size_slack: float = 0.2,
    require_coverage: bool = False,
    seed: int = 0,
    time_limit_s: float = 10.0,
) -> AssignmentResult:
    """Assign G groups to K folds minimizing coverage shortages then relative balance deviation.

    Uses ``scipy.optimize.milp`` with sparse ``coo_matrix`` constraints.
    """
    scipy_opt = require_dependency("scipy.optimize", extra="evaluation", feature="MILP stratified group splitting")
    scipy_sparse = require_dependency("scipy.sparse", extra="evaluation", feature="MILP stratified group splitting")

    sizes = np.asarray(group_sizes, dtype=np.int64)
    n_groups = int(sizes.shape[0])
    total = int(sizes.sum())
    if n_splits < 2 or n_groups < n_splits:
        raise ContractError(f"Cannot assign {n_groups} groups into {n_splits} folds", code="IMPOSSIBLE_SPLIT")

    target_size = total / float(n_splits)
    low_size = max(1, int(np.floor(target_size * (1.0 - size_slack))))
    high_size = max(int(np.ceil(target_size * (1.0 + size_slack))), int(sizes.max()))

    # Variables: x[g, k] binary (G*K), dev_size[k] >= 0 (K), plus optionally
    # shortage[c, k] binary (C*K) and dev_strata[c, k] >= 0 (C*K)
    n_x = n_groups * n_splits
    n_classes = int(strata_counts.shape[1]) if strata_counts is not None else 0
    n_short = n_classes * n_splits
    n_dev_size = n_splits
    n_dev_strata = n_classes * n_splits
    n_vars = n_x + n_dev_size + n_short + n_dev_strata

    def idx_x(g: int, k: int) -> int:
        return g * n_splits + k

    def idx_dev_size(k: int) -> int:
        return n_x + k

    def idx_short(c: int, k: int) -> int:
        return n_x + n_dev_size + c * n_splits + k

    def idx_dev_strata(c: int, k: int) -> int:
        return n_x + n_dev_size + n_short + c * n_splits + k

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    row_id = 0

    # 1. Each group assigned to exactly one fold
    for g in range(n_groups):
        for k in range(n_splits):
            rows.append(row_id)
            cols.append(idx_x(g, k))
            vals.append(1.0)
        lb.append(1.0)
        ub.append(1.0)
        row_id += 1

    # 2. Fold size bounds and absolute deviation |size_k - target_size| <= dev_size[k]
    for k in range(n_splits):
        for g in range(n_groups):
            rows.append(row_id)
            cols.append(idx_x(g, k))
            vals.append(float(sizes[g]))
        lb.append(float(low_size))
        ub.append(float(high_size))
        row_id += 1

        # size_k - dev_size[k] <= target_size
        for g in range(n_groups):
            rows.append(row_id)
            cols.append(idx_x(g, k))
            vals.append(float(sizes[g]))
        rows.append(row_id)
        cols.append(idx_dev_size(k))
        vals.append(-1.0)
        lb.append(-np.inf)
        ub.append(target_size)
        row_id += 1

        # -size_k - dev_size[k] <= -target_size
        for g in range(n_groups):
            rows.append(row_id)
            cols.append(idx_x(g, k))
            vals.append(-float(sizes[g]))
        rows.append(row_id)
        cols.append(idx_dev_size(k))
        vals.append(-1.0)
        lb.append(-np.inf)
        ub.append(-target_size)
        row_id += 1

    # 3. Class coverage & balance constraints
    if strata_counts is not None:
        sc = np.asarray(strata_counts, dtype=np.float64)
        for c in range(n_classes):
            c_tot = float(sc[:, c].sum())
            c_target = c_tot / float(n_splits)
            for k in range(n_splits):
                # sum_g sc[g, c] * x[g, k] + shortage[c, k] >= 1 (if c_tot > 0)
                if c_tot > 0:
                    for g in range(n_groups):
                        if sc[g, c] > 0:
                            rows.append(row_id)
                            cols.append(idx_x(g, k))
                            vals.append(float(sc[g, c]))
                    rows.append(row_id)
                    cols.append(idx_short(c, k))
                    vals.append(1.0)
                    lb.append(1.0)
                    ub.append(np.inf)
                    row_id += 1

                # |count[c, k] - c_target| <= dev_strata[c, k]
                for g in range(n_groups):
                    if sc[g, c] > 0:
                        rows.append(row_id)
                        cols.append(idx_x(g, k))
                        vals.append(float(sc[g, c]))
                rows.append(row_id)
                cols.append(idx_dev_strata(c, k))
                vals.append(-1.0)
                lb.append(-np.inf)
                ub.append(c_target)
                row_id += 1

                for g in range(n_groups):
                    if sc[g, c] > 0:
                        rows.append(row_id)
                        cols.append(idx_x(g, k))
                        vals.append(-float(sc[g, c]))
                rows.append(row_id)
                cols.append(idx_dev_strata(c, k))
                vals.append(-1.0)
                lb.append(-np.inf)
                ub.append(-c_target)
                row_id += 1

    A = scipy_sparse.coo_matrix((vals, (rows, cols)), shape=(row_id, n_vars)).tocsc()
    constraints = scipy_opt.LinearConstraint(A, lb, ub)

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[:n_x] = 1
    if n_short > 0:
        integrality[n_x + n_dev_size : n_x + n_dev_size + n_short] = 1

    var_lb = np.zeros(n_vars, dtype=np.float64)
    var_ub = np.full(n_vars, np.inf, dtype=np.float64)
    var_ub[:n_x] = 1.0
    if n_short > 0:
        var_ub[n_x + n_dev_size : n_x + n_dev_size + n_short] = 0.0 if require_coverage else 1.0
    bounds = scipy_opt.Bounds(var_lb, var_ub)

    # Deterministic tiny tie-break weights on x[g, k]
    rng = np.random.default_rng(seed)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:n_x] = rng.uniform(0.0, 1e-6, size=n_x)
    c_obj[n_x : n_x + n_dev_size] = 1.0 / max(1.0, target_size)
    if n_short > 0:
        c_obj[n_x + n_dev_size : n_x + n_dev_size + n_short] = 1000.0
    if strata_counts is not None:
        sc = np.asarray(strata_counts, dtype=np.float64)
        for c in range(n_classes):
            c_target = max(1.0, float(sc[:, c].sum()) / float(n_splits))
            for k in range(n_splits):
                c_obj[idx_dev_strata(c, k)] = 2.0 / c_target

    res: Any = scipy_opt.milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit_s)},
    )
    if not res.success or res.x is None:
        raise ContractError(
            f"MILP split solver could not satisfy requested constraints: {res.message}",
            code="IMPOSSIBLE_SPLIT",
        )

    x_mat = res.x[:n_x].reshape(n_groups, n_splits)
    group_folds = tuple(int(np.argmax(x_mat[g])) for g in range(n_groups))
    fold_sizes_arr = [0] * n_splits
    for g, k in enumerate(group_folds):
        fold_sizes_arr[k] += int(sizes[g])

    shortages = 0
    if strata_counts is not None:
        sc = np.asarray(strata_counts, dtype=np.float64)
        for c in range(n_classes):
            if float(sc[:, c].sum()) <= 0:
                continue
            for k in range(n_splits):
                present = sum(sc[g, c] for g in range(n_groups) if group_folds[g] == k)
                if present <= 0:
                    shortages += 1
        if require_coverage and shortages > 0:
            raise ContractError(
                f"Strict class coverage requested but {shortages} class-fold pairs are empty",
                code="UNSATISFIED_COVERAGE",
            )

    return AssignmentResult(
        group_folds=group_folds,
        shortages=shortages,
        fold_sizes=tuple(fold_sizes_arr),
    )

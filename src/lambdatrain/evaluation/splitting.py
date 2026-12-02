"""Reproducible experimental splitting, stratification, and immutable SplitPlan (migrated from Forge)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError, LeakageError

SPLIT_PLAN_SCHEMA_VERSION = "lambdatrain-split-plan:2"


def _canonical_identity(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class _UnionFind:
    def __init__(self, items: Sequence[Any]) -> None:
        self._parent = {x: x for x in items}

    def find(self, x: Any) -> Any:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: Any, b: Any) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if str(ra) < str(rb):
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb


def _closure_groups(
    members: tuple[Any, ...],
    groups: Mapping[Any, Any] | None,
    must_link: Sequence[tuple[Any, Any]] | None,
) -> dict[Any, list[Any]]:
    """Compute transitive closure over group labels and must_link edges."""
    uf = _UnionFind(members)
    if groups is not None:
        by_group: dict[Any, list[Any]] = {}
        for m in members:
            if m not in groups:
                raise ContractError(f"Member {m!r} missing from groups mapping", code="MISSING_GROUP")
            by_group.setdefault(groups[m], []).append(m)
        for grp_members in by_group.values():
            first = grp_members[0]
            for other in grp_members[1:]:
                uf.union(first, other)
    if must_link is not None:
        mem_set = set(members)
        for a, b in must_link:
            if a not in mem_set or b not in mem_set:
                raise ContractError(f"must_link edge ({a!r}, {b!r}) references unknown member", code="UNKNOWN_MEMBER")
            uf.union(a, b)

    clusters: dict[Any, list[Any]] = {}
    for m in members:
        clusters.setdefault(uf.find(m), []).append(m)
    return clusters


@dataclass(frozen=True)
class Fold:
    """Single immutable fold membership."""

    index: int
    train: tuple[Any, ...]
    eval: tuple[Any, ...]
    repeat: int = 0


@dataclass(frozen=True)
class SplitPlan:
    """Immutable, content-addressed, serializable experimental partition plan."""

    strategy: str
    members: tuple[Any, ...]
    folds: tuple[Fold, ...]
    seed: int
    identity: str
    schema_version: str = SPLIT_PLAN_SCHEMA_VERSION
    groups: Mapping[Any, Any] | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def n_splits(self) -> int:
        return len(self.folds)

    def validate(self, *, expected_members: Sequence[Any] | None = None) -> None:
        mem_set = set(self.members)
        if len(mem_set) != len(self.members):
            raise ContractError("SplitPlan contains duplicate members", code="DUPLICATE_MEMBERS")
        if expected_members is not None and set(expected_members) != mem_set:
            raise ContractError("SplitPlan members do not match expected population", code="POPULATION_MISMATCH")
        if not self.folds:
            raise ContractError("SplitPlan must contain at least one fold", code="EMPTY_PLAN")
        for f in self.folds:
            if not f.train or not f.eval:
                raise ContractError(f"Fold {f.index} has empty train or eval partition", code="EMPTY_PARTITION")
            overlap = set(f.train) & set(f.eval)
            if overlap:
                raise ContractError(
                    f"Fold {f.index} has overlapping train/eval members: {sorted(overlap, key=str)[:5]}",
                    code="FOLD_OVERLAP",
                )
            if not (set(f.train) | set(f.eval)).issubset(mem_set):
                raise ContractError(f"Fold {f.index} references members outside plan population", code="UNKNOWN_MEMBER")
            if self.groups is not None:
                train_groups = {self.groups[m] for m in f.train if m in self.groups}
                eval_groups = {self.groups[m] for m in f.eval if m in self.groups}
                shared_groups = train_groups & eval_groups
                if shared_groups:
                    raise LeakageError(
                        f"Fold {f.index} leaks groups across train/eval: {sorted(shared_groups, key=str)[:5]}",
                        code="GROUP_LEAKAGE",
                    )
        expected_id = _canonical_identity(self._identity_payload())
        if self.identity != expected_id:
            raise ContractError("SplitPlan content identity verification failed", code="CORRUPT_SPLIT_PLAN")

    def _identity_payload(self) -> dict[str, Any]:
        groups_pairs = (
            [[m, self.groups[m]] for m in self.members if m in self.groups]
            if self.groups is not None
            else None
        )
        return {
            "schema_version": self.schema_version,
            "strategy": self.strategy,
            "seed": self.seed,
            "members": list(self.members),
            "groups_pairs": groups_pairs,
            "folds": [
                {"index": f.index, "repeat": f.repeat, "train": list(f.train), "eval": list(f.eval)}
                for f in self.folds
            ],
            "parameters": self.parameters,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._identity_payload()
        payload["identity"] = self.identity
        payload["diagnostics"] = dict(self.diagnostics)
        return payload

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        expected_members: Sequence[Any] | None = None,
    ) -> SplitPlan:
        folds = tuple(
            Fold(
                index=int(f["index"]),
                repeat=int(f.get("repeat", 0)),
                train=tuple(f["train"]),
                eval=tuple(f["eval"]),
            )
            for f in data["folds"]
        )
        groups_raw = data.get("groups_pairs")
        groups: dict[Any, Any] | None = None
        if groups_raw is not None:
            groups = {pair[0]: pair[1] for pair in groups_raw}
        elif data.get("groups") is not None:
            groups = dict(data["groups"])
        plan = cls(
            strategy=str(data["strategy"]),
            members=tuple(data["members"]),
            folds=folds,
            seed=int(data["seed"]),
            identity=str(data["identity"]),
            schema_version=str(data.get("schema_version", SPLIT_PLAN_SCHEMA_VERSION)),
            groups=groups,
            parameters=dict(data.get("parameters", {})),
            diagnostics=dict(data.get("diagnostics", {})),
        )
        plan.validate(expected_members=expected_members)
        return plan

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        return p

    @classmethod
    def read(cls, path: str | Path, *, expected_members: Sequence[Any] | None = None) -> SplitPlan:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, expected_members=expected_members)


def _encode_strata(
    members: tuple[Any, ...],
    strata: Mapping[Any, Any],
    *,
    continuous_bins: int | None = None,
) -> np.ndarray:
    """Convert discrete, multilabel, or explicitly binned continuous strata into [N, C] indicator matrix."""
    values = [strata[m] for m in members]
    first = values[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        mat = np.asarray(values, dtype=np.float64)
        if mat.ndim != 2:
            raise ContractError("Multilabel strata must be 2D [N, C]")
        return (mat > 0).astype(np.float64)

    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.floating):
        if continuous_bins is None:
            raise ContractError(
                "Continuous float stratification requires explicit 'continuous_bins' rather than treating floats as classes",
                code="CONTINUOUS_STRATA_REQUIRES_BINS",
            )
        edges = np.quantile(arr, np.linspace(0.0, 1.0, continuous_bins + 1))
        edges_unique = np.unique(edges)
        binned = np.digitize(arr, edges_unique[1:-1], right=False)
        bin_classes = np.unique(binned)
        out = np.zeros((len(members), len(bin_classes)), dtype=np.float64)
        for ci, cls_val in enumerate(bin_classes):
            out[:, ci] = (binned == cls_val).astype(np.float64)
        return out

    classes = sorted(set(values), key=str)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(members), len(classes)), dtype=np.float64)
    for i, v in enumerate(values):
        out[i, cls_to_idx[v]] = 1.0
    return out


def plan_folds(
    members: Sequence[Any],
    *,
    n_splits: int = 5,
    groups: Mapping[Any, Any] | None = None,
    must_link: Sequence[tuple[Any, Any]] | None = None,
    strata: Mapping[Any, Any] | None = None,
    continuous_bins: int | None = None,
    timestamps: Mapping[Any, float | int] | None = None,
    predefined: Mapping[Any, int] | None = None,
    leave_one_group_out: bool = False,
    repeats: int = 1,
    size_slack: float = 0.2,
    require_coverage: bool = False,
    seed: int = 0,
) -> SplitPlan:
    """Generate a reproducible, content-addressed SplitPlan.

    Supports K-Fold, Stratified K-Fold, Group K-Fold, Stratified Group K-Fold,
    Multilabel Stratified Group K-Fold (via MILP), Leave-One-Group-Out,
    Temporal splits, Predefined partitions, and Repeated CV.
    """
    unique_members = tuple(sorted(members, key=str))
    if len(unique_members) != len(set(members)):
        raise ContractError("members contains duplicate identifiers", code="DUPLICATE_MEMBERS")
    if len(unique_members) < 2:
        raise ContractError("At least 2 members are required to split", code="INSUFFICIENT_MEMBERS")

    # Predefined folds
    if predefined is not None:
        if set(predefined.keys()) != set(unique_members):
            raise ContractError("predefined keys must match members exactly", code="POPULATION_MISMATCH")
        fold_ids = sorted(set(int(v) for v in predefined.values()))
        folds = []
        for idx, fid in enumerate(fold_ids):
            ev = tuple(m for m in unique_members if int(predefined[m]) == fid)
            tr = tuple(m for m in unique_members if int(predefined[m]) != fid)
            folds.append(Fold(index=idx, train=tr, eval=ev))
        return _finalize_plan("predefined", unique_members, tuple(folds), seed, groups=groups, parameters={"fold_ids": fold_ids})

    # Temporal expanding-window folds
    if timestamps is not None:
        ordered = sorted(unique_members, key=lambda m: (timestamps[m], str(m)))
        chunk = len(ordered) // (n_splits + 1)
        if chunk < 1:
            raise ContractError("Not enough samples for temporal splitting", code="IMPOSSIBLE_SPLIT")
        folds = []
        for k in range(n_splits):
            tr_end = chunk * (k + 1)
            ev_end = len(ordered) if k == n_splits - 1 else chunk * (k + 2)
            folds.append(Fold(index=k, train=tuple(ordered[:tr_end]), eval=tuple(ordered[tr_end:ev_end])))
        return _finalize_plan("temporal", unique_members, tuple(folds), seed, groups=groups, parameters={"n_splits": n_splits})

    clusters = _closure_groups(unique_members, groups, must_link)
    cluster_keys = sorted(clusters.keys(), key=str)

    # Leave-one-group-out
    if leave_one_group_out:
        if len(cluster_keys) < 2:
            raise ContractError("leave_one_group_out requires at least 2 groups", code="IMPOSSIBLE_SPLIT")
        folds = []
        for idx, ck in enumerate(cluster_keys):
            ev = tuple(sorted(clusters[ck], key=str))
            ev_set = set(ev)
            tr = tuple(m for m in unique_members if m not in ev_set)
            folds.append(Fold(index=idx, train=tr, eval=ev))
        return _finalize_plan("leave_one_group_out", unique_members, tuple(folds), seed, groups=groups)

    if n_splits < 2 or len(cluster_keys) < n_splits:
        raise ContractError(
            f"Cannot create {n_splits} folds from {len(cluster_keys)} independent leakage groups",
            code="IMPOSSIBLE_SPLIT",
        )

    strata_mat = _encode_strata(unique_members, strata, continuous_bins=continuous_bins) if strata is not None else None
    mem_to_idx = {m: i for i, m in enumerate(unique_members)}
    group_sizes = np.asarray([len(clusters[ck]) for ck in cluster_keys], dtype=np.int64)
    group_strata = None
    if strata_mat is not None:
        group_strata = np.zeros((len(cluster_keys), strata_mat.shape[1]), dtype=np.float64)
        for gi, ck in enumerate(cluster_keys):
            idxs = [mem_to_idx[m] for m in clusters[ck]]
            group_strata[gi] = strata_mat[idxs].sum(axis=0)

    all_folds: list[Fold] = []
    shortages_total = 0
    strategy_name = (
        "stratified_group_kfold"
        if (groups is not None or must_link is not None) and strata is not None
        else ("group_kfold" if (groups is not None or must_link is not None) else ("stratified_kfold" if strata is not None else "kfold"))
    )

    for rep in range(repeats):
        rep_seed = seed + rep * 1009
        if group_strata is not None:
            from lambdatrain.evaluation.group_assignment import solve_assignment

            assign = solve_assignment(
                group_sizes,
                n_splits=n_splits,
                strata_counts=group_strata,
                size_slack=size_slack,
                require_coverage=require_coverage,
                seed=rep_seed,
            )
            group_folds = assign.group_folds
            shortages_total += assign.shortages
        else:
            # Zero-dependency deterministic greedy group-size balancing
            rng = np.random.default_rng(rep_seed)
            order = list(range(len(cluster_keys)))
            rng.shuffle(order)
            order.sort(key=lambda gi: -int(group_sizes[gi]))
            fold_totals = [0] * n_splits
            gf = [0] * len(cluster_keys)
            for gi in order:
                best_k = min(range(n_splits), key=lambda k: (fold_totals[k], k))
                gf[gi] = best_k
                fold_totals[best_k] += int(group_sizes[gi])
            group_folds = tuple(gf)

        for k in range(n_splits):
            ev_list: list[Any] = []
            for gi, ck in enumerate(cluster_keys):
                if group_folds[gi] == k:
                    ev_list.extend(clusters[ck])
            ev = tuple(sorted(ev_list, key=str))
            ev_set = set(ev)
            tr = tuple(m for m in unique_members if m not in ev_set)
            all_folds.append(Fold(index=rep * n_splits + k, train=tr, eval=ev, repeat=rep))

    return _finalize_plan(
        strategy_name,
        unique_members,
        tuple(all_folds),
        seed,
        groups=groups,
        parameters={"n_splits": n_splits, "repeats": repeats, "size_slack": size_slack, "require_coverage": require_coverage},
        diagnostics={"coverage_shortages": shortages_total, "num_leakage_groups": len(cluster_keys)},
    )


def plan_holdout(
    members: Sequence[Any],
    *,
    eval_fraction: float = 0.2,
    groups: Mapping[Any, Any] | None = None,
    must_link: Sequence[tuple[Any, Any]] | None = None,
    strata: Mapping[Any, Any] | None = None,
    continuous_bins: int | None = None,
    timestamps: Mapping[Any, float | int] | None = None,
    seed: int = 0,
) -> SplitPlan:
    """Generate a single reproducible holdout split preserving group and stratification constraints."""
    if not 0.0 < eval_fraction < 1.0:
        raise ContractError("eval_fraction must be in (0, 1)")
    n_splits = max(2, int(round(1.0 / eval_fraction)))
    kplan = plan_folds(
        members,
        n_splits=n_splits,
        groups=groups,
        must_link=must_link,
        strata=strata,
        continuous_bins=continuous_bins,
        timestamps=timestamps,
        seed=seed,
    )
    first_fold = Fold(index=0, train=kplan.folds[0].train, eval=kplan.folds[0].eval)
    return _finalize_plan(
        f"holdout_{kplan.strategy}",
        kplan.members,
        (first_fold,),
        seed,
        groups=groups,
        parameters={"eval_fraction": eval_fraction},
        diagnostics=kplan.diagnostics,
    )


def _finalize_plan(
    strategy: str,
    members: tuple[Any, ...],
    folds: tuple[Fold, ...],
    seed: int,
    *,
    groups: Mapping[Any, Any] | None = None,
    parameters: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> SplitPlan:
    params = dict(parameters or {})
    groups_pairs = (
        [[m, groups[m]] for m in members if m in groups]
        if groups is not None
        else None
    )
    id_payload = {
        "schema_version": SPLIT_PLAN_SCHEMA_VERSION,
        "strategy": strategy,
        "seed": seed,
        "members": list(members),
        "groups_pairs": groups_pairs,
        "folds": [{"index": f.index, "repeat": f.repeat, "train": list(f.train), "eval": list(f.eval)} for f in folds],
        "parameters": params,
    }
    plan = SplitPlan(
        strategy=strategy,
        members=members,
        folds=folds,
        seed=seed,
        identity=_canonical_identity(id_payload),
        groups=groups,
        parameters=params,
        diagnostics=dict(diagnostics or {}),
    )
    plan.validate()
    return plan

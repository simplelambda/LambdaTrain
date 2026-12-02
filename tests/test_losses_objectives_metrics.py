"""Phase 3 scientific conformance tests: losses, objectives, metrics, aggregation, and scheduling."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.stats
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from lambdatrain.config import MetricScheduleConfig
from lambdatrain.core import ContractError, MetricStatus
from lambdatrain.losses import (
    BinaryCrossEntropyWithLogitsLoss,
    BinaryFocalLoss,
    CrossEntropyLoss,
    DiceLoss,
    InfoNCELoss,
    MeanSquaredErrorLoss,
    MulticlassFocalLoss,
    TverskyLoss,
    VariationalAutoEncoderLoss,
)
from lambdatrain.metrics import (
    NDCG,
    AggregationMode,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryPRAUC,
    ExpectedCalibrationError,
    GroupedMetric,
    MetricScheduler,
    MetricSpec,
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassF1,
    MulticlassTopKAccuracy,
    R2Score,
    SpearmanCorrelation,
    StreamingBinaryAUROC,
    StreamingBinaryAveragePrecision,
    StreamingMulticlassAUROC,
    UndefinedClassPolicy,
    multilabel_metrics,
)
from lambdatrain.objectives import BoundLossTerm, DeclarativeObjective


def test_nan_safe_masking_produces_exact_zero_gradient() -> None:
    preds = torch.tensor([0.5, -0.3, 1.2, -0.8], requires_grad=True)
    targets = torch.tensor([1.0, float("nan"), 0.0, float("nan")])
    mask = torch.tensor([True, False, True, False])

    bce = BinaryCrossEntropyWithLogitsLoss()
    loss = bce(preds, targets, mask=mask)
    loss.backward()
    assert preds.grad is not None
    assert torch.isfinite(preds.grad).all()
    assert preds.grad[1].item() == 0.0
    assert preds.grad[3].item() == 0.0
    assert preds.grad[0].item() != 0.0

    preds2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    targets2 = torch.tensor([1.5, float("nan"), 2.5])
    mask2 = torch.tensor([True, False, True])
    mse = MeanSquaredErrorLoss()
    loss2 = mse(preds2, targets2, mask=mask2)
    loss2.backward()
    assert preds2.grad is not None
    assert preds2.grad[1].item() == 0.0

    # Empty supervision fails loudly by default, returns 0 with empty='zero'
    with pytest.raises(ContractError) as exc:
        bce(preds.detach(), targets, mask=torch.zeros_like(mask))
    assert exc.value.code == "EMPTY_SUPERVISION"
    zero_loss = BinaryCrossEntropyWithLogitsLoss(empty="zero")(preds.detach(), targets, mask=torch.zeros_like(mask))
    assert zero_loss.item() == 0.0


def test_loss_mathematical_parities_and_objective_parameters() -> None:
    logits = torch.randn(16, 4)
    targets_mc = torch.randint(0, 4, (16,))
    ce = CrossEntropyLoss()(logits, targets_mc)
    mf = MulticlassFocalLoss(gamma=0.0)(logits, targets_mc)
    assert torch.allclose(ce, mf, atol=1e-6)

    bin_logits = torch.randn(16)
    bin_targets = torch.randint(0, 2, (16,)).float()
    bce = BinaryCrossEntropyWithLogitsLoss()(bin_logits, bin_targets)
    bf = BinaryFocalLoss(alpha=None, gamma=0.0)(bin_logits, bin_targets)
    assert torch.allclose(bce, bf, atol=1e-6)

    seg_logits = torch.randn(4, 1, 8, 8)
    seg_targets = torch.randint(0, 2, (4, 1, 8, 8)).float()
    assert torch.allclose(DiceLoss()(seg_logits, seg_targets), TverskyLoss(alpha=0.5, beta=0.5)(seg_logits, seg_targets))

    # InfoNCE with learnable temperature exposes parameters through DeclarativeObjective
    infonce = InfoNCELoss(temperature=0.1, learnable_temperature=True)
    obj = DeclarativeObjective(
        terms=[BoundLossTerm("contrast", infonce, {"first": "outputs.z1", "second": "outputs.z2"})]
    )
    assert len(obj.parameters()) == 1

    # VAE loss
    vae = VariationalAutoEncoderLoss(reconstruction="mse", beta=0.5, free_bits=0.1)
    vloss = vae(torch.randn(4, 6), torch.randn(4, 6), mean=torch.randn(4, 3), log_variance=torch.zeros(4, 3))
    assert torch.isfinite(vloss)


def test_binary_curve_metrics_exact_and_streaming_parity() -> None:
    rng = np.random.default_rng(123)
    scores = rng.uniform(0.0, 1.0, size=200)
    targets = rng.integers(0, 2, size=200)

    auroc = BinaryAUROC(from_logits=False)
    ap = BinaryAveragePrecision(from_logits=False)
    pr_auc = BinaryPRAUC(from_logits=False)
    s_auroc = StreamingBinaryAUROC(num_bins=4096, from_logits=False)
    s_ap = StreamingBinaryAveragePrecision(num_bins=4096, from_logits=False)

    for start in range(0, 200, 40):
        sl = slice(start, start + 40)
        for m in (auroc, ap, pr_auc, s_auroc, s_ap):
            m.update(scores[sl], targets[sl])

    ref_auroc = float(roc_auc_score(targets, scores))
    ref_ap = float(average_precision_score(targets, scores))

    assert auroc.compute().scalar == pytest.approx(ref_auroc, abs=1e-12)
    assert ap.compute().scalar == pytest.approx(ref_ap, abs=1e-12)
    assert s_auroc.compute().scalar == pytest.approx(ref_auroc, abs=2e-3)
    assert s_ap.compute().scalar == pytest.approx(ref_ap, abs=2e-3)
    # Distinct PR-AUC vs Average Precision
    assert pr_auc.compute().status == MetricStatus.COMPUTED
    assert pr_auc.compute().scalar != ap.compute().scalar

    # State dict roundtrip on streaming metric
    state = s_auroc.state_dict()
    s_auroc2 = StreamingBinaryAUROC(num_bins=4096, from_logits=False)
    s_auroc2.load_state_dict(state)
    assert s_auroc2.compute().scalar == s_auroc.compute().scalar


def test_multiclass_multilabel_regression_and_ranking_conformance() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(120, 4))
    y = rng.integers(0, 4, size=120)

    mc_auroc = MulticlassAUROC(num_classes=4)
    mc_s_auroc = StreamingMulticlassAUROC(num_classes=4, num_bins=2048)
    mc_ap = MulticlassAveragePrecision(num_classes=4)
    mc_f1 = MulticlassF1(num_classes=4, average="macro")
    mc_top2 = MulticlassTopKAccuracy(num_classes=4, k=2)
    for m in (mc_auroc, mc_s_auroc, mc_ap, mc_f1, mc_top2):
        m.update(logits, y)
    assert mc_s_auroc.compute().scalar == pytest.approx(mc_auroc.compute().scalar, abs=2e-3)
    assert 0.0 <= mc_ap.compute().scalar <= 1.0
    assert 0.0 <= mc_f1.compute().scalar <= 1.0
    assert 0.0 <= mc_top2.compute().scalar <= 1.0

    # UndefinedClassPolicy.NAN when a class is missing
    missing_y = np.where(y == 3, 2, y)
    mc_nan = MulticlassAUROC(num_classes=4, undefined_class_policy=UndefinedClassPolicy.NAN)
    mc_nan.update(logits, missing_y)
    assert mc_nan.compute().status == MetricStatus.UNDEFINED

    # Spearman tie ranks parity with scipy
    a = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 5.0])
    b = np.array([1.5, 1.5, 3.0, 3.5, 6.0, 5.0])
    sp = SpearmanCorrelation()
    sp.update(a, b)
    assert sp.compute().scalar == pytest.approx(float(scipy.stats.spearmanr(a, b).statistic), abs=1e-12)

    r2 = R2Score()
    r2.update(a, a)
    assert r2.compute().scalar == pytest.approx(1.0)

    # Masked multilabel with NaN targets
    ml_y = np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 0.0]])
    ml_s = np.array([[0.9, 0.2], [0.1, 0.8], [0.7, 0.3]])
    ml_m = np.array([[True, False], [True, True], [True, True]])
    rep = multilabel_metrics(ml_y, ml_s, mask=ml_m)
    assert rep["fully_observed_samples"] == 2
    assert rep["exact_match_ratio"] == pytest.approx(1.0)

    # Ranking & calibration
    ndcg = NDCG(k=3)
    ndcg.update(np.array([[0.9, 0.1, 0.5]]), np.array([[2.0, 0.0, 1.0]]))
    assert ndcg.compute().scalar == pytest.approx(1.0)
    ece = ExpectedCalibrationError(n_bins=5, from_logits=False)
    ece.update(np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0, 1.0]))
    assert ece.compute().scalar == pytest.approx(0.0)


def test_grouped_metric_and_metric_scheduler() -> None:
    # Group A has both classes (AUROC=1.0), Group B has both classes (AUROC=0.0), Group C is single-class (undefined)
    gm = GroupedMetric(
        name="bag.auroc",
        metric_factory=lambda: BinaryAUROC(from_logits=False),
        aggregation=AggregationMode.MACRO_GROUP,
    )
    gm.update([0.9, 0.1, 0.1], [1, 0, 1], group_ids=["A", "A", "B"])
    gm.update([0.9, 0.8, 0.7], [0, 1, 1], group_ids=["B", "C", "C"])
    res = gm.compute()
    assert res.status == MetricStatus.COMPUTED
    assert res.scalar == pytest.approx(0.5)
    assert res.metadata["valid_groups"] == 2
    assert res.metadata["excluded_groups"] == 1
    assert "C" in res.metadata["excluded_reasons"]

    # MetricScheduler independent schedules
    sched = MetricScheduler(
        [
            MetricSpec("every1", lambda: BinaryAUROC(from_logits=False), schedule=MetricScheduleConfig(every_n_epochs=1)),
            MetricSpec("every5", lambda: BinaryAUROC(from_logits=False), schedule=MetricScheduleConfig(every_n_epochs=5)),
        ],
        population="validation",
    )
    active_e1 = sched.begin_pass(epoch=1)
    assert active_e1 == ["every1"]
    sched.update({"predictions": [0.9, 0.1], "targets": [1, 0]})
    res1, scalars1 = sched.compute()
    assert res1["every1"].status == MetricStatus.COMPUTED
    assert res1["every5"].status == MetricStatus.NOT_SCHEDULED
    assert "every5" not in scalars1

    active_e5 = sched.begin_pass(epoch=5)
    assert active_e5 == ["every1", "every5"]
    sched.update({"predictions": [0.9, 0.1], "targets": [1, 0]})
    res5, _ = sched.compute()
    assert res5["every5"].status == MetricStatus.COMPUTED
    assert sched.compute_counts == {"every1": 2, "every5": 1}

"""Classical scikit-learn estimator + grouped cross-validation without requiring PyTorch."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from lambdatrain.evaluation import cross_validate, plan_folds
from lambdatrain.metrics import BinaryAUROC


def main() -> None:
    rng = np.random.default_rng(0)
    members = [f"sample_{i:02d}" for i in range(30)]
    groups = {m: f"patient_{i // 3}" for i, m in enumerate(members)}
    X = {m: rng.normal(size=4) for m in members}
    y = {m: int(X[m][0] + 0.5 * X[m][1] > 0) for m in members}

    plan = plan_folds(members, n_splits=5, groups=groups, strata=y, seed=42)

    def fit_fold(fold, seed):
        clf = LogisticRegression(random_state=seed % 10000)
        clf.fit(np.stack([X[m] for m in fold.train]), np.asarray([y[m] for m in fold.train]))
        probs = clf.predict_proba(np.stack([X[m] for m in fold.eval]))[:, 1]
        metric = BinaryAUROC(from_logits=False)
        metric.update(probs, [y[m] for m in fold.eval])
        return {m: float(p) for m, p in zip(fold.eval, probs, strict=False)}, {"auroc": metric.compute().scalar}

    def pooled(oof):
        metric = BinaryAUROC(from_logits=False)
        metric.update([oof[m] for m in members], [y[m] for m in members])
        return {"pooled_auroc": metric.compute().scalar}

    cv = cross_validate(plan, fit_and_predict=fit_fold, pooled_evaluator=pooled)
    print("Complete:", cv.complete, "| Fold summary:", cv.fold_summary, "| Pooled:", cv.pooled_metrics)


if __name__ == "__main__":
    main()

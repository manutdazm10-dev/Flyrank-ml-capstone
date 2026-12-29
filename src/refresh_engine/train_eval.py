from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from refresh_engine.features import assert_no_leakage, build_reason_codes

FEATURE_COLS = [
    "imp_prev_30d",
    "clk_prev_30d",
    "imp_recent_30d",
    "clk_recent_30d",
    "ctr_prev_30d",
    "ctr_recent_30d",
    "imp_ratio_30d_prev30d",
    "ctr_delta_30d",
    "pos_drift_30d",
]


def evaluate_models(df: pd.DataFrame, n_splits: int = 5) -> dict:
    assert_no_leakage(FEATURE_COLS)
    X = df[FEATURE_COLS].fillna(0.0)
    y = df["target_decay"].astype(int).to_numpy()
    groups = df["client_group"].astype(str).to_numpy()

    unique_groups = np.unique(groups)
    k = min(n_splits, len(unique_groups))
    if k < 2:
        raise ValueError("Need at least 2 distinct client groups for GroupKFold validation.")

    gkf = GroupKFold(n_splits=k)
    oof_baseline = np.zeros(len(df), dtype=float)
    oof_model = np.zeros(len(df), dtype=float)

    for train_idx, val_idx in gkf.split(X, y, groups):
        # Naive baseline: rank purely by inverse recent/previous impression ratio
        ratio_val = df.iloc[val_idx]["imp_ratio_30d_prev30d"].clip(lower=0.0, upper=2.0).to_numpy()
        oof_baseline[val_idx] = 1.0 - (ratio_val / 2.0)

        clf = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=150,
            random_state=42,
        )
        clf.fit(X.iloc[train_idx], y[train_idx])
        oof_model[val_idx] = clf.predict_proba(X.iloc[val_idx])[:, 1]

    ranked = df[["content_key", "imp_recent_30d", "imp_ratio_30d_prev30d", "ctr_delta_30d", "pos_drift_30d"]].copy()
    ranked["refresh_score"] = np.round(oof_model, 4)
    ranked["reason_codes"] = build_reason_codes(ranked)
    # Anonymize IDs before exporting public artifacts
    ranked = ranked.sort_values("refresh_score", ascending=False).head(25).reset_index(drop=True)
    ranked["page_rank"] = ranked.index + 1
    ranked["content_key"] = [f"page_{i:03d}" for i in ranked["page_rank"]]

    return {
        "n_rows": int(len(df)),
        "n_client_groups": int(len(unique_groups)),
        "positive_rate": round(float(y.mean()), 4),
        "baseline_pr_auc": round(float(average_precision_score(y, oof_baseline)), 4),
        "baseline_roc_auc": round(float(roc_auc_score(y, oof_baseline)), 4),
        "model_pr_auc": round(float(average_precision_score(y, oof_model)), 4),
        "model_roc_auc": round(float(roc_auc_score(y, oof_model)), 4),
        "top_recommendations": ranked.to_dict(orient="records"),
    }


def save_metrics(metrics: dict, out_path: str | Path = "docs/metrics.json") -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

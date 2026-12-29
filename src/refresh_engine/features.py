from __future__ import annotations

import pandas as pd

FORBIDDEN_LEAK_COLUMNS = {
    "target_decay",
    "future_clicks_delta",
    "future_impressions_delta",
    "label_refresh_priority",
}


def assert_no_leakage(feature_columns: list[str]) -> None:
    leaked = sorted(FORBIDDEN_LEAK_COLUMNS.intersection(feature_columns))
    if leaked:
        raise ValueError(f"Leakage detected in feature columns: {leaked}")


def build_reason_codes(df: pd.DataFrame) -> pd.Series:
    reasons: list[str] = []
    for row in df.itertuples(index=False):
        codes: list[str] = []
        if getattr(row, "imp_ratio_30d_prev30d", 1.0) < 0.80:
            codes.append("IMPRESSION_DECAY_30D")
        if getattr(row, "ctr_delta_30d", 0.0) < -0.005:
            codes.append("CTR_SLIPPAGE")
        if getattr(row, "pos_drift_30d", 0.0) > 1.5:
            codes.append("RANK_POSITION_DROP")
        if not codes:
            codes.append("MONITOR_STABLE")
        reasons.append("|".join(codes))
    return pd.Series(reasons, index=df.index, name="reason_codes")

import pandas as pd
import pytest

from refresh_engine.features import assert_no_leakage, build_reason_codes


def test_assert_no_leakage_blocks_forbidden_cols():
    with pytest.raises(ValueError, match="Leakage detected"):
        assert_no_leakage(["imp_ratio_30d_prev30d", "target_decay"])


def test_build_reason_codes_deterministic():
    df = pd.DataFrame(
        {
            "imp_ratio_30d_prev30d": [0.65, 1.05],
            "ctr_delta_30d": [-0.01, 0.002],
            "pos_drift_30d": [2.2, 0.1],
        }
    )
    out = build_reason_codes(df)
    assert out.tolist() == ["IMPRESSION_DECAY_30D|CTR_SLIPPAGE|RANK_POSITION_DROP", "MONITOR_STABLE"]

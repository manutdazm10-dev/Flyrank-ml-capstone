from __future__ import annotations

import os
import duckdb
import pandas as pd

WAREHOUSE_BASE = "hf://datasets/FlyRank/internship-warehouse"


def connect_hf_duckdb(hf_token: str | None = None) -> duckdb.DuckDBPyConnection:
    token = hf_token or os.getenv("HF_TOKEN")
    con = duckdb.connect(database=":memory:")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    if token:
        con.execute(
            f"""
            CREATE OR REPLACE SECRET hf_secret (
                TYPE HUGGINGFACE,
                TOKEN '{token}'
            );
            """
        )
    return con


def load_refresh_panel(
    con: duckdb.DuckDBPyConnection,
    cutoff_date: str = "2026-05-01",
    warehouse_base: str = WAREHOUSE_BASE,
) -> pd.DataFrame:
    """
    Aggregate daily performance into two strictly non-overlapping windows:
    - Feature window: [cutoff_date - 60d, cutoff_date)
      split into prev_30d and recent_30d for ratio/delta signals
    - Label window:   [cutoff_date, cutoff_date + 30d)
      used ONLY to compute the future decay target (never as a feature)
    """
    query = f"""
    WITH base AS (
        SELECT
            CAST(p.client_id AS VARCHAR) AS client_group,
            CAST(p.content_id AS VARCHAR) AS content_key,
            CAST(p.date AS DATE) AS dt,
            COALESCE(p.impressions, 0) AS impressions,
            COALESCE(p.clicks, 0) AS clicks,
            COALESCE(p.avg_position, 0.0) AS avg_position
        FROM read_parquet('{warehouse_base}/fact_content_daily_performance/*.parquet') p
        WHERE CAST(p.date AS DATE) >= CAST('{cutoff_date}' AS DATE) - INTERVAL 60 DAY
          AND CAST(p.date AS DATE) <  CAST('{cutoff_date}' AS DATE) + INTERVAL 30 DAY
    ),
    agg AS (
        SELECT
            client_group,
            content_key,
            -- Previous 30d feature window
            SUM(CASE WHEN dt <  CAST('{cutoff_date}' AS DATE) - INTERVAL 30 DAY THEN impressions ELSE 0 END) AS imp_prev_30d,
            SUM(CASE WHEN dt <  CAST('{cutoff_date}' AS DATE) - INTERVAL 30 DAY THEN clicks ELSE 0 END)      AS clk_prev_30d,
            AVG(CASE WHEN dt <  CAST('{cutoff_date}' AS DATE) - INTERVAL 30 DAY THEN avg_position END)       AS pos_prev_30d,
            -- Recent 30d feature window
            SUM(CASE WHEN dt >= CAST('{cutoff_date}' AS DATE) - INTERVAL 30 DAY
                      AND dt <  CAST('{cutoff_date}' AS DATE) THEN impressions ELSE 0 END) AS imp_recent_30d,
            SUM(CASE WHEN dt >= CAST('{cutoff_date}' AS DATE) - INTERVAL 30 DAY
                      AND dt <  CAST('{cutoff_date}' AS DATE) THEN clicks ELSE 0 END)      AS clk_recent_30d,
            AVG(CASE WHEN dt >= CAST('{cutoff_date}' AS DATE) - INTERVAL 30 DAY
                      AND dt <  CAST('{cutoff_date}' AS DATE) THEN avg_position END)       AS pos_recent_30d,
            -- Future 30d label window (TARGET ONLY)
            SUM(CASE WHEN dt >= CAST('{cutoff_date}' AS DATE) THEN impressions ELSE 0 END) AS imp_future_30d,
            SUM(CASE WHEN dt >= CAST('{cutoff_date}' AS DATE) THEN clicks ELSE 0 END)      AS clk_future_30d
        FROM base
        GROUP BY 1, 2
    )
    SELECT
        *,
        CASE WHEN imp_prev_30d > 0 THEN clk_prev_30d * 1.0 / imp_prev_30d ELSE 0.0 END AS ctr_prev_30d,
        CASE WHEN imp_recent_30d > 0 THEN clk_recent_30d * 1.0 / imp_recent_30d ELSE 0.0 END AS ctr_recent_30d,
        (imp_recent_30d + 1.0) / (imp_prev_30d + 1.0) AS imp_ratio_30d_prev30d,
        (CASE WHEN imp_recent_30d > 0 THEN clk_recent_30d * 1.0 / imp_recent_30d ELSE 0.0 END)
          - (CASE WHEN imp_prev_30d > 0 THEN clk_prev_30d * 1.0 / imp_prev_30d ELSE 0.0 END) AS ctr_delta_30d,
        COALESCE(pos_recent_30d, 0.0) - COALESCE(pos_prev_30d, 0.0) AS pos_drift_30d,
        CASE
            WHEN imp_recent_30d >= 50 AND imp_future_30d < 0.80 * imp_recent_30d THEN 1
            ELSE 0
        END AS target_decay
    FROM agg
    WHERE imp_recent_30d >= 50
    """
    return con.execute(query).df()

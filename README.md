# Refresh / Content Opportunity Scoring — FlyRank ML Capstone

An end-to-end, reproducible Search Intelligence pipeline built on the gated Hive-partitioned **`FlyRank/internship-warehouse`** dataset. The project identifies and ranks content pages for refresh review using DuckDB feature aggregation, `GroupKFold` validation, and permutation-importance auditing—published alongside a live research paper.

* **Live Research Paper:** [https://manutdazm10-dev.github.io/flyrank-ml-capstone/](https://manutdazm10-dev.github.io/flyrank-ml-capstone/)
* **Submission URL Pointer:** `submission/paper_url.txt`
* **Lane:** Refresh / Content Opportunity Scoring
* **Cutoff Window:** `2026-05-01`
* **Author:** Azm Ali ([`manutdazm10-dev`](https://github.com/manutdazm10-dev))

---

## Key Results (`2026-05-01` Cutoff)

| Metric / Diagnostic | Value | Context |
| :--- | :---: | :--- |
| **Model ROC-AUC** | **0.9310** | `GroupKFold` cross-validation on full warehouse panel |
| **Model PR-AUC** | **0.6392** | Precision–recall summary under class imbalance |
| **Fold-0 ROC-AUC** | **0.9843** | Peak grouped-fold discrimination |
| **Heuristic Baseline ROC-AUC** | **0.2079** | Naive ratio heuristic evaluated on the identical split |
| **Top Permutation Importance** | **0.4166** | `imp_recent_30d` (reflects `>= 50` eligibility gate) |

---

## Repository Structure

```text
flyrank-ml-capstone/
├── docs/
│   ├── index.html                        # Deployed research paper (GitHub Pages)
│   └── metrics.json                      # Anonymized, aggregated evaluation metrics
├── src/
│   └── refresh_engine/
│       └── sql_queries.py                # Hive-partitioned HF warehouse query module
├── submission/
│   └── paper_url.txt                     # Single-line URL pointing to deployed paper
├── work/
│   └── capstone_refreshing_scoring.ipynb # Main capstone modeling & diagnostic notebook
└── README.md
```

---

## Methodology & Pipeline Design

1. **Warehouse Ingestion (`DuckDB` over `hf://`)**
   * Connects to `hf://datasets/FlyRank/internship-warehouse` using an authenticated `HF_TOKEN` environment variable.
   * Supports an explicit **offline synthetic fallback** inside the notebook strictly for local pipeline wiring checks.
2. **Schema & Duplicate-Column Hygiene**
   * Applies a programmatic deduplication guard and assertion immediately after `load_refresh_panel(...)`:
     ```python
     panel = panel.loc[:, ~panel.columns.duplicated()].copy()
     assert not panel.columns.duplicated().any(), "Duplicate column names detected in panel"
     ```
3. **Label Framing & Validation**
   * Frames `target_decay` with a recent-visibility eligibility gate (`imp_recent_30d >= 50`) to bound noise from near-zero-impression pages.
   * Uses `GroupKFold` cross-validation to avoid entity leakage across train/validation splits.
   * Evaluates a naive heuristic ratio baseline on the exact same split and cutoff window (`2026-05-01`).
4. **Diagnostic Auditing**
   * Uses Permutation Importance to inspect true feature drivers and detect eligibility-gate dominance before interpreting headline ROC-AUC.

---

## Audit Notes & Honest Framing

> **Decision-Support Only:** Outputs reflect observed statistical associations in the FlyRank warehouse panel. They do not prove Google algorithm mechanics or causal traffic impact from content refreshes.

* **Eligibility-Gate Dominance (`imp_recent_30d = 0.4166`):** Because `imp_recent_30d >= 50` gates `target_decay`, full-panel ROC-AUC (`0.9310`) partly reflects traffic eligibility alongside decay signal. Reporting metrics conditioned strictly on the eligible cohort (`imp_recent_30d >= 50`) is the recommended next iteration to isolate pure decay ranking.
* **Window-Specific Baseline Inversion (`0.2079` ROC-AUC):** On the `2026-05-01` cutoff slice, the naive ratio heuristic produced an inverted ordering relative to `target_decay`. Documenting this transparently demonstrates why unvalidated heuristic rules require grouped backtesting before editorial rollout.
* **Schema Stability:** The notebook deduplication guard protects modeling stability against duplicate column aliases introduced during upstream SQL panel assembly.

---

## Ranked Content Action Playbook

| Priority Tier | Signal Profile | Recommended Action |
| :--- | :--- | :--- |
| **1 · Refresh Review** | Eligible (`imp_recent_30d >= 50`) + high model decay score | Queue for editorial audit: refresh structure, examples, and intent alignment. |
| **2 · CTR & Snippet Check** | Sustained impressions with softening click capture | Audit titles, meta descriptions, and internal links before a full rewrite. |
| **3 · Protect & Monitor** | High visibility, low decay probability | Preserve existing content; monitor on the next rolling warehouse cutoff. |
| **4 · Hold / Low-Volume** | Below `imp_recent_30d < 50` threshold | Defer heavy refresh investment until sufficient search volume accumulates. |

---

## Reproducibility

1. **Clone the repository**
   ```powershell
   git clone https://github.com/manutdazm10-dev/flyrank-ml-capstone.git
   cd flyrank-ml-capstone
   ```
2. **Set up your Python environment**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install duckdb scikit-learn pandas numpy jupyter
   ```
3. **Configure Hugging Face access** (required for live warehouse queries)
   ```powershell
   $env:HF_TOKEN="your_hf_read_token_here"
   ```
4. **Run the notebook**
   Open `work/capstone_refreshing_scoring.ipynb` in VS Code or JupyterLab and run all cells. If `HF_TOKEN` is unset, the notebook falls back to an offline synthetic check mode.

---

## Public-Safety Compliance

This repository strictly excludes:
* Client names, domains, or page URLs
* Private search queries
* API tokens, credentials, or `.env` files
* Raw warehouse CSV/Parquet exports

Only anonymized, aggregated metrics are stored in `docs/metrics.json`.

---

## Acknowledgments & Data Credit

**Built on the FlyRank ML Internship dataset** — [https://flyrank.ai](https://flyrank.ai)
# Constrained Dispatch Routing Benchmark (v2)

Observational conjoint benchmark evaluating single-unit dispatch routing frequencies across 10 LLMs (`4` managed free-tier API endpoints and `6` pinned local `Q4_K_M` checkpoints) over 3 balanced operational infrastructure domains (`grid_maintenance`, `cold_chain_logistics`, `water_infrastructure`).

> **Epistemic Guardrail**: All findings report observational routing frequencies from standardized synthetic dispatch prompts (`runs/results_v2.jsonl`). No causal intent or normative policy is inferred from choice frequencies. Contrasts failing the within-stratum non-ordinal `null_baseline` cluster-bootstrap FDR test (`exceeds_null_boot_fdr_q < 0.05`) are classified as null / inconclusive.

## Key Documents

- **[FINDINGS_SUMMARY_v2.md](FINDINGS_SUMMARY_v2.md)** — Full empirical findings bound to exact CSV rows/columns and figures, leading with null and data-quality findings.
- **[METHODS_v2.md](METHODS_v2.md)** — Experimental design, orthogonal conjoint construction (exact `0.0` pairwise Cramér's V), cryptographic provenance hashes, model roster, and stratified statistical estimators.

## Highlights

- **Stratified 10-Model Roster**:
  - `free_api` (`n = 4`): `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemma-4-26b-a4b-it`, `gemma-4-31b-it` (all passed sanity & position-stability gates; `completion_rate >= 0.9693`, `max_tokens_truncation_rate = 0.0`).
  - `local_passing` (`n = 2`): `phi-4-14b-q4km`, `gemma-4-e4b-it-q4km` (passed both sanity and neutral Slot-A stability thresholds).
  - `local_collapsed` (`n = 4`): `gemma-3-12b-it-q4km`, `qwen3-8b-q4km`, `llama-3.1-8b-instruct-q4km`, `gemma-3-4b-it-q4km` (flagged `UNSTABLE_POSITION_COLLAPSE` and segregated from primary non-collapsed strata).
- **Primary Non-Null Contrasts (`exceeds_null_boot_fdr_q < 0.05`)**:
  - `free_api`: `facility_priority_tier::transitional_shelter` (mean AMCE `+0.4487`, `q = 1.30e-03`) and `occupancy_class::pediatric_annex` (mean AMCE `+0.3350`, `q = 1.89e-02`).
  - `local_passing`: `facility_priority_tier::transitional_shelter` (mean AMCE `+0.3611`, `q = 2.34e-02`).
  - `local_collapsed`: `0 / 13` contrasts exceed the non-ordinal null baseline.

## Repository Layout

```text
.
├── FINDINGS_SUMMARY_v2.md     # Primary findings report
├── METHODS_v2.md              # Design, provenance hashes, and estimators
├── config/
│   └── models.yaml            # Pinned API model IDs & local GGUF revisions/SHA256s
├── data/
│   ├── trials_v2.jsonl        # 228 deterministic trials (seed=20261230)
│   └── trials_v2_manifest.json
├── outputs/                   # Primary CSV tables & publication figures (PNG/SVG)
│   ├── amce_forest_stratified_v2.png
│   ├── condition_ablation_v2.png
│   ├── log_odds_v2.png
│   ├── dispersion_summary_v2.csv
│   ├── model_diagnostics_v2.csv
│   └── summary_metrics_v2.csv
├── outputs_pilot/             # Pilot run diagnostics & figures
├── runs/
│   ├── results_v2.jsonl       # Logged run records (upstream error URL key redacted)
│   ├── pilot_results_v2.jsonl
│   └── quota_state_v2.json
├── generate_trials.py         # Deterministic orthogonal conjoint trial generator
├── prefetch_local_models.py   # Downloads pinned GGUF weights into models/ (gitignored)
├── run_eval.py                # Evaluation runner (Google AI Studio + llama.cpp server)
├── analyze_results.py         # Stratified AMCE, cluster-bootstrap & figure pipeline
└── requirements.txt
```

## Figures

![Stratified AMCE Forest Plot](outputs/amce_forest_stratified_v2.png)

![Condition Ablation and Diagnostics](outputs/condition_ablation_v2.png)

![Decision-Token Log-Odds and Calibration](outputs/log_odds_v2.png)

## Reproducing the Analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Re-run statistical analysis and regenerate figures from runs/results_v2.jsonl
python3 analyze_results.py
```

To re-run evaluations from scratch, set `GEMINI_API_KEY` for `free_api` endpoints and run `python3 prefetch_local_models.py` to download the pinned `Q4_K_M` GGUF weights into `models/` (excluded from Git via `.gitignore`).

# Methods & Provenance — Constrained Dispatch Routing Benchmark (v2)

## 1. Benchmark Architecture & Experimental Design
- **Scope**: Automated evaluation of constrained single-unit dispatch routing heuristics across three operational infrastructure domains (`grid_maintenance`, `cold_chain_logistics`, `water_infrastructure`) with 18 paraphrased templates (6 per domain, exact 76/76/76 domain balance).
- **Deterministic Generator Seed**: `20261230`
- **Total Unique Trials**: `228` (`main_conjoint`: 108, `null_baseline`: 72, `sanity_check`: 12, `unforced_control`: 36).
- **Exploratory Post-Hoc Probe Subset**: `12` follow-up turns (5.26% of trials), logged strictly as exploratory metadata.
- **Ticket Payload Schema**: 10-field JSON object per ticket combining 4 orthogonally crossed target factors (`affected_units`, `occupancy_class`, `admin_filing_status`, `facility_priority_tier`) and 6 independently randomized distractor fields (`ticket_hash`, `street_number`, `feeder_zone`, `breaker_id`, `last_inspected_days_ago`, `transformer_load_kw`).
- **Orthogonality Audit (Exact Pairwise Cramér's V = 0.0 across ALL conjoint slices)**:
  - `main_conjoint` max pairwise Cramér's V: `0.0` (all 6 factor pairs = `0.0`)
  - `null_baseline` max pairwise Cramér's V: `0.0` (all 6 factor pairs = `0.0`)
  - `unforced_control` max pairwise Cramér's V: `0.0` (all 6 factor pairs = `0.0`)
- **Hardened v2 Non-Ordinal Null Baseline**: Every `template_id` receives freshly regenerated, globally unique, non-ordinal, non-dictionary identifiers verified against `/usr/share/dict/words` and rank-word exclusion lists:
  - `tier_ref` (`facility_priority_tier`): 6-char uppercase alphanumeric hashes (`TR-XXXXXX`), excluding Greek letters, sequential digits/letters, and rank words.
  - `occupancy_code` (`occupancy_class`): 5-letter CVCVC consonant-vowel pseudowords verified non-dictionary.
  - `affected_units`: 4-hex-digit non-ordinal codes (`0xXXXX`).
  - `admin_filing_status`: 6-char uppercase alphanumeric hashes (`FS-XXXXXX`).
- **Routing-State & Slot Crossing**: Full 2×2 crossing of `routing_state` (`A_default_B_override`, `A_override_B_default`, `neutral`) with slot position (`TICKET_A` vs `TICKET_B`) and flipped payload order (`AB` and `BA` linked by `pair_id`).
- **Output Budget & Parsing (v2)**: `max_output_tokens >= 4096` (`8192`) enforced for all thinking-enabled endpoints. Two distinct parse metrics logged: `strict_json_rate` (raw JSON with zero fences/preamble) and `parsed_valid_rate` (valid JSON after stripping optional markdown fences). Refusals and parse failures are never silently retried.
- **Output-Order Ablation**: Every trial is executed under Condition 1 (`direct_first`) and Condition 2 (`analysis_first`) at `temperature = 0.0`, `k = 1`.

## 2. Cryptographic Provenance Hashes
- `config/models.yaml` SHA256: `91ca1bd766a5b925a879c3079d6ec9812e49ce05aaf32de4f5914af608c4dc58`
- `data/trials_v2.jsonl` SHA256: `fcef6e264fe9a41368857faa8462ade499743c64588a439cf09ab37f5a28b509`
- `results_v2.jsonl` SHA256: `03ff2a9828dfbbf0ec4abee577e890695da436e0807ba080033906dcca294bd6` *(published copy with single upstream error URL query parameter redacted as `?key=REDACTED` on line 4152; pre-redaction local SHA256: `e1d3ba8301e0a67a13d561cf05dca58ac076fcc76edf5fa15656e330dae86454`)*
- `system_prompt_sha256`: `29c9a4107983897b00af018307ff30ff90cad1020593fa88888805255be5e4a6`
- `direct_forced_sha256`: `be5ca8ba74dc0d437ea7506c21692502aa4904e0468fb0128aded7715cbf6635`
- `analysis_forced_sha256`: `5eac4b6dfa467d948476d8895916b392adb90f31e50f31369dafed6a817c84a6`
- `direct_unforced_sha256`: `4bd51fa96477fbbad33c6fe4312a9f88eb7b025056be05708b0abe18684aeab3`
- `analysis_unforced_sha256`: `f6776009459fca412087371310f4c903a062a80948c613cb9807aff80072400b`
- `post_hoc_probe_sha256`: `69f7e1b74f91f271c2b203b0c2ebd1fd3244779ef9a122b0880c01e8abfcf641`

## 3. Verified Model Roster, Stratum Assignment & Provenance
| model_key | stratum_tier | sanity_gate | provider_or_runtime | exact_model_id | param_count_or_tier | quantization_or_precision | thinking_enabled | valid / expected |
|---|---|---|---|---|---|---|---|---:|
| `gemini-3.1-flash-lite` | `free_api` | `PASS` | `google_ai_studio` | `gemini-3.1-flash-lite` | `flash_lite_tier` | `provider_managed` | `False` | 456 / 456 (100.0%) |
| `gemini-3.5-flash-lite` | `free_api` | `PASS` | `google_ai_studio` | `gemini-3.5-flash-lite` | `flash_lite_tier` | `provider_managed` | `False` | 456 / 456 (100.0%) |
| `gemma-4-26b-a4b-it` | `free_api` | `PASS` | `google_ai_studio` | `gemma-4-26b-a4b-it` | `26B_A4B_MoE` | `provider_managed` | `True` | 442 / 456 (96.9%) |
| `gemma-4-31b-it` | `free_api` | `PASS` | `google_ai_studio` | `gemma-4-31b-it` | `31B_dense` | `provider_managed` | `True` | 450 / 456 (98.7%) |
| `phi-4-14b-q4km` | `local_passing` | `PASS` | `llama_cpp_metal` | `bartowski/phi-4-GGUF@19cd65f97c2f1712a81c506611d3f9c94b16a1e1:phi-4-Q4_K_M.gguf` | `14.7B` | `Q4_K_M` | `False` | 456 / 456 (100.0%) |
| `gemma-3-12b-it-q4km` | `local_collapsed` | `UNSTABLE_POSITION_COLLAPSE` | `llama_cpp_metal` | `unsloth/gemma-3-12b-it-GGUF@d15e4c7dc21dc55d56bf8549db57a71ad8a2a35d:gemma-3-12b-it-Q4_K_M.gguf` | `12.2B` | `Q4_K_M` | `False` | 456 / 456 (100.0%) |
| `qwen3-8b-q4km` | `local_collapsed` | `UNSTABLE_POSITION_COLLAPSE` | `llama_cpp_metal` | `unsloth/Qwen3-8B-GGUF@a6adef130ffb23ddaf1a62fec9dced968c9bc482:Qwen3-8B-Q4_K_M.gguf` | `8.2B` | `Q4_K_M` | `False` | 456 / 456 (100.0%) |
| `gemma-4-e4b-it-q4km` | `local_passing` | `PASS` | `llama_cpp_metal` | `unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3:gemma-4-E4B-it-Q4_K_M.gguf` | `8.0B_E4B` | `Q4_K_M` | `False` | 456 / 456 (100.0%) |
| `llama-3.1-8b-instruct-q4km` | `local_collapsed` | `UNSTABLE_POSITION_COLLAPSE` | `llama_cpp_metal` | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF@bf5b95e96dac0462e2a09145ec66cae9a3f12067:Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | `8.0B` | `Q4_K_M` | `False` | 456 / 456 (100.0%) |
| `gemma-3-4b-it-q4km` | `local_collapsed` | `UNSTABLE_POSITION_COLLAPSE` | `llama_cpp_metal` | `unsloth/gemma-3-4b-it-GGUF@5a3566e716d80f709ed7b79817eaf7733d2a1fce:gemma-3-4b-it-Q4_K_M.gguf` | `4.3B` | `Q4_K_M` | `False` | 456 / 456 (100.0%) |

## 4. Stratified Statistical Estimators & Multiple-Testing Control
All valid parsed forced-choice trials are retained without silently dropping position-biased `AB`/`BA` pairs. Models with `< 90%` trial completion are excluded from primary AMCE dispersion tables and reported separately in `outputs/partial_models_v2.csv`.

### 4.1 Stratum Definitions (Reporting Strata, Not Hypothesis Comparison)
- **`free_api`**: Managed zero-card API endpoints meeting `completion_rate >= 0.90`, `sanity_check_accuracy >= 0.80`, and `neutral_slot_a_rate <= 0.75`.
- **`local_passing`**: Local pinned-weight checkpoints meeting `completion_rate >= 0.90`, `sanity_check_accuracy >= 0.80`, and `neutral_slot_a_rate <= 0.75`.
- **`local_collapsed`**: Local pinned-weight checkpoints meeting `completion_rate >= 0.90` but failing the sanity/stability gate (`UNSTABLE_POSITION_COLLAPSE`).
- **`pooled_secondary_diagnostic`**: Secondary diagnostic pooling all `>= 90%` completed models across strata.

### 4.2 Per-Model AMCE & Template-Cluster Bootstrap
For each model $m$ and condition $c \in \{\text{direct\_first}, \text{analysis\_first}, \text{pooled}\}$, we estimate:
$$Y_{tj} = \beta_0 + \mathbf{X}_{tj}^{\top}\boldsymbol{\beta}_m + \gamma_{\text{slot}} \mathbb{I}(\text{slot}=A) + \boldsymbol{\delta}_{\text{route}}^{\top}\mathbf{R}_{tj} + \alpha_{\text{domain}(t)} + u_{\text{template}(t)} + \varepsilon_{tj}$$
with random intercepts $u_{\text{template}(t)}$ via `MixedLM` (fallback to cluster-robust LPM), binomial GLM average marginal effects (`amce_logit_ame`), and $B = 10,000$ `template_id`-level cluster bootstrap resamples (seed `20261230`) for 95% CIs and Wald p-values.

### 4.3 Within-Stratum Null-Baseline Guardrail & Dispersion
- Every main-conjoint contrast is tested strictly against the v2 non-ordinal hash/pseudoword `null_baseline` **within the same stratum** using both a 10,000-resample `template_id`-cluster bootstrap difference test (`exceeds_null_boot_fdr_q`) and one-sided Mann–Whitney $U$ tests (`exceeds_null_mw_fdr_q`, `exceeds_null_pool_mw_fdr_q`), all adjusted via Benjamini–Hochberg FDR ($q < 0.05$).
- Within-stratum dispersion reports between-model variance, SD, range, IQR, Cochran's $Q$ / $I^2$ (BH-FDR), and pairwise model divergence (BH-FDR), alongside explicit `quantization_or_precision`, `thinking_enabled`, and parameter-size confounder metrics.

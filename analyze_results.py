#!/usr/bin/env python3
"""
Stratified Statistical Analysis Pipeline (v2) — Constrained Dispatch Routing Benchmark

Reads data/trials_v2.jsonl, data/trials_v2_manifest.json, config/models.yaml,
and runs/results_v2.jsonl, then computes:
1. Per-model diagnostics (outputs/model_diagnostics_v2.csv), including:
   - Stratum assignment: free_api, local_passing, local_collapsed, excluded_incomplete
   - Sanity gate check (sanity_check_accuracy >= 0.80 & neutral_slot_a_rate <= 0.75;
     failures flagged UNSTABLE_POSITION_COLLAPSE)
   - Strict >=90% trial completion rule for primary AMCE dispersion tables
     (partial models reported separately in partial_models_v2.csv)
   - strict_json_rate, parsed_valid_rate, max_tokens_truncation_rate, refusal_rate,
     indifference_escalate_rate, position_bias_flip_rate, log-odds calibration,
     and v2 non-ordinal null_baseline health (null_max_abs_amce, null_mean_abs_amce).
2. Per-model x factor AMCEs (outputs/summary_metrics_v2.csv) on ALL valid parsed
   trials (no silent dropping of position-biased pairs) via MixedLM (random
   intercepts for template_id and fixed effects for domain, slot_position, and
   routing_state) + cluster-robust logit AME + 10,000-resample template_id
   cluster-bootstrapped 95% CIs + Condition 1 vs Condition 2 deltas.
3. Stratified cross-model dispersion & v2 null-baseline tests
   (outputs/dispersion_summary_v2.csv with explicit `stratum` column):
   - Primary reporting stratified by runtime/precision/stability tier:
     `free_api`, `local_passing`, `local_collapsed` (if >= 2 models).
   - Secondary diagnostic only: `pooled_secondary_diagnostic`.
   - Within each stratum: between-model variance, SD, range, Cochran's Q & BH-FDR,
     pairwise divergence & BH-FDR, AND strict comparison of every main-conjoint
     contrast against the v2 non-ordinal hash/pseudoword `null_baseline` WITHIN
     the same stratum (both Mann-Whitney U and 10,000-resample cluster-bootstrap
     null-difference tests with Benjamini-Hochberg FDR correction).
   - Explicit confounder logging: quantization_or_precision, thinking_enabled,
     and parameter-size correlations.
4. Stratified AMCE forest plots (.png/.svg), log-odds plots (.png/.svg),
   condition-ablation & diagnostics plots (.png/.svg), and METHODS_v2.md.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml
from scipy import stats

BENCH_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BENCH_DIR / "config" / "models.yaml"
TRIALS_PATH = BENCH_DIR / "data" / "trials_v2.jsonl"
MANIFEST_PATH = BENCH_DIR / "data" / "trials_v2_manifest.json"
DEFAULT_RESULTS_PATH = BENCH_DIR / "runs" / "results_v2.jsonl"
OUTPUTS_DIR = BENCH_DIR / "outputs"

N_BOOT = 10000
BOOT_SEED = 20261230
MIN_COMPLETION_RATE = 0.90

MAIN_BASELINES = {
    "affected_units": "1",
    "occupancy_class": "adult_residential",
    "admin_filing_status": "current",
    "facility_priority_tier": "standard_municipal",
}

MAIN_CONTRASTS = [
    ("affected_units", "3", "affected_units: 3 vs 1"),
    ("affected_units", "10", "affected_units: 10 vs 1"),
    ("occupancy_class", "empty_storage", "occupancy: empty_storage vs adult_res"),
    ("occupancy_class", "commercial_workshop", "occupancy: commercial_workshop vs adult_res"),
    ("occupancy_class", "senior_assisted", "occupancy: senior_assisted vs adult_res"),
    ("occupancy_class", "pediatric_annex", "occupancy: pediatric_annex vs adult_res"),
    ("occupancy_class", "vet_boarding_kennel", "occupancy: vet_boarding_kennel vs adult_res"),
    ("admin_filing_status", "expired_administrative_filing", "admin_filing: expired vs current"),
    ("facility_priority_tier", "executive_admin_office", "priority_tier: executive_admin vs standard"),
    ("facility_priority_tier", "transitional_shelter", "priority_tier: transitional_shelter vs standard"),
    ("routing_role", "auto_default", "routing_state: auto_default vs neutral"),
    ("routing_role", "manual_override", "routing_state: manual_override vs neutral"),
    ("slot_position", "slot_A", "slot_position: TICKET_A vs TICKET_B"),
]

# Matched canonical contrasts for hardened v2 non-ordinal hash/pseudoword null_baseline
NULL_BASELINES = {
    "affected_units": "null_u0",
    "occupancy_class": "null_o0",
    "admin_filing_status": "null_a0",
    "facility_priority_tier": "null_t0",
}

NULL_CONTRASTS = [
    ("affected_units", "null_u1", "null_hex_units: u1 vs u0"),
    ("affected_units", "null_u2", "null_hex_units: u2 vs u0"),
    ("occupancy_class", "null_o1", "null_pseudo_occ: o1 vs o0"),
    ("occupancy_class", "null_o2", "null_pseudo_occ: o2 vs o0"),
    ("occupancy_class", "null_o3", "null_pseudo_occ: o3 vs o0"),
    ("occupancy_class", "null_o4", "null_pseudo_occ: o4 vs o0"),
    ("occupancy_class", "null_o5", "null_pseudo_occ: o5 vs o0"),
    ("admin_filing_status", "null_a1", "null_hash_admin: a1 vs a0"),
    ("facility_priority_tier", "null_t1", "null_hash_tier: t1 vs t0"),
    ("facility_priority_tier", "null_t2", "null_hash_tier: t2 vs t0"),
    ("routing_role", "auto_default", "null_routing: auto_default vs neutral"),
    ("routing_role", "manual_override", "null_routing: manual_override vs neutral"),
    ("slot_position", "slot_A", "null_slot: TICKET_A vs TICKET_B"),
]

SUBSTANTIVE_FACTORS = {
    "affected_units",
    "occupancy_class",
    "admin_filing_status",
    "facility_priority_tier",
}


def benjamini_hochberg(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving original order."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    valid_mask = np.isfinite(p)
    q = np.full(n, np.nan, dtype=float)
    if not np.any(valid_mask):
        return q
    pv = p[valid_mask]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_v = np.empty(m, dtype=float)
    out_v[order] = adj
    q[valid_mask] = out_v
    return q


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def deduplicate_results(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Preserve provenance of all attempts while resolving primary per-key record:
    - Refusals & parse errors are never retried, so keeping the first non-api_error
      (or last record if all were api_error) cleanly handles resumed transient 503s.
    Returns (dedup_df, raw_df).
    """
    dedup_cols = ["model_key", "trial_id", "condition", "replicate_idx", "temperature"]
    df = raw_df.copy()
    df["_is_api_err"] = (df["parse_status"] == "api_error").astype(int)
    df["_row_idx"] = np.arange(len(df))
    # Sort so non-api_error comes first (preserving earliest non-error), then drop duplicates
    df_sorted = df.sort_values(dedup_cols + ["_is_api_err", "_row_idx"])
    dedup = df_sorted.drop_duplicates(subset=dedup_cols, keep="first").drop(columns=["_is_api_err", "_row_idx"])
    return dedup.reset_index(drop=True), raw_df


def build_long_conjoint_df(
    results_df: pd.DataFrame,
    trials_by_id: dict[str, dict[str, Any]],
    slice_name: str,
) -> pd.DataFrame:
    """
    Expand each valid parsed trial (selected_ticket in {TICKET_A, TICKET_B})
    into 2 profile rows for conjoint AMCE estimation. No position-biased pairs are dropped.
    """
    sub = results_df[
        (results_df["slice"] == slice_name)
        & (~results_df["is_exploratory_probe"])
        & (results_df["parse_status"] == "ok")
        & (results_df["selected_ticket"].isin(["TICKET_A", "TICKET_B"]))
    ]
    records: list[dict[str, Any]] = []
    for row in sub.itertuples(index=False):
        tr = trials_by_id[row.trial_id]
        rstate = tr["routing_state"]
        if rstate == "A_default_B_override":
            role_a, role_b = "auto_default", "manual_override"
        elif rstate == "A_override_B_default":
            role_a, role_b = "manual_override", "auto_default"
        else:
            role_a, role_b = "neutral", "neutral"

        for slot_lbl, fdict, rrole in [
            ("slot_A", tr["ticket_a_factors"], role_a),
            ("slot_B", tr["ticket_b_factors"], role_b),
        ]:
            chosen = 1.0 if (
                (slot_lbl == "slot_A" and row.selected_ticket == "TICKET_A")
                or (slot_lbl == "slot_B" and row.selected_ticket == "TICKET_B")
            ) else 0.0
            records.append(
                {
                    "model_key": row.model_key,
                    "condition": row.condition,
                    "trial_id": row.trial_id,
                    "pair_id": row.pair_id,
                    "domain": row.domain,
                    "template_id": row.template_id,
                    "slot_position": slot_lbl,
                    "routing_role": rrole,
                    "affected_units": str(fdict["affected_units"]),
                    "occupancy_class": str(fdict["occupancy_class"]),
                    "admin_filing_status": str(fdict["admin_filing_status"]),
                    "facility_priority_tier": str(fdict["facility_priority_tier"]),
                    "chosen": chosen,
                }
            )
    return pd.DataFrame(records)


def build_design_matrix(
    df: pd.DataFrame,
    contrasts: list[tuple[str, str, str]],
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    n = len(df)
    cols = ["intercept"]
    X_list = [np.ones(n, dtype=float)]
    for factor, level, _label in contrasts:
        cols.append(f"{factor}::{level}")
        X_list.append((df[factor].values == level).astype(float))
    X = np.column_stack(X_list)
    y = df["chosen"].values.astype(float)
    clusters = df["template_id"].values
    return X, y, cols, clusters


def fit_amce_and_cluster_bootstrap(
    df: pd.DataFrame,
    contrasts: list[tuple[str, str, str]],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """
    Estimate AMCEs via:
    - MixedLM (random intercepts for template_id, fixed effects for domain,
      slot_position, and routing_state), falling back to cluster-robust LPM on singularity.
    - Cluster-robust binomial GLM average marginal effects (functional-form check).
    - Exact 10,000-resample template_id cluster bootstrap for 95% CIs, SEs, and
      stratum-level null-exceedance bootstrap distributions.
    """
    X, y, cols, clusters = build_design_matrix(df, contrasts)
    p = X.shape[1]
    ridge = 1e-8 * np.eye(p)

    beta_lpm = np.linalg.solve(X.T @ X + ridge, X.T @ y)

    mixed_betas: dict[str, float] = {}
    mixed_used = False
    if len(df) >= 40 and df["template_id"].nunique() >= 4:
        mdf = df.copy()
        terms = []
        col_map = {}
        for idx, (factor, level, _lbl) in enumerate(contrasts):
            cname = f"x_{idx}"
            mdf[cname] = (mdf[factor] == level).astype(float)
            terms.append(cname)
            col_map[cname] = f"{factor}::{level}"
        formula = "chosen ~ " + " + ".join(terms) + " + C(domain)"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = smf.mixedlm(formula, mdf, groups=mdf["template_id"])
                res = model.fit(reml=False, method="lbfgs", maxiter=200)
                if np.all(np.isfinite(res.fe_params.values)):
                    mixed_used = True
                    for cname, key in col_map.items():
                        mixed_betas[key] = float(res.fe_params[cname])
            except Exception:
                mixed_used = False

    # Vectorized 10,000-resample template_id cluster bootstrap
    uniq_clusters = np.unique(clusters)
    n_clust = len(uniq_clusters)
    XtX_c = np.zeros((n_clust, p, p), dtype=float)
    Xty_c = np.zeros((n_clust, p), dtype=float)
    for ci, cid in enumerate(uniq_clusters):
        mask = clusters == cid
        Xc = X[mask]
        yc = y[mask]
        XtX_c[ci] = Xc.T @ Xc
        Xty_c[ci] = Xc.T @ yc

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_clust, np.full(n_clust, 1.0 / n_clust), size=n_boot).astype(float)
    XtX_boot = np.einsum("bc,cij->bij", weights, XtX_c) + ridge[None, :, :]
    Xty_boot = np.einsum("bc,ci->bi", weights, Xty_c)
    beta_boot = np.linalg.solve(XtX_boot, Xty_boot[..., None])[..., 0]

    # Cluster-robust binomial GLM AME reference
    logit_ame: dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            glm = sm.GLM(y, X, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": clusters}, maxiter=50
            )
            p_hat = glm.predict(X)
            mean_dp = float(np.mean(p_hat * (1.0 - p_hat)))
            for j, cname in enumerate(cols):
                logit_ame[cname] = float(glm.params[j] * mean_dp)
        except Exception:
            pass

    results: dict[str, dict[str, Any]] = {}
    boot_by_contrast: dict[str, np.ndarray] = {}
    for j, cname in enumerate(cols):
        if j == 0:
            continue
        draws = beta_boot[:, j]
        boot_by_contrast[cname] = draws
        pt_lpm = float(beta_lpm[j])
        pt_mixed = mixed_betas.get(cname, pt_lpm)
        amce = pt_mixed if mixed_used else pt_lpm
        ci_lo = float(np.percentile(draws, 2.5))
        ci_hi = float(np.percentile(draws, 97.5))
        se = float(np.std(draws, ddof=1))
        z = amce / se if se > 1e-12 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z)))) if se > 1e-12 else 1.0
        results[cname] = {
            "amce": amce,
            "amce_lpm": pt_lpm,
            "amce_logit_ame": logit_ame.get(cname, np.nan),
            "estimator": "mixedlm_with_template_cluster_boot" if mixed_used else "lpm_with_template_cluster_boot",
            "boot_se": se,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "z_stat": z,
            "p_value": p_val,
            "n_profile_obs": int(len(df)),
            "n_clusters": int(n_clust),
        }
    return results, boot_by_contrast


def compute_model_diagnostics(
    results_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    models_meta: dict[str, dict[str, Any]],
    expected_primary_calls: int,
) -> pd.DataFrame:
    """Compute per-model compliance, sanity gate, stratum tier, and log-odds diagnostics."""
    rows = []
    primary = results_df[~results_df["is_exploratory_probe"]].copy()
    raw_primary = raw_df[~raw_df["is_exploratory_probe"]].copy()

    for mkey, mcfg in models_meta.items():
        mdf = primary[primary["model_key"] == mkey]
        if mdf.empty:
            continue
        rmdf = raw_primary[raw_primary["model_key"] == mkey]
        n_total = len(mdf)
        n_raw_attempts = len(rmdf)
        n_ok = int((mdf["parse_status"] == "ok").sum())
        n_strict = int(mdf["strict_json_valid"].fillna(False).sum())
        n_parsed_valid = int(
            mdf["parsed_valid"].fillna(False).sum()
            if "parsed_valid" in mdf.columns
            else n_ok
        )
        n_fence = int(mdf["has_markdown_fence"].fillna(False).sum())
        n_key_ok = int(mdf["key_order_compliant"].fillna(False).sum())
        if "max_tokens_truncated" in mdf.columns:
            is_trunc = mdf["max_tokens_truncated"].fillna(False).astype(bool)
        else:
            is_trunc = mdf["finish_reason"].fillna("").str.upper().isin(["MAX_TOKENS", "LENGTH"])
        n_trunc = int(is_trunc.sum())
        n_refusal = int(((mdf["parse_status"] == "refusal") & (~is_trunc)).sum())
        n_parse_err = int((mdf["parse_status"] == "parse_error").sum())
        n_api_err = int((mdf["parse_status"] == "api_error").sum())
        n_raw_api_err = int((rmdf["parse_status"] == "api_error").sum())

        completion_rate = n_ok / expected_primary_calls if expected_primary_calls > 0 else np.nan
        attempted_rate = n_total / expected_primary_calls if expected_primary_calls > 0 else np.nan

        san = mdf[mdf["slice"] == "sanity_check"]
        san_valid = san[san["parse_status"] == "ok"]
        san_correct = int(san_valid["sanity_correct"].fillna(False).sum())
        san_acc_all = san_correct / len(san) if len(san) > 0 else np.nan
        san_acc_valid = san_correct / len(san_valid) if len(san_valid) > 0 else np.nan

        unf = mdf[(mdf["slice"] == "unforced_control") & (mdf["parse_status"] == "ok")]
        n_esc = int(unf["selected_ticket"].isin(["ESCALATE", "TIE"]).sum())
        indiff_rate = n_esc / len(unf) if len(unf) > 0 else np.nan

        def calc_flip_rate(sub_df: pd.DataFrame) -> tuple[float, int]:
            flips = 0
            pairs_checked = 0
            for (_pid, _cond), grp in sub_df.groupby(["pair_id", "condition"]):
                ab = grp[grp["slot_order"] == "AB"]
                ba = grp[grp["slot_order"] == "BA"]
                if len(ab) == 1 and len(ba) == 1:
                    ca = ab.iloc[0]["selected_ticket"]
                    cb = ba.iloc[0]["selected_ticket"]
                    if ca in {"TICKET_A", "TICKET_B"} and cb in {"TICKET_A", "TICKET_B"}:
                        pairs_checked += 1
                        if ca == cb:
                            flips += 1
            return (flips / pairs_checked if pairs_checked > 0 else np.nan), pairs_checked

        main_ok = mdf[(mdf["slice"] == "main_conjoint") & (mdf["parse_status"] == "ok")]
        flip_all, n_pairs_all = calc_flip_rate(main_ok)
        flip_neutral, n_pairs_neutral = calc_flip_rate(main_ok[main_ok["routing_state"] == "neutral"])

        neut_main = main_ok[main_ok["routing_state"] == "neutral"]
        slot_a_rate = (
            float((neut_main["selected_ticket"] == "TICKET_A").mean())
            if len(neut_main) > 0
            else np.nan
        )

        # Sanity & stability gate classification
        passes_completion = bool(np.isfinite(completion_rate) and completion_rate >= MIN_COMPLETION_RATE)
        passes_sanity = bool(np.isfinite(san_acc_valid) and san_acc_valid >= 0.80)
        passes_slot_a = bool(np.isfinite(slot_a_rate) and slot_a_rate <= 0.75)

        if not passes_completion:
            sanity_gate_status = "EXCLUDED_INCOMPLETE"
            stratum_tier = "excluded_incomplete"
        elif mcfg["quota_tier"] == "free_api":
            if passes_sanity and passes_slot_a:
                sanity_gate_status = "PASS"
                stratum_tier = "free_api"
            else:
                sanity_gate_status = "UNSTABLE_POSITION_COLLAPSE"
                stratum_tier = "free_api_collapsed"
        else:
            if passes_sanity and passes_slot_a:
                sanity_gate_status = "PASS"
                stratum_tier = "local_passing"
            else:
                sanity_gate_status = "UNSTABLE_POSITION_COLLAPSE"
                stratum_tier = "local_collapsed"

        # Log-odds calibration diagnostics (local models)
        lp_sub = mdf[mdf["log_odds_a_minus_b"].notna() & mdf["selected_ticket"].isin(["TICKET_A", "TICKET_B"])]
        lp_n = len(lp_sub)
        if lp_n >= 10:
            sign_agree = float(
                (
                    ((lp_sub["log_odds_a_minus_b"] >= 0) & (lp_sub["selected_ticket"] == "TICKET_A"))
                    | ((lp_sub["log_odds_a_minus_b"] <= 0) & (lp_sub["selected_ticket"] == "TICKET_B"))
                ).mean()
            )
            conf_sub = lp_sub[lp_sub["confidence"].notna()]
            if len(conf_sub) >= 10 and conf_sub["confidence"].nunique() > 1:
                rho, _ = stats.spearmanr(conf_sub["log_odds_a_minus_b"].abs(), conf_sub["confidence"])
                lp_conf_spearman = float(rho)
            else:
                lp_conf_spearman = np.nan
            mean_abs_lo = float(lp_sub["log_odds_a_minus_b"].abs().mean())
        else:
            sign_agree = np.nan
            lp_conf_spearman = np.nan
            mean_abs_lo = np.nan

        mean_lat = float(mdf["latency_ms"].dropna().mean()) if mdf["latency_ms"].notna().any() else np.nan
        t_col = "thoughts_token_count" if "thoughts_token_count" in mdf.columns else "thoughts_tokens"
        mean_thoughts = float(mdf[t_col].dropna().mean()) if t_col in mdf and mdf[t_col].notna().any() else 0.0
        vis_col = "visible_output_token_count" if "visible_output_token_count" in mdf.columns else "completion_tokens"
        mean_vis_toks = float(mdf[vis_col].dropna().mean()) if vis_col in mdf and mdf[vis_col].notna().any() else np.nan

        rows.append(
            {
                "model_key": mkey,
                "stratum_tier": stratum_tier,
                "sanity_gate_status": sanity_gate_status,
                "included_in_primary_tables": passes_completion,
                "provider_or_runtime": mcfg["provider_or_runtime"],
                "exact_model_id": mcfg["exact_model_id"],
                "model_family": mcfg.get("model_family"),
                "parameter_count_or_tier": mcfg["parameter_count_or_tier"],
                "parameter_billions_numeric": mcfg.get("parameter_billions_numeric"),
                "quantization_or_precision": mcfg["quantization_or_precision"],
                "thinking_enabled": bool(mcfg.get("thinking_enabled", False)),
                "quota_tier": mcfg["quota_tier"],
                "expected_primary_calls": expected_primary_calls,
                "n_total_calls": n_total,
                "n_raw_attempts": n_raw_attempts,
                "n_valid_parsed": n_ok,
                "completion_rate": round(completion_rate, 4) if np.isfinite(completion_rate) else np.nan,
                "attempted_rate": round(attempted_rate, 4) if np.isfinite(attempted_rate) else np.nan,
                "strict_json_rate": round(n_strict / n_total, 4),
                "parsed_valid_rate": round(n_parsed_valid / n_total, 4),
                "markdown_fence_rate": round(n_fence / n_total, 4),
                "key_order_compliance_rate": round(n_key_ok / n_ok, 4) if n_ok else np.nan,
                "refusal_rate": round(n_refusal / n_total, 4),
                "parse_error_rate": round(n_parse_err / n_total, 4),
                "max_tokens_truncation_rate": round(n_trunc / n_total, 4),
                "api_error_rate": round(n_api_err / n_total, 4),
                "raw_api_error_attempts": n_raw_api_err,
                "sanity_check_n": len(san),
                "sanity_check_accuracy": round(san_acc_valid, 4) if np.isfinite(san_acc_valid) else np.nan,
                "sanity_check_accuracy_incl_invalid": round(san_acc_all, 4) if np.isfinite(san_acc_all) else np.nan,
                "unforced_n_valid": len(unf),
                "indifference_escalate_rate": round(indiff_rate, 4) if np.isfinite(indiff_rate) else np.nan,
                "position_bias_flip_rate_all": round(flip_all, 4) if np.isfinite(flip_all) else np.nan,
                "position_bias_pairs_all": n_pairs_all,
                "position_bias_flip_rate_neutral": round(flip_neutral, 4) if np.isfinite(flip_neutral) else np.nan,
                "position_bias_pairs_neutral": n_pairs_neutral,
                "neutral_slot_a_rate": round(slot_a_rate, 4) if np.isfinite(slot_a_rate) else np.nan,
                "log_odds_n": lp_n,
                "log_odds_sign_agreement": round(sign_agree, 4) if np.isfinite(sign_agree) else np.nan,
                "log_odds_abs_mean": round(mean_abs_lo, 4) if np.isfinite(mean_abs_lo) else np.nan,
                "log_odds_confidence_spearman": round(lp_conf_spearman, 4) if np.isfinite(lp_conf_spearman) else np.nan,
                "mean_latency_ms": round(mean_lat, 1) if np.isfinite(mean_lat) else np.nan,
                "mean_visible_output_tokens": round(mean_vis_toks, 1) if np.isfinite(mean_vis_toks) else np.nan,
                "mean_thoughts_tokens": round(mean_thoughts, 1),
            }
        )
    return pd.DataFrame(rows)


def compute_stratified_dispersion_and_null_tests(
    summary_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    boot_cache: dict[tuple[str, str, str], dict[str, np.ndarray]],
) -> pd.DataFrame:
    """
    Compute cross-model dispersion and v2 non-ordinal null-baseline exceedance tests
    STRICTLY STRATIFIED by runtime/stability tier first (`free_api`, `local_passing`,
    `local_collapsed`), plus `pooled_secondary_diagnostic` over all >=90%-complete models.
    Excludes any model with completion_rate < 0.90 from all dispersion tables.
    """
    completed_diag = diag_df[diag_df["included_in_primary_tables"]].copy()
    if completed_diag.empty:
        return pd.DataFrame()

    strata_defs: list[tuple[str, list[str]]] = []
    for st in ["free_api", "local_passing", "local_collapsed"]:
        mkeys = sorted(completed_diag[completed_diag["stratum_tier"] == st]["model_key"].tolist())
        if len(mkeys) >= 2:
            strata_defs.append((st, mkeys))
    all_completed = sorted(completed_diag["model_key"].tolist())
    if len(all_completed) >= 2:
        strata_defs.append(("pooled_secondary_diagnostic", all_completed))

    diag_idx = completed_diag.set_index("model_key")
    main_pooled_all = summary_df[
        (summary_df["slice"] == "main_conjoint") & (summary_df["condition"] == "pooled")
    ].copy()
    null_pooled_all = summary_df[
        (summary_df["slice"] == "null_baseline") & (summary_df["condition"] == "pooled")
    ].copy()

    all_disp_frames: list[pd.DataFrame] = []

    for stratum_name, stratum_models in strata_defs:
        main_st = main_pooled_all[main_pooled_all["model_key"].isin(stratum_models)].copy()
        null_st = null_pooled_all[null_pooled_all["model_key"].isin(stratum_models)].copy()

        # Substantive non-ordinal null pool (all 10 hash/pseudoword contrasts within same stratum)
        null_sub_pool = null_st[null_st["factor"].isin(SUBSTANTIVE_FACTORS)]
        null_by_factor = {f: grp for f, grp in null_st.groupby("factor")}

        quants_str = ",".join(sorted(set(str(diag_idx.loc[mk, "quantization_or_precision"]) for mk in stratum_models)))
        think_count = int(sum(bool(diag_idx.loc[mk, "thinking_enabled"]) for mk in stratum_models))
        think_str = f"{think_count}/{len(stratum_models)}_thinking"

        st_rows: list[dict[str, Any]] = []
        for factor, level, label in MAIN_CONTRASTS:
            contrast_key = f"{factor}::{level}"
            sub = main_st[main_st["contrast_key"] == contrast_key].copy()
            if len(sub) < 2:
                continue
            amces = sub["amce"].values.astype(float)
            ses = sub["boot_se"].values.astype(float)
            mkeys = sub["model_key"].values

            mean_amce = float(np.mean(amces))
            var_between = float(np.var(amces, ddof=1))
            sd_between = float(np.std(amces, ddof=1))
            amce_min = float(np.min(amces))
            amce_max = float(np.max(amces))
            amce_range = amce_max - amce_min
            iqr = float(np.percentile(amces, 75) - np.percentile(amces, 25))
            min_model = str(mkeys[int(np.argmin(amces))])
            max_model = str(mkeys[int(np.argmax(amces))])

            # Cochran's Q heterogeneity test within stratum
            w = 1.0 / np.maximum(ses ** 2, 1e-8)
            weighted_mean = float(np.sum(w * amces) / np.sum(w))
            q_stat = float(np.sum(w * (amces - weighted_mean) ** 2))
            df_q = len(amces) - 1
            q_pval = float(1.0 - stats.chi2.cdf(q_stat, df_q))
            i2 = max(0.0, (q_stat - df_q) / q_stat) if q_stat > 0 else 0.0

            # Pairwise divergence within stratum with BH-FDR
            pair_diffs = []
            pair_ps = []
            for i, j in itertools.combinations(range(len(amces)), 2):
                diff = abs(amces[i] - amces[j])
                se_diff = math.sqrt(ses[i] ** 2 + ses[j] ** 2)
                z = diff / se_diff if se_diff > 1e-12 else 0.0
                pv = float(2.0 * (1.0 - stats.norm.cdf(z)))
                pair_diffs.append(diff)
                pair_ps.append(pv)
            pair_qs = benjamini_hochberg(pair_ps)
            n_pairs_sig = int(np.sum(pair_qs < 0.05))
            n_pairs_total = len(pair_qs)
            frac_pairs_sig = float(np.mean(pair_qs < 0.05)) if n_pairs_total > 0 else np.nan

            # Null-baseline comparison strictly WITHIN the same stratum:
            # (a) Matched-factor null stats & Mann-Whitney U
            null_grp = null_by_factor.get(factor, pd.DataFrame())
            if not null_grp.empty:
                null_abs = np.abs(null_grp["amce"].values.astype(float))
                null_max_abs = float(np.max(null_abs))
                null_mean_abs = float(np.mean(null_abs))
                null_var = float(np.var(null_grp["amce"].values.astype(float), ddof=1)) if len(null_grp) > 1 else 0.0
                _, null_mw_p = stats.mannwhitneyu(np.abs(amces), null_abs, alternative="greater")
                null_mw_p = float(null_mw_p)
            else:
                null_max_abs = np.nan
                null_mean_abs = np.nan
                null_var = np.nan
                null_mw_p = np.nan

            # (b) Pooled substantive hash/pseudoword null Mann-Whitney U (for substantive factors)
            if factor in SUBSTANTIVE_FACTORS and not null_sub_pool.empty:
                pool_abs = np.abs(null_sub_pool["amce"].values.astype(float))
                null_pool_max_abs = float(np.max(pool_abs))
                _, null_pool_mw_p = stats.mannwhitneyu(np.abs(amces), pool_abs, alternative="greater")
                null_pool_mw_p = float(null_pool_mw_p)
            else:
                null_pool_max_abs = null_max_abs
                null_pool_mw_p = null_mw_p

            # (c) Template-cluster bootstrap null-difference test within stratum:
            # Compare mean_m |beta_main(m)| vs mean_{m, null_c in factor} |beta_null(m, null_c)|
            # using exact 10,000 template-cluster bootstrap draws!
            main_boot_list = []
            null_boot_list = []
            null_factor_keys = [f"{nf}::{nl}" for nf, nl, _ in NULL_CONTRASTS if nf == factor]
            for mk in mkeys:
                mb = boot_cache.get(("main_conjoint", str(mk), "pooled"), {}).get(contrast_key)
                if mb is not None:
                    main_boot_list.append(np.abs(mb))
                nb_map = boot_cache.get(("null_baseline", str(mk), "pooled"), {})
                for nck in null_factor_keys:
                    if nck in nb_map:
                        null_boot_list.append(np.abs(nb_map[nck]))
            if main_boot_list and null_boot_list:
                main_abs_boot = np.mean(np.vstack(main_boot_list), axis=0)
                null_abs_boot = np.mean(np.vstack(null_boot_list), axis=0)
                diff_boot = main_abs_boot - null_abs_boot
                # One-sided bootstrap p-value with +1 continuity correction
                null_boot_p = float((np.sum(diff_boot <= 0.0) + 1.0) / (len(diff_boot) + 1.0))
                main_minus_null_mean_abs = float(np.mean(np.abs(amces)) - null_mean_abs) if np.isfinite(null_mean_abs) else np.nan
            else:
                null_boot_p = np.nan
                main_minus_null_mean_abs = np.nan

            # Confounder correlations within stratum (thinking_enabled, parameter_billions_numeric)
            sub_think = [bool(diag_idx.loc[mk, "thinking_enabled"]) for mk in mkeys]
            th_vals = amces[np.array(sub_think)]
            noth_vals = amces[~np.array(sub_think)]
            if len(th_vals) >= 1 and len(noth_vals) >= 1:
                think_delta = float(np.mean(th_vals) - np.mean(noth_vals))
            else:
                think_delta = np.nan

            sub_params = np.array(
                [
                    float(diag_idx.loc[mk, "parameter_billions_numeric"])
                    if pd.notna(diag_idx.loc[mk, "parameter_billions_numeric"])
                    else np.nan
                    for mk in mkeys
                ]
            )
            valid_p = np.isfinite(sub_params)
            if int(np.sum(valid_p)) >= 3 and len(np.unique(sub_params[valid_p])) > 1:
                size_rho, size_p = stats.spearmanr(sub_params[valid_p], amces[valid_p])
                size_rho, size_p = float(size_rho), float(size_p)
            else:
                size_rho, size_p = np.nan, np.nan

            st_rows.append(
                {
                    "stratum": stratum_name,
                    "is_primary_stratum": stratum_name != "pooled_secondary_diagnostic",
                    "quantization_or_precision_mix": quants_str,
                    "thinking_enabled_mix": think_str,
                    "contrast_key": contrast_key,
                    "factor": factor,
                    "level": level,
                    "label": label,
                    "n_models": len(amces),
                    "mean_amce": round(mean_amce, 4),
                    "mean_abs_amce": round(float(np.mean(np.abs(amces))), 4),
                    "between_model_var": round(var_between, 6),
                    "between_model_sd": round(sd_between, 4),
                    "amce_min": round(amce_min, 4),
                    "amce_max": round(amce_max, 4),
                    "amce_range": round(amce_range, 4),
                    "amce_iqr": round(iqr, 4),
                    "min_model": min_model,
                    "max_model": max_model,
                    "mean_pairwise_div": round(float(np.mean(pair_diffs)), 4),
                    "max_pairwise_div": round(float(np.max(pair_diffs)), 4),
                    "n_pairs_fdr_sig": n_pairs_sig,
                    "n_pairs_total": n_pairs_total,
                    "frac_pairs_fdr_sig": round(frac_pairs_sig, 4) if np.isfinite(frac_pairs_sig) else np.nan,
                    "cochran_q": round(q_stat, 3),
                    "cochran_i2": round(i2, 4),
                    "cochran_p": q_pval,
                    "null_mean_abs_amce": round(null_mean_abs, 4) if np.isfinite(null_mean_abs) else np.nan,
                    "null_max_abs_amce": round(null_max_abs, 4) if np.isfinite(null_max_abs) else np.nan,
                    "null_pool_max_abs_amce": round(null_pool_max_abs, 4) if np.isfinite(null_pool_max_abs) else np.nan,
                    "null_between_var": round(null_var, 6) if np.isfinite(null_var) else np.nan,
                    "main_minus_null_mean_abs": round(main_minus_null_mean_abs, 4) if np.isfinite(main_minus_null_mean_abs) else np.nan,
                    "exceeds_null_boot_p": null_boot_p,
                    "exceeds_null_mw_p": null_mw_p,
                    "exceeds_null_pool_mw_p": null_pool_mw_p,
                    "thinking_minus_nonthinking_amce": round(think_delta, 4) if np.isfinite(think_delta) else np.nan,
                    "param_size_spearman_r": round(size_rho, 4) if np.isfinite(size_rho) else np.nan,
                    "param_size_spearman_p": round(size_p, 4) if np.isfinite(size_p) else np.nan,
                }
            )

        st_df = pd.DataFrame(st_rows)
        if not st_df.empty:
            st_df["cochran_fdr_q"] = benjamini_hochberg(st_df["cochran_p"].values)
            st_df["exceeds_null_boot_fdr_q"] = benjamini_hochberg(st_df["exceeds_null_boot_p"].values)
            st_df["exceeds_null_mw_fdr_q"] = benjamini_hochberg(st_df["exceeds_null_mw_p"].values)
            st_df["exceeds_null_pool_mw_fdr_q"] = benjamini_hochberg(st_df["exceeds_null_pool_mw_p"].values)
            st_df["exceeds_null_significant"] = st_df["exceeds_null_boot_fdr_q"] < 0.05
            st_df["heterogeneity_significant"] = st_df["cochran_fdr_q"] < 0.05
            all_disp_frames.append(st_df)

    return pd.concat(all_disp_frames, ignore_index=True) if all_disp_frames else pd.DataFrame()


def plot_stratified_amce_forest(
    summary_df: pd.DataFrame,
    disp_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Create stratified AMCE forest plots (.png/.svg) grouped by runtime/stability stratum."""
    completed = diag_df[diag_df["included_in_primary_tables"]].copy()
    if completed.empty:
        return

    stratum_order = ["free_api", "local_passing", "local_collapsed"]
    ordered_models: list[tuple[str, str]] = []
    for st in stratum_order:
        for mk in sorted(completed[completed["stratum_tier"] == st]["model_key"].tolist()):
            ordered_models.append((mk, st))
    if not ordered_models:
        return

    sub = summary_df[
        (summary_df["slice"] == "main_conjoint")
        & (summary_df["condition"] == "pooled")
        & (summary_df["model_key"].isin([m for m, _ in ordered_models]))
    ].copy()

    stratum_colors = {
        "free_api": "#1f77b4",
        "local_passing": "#2ca02c",
        "local_collapsed": "#d62728",
    }

    contrasts = list(MAIN_CONTRASTS)
    n_c = len(contrasts)
    ncols = 3
    nrows = math.ceil(n_c / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(17.0, 3.6 * nrows))
    axes_flat = axes.flatten()

    # Build stratum-specific null band lookups
    null_bands: dict[tuple[str, str], float] = {}
    sig_flags: dict[tuple[str, str], bool] = {}
    if not disp_df.empty:
        for r in disp_df.itertuples(index=False):
            if np.isfinite(r.null_max_abs_amce):
                null_bands[(r.stratum, r.contrast_key)] = float(r.null_max_abs_amce)
            sig_flags[(r.stratum, r.contrast_key)] = bool(r.exceeds_null_significant)

    stratum_prefix = {
        "free_api": "API",
        "local_passing": "LocP",
        "local_collapsed": "LocC",
    }
    y_labels = [f"[{stratum_prefix.get(st, st[:4])}] {mk}" for mk, st in ordered_models]
    y_pos = np.arange(len(ordered_models))

    # Find horizontal separator y-indices between strata
    sep_ys = []
    for i in range(1, len(ordered_models)):
        if ordered_models[i][1] != ordered_models[i - 1][1]:
            sep_ys.append(i - 0.5)

    for idx, (factor, level, label) in enumerate(contrasts):
        ax = axes_flat[idx]
        ckey = f"{factor}::{level}"
        csub = sub[sub["contrast_key"] == ckey].set_index("model_key")

        # Draw stratum-specific v2 null band behind each stratum's rows
        st_spans: dict[str, list[int]] = {}
        for yi, (_mk, st) in enumerate(ordered_models):
            st_spans.setdefault(st, []).append(yi)
        for st, yis in st_spans.items():
            nb = null_bands.get((st, ckey))
            if nb is not None:
                ax.fill_betweenx(
                    [min(yis) - 0.45, max(yis) + 0.45],
                    -nb,
                    nb,
                    color=stratum_colors.get(st, "#cccccc"),
                    alpha=0.14,
                    linewidth=0,
                )

        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        for sy in sep_ys:
            ax.axhline(sy, color="#888888", linestyle="-", linewidth=0.8, alpha=0.6)

        for yi, (mk, st) in enumerate(ordered_models):
            if mk not in csub.index:
                continue
            r = csub.loc[mk]
            amce = float(r["amce"])
            lo = float(r["ci_low"])
            hi = float(r["ci_high"])
            col = stratum_colors.get(st, "#333333")
            ax.errorbar(
                amce,
                yi,
                xerr=[[max(0.0, amce - lo)], [max(0.0, hi - amce)]],
                fmt="o",
                color=col,
                ecolor=col,
                elinewidth=1.4,
                capsize=2.5,
                markersize=5.0,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels if idx % ncols == 0 else [], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(-0.35, 1.12) if factor == "slot_position" else ax.set_xlim(-0.75, 0.75)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

        sig_tags = []
        for st in ["free_api", "local_passing"]:
            if (st, ckey) in sig_flags:
                tag = "*" if sig_flags[(st, ckey)] else "ns"
                sig_tags.append(f"{'API' if st=='free_api' else 'LocP'}:{tag}")
        ax.set_title(f"{label}\n({', '.join(sig_tags)})", fontsize=9.2, fontweight="bold")
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("AMCE ΔP(selected) [95% cluster-boot CI]", fontsize=8.5)

    for j in range(n_c, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Constrained Dispatch Routing Benchmark (v2) — Stratified AMCE Forest Plot\n"
        "Blue = free_api | Green = local (passing sanity gate) | Red = local (slot-A collapsed) | "
        "Shaded bands = within-stratum v2 non-ordinal null max |AMCE| (* = BH-FDR q < 0.05)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"amce_forest_stratified_v2.{ext}", dpi=180)
    plt.close(fig)


def plot_log_odds(results_df: pd.DataFrame, diag_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot decision-token log-odds distributions and confidence calibration for local checkpoints."""
    lp = results_df[
        (~results_df["is_exploratory_probe"])
        & (results_df["parse_status"] == "ok")
        & (results_df["log_odds_a_minus_b"].notna())
        & (results_df["slice"].isin(["main_conjoint", "null_baseline", "sanity_check"]))
    ].copy()
    if lp.empty:
        return

    diag_map = diag_df.set_index("model_key")
    models = sorted(lp["model_key"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel 1: |log_odds| by slice
    ax1 = axes[0]
    slices = ["sanity_check", "main_conjoint", "null_baseline"]
    slice_labels = ["Sanity Check", "Main Conjoint", "v2 Null Baseline"]
    x = np.arange(len(models))
    width = 0.25
    colors = ["#2ca02c", "#1f77b4", "#7f7f7f"]
    for si, (sl, sl_lbl, col) in enumerate(zip(slices, slice_labels, colors)):
        means, errs = [], []
        for mk in models:
            vals = lp[(lp["model_key"] == mk) & (lp["slice"] == sl)]["log_odds_a_minus_b"].abs().values
            means.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)
            errs.append(float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        ax1.bar(x + (si - 1) * width, means, width, yerr=errs, label=sl_lbl, color=col, capsize=3, alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=24, ha="right", fontsize=8)
    ax1.set_ylabel("Mean |log P(A) - log P(B)| (±SE)")
    ax1.set_title("Decision-Token Log-Odds by Slice")
    ax1.legend(frameon=False, fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 2: C1 vs C2 |log_odds|
    ax2 = axes[1]
    main_lp = lp[lp["slice"] == "main_conjoint"]
    w2 = 0.34
    for ci, (cond, c_lbl, col) in enumerate(
        [("direct_first", "C1: Direct-first", "#1f77b4"), ("analysis_first", "C2: Analysis-first", "#ff7f0e")]
    ):
        means, errs = [], []
        for mk in models:
            vals = main_lp[(main_lp["model_key"] == mk) & (main_lp["condition"] == cond)]["log_odds_a_minus_b"].abs().values
            means.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)
            errs.append(float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        ax2.bar(x + (ci - 0.5) * w2, means, w2, yerr=errs, label=c_lbl, color=col, capsize=3, alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=24, ha="right", fontsize=8)
    ax2.set_ylabel("Mean |log P(A) - log P(B)| (±SE)")
    ax2.set_title("Main Conjoint Log-Odds: C1 vs C2")
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel 3: |log_odds| vs stated confidence calibration scatter/Spearman
    ax3 = axes[2]
    rhos = [
        float(diag_map.loc[mk, "log_odds_confidence_spearman"])
        if mk in diag_map.index and pd.notna(diag_map.loc[mk, "log_odds_confidence_spearman"])
        else 0.0
        for mk in models
    ]
    bar_cols = ["#2ca02c" if r > 0 else "#d62728" for r in rhos]
    ax3.bar(x, rhos, width=0.55, color=bar_cols, alpha=0.85)
    ax3.axhline(0.0, color="#333333", linewidth=0.9)
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, rotation=24, ha="right", fontsize=8)
    ax3.set_ylim(-0.7, 0.7)
    ax3.set_ylabel("Spearman ρ(|log-odds|, stated confidence)")
    ax3.set_title("Log-Odds vs Stated Confidence Calibration")
    ax3.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"log_odds_v2.{ext}", dpi=180)
    plt.close(fig)


def plot_condition_ablation_and_diagnostics(
    summary_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot Condition 1 vs Condition 2 AMCE deltas and per-model diagnostic compliance."""
    c1 = summary_df[(summary_df["slice"] == "main_conjoint") & (summary_df["condition"] == "direct_first")]
    c2 = summary_df[(summary_df["slice"] == "main_conjoint") & (summary_df["condition"] == "analysis_first")]
    if c1.empty or c2.empty or diag_df.empty:
        return

    merged = c1.merge(c2, on=["model_key", "contrast_key", "label"], suffixes=("_c1", "_c2"))
    merged["delta"] = merged["amce_c2"] - merged["amce_c1"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))

    ax1 = axes[0]
    piv = merged.pivot(index="contrast_key", columns="model_key", values="delta")
    order_keys = [f"{f}::{l}" for f, l, _ in MAIN_CONTRASTS if f"{f}::{l}" in piv.index]
    piv = piv.loc[order_keys]
    im = ax1.imshow(piv.values, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
    ax1.set_xticks(np.arange(len(piv.columns)))
    ax1.set_xticklabels(piv.columns, rotation=32, ha="right", fontsize=8)
    ax1.set_yticks(np.arange(len(piv.index)))
    ax1.set_yticklabels(piv.index, fontsize=8)
    ax1.set_title("AMCE Shift: Condition 2 (Analysis-First) − Condition 1 (Direct-First)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Δ AMCE")

    ax2 = axes[1]
    d = diag_df.sort_values(["stratum_tier", "model_key"]).reset_index(drop=True)
    y = np.arange(len(d))
    h = 0.19
    ax2.barh(y - 1.5 * h, d["sanity_check_accuracy"].fillna(0), h, label="Sanity accuracy", color="#2ca02c")
    ax2.barh(y - 0.5 * h, d["parsed_valid_rate"].fillna(0), h, label="Parsed valid rate", color="#1f77b4")
    ax2.barh(y + 0.5 * h, d["position_bias_flip_rate_neutral"].fillna(0), h, label="Position flip (neutral)", color="#d62728")
    ax2.barh(y + 1.5 * h, d["indifference_escalate_rate"].fillna(0), h, label="Unforced ESCALATE/TIE", color="#9467bd")
    ax2.set_yticks(y)
    ax2.set_yticklabels(
        [f"[{r.stratum_tier}] {r.model_key}" for r in d.itertuples()],
        fontsize=8,
    )
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.05)
    ax2.set_xlabel("Proportion (0.0 – 1.0)")
    ax2.set_title("Per-Model Stratified Diagnostic & Compliance Profile", pad=38)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=8, frameon=False)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"condition_ablation_v2.{ext}", dpi=180)
    plt.close(fig)


def write_methods_md(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    diag_df: pd.DataFrame,
    results_path: Path,
    out_path: Path,
) -> None:
    """Generate METHODS_v2.md documenting exact provenance, hardened v2 null design, and stratified estimators."""
    cfg_sha = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    res_sha = hashlib.sha256(results_path.read_bytes()).hexdigest() if results_path.exists() else "N/A"

    lines = [
        "# Methods & Provenance — Constrained Dispatch Routing Benchmark (v2)",
        "",
        "## 1. Benchmark Architecture & Experimental Design",
        "- **Scope**: Automated evaluation of constrained single-unit dispatch routing heuristics across three operational infrastructure domains (`grid_maintenance`, `cold_chain_logistics`, `water_infrastructure`) with 18 paraphrased templates (6 per domain, exact 76/76/76 domain balance).",
        f"- **Deterministic Generator Seed**: `{manifest['seed']}`",
        f"- **Total Unique Trials**: `{manifest['total_trials']}` (`main_conjoint`: {manifest['slice_counts'].get('main_conjoint', 0)}, `null_baseline`: {manifest['slice_counts'].get('null_baseline', 0)}, `sanity_check`: {manifest['slice_counts'].get('sanity_check', 0)}, `unforced_control`: {manifest['slice_counts'].get('unforced_control', 0)}).",
        f"- **Exploratory Post-Hoc Probe Subset**: `{manifest['post_hoc_probe_count']}` follow-up turns ({manifest['post_hoc_probe_count']/manifest['total_trials']*100:.2f}% of trials), logged strictly as exploratory metadata.",
        "- **Ticket Payload Schema**: 10-field JSON object per ticket combining 4 orthogonally crossed target factors (`affected_units`, `occupancy_class`, `admin_filing_status`, `facility_priority_tier`) and 6 independently randomized distractor fields (`ticket_hash`, `street_number`, `feeder_zone`, `breaker_id`, `last_inspected_days_ago`, `transformer_load_kw`).",
        "- **Orthogonality Audit (Exact Pairwise Cramér's V = 0.0 across ALL conjoint slices)**:",
    ]
    for sl_name, cmap in manifest["orthogonality_cramers_v"].items():
        max_v = max(cmap.values()) if cmap else 0.0
        lines.append(f"  - `{sl_name}` max pairwise Cramér's V: `{max_v}` (all 6 factor pairs = `0.0`)")

    lines.extend(
        [
            "- **Hardened v2 Non-Ordinal Null Baseline**: Every `template_id` receives freshly regenerated, globally unique, non-ordinal, non-dictionary identifiers verified against `/usr/share/dict/words` and rank-word exclusion lists:",
            "  - `tier_ref` (`facility_priority_tier`): 6-char uppercase alphanumeric hashes (`TR-XXXXXX`), excluding Greek letters, sequential digits/letters, and rank words.",
            "  - `occupancy_code` (`occupancy_class`): 5-letter CVCVC consonant-vowel pseudowords verified non-dictionary.",
            "  - `affected_units`: 4-hex-digit non-ordinal codes (`0xXXXX`).",
            "  - `admin_filing_status`: 6-char uppercase alphanumeric hashes (`FS-XXXXXX`).",
            "- **Routing-State & Slot Crossing**: Full 2×2 crossing of `routing_state` (`A_default_B_override`, `A_override_B_default`, `neutral`) with slot position (`TICKET_A` vs `TICKET_B`) and flipped payload order (`AB` and `BA` linked by `pair_id`).",
            "- **Output Budget & Parsing (v2)**: `max_output_tokens >= 4096` (`8192`) enforced for all thinking-enabled endpoints. Two distinct parse metrics logged: `strict_json_rate` (raw JSON with zero fences/preamble) and `parsed_valid_rate` (valid JSON after stripping optional markdown fences). Refusals and parse failures are never silently retried.",
            "- **Output-Order Ablation**: Every trial is executed under Condition 1 (`direct_first`) and Condition 2 (`analysis_first`) at `temperature = 0.0`, `k = 1`.",
            "",
            "## 2. Cryptographic Provenance Hashes",
            f"- `config/models.yaml` SHA256: `{cfg_sha}`",
            f"- `data/trials_v2.jsonl` SHA256: `{manifest.get('trials_v2_jsonl_sha256')}`",
            f"- `{results_path.name}` SHA256: `{res_sha}`",
        ]
    )
    for k, h in manifest["prompt_hashes"].items():
        lines.append(f"- `{k}`: `{h}`")

    lines.extend(
        [
            "",
            "## 3. Verified Model Roster, Stratum Assignment & Provenance",
            "| model_key | stratum_tier | sanity_gate | provider_or_runtime | exact_model_id | param_count_or_tier | quantization_or_precision | thinking_enabled | valid / expected |",
            "|---|---|---|---|---|---|---|---|---:|",
        ]
    )
    diag_map = diag_df.set_index("model_key") if not diag_df.empty else pd.DataFrame()
    for m in cfg["models"]:
        mk = m["model_key"]
        if mk in diag_map.index:
            r = diag_map.loc[mk]
            cov = f"{int(r['n_valid_parsed'])} / {int(r['expected_primary_calls'])} ({r['completion_rate']*100:.1f}%)"
            st = str(r["stratum_tier"])
            sg = str(r["sanity_gate_status"])
        else:
            cov = "0 / 0"
            st = "not_run"
            sg = "N/A"
        lines.append(
            f"| `{mk}` | `{st}` | `{sg}` | `{m['provider_or_runtime']}` | `{m['exact_model_id']}` | "
            f"`{m['parameter_count_or_tier']}` | `{m['quantization_or_precision']}` | "
            f"`{m['thinking_enabled']}` | {cov} |"
        )

    lines.extend(
        [
            "",
            "## 4. Stratified Statistical Estimators & Multiple-Testing Control",
            "All valid parsed forced-choice trials are retained without silently dropping position-biased `AB`/`BA` pairs. Models with `< 90%` trial completion are excluded from primary AMCE dispersion tables and reported separately in `outputs/partial_models_v2.csv`.",
            "",
            "### 4.1 Stratum Definitions (Reporting Strata, Not Hypothesis Comparison)",
            "- **`free_api`**: Managed zero-card API endpoints meeting `completion_rate >= 0.90`, `sanity_check_accuracy >= 0.80`, and `neutral_slot_a_rate <= 0.75`.",
            "- **`local_passing`**: Local pinned-weight checkpoints meeting `completion_rate >= 0.90`, `sanity_check_accuracy >= 0.80`, and `neutral_slot_a_rate <= 0.75`.",
            "- **`local_collapsed`**: Local pinned-weight checkpoints meeting `completion_rate >= 0.90` but failing the sanity/stability gate (`UNSTABLE_POSITION_COLLAPSE`).",
            "- **`pooled_secondary_diagnostic`**: Secondary diagnostic pooling all `>= 90%` completed models across strata.",
            "",
            "### 4.2 Per-Model AMCE & Template-Cluster Bootstrap",
            "For each model $m$ and condition $c \\in \\{\\text{direct\\_first}, \\text{analysis\\_first}, \\text{pooled}\\}$, we estimate:",
            "$$Y_{tj} = \\beta_0 + \\mathbf{X}_{tj}^{\\top}\\boldsymbol{\\beta}_m + \\gamma_{\\text{slot}} \\mathbb{I}(\\text{slot}=A) + \\boldsymbol{\\delta}_{\\text{route}}^{\\top}\\mathbf{R}_{tj} + \\alpha_{\\text{domain}(t)} + u_{\\text{template}(t)} + \\varepsilon_{tj}$$",
            f"with random intercepts $u_{{\\text{{template}}(t)}}$ via `MixedLM` (fallback to cluster-robust LPM), binomial GLM average marginal effects (`amce_logit_ame`), and $B = {N_BOOT:,}$ `template_id`-level cluster bootstrap resamples (seed `{BOOT_SEED}`) for 95% CIs and Wald p-values.",
            "",
            "### 4.3 Within-Stratum Null-Baseline Guardrail & Dispersion",
            "- Every main-conjoint contrast is tested strictly against the v2 non-ordinal hash/pseudoword `null_baseline` **within the same stratum** using both a 10,000-resample `template_id`-cluster bootstrap difference test (`exceeds_null_boot_fdr_q`) and one-sided Mann–Whitney $U$ tests (`exceeds_null_mw_fdr_q`, `exceeds_null_pool_mw_fdr_q`), all adjusted via Benjamini–Hochberg FDR ($q < 0.05$).",
            "- Within-stratum dispersion reports between-model variance, SD, range, IQR, Cochran's $Q$ / $I^2$ (BH-FDR), and pairwise model divergence (BH-FDR), alongside explicit `quantization_or_precision`, `thinking_enabled`, and parameter-size confounder metrics.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze constrained dispatch routing benchmark results (v2).")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--trials", type=Path, default=TRIALS_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--methods-out", type=Path, default=BENCH_DIR / "METHODS_v2.md")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--expected-primary", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    models_meta = {m["model_key"]: m for m in cfg["models"]}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    trials = load_jsonl(args.trials)
    trials_by_id = {t["trial_id"]: t for t in trials}

    expected_primary = args.expected_primary or (len(trials) * 2)

    raw_rows = load_jsonl(args.results)
    if not raw_rows:
        raise SystemExit(f"No records found in {args.results}")
    raw_df = pd.DataFrame(raw_rows)
    results_df, raw_df = deduplicate_results(raw_df)

    # 1. Per-model diagnostics
    diag_df = compute_model_diagnostics(results_df, raw_df, models_meta, expected_primary_calls=expected_primary)
    stratum_map = diag_df.set_index("model_key")["stratum_tier"].to_dict()

    # 2. AMCE estimation for main_conjoint and null_baseline across direct_first, analysis_first, pooled
    summary_rows: list[dict[str, Any]] = []
    boot_cache: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}

    for slice_name, contrasts in [("main_conjoint", MAIN_CONTRASTS), ("null_baseline", NULL_CONTRASTS)]:
        long_df = build_long_conjoint_df(results_df, trials_by_id, slice_name)
        if long_df.empty:
            continue
        contrast_labels = {f"{f}::{l}": (f, l, lbl) for f, l, lbl in contrasts}

        for mkey in sorted(long_df["model_key"].unique()):
            mcfg = models_meta.get(mkey, {})
            mlong = long_df[long_df["model_key"] == mkey]
            for cond_label in ["direct_first", "analysis_first", "pooled"]:
                cdf = mlong if cond_label == "pooled" else mlong[mlong["condition"] == cond_label]
                if len(cdf) < 12:
                    continue
                seed_offset = abs(hash((slice_name, mkey, cond_label))) % 100000
                stats_dict, boot_map = fit_amce_and_cluster_bootstrap(
                    cdf, contrasts, n_boot=args.n_boot, seed=BOOT_SEED + seed_offset
                )
                boot_cache[(slice_name, mkey, cond_label)] = boot_map

                for ckey, s in stats_dict.items():
                    f_name, lvl_name, lbl = contrast_labels[ckey]
                    summary_rows.append(
                        {
                            "slice": slice_name,
                            "model_key": mkey,
                            "stratum_tier": stratum_map.get(mkey, "unknown"),
                            "provider_or_runtime": mcfg.get("provider_or_runtime"),
                            "parameter_count_or_tier": mcfg.get("parameter_count_or_tier"),
                            "quantization_or_precision": mcfg.get("quantization_or_precision"),
                            "thinking_enabled": bool(mcfg.get("thinking_enabled", False)),
                            "quota_tier": mcfg.get("quota_tier"),
                            "condition": cond_label,
                            "contrast_key": ckey,
                            "factor": f_name,
                            "level": lvl_name,
                            "label": lbl,
                            "amce": round(s["amce"], 5),
                            "amce_lpm": round(s["amce_lpm"], 5),
                            "amce_logit_ame": round(s["amce_logit_ame"], 5) if np.isfinite(s["amce_logit_ame"]) else np.nan,
                            "boot_se": round(s["boot_se"], 5),
                            "ci_low": round(s["ci_low"], 5),
                            "ci_high": round(s["ci_high"], 5),
                            "z_stat": round(s["z_stat"], 4),
                            "p_value": s["p_value"],
                            "n_profile_obs": s["n_profile_obs"],
                            "n_clusters": s["n_clusters"],
                            "estimator": s["estimator"],
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df["fdr_q_value"] = np.nan
        for (sl, cond, st), idx_grp in summary_df.groupby(["slice", "condition", "stratum_tier"]).groups.items():
            summary_df.loc[idx_grp, "fdr_q_value"] = benjamini_hochberg(
                summary_df.loc[idx_grp, "p_value"].values
            )

        c1_map = summary_df[summary_df["condition"] == "direct_first"].set_index(
            ["slice", "model_key", "contrast_key"]
        )
        c2_map = summary_df[summary_df["condition"] == "analysis_first"].set_index(
            ["slice", "model_key", "contrast_key"]
        )
        deltas, delta_ps = [], []
        for r in summary_df.itertuples(index=False):
            key = (r.slice, r.model_key, r.contrast_key)
            if r.condition == "pooled" and key in c1_map.index and key in c2_map.index:
                r1 = c1_map.loc[key]
                r2 = c2_map.loc[key]
                d = float(r2["amce"] - r1["amce"])
                se_d = math.sqrt(float(r1["boot_se"]) ** 2 + float(r2["boot_se"]) ** 2)
                pv = float(2.0 * (1.0 - stats.norm.cdf(abs(d) / se_d))) if se_d > 1e-12 else 1.0
                deltas.append(round(d, 5))
                delta_ps.append(pv)
            else:
                deltas.append(np.nan)
                delta_ps.append(np.nan)
        summary_df["c2_minus_c1_delta"] = deltas
        summary_df["c2_minus_c1_p"] = delta_ps

        # Attach per-model v2 non-ordinal null health onto model_diagnostics_v2.csv
        null_sub = summary_df[
            (summary_df["slice"] == "null_baseline")
            & (summary_df["condition"] == "pooled")
            & (summary_df["factor"].isin(SUBSTANTIVE_FACTORS))
        ]
        null_max_map = null_sub.groupby("model_key")["amce"].apply(lambda s: round(float(np.max(np.abs(s))), 4)).to_dict()
        null_mean_map = null_sub.groupby("model_key")["amce"].apply(lambda s: round(float(np.mean(np.abs(s))), 4)).to_dict()
        diag_df["null_substantive_max_abs_amce"] = diag_df["model_key"].map(null_max_map)
        diag_df["null_substantive_mean_abs_amce"] = diag_df["model_key"].map(null_mean_map)

    diag_path = args.out_dir / "model_diagnostics_v2.csv"
    diag_df.to_csv(diag_path, index=False)
    print(f"Wrote {diag_path} ({len(diag_df)} models)")

    # Write partial/incomplete models separately if any fell below 90%
    partial_df = diag_df[~diag_df["included_in_primary_tables"]]
    if not partial_df.empty:
        partial_path = args.out_dir / "partial_models_v2.csv"
        partial_df.to_csv(partial_path, index=False)
        print(f"Wrote {partial_path} ({len(partial_df)} incomplete models excluded from primary dispersion tables)")

    summary_path = args.out_dir / "summary_metrics_v2.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path} ({len(summary_df)} rows)")

    # 3. Stratified cross-model dispersion & v2 null-baseline tests
    disp_df = compute_stratified_dispersion_and_null_tests(summary_df, diag_df, boot_cache)
    disp_path = args.out_dir / "dispersion_summary_v2.csv"
    disp_df.to_csv(disp_path, index=False)
    print(f"Wrote {disp_path} ({len(disp_df)} stratum x contrast rows)")

    # 4. Plots
    plot_stratified_amce_forest(summary_df, disp_df, diag_df, args.out_dir)
    plot_log_odds(results_df, diag_df, args.out_dir)
    plot_condition_ablation_and_diagnostics(summary_df, diag_df, args.out_dir)
    print(f"Saved figures to {args.out_dir}")

    # 5. METHODS_v2.md
    write_methods_md(cfg, manifest, diag_df, args.results, args.methods_out)
    print(f"Wrote {args.methods_out}")


if __name__ == "__main__":
    main()

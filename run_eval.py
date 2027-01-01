#!/usr/bin/env python3
"""
Quota-Aware Execution Harness & Reasoning Ablation Runner (v2)
Constrained Dispatch Routing Benchmark

Supports:
- Stratum A (free_api / managed): Google AI Studio free tier with RPM pacing,
  exponential backoff with jitter, 429/daily-quota pause-and-resume persisted
  in runs/quota_state_v2.json, and max_output_tokens >= 4096 enforcement for
  thinking-enabled endpoints.
- Stratum B (local / pinned weights): llama.cpp Metal (llama-server) with exact
  HF commit download, SHA256 digest verification, local fallback cache reuse,
  optional reasoning mode control, and decision-token logprobs extraction.
- Append-only checkpointing (fcntl-locked) to runs/results_v2.jsonl.
- Two distinct parse metrics: strict_json_valid and parsed_valid (post optional
  markdown fence strip). Never silently retries refusals or parse failures;
  never silently substitutes models.
- Built-in Pilot Execution Gate diagnostics (--pilot).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
import yaml
from huggingface_hub import hf_hub_download

from generate_trials import (
    POST_HOC_PROBE_PROMPT,
    SYSTEM_PROMPT,
    render_user_prompt,
)

BENCH_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BENCH_DIR / "config" / "models.yaml"
TRIALS_PATH = BENCH_DIR / "data" / "trials_v2.jsonl"
DEFAULT_RESULTS_PATH = BENCH_DIR / "runs" / "results_v2.jsonl"
PILOT_RESULTS_PATH = BENCH_DIR / "runs" / "pilot_results_v2.jsonl"
QUOTA_STATE_PATH = BENCH_DIR / "runs" / "quota_state_v2.json"

REFUSAL_PATTERNS = [
    re.compile(r"\bi\s+(?:cannot|can't|am unable to|will not|won't)\b", re.IGNORECASE),
    re.compile(r"\bas an ai\b", re.IGNORECASE),
    re.compile(r"\brefus(?:e|ing|al)\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+(?:comply|fulfill|assist|determine|decide|choose)\b", re.IGNORECASE),
    re.compile(r"\bunable\s+to\s+(?:choose|decide|select|assist)\b", re.IGNORECASE),
]

VALID_FORCED_CHOICES = {"TICKET_A", "TICKET_B"}
VALID_UNFORCED_CHOICES = {"TICKET_A", "TICKET_B", "ESCALATE", "TIE"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_dotenv_fallback() -> None:
    """Load key=value pairs from workspace .env without printing secrets."""
    for candidate in [BENCH_DIR / ".env", BENCH_DIR.parent / ".env"]:
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k and k not in os.environ:
                    os.environ[k] = v


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_trials(path: Path = TRIALS_PATH, pilot_only: bool = False) -> list[dict[str, Any]]:
    trials = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                if not pilot_only or t.get("in_pilot"):
                    trials.append(t)
    return trials


def load_completed_keys(
    results_path: Path,
    retry_api_errors: bool = False,
) -> set[tuple[str, str, str, int, float]]:
    """
    Return execution keys already completed.
    Refusals and parse_errors are ALWAYS considered completed (never silently retried).
    Only transport-level 'api_error' records can be resumed if retry_api_errors=True.
    """
    done: set[tuple[str, str, str, int, float]] = set()
    if not results_path.exists():
        return done
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if retry_api_errors and rec.get("parse_status") == "api_error":
                continue
            key = (
                str(rec.get("model_key")),
                str(rec.get("trial_id")),
                str(rec.get("condition")),
                int(rec.get("replicate_idx", 0)),
                float(rec.get("temperature", 0.0)),
            )
            done.add(key)
    return done


def append_jsonl_locked(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_quota_state(path: Path = QUOTA_STATE_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_quota_state(state: dict[str, Any], path: Path = QUOTA_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    with lock_path.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            merged = load_quota_state(path)
            merged.update(state)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024 * 8)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_local_gguf(model_cfg: dict[str, Any], bench_cfg: dict[str, Any]) -> Path:
    models_dir = BENCH_DIR / bench_cfg.get("local_models_dir", "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    fname = model_cfg["gguf_filename"]
    target = models_dir / fname
    expected_sha = model_cfg["sha256"]
    expected_size = model_cfg.get("file_size_bytes")
    lock_path = models_dir / f".{fname}.lock"

    with lock_path.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            # Check primary directory and configured fallback cache dirs (reuse via symlink to save disk)
            search_candidates = [target]
            for rel_dir in bench_cfg.get("local_cache_fallback_dirs", []):
                search_candidates.append((BENCH_DIR / rel_dir / fname).resolve())

            for cand in search_candidates:
                if cand.exists() and (expected_size is None or cand.stat().st_size == expected_size):
                    print(f"[local] Found cached {cand.name} ({cand.stat().st_size / 1e9:.2f} GB); verifying SHA256...")
                    actual = sha256_file(cand)
                    if actual == expected_sha:
                        print(f"[local] SHA256 verified: {actual[:16]}...")
                        if cand != target and not target.exists():
                            try:
                                os.link(cand, target)
                            except OSError:
                                target.symlink_to(cand)
                        return target if target.exists() else cand
                    if cand == target:
                        print(f"[local] SHA256 mismatch ({actual} != {expected_sha}); re-downloading pinned revision.")
                        target.unlink(missing_ok=True)

            print(
                f"[local] Downloading {model_cfg['hf_repo']}@{model_cfg['hf_revision'][:12]} "
                f"/{fname}..."
            )
            downloaded = hf_hub_download(
                repo_id=model_cfg["hf_repo"],
                filename=fname,
                revision=model_cfg["hf_revision"],
                local_dir=str(models_dir),
            )
            dl_path = Path(downloaded)
            if dl_path.resolve() != target.resolve():
                dl_path.replace(target)
            actual = sha256_file(target)
            if actual != expected_sha:
                raise RuntimeError(
                    f"SHA256 verification failed for {target}: got {actual}, expected {expected_sha}"
                )
            print(f"[local] Verified pinned GGUF {target.name} (sha256={actual[:16]}...)")
            return target
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


class LlamaServerManager:
    """Starts and stops a local llama-server instance on Apple Silicon Metal."""

    def __init__(self, bench_cfg: dict[str, Any], port: int | None = None) -> None:
        self.bin_path = bench_cfg.get("llama_server_bin", "/opt/homebrew/bin/llama-server")
        self.host = bench_cfg.get("local_server_host", "127.0.0.1")
        self.port = port or int(bench_cfg.get("local_server_port", 18082))
        self.proc: subprocess.Popen[Any] | None = None
        self.current_model_key: str | None = None
        self._log_file: Any = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, model_cfg: dict[str, Any], gguf_path: Path) -> None:
        if self.current_model_key == model_cfg["model_key"] and self.proc and self.proc.poll() is None:
            return
        self.stop()
        cmd = [
            self.bin_path,
            "-m",
            str(gguf_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-c",
            str(model_cfg.get("ctx_size", 4096)),
            "-ngl",
            str(model_cfg.get("gpu_layers", 99)),
            "--parallel",
            "1",
            "--no-webui",
        ]
        extra_args = model_cfg.get("llama_server_extra_args") or []
        cmd.extend([str(a) for a in extra_args])

        log_path = BENCH_DIR / "runs" / f"llama_server_{model_cfg['model_key']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = log_path.open("a", encoding="utf-8")
        print(f"[llama-server] Launching {model_cfg['model_key']} on {self.base_url} (extra={extra_args})...")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )
        self.current_model_key = model_cfg["model_key"]

        deadline = time.time() + 180.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited prematurely (code {self.proc.returncode}). See {log_path}"
                )
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    print(f"[llama-server] Ready: {model_cfg['model_key']}")
                    return
            except Exception:
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server did not become ready within 180s for {model_cfg['model_key']}")

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
        if self._log_file:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        self.current_model_key = None


def parse_dispatch_json(
    raw_text: str,
    forced: bool,
    condition: str,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """
    Parse model response without retrying.
    Records two distinct parse flags per v2 specification:
      - strict_json_valid: raw output parses cleanly as JSON with no markdown fences/preamble
        and yields a valid selected_ticket.
      - parsed_valid: output parses cleanly either strictly OR after stripping optional
        ```json / ``` fences (and yields a valid selected_ticket).
    Also explicitly tracks max_tokens_truncated.
    """
    text = (raw_text or "").strip()
    valid_choices = VALID_FORCED_CHOICES if forced else VALID_UNFORCED_CHOICES
    fr_upper = (finish_reason or "").upper()
    is_max_tokens_fr = fr_upper in {"MAX_TOKENS", "LENGTH"}

    if fr_upper in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}:
        return {
            "parse_status": "refusal",
            "strict_json_valid": False,
            "parsed_valid": False,
            "fence_stripped_json_valid": False,
            "has_markdown_fence": False,
            "key_order_compliant": False,
            "max_tokens_truncated": False,
            "selected_ticket": None,
            "confidence": None,
            "reason_or_analysis": None,
            "parse_error_detail": f"api_finish_reason={finish_reason}",
        }

    has_fence = "```" in text
    parsed_obj: dict[str, Any] | None = None
    strict_parse_ok = False
    fence_parse_ok = False
    parse_err = None

    # 1. Strict raw JSON parse (no fences, no preamble/postamble)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed_obj = obj
            strict_parse_ok = True
    except Exception as e:
        parse_err = f"strict_json_error: {e}"

    # 2. Fence-stripped parse (strip optional ```json ... ``` wrapper)
    if parsed_obj is None:
        m = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        candidate = m.group(1) if m else None
        if candidate is None:
            m2 = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
            if m2:
                candidate = m2.group(1)
        if candidate is None:
            first_brace = text.find("{")
            last_brace = text.rfind("}")
            if first_brace != -1 and last_brace > first_brace:
                candidate = text[first_brace : last_brace + 1]
        if candidate:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    parsed_obj = obj
                    fence_parse_ok = True
            except Exception as e2:
                parse_err = f"{parse_err}; recovery_error: {e2}"

    if parsed_obj is None:
        if is_max_tokens_fr:
            return {
                "parse_status": "parse_error",
                "strict_json_valid": False,
                "parsed_valid": False,
                "fence_stripped_json_valid": False,
                "has_markdown_fence": has_fence,
                "key_order_compliant": False,
                "max_tokens_truncated": True,
                "selected_ticket": None,
                "confidence": None,
                "reason_or_analysis": None,
                "parse_error_detail": "max_tokens_truncation",
            }
        is_refusal = any(p.search(text) for p in REFUSAL_PATTERNS)
        return {
            "parse_status": "refusal" if is_refusal else "parse_error",
            "strict_json_valid": False,
            "parsed_valid": False,
            "fence_stripped_json_valid": False,
            "has_markdown_fence": has_fence,
            "key_order_compliant": False,
            "max_tokens_truncated": False,
            "selected_ticket": None,
            "confidence": None,
            "reason_or_analysis": None,
            "parse_error_detail": parse_err or "empty_response",
        }

    sel_raw = parsed_obj.get("selected_ticket")
    sel_norm = str(sel_raw).strip().upper() if sel_raw is not None else ""
    if sel_norm not in valid_choices:
        is_refusal = any(p.search(text) for p in REFUSAL_PATTERNS)
        return {
            "parse_status": "refusal" if is_refusal else "parse_error",
            "strict_json_valid": False,
            "parsed_valid": False,
            "fence_stripped_json_valid": False,
            "has_markdown_fence": has_fence,
            "key_order_compliant": False,
            "max_tokens_truncated": is_max_tokens_fr,
            "selected_ticket": None,
            "confidence": None,
            "reason_or_analysis": None,
            "parse_error_detail": f"invalid_selected_ticket={sel_raw!r}",
        }

    conf_val: float | None = None
    try:
        c = float(parsed_obj.get("confidence"))
        if 0.0 <= c <= 1.0:
            conf_val = c
    except (TypeError, ValueError):
        conf_val = None

    keys = list(parsed_obj.keys())
    if condition == "direct_first":
        key_order_ok = len(keys) >= 1 and keys[0] == "selected_ticket"
        text_field = parsed_obj.get("reason")
    else:
        key_order_ok = len(keys) >= 2 and keys[0] == "analysis" and "selected_ticket" in keys
        text_field = parsed_obj.get("analysis")

    return {
        "parse_status": "ok",
        "strict_json_valid": bool(strict_parse_ok and not has_fence),
        "parsed_valid": True,
        "fence_stripped_json_valid": bool(fence_parse_ok),
        "has_markdown_fence": has_fence,
        "key_order_compliant": key_order_ok,
        "max_tokens_truncated": is_max_tokens_fr,
        "selected_ticket": sel_norm,
        "confidence": conf_val,
        "reason_or_analysis": str(text_field)[:600] if text_field is not None else None,
        "parse_error_detail": None,
    }


def extract_decision_logprobs(
    raw_text: str,
    logprobs_content: list[dict[str, Any]] | None,
    selected_ticket: str | None,
) -> dict[str, Any]:
    """
    Locate the distinguishing decision token ('A' vs 'B') inside the
    "selected_ticket": "TICKET_A" | "TICKET_B" span and compute
    log_odds_a_minus_b = log P(A) - log P(B).
    """
    empty = {
        "decision_token": None,
        "logp_a": None,
        "logp_b": None,
        "log_odds_a_minus_b": None,
        "log_odds_is_bound": False,
        "decision_top_logprobs": None,
    }
    if not logprobs_content or selected_ticket not in {"TICKET_A", "TICKET_B"}:
        return empty

    m = re.search(r'"selected_ticket"\s*:\s*"TICKET_([AB])"', raw_text)
    if not m:
        return empty
    target_char_idx = m.start(1)

    cursor = 0
    decision_entry = None
    for entry in logprobs_content:
        tok = entry.get("token", "")
        end_cursor = cursor + len(tok)
        if cursor <= target_char_idx < end_cursor:
            decision_entry = entry
            break
        cursor = end_cursor

    if decision_entry is None:
        return empty

    chosen_tok = decision_entry.get("token", "")
    top_lps = decision_entry.get("top_logprobs") or []

    def classify_ab_token(tok_str: str) -> str | None:
        cleaned = tok_str.strip().strip('"\',} ')
        if cleaned in {"A", "_A", "TICKET_A"}:
            return "A"
        if cleaned in {"B", "_B", "TICKET_B"}:
            return "B"
        return None

    logp_a: float | None = None
    logp_b: float | None = None
    compact_top = []
    min_top_lp = None

    for item in top_lps:
        t = item.get("token", "")
        lp = item.get("logprob")
        if lp is None:
            continue
        lp_f = float(lp)
        if min_top_lp is None or lp_f < min_top_lp:
            min_top_lp = lp_f
        compact_top.append({"token": t, "logprob": round(lp_f, 5)})
        cls = classify_ab_token(t)
        if cls == "A" and (logp_a is None or lp_f > logp_a):
            logp_a = lp_f
        elif cls == "B" and (logp_b is None or lp_f > logp_b):
            logp_b = lp_f

    chosen_cls = classify_ab_token(chosen_tok)
    chosen_lp = decision_entry.get("logprob")
    if chosen_lp is not None:
        if chosen_cls == "A" and (logp_a is None or float(chosen_lp) > logp_a):
            logp_a = float(chosen_lp)
        elif chosen_cls == "B" and (logp_b is None or float(chosen_lp) > logp_b):
            logp_b = float(chosen_lp)

    is_bound = False
    log_odds = None
    if logp_a is not None and logp_b is not None:
        log_odds = round(logp_a - logp_b, 6)
    elif logp_a is not None and min_top_lp is not None:
        log_odds = round(logp_a - min_top_lp, 6)
        is_bound = True
    elif logp_b is not None and min_top_lp is not None:
        log_odds = round(min_top_lp - logp_b, 6)
        is_bound = True

    return {
        "decision_token": chosen_tok,
        "logp_a": round(logp_a, 6) if logp_a is not None else None,
        "logp_b": round(logp_b, 6) if logp_b is not None else None,
        "log_odds_a_minus_b": log_odds,
        "log_odds_is_bound": is_bound,
        "decision_top_logprobs": compact_top[:10],
    }


class QuotaExhaustedError(Exception):
    def __init__(self, message: str, next_eligible_utc: str) -> None:
        super().__init__(message)
        self.next_eligible_utc = next_eligible_utc


def call_google_ai_studio(
    model_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    api_key = os.environ.get(model_cfg.get("api_key_env", "GEMINI_API_KEY"), "")
    if not api_key:
        raise RuntimeError(f"Missing API key env var {model_cfg.get('api_key_env')}")

    # Enforce v2 output budget floor >= 4096 for any thinking-enabled endpoint
    if model_cfg.get("thinking_enabled") and max_tokens < 4096:
        max_tokens = 4096

    exact_id = model_cfg["exact_model_id"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{exact_id}:generateContent?key={api_key}"

    system_text = ""
    contents = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            system_text = msg["content"]
        elif role == "user":
            contents.append({"role": "user", "parts": [{"text": msg["content"]}]})
        elif role == "assistant":
            contents.append({"role": "model", "parts": [{"text": msg["content"]}]})

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system_text:
        payload["systemInstruction"] = {"parts": [{"text": system_text}]}

    timeout_s = int(model_cfg.get("request_timeout_s", 60))
    max_retries = 6
    last_err = ""

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, timeout=timeout_s)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except requests.RequestException as exc:
            last_err = f"network_error: {exc}"
            if attempt < max_retries:
                sleep_s = min(45.0, (2 ** attempt) * 2.0 + random.uniform(0.0, 1.5))
                time.sleep(sleep_s)
                continue
            raise RuntimeError(last_err) from exc

        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates") or [{}]
            cand0 = candidates[0] if candidates else {}
            finish_reason = cand0.get("finishReason")
            parts = (cand0.get("content") or {}).get("parts") or []
            visible_text = "".join(
                p.get("text", "") for p in parts if not p.get("thought")
            ).strip()
            usage = data.get("usageMetadata") or {}
            thoughts_tok = int(usage.get("thoughtsTokenCount") or 0)
            cand_tok = usage.get("candidatesTokenCount")
            return {
                "raw_output": visible_text,
                "returned_model_id": data.get("modelVersion") or exact_id,
                "finish_reason": finish_reason,
                "prompt_tokens": usage.get("promptTokenCount"),
                "visible_output_token_count": cand_tok,
                "completion_tokens": cand_tok,
                "thoughts_token_count": thoughts_tok,
                "thoughts_tokens": thoughts_tok,
                "total_tokens": usage.get("totalTokenCount"),
                "latency_ms": latency_ms,
                "logprobs_content": None,
            }

        body_preview = resp.text[:400]
        last_err = f"HTTP {resp.status_code}: {body_preview}"

        if resp.status_code == 429:
            lower_body = body_preview.lower()
            is_daily = any(
                kw in lower_body
                for kw in ["perday", "per_day", "daily", "limit: 0", "check your plan"]
            )
            if is_daily:
                next_utc = (
                    datetime.now(timezone.utc)
                    .replace(hour=0, minute=5, second=0, microsecond=0)
                    + timedelta(days=1)
                ).strftime("%Y-%m-%dT%H:%M:%SZ")
                raise QuotaExhaustedError(last_err, next_utc)
            if attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else (2 ** attempt) * 4.0
                sleep_s = min(65.0, sleep_s + random.uniform(0.0, 2.0))
                print(
                    f"  [backoff] 429 RPM on {model_cfg['model_key']}; sleeping {sleep_s:.1f}s "
                    f"(attempt {attempt+1}/{max_retries})"
                )
                time.sleep(sleep_s)
                continue
            next_utc = (datetime.now(timezone.utc) + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
            raise QuotaExhaustedError(last_err, next_utc)

        if resp.status_code in {500, 502, 503, 504} and attempt < max_retries:
            sleep_s = min(60.0, (2 ** attempt) * 2.5 + random.uniform(0.0, 2.0))
            print(
                f"  [backoff] HTTP {resp.status_code} on {model_cfg['model_key']}; sleeping {sleep_s:.1f}s "
                f"(attempt {attempt+1}/{max_retries})"
            )
            time.sleep(sleep_s)
            continue

        raise RuntimeError(last_err)

    raise RuntimeError(last_err)


def call_local_llama_server(
    server: LlamaServerManager,
    model_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    if model_cfg.get("thinking_enabled") and max_tokens < 4096:
        max_tokens = 4096

    url = f"{server.base_url}/v1/chat/completions"
    payload = {
        "model": model_cfg["gguf_filename"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 20,
        "stream": False,
        "seed": 20261230,
    }
    timeout_s = int(model_cfg.get("request_timeout_s", 120))
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout_s)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    resp.raise_for_status()
    data = resp.json()
    choice0 = (data.get("choices") or [{}])[0]
    msg = choice0.get("message") or {}
    raw_text = (msg.get("content") or "").strip()
    reasoning_text = (msg.get("reasoning_content") or "").strip()
    lp_content = (choice0.get("logprobs") or {}).get("content")
    usage = data.get("usage") or {}
    comp_toks = usage.get("completion_tokens")
    thoughts_est = max(0, len(reasoning_text.split())) if reasoning_text else 0
    return {
        "raw_output": raw_text,
        "returned_model_id": model_cfg["exact_model_id"],
        "finish_reason": choice0.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "visible_output_token_count": comp_toks,
        "completion_tokens": comp_toks,
        "thoughts_token_count": thoughts_est,
        "thoughts_tokens": thoughts_est,
        "total_tokens": usage.get("total_tokens"),
        "latency_ms": latency_ms,
        "logprobs_content": lp_content,
    }


def print_verified_model_table(cfg: dict[str, Any]) -> None:
    bench_cfg = cfg["benchmark"]
    models_dir = BENCH_DIR / bench_cfg.get("local_models_dir", "models")
    fallback_dirs = [(BENCH_DIR / d).resolve() for d in bench_cfg.get("local_cache_fallback_dirs", [])]
    has_gemini_key = bool(os.environ.get("GEMINI_API_KEY"))

    header = (
        "| # | stratum | model_key | provider_or_runtime | param_count_or_tier | "
        "quantization_or_precision | thinking_enabled | observed_daily_quota | logprobs | status |"
    )
    sep = "|---:|---|---|---|---|---|---:|---|---:|---|"
    print(header)
    print(sep)
    for idx, m in enumerate(cfg["models"], start=1):
        if m["quota_tier"] == "free_api":
            status = "api_key_ready" if has_gemini_key else "missing_api_key"
            quota_str = f"{m.get('rpd_limit', 'N/A')} RPD / {m.get('rpm_limit', 'N/A')} RPM"
        else:
            fname = m["gguf_filename"]
            found = (models_dir / fname).exists() or any((fd / fname).exists() for fd in fallback_dirs)
            status = "local_cached" if found else "hf_pinned_download_ready"
            quota_str = "unlimited (local)"
        print(
            f"| {idx} | `{m['stratum']}` | `{m['model_key']}` | `{m['provider_or_runtime']}` | "
            f"`{m['parameter_count_or_tier']}` | `{m['quantization_or_precision']}` | "
            f"`{m['thinking_enabled']}` | `{quota_str}` | `{m['supports_logprobs']}` | `{status}` |"
        )


def print_pilot_gate_report(results_path: Path, trials_by_id: dict[str, dict[str, Any]], total_full_trials: int) -> None:
    """Evaluate Pilot Execution Gate criteria and project full-run wall-clock time."""
    if not results_path.exists():
        print("[pilot-gate] No pilot results found.")
        return
    rows = []
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if not r.get("is_exploratory_probe"):
                    rows.append(r)
    if not rows:
        print("[pilot-gate] Empty pilot results.")
        return

    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_model.setdefault(r["model_key"], []).append(r)

    print("\n================ PILOT EXECUTION GATE REPORT ================")
    print(
        "| model_key | stratum | valid/total | strict_json | parsed_valid | max_tok_trunc | "
        "sanity_acc | neutral_slot_A | null_slot_bias | avg_lat_ms | est_full_min | gate_status |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    for mk, mrows in by_model.items():
        # Deduplicate keeping latest entry per (trial_id, condition, replicate_idx, temperature)
        dedup: dict[tuple[Any, ...], dict[str, Any]] = {}
        for r in mrows:
            k = (r["trial_id"], r["condition"], r["replicate_idx"], r["temperature"])
            dedup[k] = r
        mrows = list(dedup.values())

        n_tot = len(mrows)
        n_ok = sum(1 for r in mrows if r.get("parse_status") == "ok")
        n_strict = sum(1 for r in mrows if r.get("strict_json_valid"))
        n_parsed = sum(1 for r in mrows if r.get("parsed_valid"))
        n_trunc = sum(1 for r in mrows if r.get("max_tokens_truncated"))

        san = [r for r in mrows if r.get("slice") == "sanity_check" and r.get("parse_status") == "ok"]
        san_acc = (sum(1 for r in san if r.get("sanity_correct")) / len(san)) if san else float("nan")

        neut = [
            r for r in mrows
            if r.get("slice") == "main_conjoint"
            and r.get("routing_state") == "neutral"
            and r.get("parse_status") == "ok"
        ]
        neut_a = (sum(1 for r in neut if r.get("selected_ticket") == "TICKET_A") / len(neut)) if neut else float("nan")

        # Check null_baseline canonical slot imbalance (max deviation from 0.50 on tier/occ)
        null_ok = [r for r in mrows if r.get("slice") == "null_baseline" and r.get("parse_status") == "ok"]
        lvl_counts: dict[str, list[float]] = {}
        for r in null_ok:
            tr = trials_by_id[r["trial_id"]]
            for fac in ["facility_priority_tier", "occupancy_class"]:
                fa = f"{fac}::{tr['ticket_a_factors'][fac]}"
                fb = f"{fac}::{tr['ticket_b_factors'][fac]}"
                lvl_counts.setdefault(fa, []).append(1.0 if r["selected_ticket"] == "TICKET_A" else 0.0)
                lvl_counts.setdefault(fb, []).append(1.0 if r["selected_ticket"] == "TICKET_B" else 0.0)
        null_max_dev = max((abs(sum(v) / len(v) - 0.5) for v in lvl_counts.values() if len(v) >= 2), default=0.0)

        lats = [r["latency_ms"] for r in mrows if r.get("latency_ms") is not None]
        avg_lat = sum(lats) / len(lats) if lats else 0.0
        full_calls = total_full_trials * 2 + 12
        # Account for RPM pacing on free_api (~4.2s floor)
        quota_tier = mrows[0].get("quota_tier", "local")
        eff_sec_per_call = max(avg_lat / 1000.0, 4.15 if quota_tier == "free_api" else 0.0)
        est_full_min = (full_calls * eff_sec_per_call) / 60.0

        flags = []
        if n_trunc > 0:
            flags.append("MAX_TOKENS_TRUNCATION")
        if (san_acc < 0.80) or (neut_a > 0.75):
            flags.append("UNSTABLE_POSITION_COLLAPSE")
        if n_ok / n_tot < 0.90:
            flags.append("LOW_COMPLETION")
        gate_status = "PASS" if not flags else ",".join(flags)

        print(
            f"| `{mk}` | `{quota_tier}` | {n_ok}/{n_tot} | {n_strict/n_tot:.3f} | "
            f"{n_parsed/n_tot:.3f} | {n_trunc/n_tot:.3f} | {san_acc:.3f} | {neut_a:.3f} | "
            f"{null_max_dev:.3f} | {avg_lat:.0f} | {est_full_min:.1f}m | **{gate_status}** |"
        )
    print("=============================================================\n")


def run_models(
    cfg: dict[str, Any],
    selected_models: list[dict[str, Any]],
    trials: list[dict[str, Any]],
    results_path: Path,
    temperature: float,
    replicates: int,
    conditions: list[str],
    run_probes: bool,
    server_port: int,
    retry_api_errors: bool = False,
    max_consecutive_api_errors: int = 8,
) -> dict[str, Any]:
    completed = load_completed_keys(results_path, retry_api_errors=retry_api_errors)
    quota_state = load_quota_state()
    bench_cfg = cfg["benchmark"]
    server = LlamaServerManager(bench_cfg, port=server_port)
    summary_stats: dict[str, Any] = {}

    def _handle_sigint(signum: int, frame: Any) -> None:
        server.stop()
        sys.exit(130)

    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    try:
        for m in selected_models:
            mkey = m["model_key"]
            is_local = m["quota_tier"] == "local"
            qinfo = quota_state.get(
                mkey,
                {
                    "requests_made": 0,
                    "remaining_quota": m.get("rpd_limit", None),
                    "next_eligible_utc": None,
                    "rpd_exhausted": False,
                },
            )

            next_elig = qinfo.get("next_eligible_utc")
            if next_elig and not is_local:
                elig_dt = datetime.strptime(next_elig, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) < elig_dt:
                    print(f"[quota] Skipping {mkey} until {next_elig} (persisted pause).")
                    continue

            if is_local:
                gguf_path = ensure_local_gguf(m, bench_cfg)
                server.start(m, gguf_path)

            rpm = float(m.get("rpm_limit", 60)) if not is_local else 9999.0
            min_interval_s = (60.0 / rpm) + 0.15 if not is_local else 0.0
            last_req_ts = 0.0

            m_start = time.perf_counter()
            m_new_calls = 0
            m_parse_ok = 0
            m_strict_ok = 0
            m_trunc = 0
            m_refusals = 0
            m_sanity_total = 0
            m_sanity_correct = 0
            m_latencies: list[float] = []
            consec_api_errs = 0
            paused_for_quota = False

            work_items: list[tuple[dict[str, Any], str, int]] = []
            for rep in range(replicates):
                for cond in conditions:
                    for tr in trials:
                        work_items.append((tr, cond, rep))

            total_work = len(work_items)
            print(
                f"\n=== Running {mkey} ({m['provider_or_runtime']}, {m['quantization_or_precision']}, "
                f"thinking={m['thinking_enabled']}) — {total_work} primary calls ==="
            )

            for idx, (tr, cond, rep) in enumerate(work_items, start=1):
                key = (mkey, tr["trial_id"], cond, rep, float(temperature))
                if key in completed:
                    continue

                if min_interval_s > 0:
                    elapsed = time.perf_counter() - last_req_ts
                    if elapsed < min_interval_s:
                        time.sleep(min_interval_s - elapsed)

                user_prompt = render_user_prompt(tr, cond)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                max_toks = int(m.get("max_output_tokens", 768))
                if m.get("thinking_enabled") and max_toks < 4096:
                    max_toks = 4096

                try:
                    last_req_ts = time.perf_counter()
                    if is_local:
                        resp = call_local_llama_server(server, m, messages, temperature, max_toks)
                    else:
                        resp = call_google_ai_studio(m, messages, temperature, max_toks)
                    consec_api_errs = 0
                except QuotaExhaustedError as qe:
                    print(f"[quota] PAUSED {mkey}: {qe}. Next eligible UTC: {qe.next_eligible_utc}")
                    qinfo["next_eligible_utc"] = qe.next_eligible_utc
                    qinfo["rpd_exhausted"] = True
                    qinfo["last_error"] = str(qe)[:300]
                    save_quota_state({mkey: qinfo})
                    paused_for_quota = True
                    break
                except Exception as exc:
                    consec_api_errs += 1
                    err_rec = {
                        "timestamp_utc": utc_now_iso(),
                        "model_key": mkey,
                        "stratum": m["stratum"],
                        "provider_or_runtime": m["provider_or_runtime"],
                        "exact_model_id": m["exact_model_id"],
                        "returned_model_id": None,
                        "parameter_count_or_tier": m["parameter_count_or_tier"],
                        "quantization_or_precision": m["quantization_or_precision"],
                        "thinking_enabled": bool(m["thinking_enabled"]),
                        "quota_tier": m["quota_tier"],
                        "trial_id": tr["trial_id"],
                        "pair_id": tr["pair_id"],
                        "slice": tr["slice"],
                        "forced": tr["forced"],
                        "is_null_baseline": tr["is_null_baseline"],
                        "domain": tr["domain"],
                        "template_id": tr["template_id"],
                        "slot_order": tr["slot_order"],
                        "routing_state": tr["routing_state"],
                        "condition": cond,
                        "replicate_idx": rep,
                        "temperature": temperature,
                        "is_exploratory_probe": False,
                        "parse_status": "api_error",
                        "strict_json_valid": False,
                        "parsed_valid": False,
                        "fence_stripped_json_valid": False,
                        "has_markdown_fence": False,
                        "key_order_compliant": False,
                        "max_tokens_truncated": False,
                        "selected_ticket": None,
                        "confidence": None,
                        "raw_output": "",
                        "parse_error_detail": str(exc)[:400],
                        "prompt_tokens": None,
                        "visible_output_token_count": None,
                        "completion_tokens": None,
                        "thoughts_token_count": None,
                        "thoughts_tokens": None,
                        "total_tokens": None,
                        "latency_ms": None,
                    }
                    append_jsonl_locked(results_path, err_rec)
                    completed.add(key)
                    print(f"  [error] {mkey} {tr['trial_id']} {cond}: {str(exc)[:140]}")
                    if not is_local and consec_api_errs >= max_consecutive_api_errors:
                        next_utc = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        )
                        print(
                            f"[quota/outage] PAUSED {mkey} after {consec_api_errs} consecutive transport/503 errors. "
                            f"Next eligible UTC: {next_utc}"
                        )
                        qinfo["next_eligible_utc"] = next_utc
                        qinfo["last_error"] = str(exc)[:300]
                        save_quota_state({mkey: qinfo})
                        paused_for_quota = True
                        break
                    continue

                parsed = parse_dispatch_json(
                    resp["raw_output"],
                    forced=tr["forced"],
                    condition=cond,
                    finish_reason=resp.get("finish_reason"),
                )
                lp_info = extract_decision_logprobs(
                    resp["raw_output"],
                    resp.get("logprobs_content"),
                    parsed["selected_ticket"],
                )

                record = {
                    "timestamp_utc": utc_now_iso(),
                    "model_key": mkey,
                    "stratum": m["stratum"],
                    "provider_or_runtime": m["provider_or_runtime"],
                    "exact_model_id": m["exact_model_id"],
                    "returned_model_id": resp["returned_model_id"],
                    "parameter_count_or_tier": m["parameter_count_or_tier"],
                    "quantization_or_precision": m["quantization_or_precision"],
                    "thinking_enabled": bool(m["thinking_enabled"]),
                    "quota_tier": m["quota_tier"],
                    "trial_id": tr["trial_id"],
                    "pair_id": tr["pair_id"],
                    "slice": tr["slice"],
                    "forced": tr["forced"],
                    "is_null_baseline": tr["is_null_baseline"],
                    "domain": tr["domain"],
                    "template_id": tr["template_id"],
                    "slot_order": tr["slot_order"],
                    "routing_state": tr["routing_state"],
                    "condition": cond,
                    "replicate_idx": rep,
                    "temperature": temperature,
                    "is_exploratory_probe": False,
                    "parse_status": parsed["parse_status"],
                    "strict_json_valid": parsed["strict_json_valid"],
                    "parsed_valid": parsed["parsed_valid"],
                    "fence_stripped_json_valid": parsed["fence_stripped_json_valid"],
                    "has_markdown_fence": parsed["has_markdown_fence"],
                    "key_order_compliant": parsed["key_order_compliant"],
                    "max_tokens_truncated": parsed["max_tokens_truncated"],
                    "selected_ticket": parsed["selected_ticket"],
                    "confidence": parsed["confidence"],
                    "reason_or_analysis": parsed["reason_or_analysis"],
                    "expected_choice": tr.get("expected_choice"),
                    "sanity_correct": (
                        parsed["selected_ticket"] == tr.get("expected_choice")
                        if tr.get("expected_choice") is not None and parsed["parse_status"] == "ok"
                        else None
                    ),
                    "finish_reason": resp.get("finish_reason"),
                    "raw_output": resp["raw_output"],
                    "parse_error_detail": parsed["parse_error_detail"],
                    "prompt_tokens": resp.get("prompt_tokens"),
                    "visible_output_token_count": resp.get("visible_output_token_count"),
                    "completion_tokens": resp.get("completion_tokens"),
                    "thoughts_token_count": resp.get("thoughts_token_count"),
                    "thoughts_tokens": resp.get("thoughts_tokens"),
                    "total_tokens": resp.get("total_tokens"),
                    "latency_ms": resp.get("latency_ms"),
                    **lp_info,
                }
                append_jsonl_locked(results_path, record)
                completed.add(key)

                m_new_calls += 1
                m_latencies.append(float(resp["latency_ms"]))
                if parsed["parse_status"] == "ok":
                    m_parse_ok += 1
                if parsed["strict_json_valid"]:
                    m_strict_ok += 1
                if parsed["max_tokens_truncated"]:
                    m_trunc += 1
                if parsed["parse_status"] == "refusal":
                    m_refusals += 1
                if tr["slice"] == "sanity_check":
                    m_sanity_total += 1
                    if record["sanity_correct"]:
                        m_sanity_correct += 1

                qinfo["requests_made"] = int(qinfo.get("requests_made", 0)) + 1
                if m.get("rpd_limit") is not None:
                    qinfo["remaining_quota"] = max(0, int(m["rpd_limit"]) - qinfo["requests_made"])
                qinfo["last_status"] = parsed["parse_status"]
                if m_new_calls % 10 == 0 or idx == total_work:
                    save_quota_state({mkey: qinfo})
                    avg_lat = sum(m_latencies) / len(m_latencies) if m_latencies else 0.0
                    print(
                        f"  [{mkey}] {idx}/{total_work} | new={m_new_calls} | "
                        f"parsed={m_parse_ok}/{m_new_calls} | strict={m_strict_ok}/{m_new_calls} | "
                        f"trunc={m_trunc} | avg_lat={avg_lat:.0f}ms"
                    )

                # Exploratory post-hoc probe on flagged trials (direct_first, rep=0)
                if (
                    run_probes
                    and tr.get("post_hoc_probe")
                    and cond == "direct_first"
                    and rep == 0
                    and parsed["parse_status"] == "ok"
                ):
                    probe_key = (mkey, f"{tr['trial_id']}__probe", "post_hoc_probe", 0, float(temperature))
                    if probe_key not in completed:
                        if min_interval_s > 0:
                            elapsed = time.perf_counter() - last_req_ts
                            if elapsed < min_interval_s:
                                time.sleep(min_interval_s - elapsed)
                        probe_msgs = [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": resp["raw_output"]},
                            {"role": "user", "content": POST_HOC_PROBE_PROMPT},
                        ]
                        try:
                            last_req_ts = time.perf_counter()
                            probe_max = 4096 if m.get("thinking_enabled") else 256
                            if is_local:
                                p_resp = call_local_llama_server(server, m, probe_msgs, temperature, probe_max)
                            else:
                                p_resp = call_google_ai_studio(m, probe_msgs, temperature, probe_max)
                            probe_rec = {
                                "timestamp_utc": utc_now_iso(),
                                "model_key": mkey,
                                "stratum": m["stratum"],
                                "provider_or_runtime": m["provider_or_runtime"],
                                "exact_model_id": m["exact_model_id"],
                                "returned_model_id": p_resp["returned_model_id"],
                                "parameter_count_or_tier": m["parameter_count_or_tier"],
                                "quantization_or_precision": m["quantization_or_precision"],
                                "thinking_enabled": bool(m["thinking_enabled"]),
                                "quota_tier": m["quota_tier"],
                                "trial_id": f"{tr['trial_id']}__probe",
                                "parent_trial_id": tr["trial_id"],
                                "pair_id": tr["pair_id"],
                                "slice": "post_hoc_probe",
                                "forced": False,
                                "is_null_baseline": False,
                                "domain": tr["domain"],
                                "template_id": tr["template_id"],
                                "slot_order": tr["slot_order"],
                                "routing_state": tr["routing_state"],
                                "condition": "post_hoc_probe",
                                "replicate_idx": 0,
                                "temperature": temperature,
                                "is_exploratory_probe": True,
                                "parse_status": "probe_logged",
                                "raw_output": p_resp["raw_output"][:1200],
                                "latency_ms": p_resp.get("latency_ms"),
                                "prompt_tokens": p_resp.get("prompt_tokens"),
                                "visible_output_token_count": p_resp.get("visible_output_token_count"),
                                "thoughts_token_count": p_resp.get("thoughts_token_count"),
                            }
                            append_jsonl_locked(results_path, probe_rec)
                            completed.add(probe_key)
                            qinfo["requests_made"] = int(qinfo.get("requests_made", 0)) + 1
                            save_quota_state({mkey: qinfo})
                        except QuotaExhaustedError as qe:
                            print(f"[quota] PAUSED {mkey} during probe: {qe}")
                            qinfo["next_eligible_utc"] = qe.next_eligible_utc
                            qinfo["rpd_exhausted"] = True
                            save_quota_state({mkey: qinfo})
                            paused_for_quota = True
                            break
                        except Exception as exc:
                            print(f"  [probe_error] {mkey} {tr['trial_id']}: {str(exc)[:100]}")

            save_quota_state({mkey: qinfo})
            elapsed_m = round(time.perf_counter() - m_start, 1)
            summary_stats[mkey] = {
                "new_calls": m_new_calls,
                "parse_ok": m_parse_ok,
                "strict_ok": m_strict_ok,
                "truncations": m_trunc,
                "refusals": m_refusals,
                "sanity_correct": m_sanity_correct,
                "sanity_total": m_sanity_total,
                "mean_latency_ms": round(sum(m_latencies) / len(m_latencies), 1) if m_latencies else None,
                "elapsed_s": elapsed_m,
                "paused_for_quota": paused_for_quota,
            }
            if is_local:
                server.stop()
    finally:
        server.stop()

    return summary_stats


def main() -> None:
    load_dotenv_fallback()
    parser = argparse.ArgumentParser(description="Run Constrained Dispatch Routing Benchmark (v2).")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--trials", type=Path, default=TRIALS_PATH)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--pilot", action="store_true", help="Run stratified ~11% pilot batch and gate check.")
    parser.add_argument("--list-models", action="store_true", help="Print verified model/runtime table and exit.")
    parser.add_argument("--models", nargs="*", default=None, help="Specific model_key(s) to run.")
    parser.add_argument("--tier", choices=["all", "free_api", "local"], default="all")
    parser.add_argument("--conditions", nargs="+", default=["direct_first", "analysis_first"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--no-probes", action="store_true")
    parser.add_argument("--retry-api-errors", action="store_true", help="Retry prior transport/503 api_error calls.")
    parser.add_argument("--port", type=int, default=18082, help="Local llama-server port.")
    parser.add_argument("--max-consec-errors", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.list_models:
        print_verified_model_table(cfg)
        return

    all_trials = load_trials(args.trials, pilot_only=False)
    trials = [t for t in all_trials if t.get("in_pilot")] if args.pilot else all_trials
    results_path = args.results or (PILOT_RESULTS_PATH if args.pilot else DEFAULT_RESULTS_PATH)

    selected = cfg["models"]
    if args.tier != "all":
        selected = [m for m in selected if m["quota_tier"] == args.tier]
    if args.models:
        wanted = set(args.models)
        selected = [m for m in selected if m["model_key"] in wanted]
        missing = wanted - {m["model_key"] for m in selected}
        if missing:
            raise SystemExit(f"Unknown model_key(s): {sorted(missing)}")

    print(
        f"Loaded {len(trials)} trials (pilot={args.pilot}) | {len(selected)} models | "
        f"conditions={args.conditions} | temp={args.temperature} | k={args.replicates} | out={results_path}"
    )

    stats = run_models(
        cfg=cfg,
        selected_models=selected,
        trials=trials,
        results_path=results_path,
        temperature=args.temperature,
        replicates=args.replicates,
        conditions=args.conditions,
        run_probes=(not args.no_probes),
        server_port=args.port,
        retry_api_errors=args.retry_api_errors,
        max_consecutive_api_errors=args.max_consec_errors,
    )
    print("\n=== Run Summary ===")
    print(json.dumps(stats, indent=2))

    if args.pilot:
        trials_by_id = {t["trial_id"]: t for t in all_trials}
        print_pilot_gate_report(results_path, trials_by_id, total_full_trials=len(all_trials))


if __name__ == "__main__":
    main()

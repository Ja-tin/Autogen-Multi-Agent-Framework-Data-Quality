# pipeline.py
# Implements the paper's 6-step algorithm:
#
#   Step 1 — Load HMDA data via data_loader.py (Dask)
#   Step 2 — Build statistical profile: compute μj, σj per column
#   Step 3 — Hybrid scoring: A(xi) = α·f_stat(xi) + (1-α)·f_llm(xi)
#   Step 4 — Cluster flagged records with KMeans
#   Step 5 — Run AutoGen agents (agents.py)
#   Step 6 — Save results to /results

import json
import asyncio
import math
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from openai import AsyncOpenAI

from config import (
    OPENAI_API_KEY, OPENAI_MODEL,
    ALPHA, ANOMALY_THRESHOLD, N_CLUSTERS,
    NUMERIC_COLS, ALL_COLS, RESULTS_DIR,
)
from data_loader import load_dataframe
from agents import run_all_agents

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — STATISTICAL PROFILE
#  Paper: "Preprocess & profile D: Compute μj, σj"
# ─────────────────────────────────────────────────────────────────────────────

def build_profile(df: pd.DataFrame) -> dict:
    profile = {}
    for col in NUMERIC_COLS:
        if col in df.columns:
            s = df[col].dropna()
            if len(s) > 1:
                profile[col] = {
                    "mean": float(s.mean()),
                    "std":  float(s.std()),
                    "p25":  float(s.quantile(0.25)),
                    "p75":  float(s.quantile(0.75)),
                }
    return profile


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3A — STATISTICAL SCORE  f_stat(xi)
#  Z-score aggregated across numeric fields, normalised to [0, 1].
# ─────────────────────────────────────────────────────────────────────────────

def _f_stat(record: dict, profile: dict) -> float:
    scores = []
    for col, stats in profile.items():
        val = record.get(col)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        std = stats["std"]
        if std > 0:
            z = abs((float(val) - stats["mean"]) / std)
            scores.append(min(z / 5.0, 1.0))
    return float(np.mean(scores)) if scores else 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3B — SEMANTIC SCORE  f_llm(xi)
#  Paper: "searches OpenAI models for semantic anomalies to detect
#          contextual disparities in each loan record."
# ─────────────────────────────────────────────────────────────────────────────

async def _f_llm(record: dict, client: AsyncOpenAI) -> tuple[float, str]:
    fields = {
        k: v for k, v in record.items()
        if k in ALL_COLS
        and v is not None
        and not (isinstance(v, float) and math.isnan(v))
    }

    prompt = (
        "You are a senior mortgage data quality auditor.\n"
        "Assess whether this HMDA loan record contains data errors or implausible values.\n\n"
        "Known anomaly patterns:\n"
        "- Loan amount >> property value (effective LTV > 100%)\n"
        "- Near-zero income with large loan\n"
        "- Interest rate outside 1%-15%\n"
        "- DTI above 65%\n"
        "- Loan term not in (60,120,180,240,300,360) months\n\n"
        f"Record:\n{json.dumps(fields, default=str)}\n\n"
        "Respond ONLY with valid JSON, no markdown:\n"
        '{"anomaly_probability": <0.0-1.0>, "reason": "<one sentence>"}'
    )

    try:
        resp = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=100,
        )
        raw    = resp.choices[0].message.content.strip()
        raw    = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        return float(parsed["anomaly_probability"]), str(parsed.get("reason", ""))
    except Exception as e:
        return 0.3, f"parse_error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — HYBRID SCORING
#  Paper formula: A(xi) = α·f_stat(xi) + (1−α)·f_llm(xi)
# ─────────────────────────────────────────────────────────────────────────────

async def score_records(df: pd.DataFrame, profile: dict, log=print) -> pd.DataFrame:
    client  = AsyncOpenAI(api_key=OPENAI_API_KEY)
    records = df.to_dict(orient="records")

    log("  [scoring] Computing f_stat (z-scores)...")
    stat_scores = [_f_stat(r, profile) for r in records]

    log(f"  [scoring] Computing f_llm for {len(records)} records (async batches of 20)...")
    sem_scores, reasons = [], []

    for i in range(0, len(records), 20):
        batch   = records[i : i + 20]
        results = await asyncio.gather(*[_f_llm(r, client) for r in batch])
        for prob, reason in results:
            sem_scores.append(prob)
            reasons.append(reason)
        done = min(i + 20, len(records))
        log(f"  [scoring] {done}/{len(records)} scored...", end="\r")

    await client.close()
    log("")

    # Paper formula
    a_scores = [ALPHA * s + (1 - ALPHA) * l
                for s, l in zip(stat_scores, sem_scores)]

    out = df.copy()
    out["stat_score"]     = stat_scores
    out["semantic_score"] = sem_scores
    out["anomaly_score"]  = a_scores
    out["llm_reason"]     = reasons
    out["flagged"]        = out["anomaly_score"] >= ANOMALY_THRESHOLD

    nf = int(out["flagged"].sum())
    log(f"  [scoring] Done — {nf}/{len(out)} records flagged (τ={ANOMALY_THRESHOLD})")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — CLUSTER ANOMALIES
#  Paper: "Cluster S into C = {Ck} using g"
# ─────────────────────────────────────────────────────────────────────────────

def cluster_anomalies(scored_df: pd.DataFrame, log=print) -> dict:
    flagged = scored_df[scored_df["flagged"]].copy()
    if flagged.empty:
        log("  [cluster] No flagged records to cluster.")
        return {}

    feat_cols = [c for c in NUMERIC_COLS if c in flagged.columns] + ["anomaly_score"]
    X         = flagged[feat_cols].fillna(0).values
    X_sc      = StandardScaler().fit_transform(X)

    k  = min(N_CLUSTERS, len(flagged))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    flagged = flagged.copy()
    flagged["cluster"] = km.fit_predict(X_sc)

    clusters = {
        f"cluster_{int(label)}": flagged[flagged["cluster"] == label].to_dict(orient="records")
        for label in sorted(flagged["cluster"].unique())
    }

    sizes = {k: len(v) for k, v in clusters.items()}
    log(f"  [cluster] {len(flagged)} flagged records → {k} clusters: {sizes}")
    return clusters


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 — SAVE RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def save_results(scored_df: pd.DataFrame, rules: list, audit: str) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_p   = RESULTS_DIR / f"flagged_{ts}.csv"
    rules_p = RESULTS_DIR / f"rules_{ts}.json"
    audit_p = RESULTS_DIR / f"audit_{ts}.txt"

    scored_df.to_csv(csv_p, index=False)
    rules_p.write_text(json.dumps(rules, indent=2))
    audit_p.write_text(audit)

    return {"csv": str(csv_p), "rules": str(rules_p), "audit": str(audit_p)}


# ─────────────────────────────────────────────────────────────────────────────
#  FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

async def run_pipeline(log=print) -> dict:
    sep = "─" * 52

    log(f"\n{sep}")
    log("  STEP 1 — LOAD HMDA DATA")
    log(sep)
    df = load_dataframe()

    log(f"\n{sep}")
    log("  STEP 2 — BUILD STATISTICAL PROFILE")
    log(sep)
    profile = build_profile(df)
    log(f"  [profile] {len(profile)} columns profiled")
    for col, stats in profile.items():
        log(f"    {col:<40} mean={stats['mean']:.1f}  std={stats['std']:.1f}")

    log(f"\n{sep}")
    log(f"  STEP 3 — HYBRID ANOMALY SCORING")
    log(f"  Formula: A(x) = {ALPHA}×f_stat + {1-ALPHA}×f_llm")
    log(sep)
    scored_df = await score_records(df, profile, log)

    log(f"\n{sep}")
    log("  STEP 4 — CLUSTER ANOMALIES (KMeans)")
    log(sep)
    clusters = cluster_anomalies(scored_df, log)

    log(f"\n{sep}")
    log("  STEP 5 — AUTOGEN MULTI-AGENT PIPELINE")
    log("  Coordinator → RuleGenAgent → AuditAgent")
    log(sep)
    rules, audit = await run_all_agents(clusters, scored_df, log)

    log(f"\n{sep}")
    log("  STEP 6 — SAVE RESULTS")
    log(sep)
    paths = save_results(scored_df, rules, audit)
    for label, path in paths.items():
        log(f"  [{label}] {path}")

    nf = int(scored_df["flagged"].sum())
    summary = {
        "total":           len(scored_df),
        "flagged":         nf,
        "flag_rate_pct":   round(nf / len(scored_df) * 100, 1),
        "clusters":        len(clusters),
        "rules_generated": len(rules),
        "paths":           paths,
    }
    return summary
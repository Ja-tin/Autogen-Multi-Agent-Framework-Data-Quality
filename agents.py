# agents.py
# All 4 AutoGen agents using autogen-agentchat v0.4 (Python 3.12 compatible).
# API key and model name come from config.py which reads from .env only.
#
# Paper Section III.A agents:
#   1. Coordinator   — analyses clusters, produces action plan
#   2. Validator     — checks records for quantitative violations
#   3. RuleGenAgent  — generates executable Pandas validation rules
#   4. AuditAgent    — writes human-readable compliance report

import json
import math
from datetime import datetime

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from config import OPENAI_API_KEY, OPENAI_MODEL, ALPHA, ANOMALY_THRESHOLD, NUMERIC_COLS


def _make_client() -> OpenAIChatCompletionClient:
    """
    Creates an OpenAI model client.
    API key and model name come exclusively from .env via config.py.
    """
    return OpenAIChatCompletionClient(
        model=OPENAI_MODEL,
        api_key=OPENAI_API_KEY,
    )


async def _ask(system_message: str, task: str, agent_name: str) -> str:
    """
    Creates a fresh agent, runs it on one task, closes the client, returns text.
    Each agent gets its own client to avoid state bleed between calls.
    """
    client = _make_client()
    agent  = AssistantAgent(
        name=agent_name,
        model_client=client,
        system_message=system_message,
    )
    result = await agent.run(task=task)
    await client.close()

    # result.messages[-1] is the agent's final reply
    if result.messages:
        return result.messages[-1].content or ""
    return ""


def _parse_json(raw: str, fallback):
    """Strip markdown fences and parse JSON. Returns fallback on failure."""
    try:
        clean = raw.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(clean)
    except Exception:
        return fallback


def _cluster_summary(clusters: dict) -> str:
    """3 slim example records per cluster for agent context."""
    parts = []
    for name, records in clusters.items():
        slim = [
            {k: v for k, v in r.items()
             if k in NUMERIC_COLS + ["anomaly_score", "llm_reason"]
             and v is not None
             and not (isinstance(v, float) and math.isnan(v))}
            for r in records[:3]
        ]
        parts.append(
            f"\n{name} ({len(records)} records):\n"
            + json.dumps(slim, indent=2, default=str)
        )
    return "".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
#  AGENT 1 — COORDINATOR
#  Paper: "The Coordinator oversees execution of workflows, controls agent
#          dependencies, and guarantees fault-tolerant scaling."
# ─────────────────────────────────────────────────────────────────────────────
async def run_coordinator(clusters: dict, scored_df, log=print) -> dict:
    log("  [Coordinator] Analysing anomaly clusters...")

    n  = len(scored_df)
    nf = int(scored_df["flagged"].sum())
    top_reasons = (
        scored_df[scored_df["flagged"]]["llm_reason"]
        .value_counts().head(5).to_dict()
    )

    system = (
        "You are the Coordinator of a mortgage data quality pipeline. "
        "Analyse the anomaly cluster summary and produce a structured action plan. "
        "Respond ONLY with this JSON — no markdown, no prose outside the braces:\n"
        "{\n"
        '  "critical_issues": ["issue 1", "issue 2", "issue 3"],\n'
        '  "rule_gen_focus": "specific instruction for rule generation agent",\n'
        '  "audit_focus": "specific instruction for audit agent",\n'
        '  "priority_clusters": ["cluster_0"]\n'
        "}"
    )

    task = (
        f"Analyse this HMDA mortgage data quality run.\n\n"
        f"Total records: {n} | Flagged: {nf} ({nf/n*100:.1f}%)\n"
        f"Alpha: {ALPHA} | Threshold: {ANOMALY_THRESHOLD} | Model: {OPENAI_MODEL}\n"
        f"Clusters: {list(clusters.keys())}\n"
        f"Top anomaly reasons: {json.dumps(top_reasons, default=str)}\n\n"
        "Produce the coordinator JSON action plan."
    )

    raw  = await _ask(system, task, "Coordinator")
    plan = _parse_json(raw, {
        "critical_issues": [],
        "rule_gen_focus": "all anomaly types found in clusters",
        "audit_focus": "general compliance review",
        "priority_clusters": list(clusters.keys()),
    })

    log(f"  [Coordinator] Done — {len(plan.get('critical_issues', []))} critical issues identified")
    return plan


# ─────────────────────────────────────────────────────────────────────────────
#  AGENT 2 — VALIDATOR
#  Paper: "The Validation Agent identifies both conceptual and quantitative
#          anomalies."
# ─────────────────────────────────────────────────────────────────────────────
async def run_validator(records: list, log=print) -> list:
    log(f"  [Validator] Checking {len(records)} records for rule violations...")

    system = (
        "You are a mortgage data validation specialist with deep expertise in HMDA "
        "(Home Mortgage Disclosure Act) lending standards.\n\n"
        "Validate records for:\n"
        "- Range violations: CLTV > 100%, DTI > 65%, interest_rate outside 1-15%\n"
        "- Cross-field: very high loan_amount vs very low income\n"
        "- Structural: loan_term not in (60,120,180,240,300,360)\n"
        "- Categorical: invalid loan_type, action_taken, occupancy_type values\n\n"
        "Return ONLY a JSON list — no other text:\n"
        '[{"record_index": 0, "field": "combined_loan_to_value_ratio", '
        '"issue": "CLTV of 115 exceeds 100%", "severity": "high", '
        '"category": "range_violation"}]'
    )

    task = (
        f"Validate these {len(records)} HMDA mortgage records.\n\n"
        + json.dumps(records[:20], indent=2, default=str)
    )

    raw  = await _ask(system, task, "ValidationAgent")
    violations = _parse_json(raw, [])
    log(f"  [Validator] Found {len(violations)} violations")
    return violations


# ─────────────────────────────────────────────────────────────────────────────
#  AGENT 3 — RULE GENERATION AGENT
#  Paper: "employs LLM reasoning to generate predictive data validation rules
#          implemented as executable Pandas expressions and validated on
#          test folds."
# ─────────────────────────────────────────────────────────────────────────────
async def run_rule_gen(clusters: dict, coord_plan: dict, log=print) -> list:
    log("  [RuleGenAgent] Generating Pandas validation rules from clusters...")

    system = (
        "You are a mortgage data validation rule engineer.\n"
        "Given anomaly clusters from HMDA loan data, generate executable Pandas "
        "validation rules. Each rule catches a specific, recurring data problem.\n\n"
        "Return ONLY a JSON list — no markdown, no prose:\n"
        "[\n"
        "  {\n"
        '    "rule_name": "cltv_exceeds_maximum",\n'
        '    "description": "Flags loans where CLTV > 100%",\n'
        '    "pandas_expr": "df[pd.to_numeric(df[\'combined_loan_to_value_ratio\'], errors=\'coerce\') > 100]",\n'
        '    "severity": "high",\n'
        '    "expected_flag_rate": "~2-5%"\n'
        "  }\n"
        "]\n\n"
        "Rules must:\n"
        "- Use real HMDA column names\n"
        "- Be valid Pandas boolean index expressions on variable df\n"
        "- Not overlap each other\n"
        "Generate 5-8 distinct rules."
    )

    focus = coord_plan.get("rule_gen_focus", "all anomaly types")
    task  = (
        f"Coordinator focus: {focus}\n\n"
        f"Anomaly clusters:{_cluster_summary(clusters)}\n\n"
        "Generate the JSON rules list now."
    )

    raw   = await _ask(system, task, "RuleGenAgent")
    rules = _parse_json(raw, [])
    log(f"  [RuleGenAgent] Generated {len(rules)} validation rules")
    return rules


# ─────────────────────────────────────────────────────────────────────────────
#  AGENT 4 — AUDIT AGENT
#  Paper: "The audit agent generates human-readable findings that highlight
#          anomalies, extracted fields, rule performance and disparities."
# ─────────────────────────────────────────────────────────────────────────────
async def run_auditor(clusters: dict, rules: list, scored_df, log=print) -> str:
    log("  [AuditAgent] Writing compliance audit report...")

    system = (
        "You are a compliance audit report writer for financial data pipelines.\n"
        "Write a clear, structured audit report for HMDA mortgage data quality validation.\n\n"
        "Use exactly these section headers:\n"
        "## EXECUTIVE SUMMARY\n"
        "## ANOMALY BREAKDOWN\n"
        "## TOP RISK FIELDS\n"
        "## RULE PERFORMANCE\n"
        "## RECOMMENDATIONS\n\n"
        "Cite real numbers. Write for both technical and compliance audiences."
    )

    n  = len(scored_df)
    nf = int(scored_df["flagged"].sum())

    display_cols = [c for c in
                    ["loan_amount", "income", "interest_rate",
                     "combined_loan_to_value_ratio", "anomaly_score", "llm_reason"]
                    if c in scored_df.columns]

    top5 = (
        scored_df[scored_df["flagged"]]
        .nlargest(5, "anomaly_score")[display_cols]
        .fillna("N/A")
        .to_string()
    )

    task = (
        f"Write the full audit report for this HMDA validation run.\n\n"
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"Total records: {n} | Flagged: {nf} ({nf/n*100:.1f}%)\n"
        f"Threshold: {ANOMALY_THRESHOLD}\n"
        f"Scoring formula: A(x) = {ALPHA}×f_stat + {1-ALPHA}×f_llm  (model: {OPENAI_MODEL})\n"
        f"Clusters: { {k: len(v) for k, v in clusters.items()} }\n"
        f"Rules generated ({len(rules)}): {[r.get('rule_name','?') for r in rules]}\n\n"
        f"Top 5 most anomalous records:\n{top5}"
    )

    report = await _ask(system, task, "AuditAgent")
    log("  [AuditAgent] Report complete")
    return report


# ─────────────────────────────────────────────────────────────────────────────
#  ORCHESTRATOR — runs all agents in sequence (paper Figure 1)
# ─────────────────────────────────────────────────────────────────────────────
async def run_all_agents(clusters: dict, scored_df, log=print) -> tuple[list, str]:
    """
    Coordinator → RuleGenAgent → AuditAgent
    Returns (rules_list, audit_report_string)
    """
    coord_plan = await run_coordinator(clusters, scored_df, log)
    rules      = await run_rule_gen(clusters, coord_plan, log)
    audit      = await run_auditor(clusters, rules, scored_df, log)
    return rules, audit
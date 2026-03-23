# main.py ── FastAPI server + WebSocket chat handler
# Run: python main.py
# Opens: http://localhost:8000

import asyncio
import json
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

load_dotenv()

from pipeline import run_full_pipeline
from config import RESULTS_DIR, DATA_DIR, ANOMALY_THRESHOLD, ALPHA, OPENAI_MODEL

app = FastAPI(title="MortgageIQ — Data Quality Chatbot")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

FRONTEND = Path(__file__).parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

_jobs: dict = {}


# ── REST ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return FileResponse(str(FRONTEND / "index.html"))

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": OPENAI_MODEL,
        "alpha": ALPHA,
        "threshold": ANOMALY_THRESHOLD,
        "cached_data": [f.name for f in DATA_DIR.glob("*.csv")],
    }

@app.get("/results")
def list_results():
    if not RESULTS_DIR.exists():
        return {"files": []}
    return {"files": [
        {"name": f.name, "size_kb": round(f.stat().st_size / 1024, 1)}
        for f in sorted(RESULTS_DIR.iterdir(), reverse=True)
    ]}

@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    return _jobs.get(job_id, {"status": "not_found"})


# ── WebSocket Chat ────────────────────────────────────────────────────────────

async def _send(ws: WebSocket, type_: str, content: str, meta: dict = None):
    payload = {"type": type_, "content": content}
    if meta:
        payload["meta"] = meta
    await ws.send_json(payload)


@app.websocket("/ws/chat")
async def chat(ws: WebSocket):
    await ws.accept()
    await _send(ws, "assistant",
        "👋 Welcome to **MortgageIQ** — HMDA Data Quality Assistant\n\n"
        "I use the **AutoGen multi-agent framework** with hybrid anomaly scoring "
        f"(α={ALPHA} statistical + {1-ALPHA} semantic) on real HMDA mortgage data "
        "from the CFPB public API.\n\n"
        "**Quick start:** type `run` to fetch HMDA data and run the full pipeline.\n"
        "Type `help` to see all commands."
    )

    ctx = {"last_result": None}

    try:
        while True:
            data = await ws.receive_json()
            msg  = data.get("message", "").strip()
            cmd  = msg.lower()

            # ── help ──────────────────────────────────────────────────────────
            if cmd in ("help", "?"):
                await _send(ws, "assistant",
                    "**Available commands:**\n\n"
                    "| Command | Description |\n|---|---|\n"
                    "| `run` | Fetch HMDA API data + run full 6-step pipeline |\n"
                    "| `status` | Show current config and pipeline status |\n"
                    "| `top anomalies` | Top 10 flagged records by score |\n"
                    "| `clusters` | Anomaly cluster breakdown |\n"
                    "| `rules` | Generated Pandas validation rules |\n"
                    "| `report` | Full compliance audit report |\n"
                    "| `clean` | Data cleaning summary |\n"
                    "| `stats` | Dataset column statistics |\n"
                )

            # ── status ────────────────────────────────────────────────────────
            elif cmd == "status":
                r   = ctx["last_result"]
                cached = list(DATA_DIR.glob("*.csv"))
                await _send(ws, "assistant",
                    f"**Pipeline Config**\n\n"
                    f"- Model: `{OPENAI_MODEL}`\n"
                    f"- Scoring formula: `A(x) = {ALPHA}×f_stat + {1-ALPHA}×f_llm`\n"
                    f"- Anomaly threshold τ: `{ANOMALY_THRESHOLD}`\n"
                    f"- Cached HMDA data: `{'✓ ' + cached[0].name if cached else '✗ none'}`\n"
                    f"- Last run: `{'✓ complete' if r else '✗ not run yet'}`\n"
                    + (f"- Records scored: **{r['total']:,}** | "
                       f"Flagged: **{r['flagged']}** ({r['flag_rate']}%)" if r else "")
                )

            # ── run pipeline ──────────────────────────────────────────────────
            elif cmd in ("run", "start", "analyse", "analyze", "go"):
                job_id = str(uuid.uuid4())[:8]
                _jobs[job_id] = {"status": "running"}

                await _send(ws, "thinking",
                    f"🚀 Starting full pipeline (job `{job_id}`)…\n"
                    "Steps: **Fetch HMDA API → Profile → Score → Cluster → Agents → Report**"
                )

                # Stream step labels while pipeline runs
                STEPS = [
                    ("📡 Fetching HMDA data from CFPB API…",  1.0),
                    ("📊 Building statistical profile (μ, σ)…", 0.5),
                    ("🔢 Computing f_stat (z-scores)…",         0.8),
                    ("🤖 Computing f_llm (semantic scores)…",   2.0),
                    ("🔵 Clustering flagged records (KMeans)…", 0.8),
                    ("🧠 Coordinator agent analysing…",          1.5),
                    ("📏 RuleGenAgent generating rules…",        2.0),
                    ("📋 AuditAgent writing report…",            2.0),
                ]

                log_msgs = []

                def log(msg, end="\n"):
                    log_msgs.append(msg)

                async def stream_steps():
                    for label, delay in STEPS:
                        await _send(ws, "step", label)
                        await asyncio.sleep(delay)

                try:
                    result, _ = await asyncio.gather(
                        run_full_pipeline(log),
                        stream_steps(),
                    )
                    ctx["last_result"] = result
                    _jobs[job_id] = {"status": "complete", "result": result}

                    await _send(ws, "result",
                        f"✅ **Pipeline complete!** (job `{job_id}`)\n\n"
                        f"| Metric | Value |\n|---|---|\n"
                        f"| Records analysed | **{result['total']:,}** |\n"
                        f"| Anomalies flagged | **{result['flagged']}** "
                        f"({result['flag_rate']}%) |\n"
                        f"| Clusters found | **{result['clusters']}** |\n"
                        f"| Validation rules | **{result['rules_generated']}** |\n\n"
                        "Type `top anomalies`, `rules`, or `report` to explore.",
                        meta=result,
                    )
                except Exception as e:
                    _jobs[job_id] = {"status": "error", "error": str(e)}
                    await _send(ws, "error", f"Pipeline error: {str(e)}")

            # ── top anomalies ─────────────────────────────────────────────────
            elif "anomal" in cmd or cmd == "top":
                r = ctx["last_result"]
                if not r:
                    await _send(ws, "assistant",
                                "Run the pipeline first — type `run`.")
                    continue
                top = r.get("top_anomalies", [])
                lines = ["**Top Anomalous Records** (by hybrid score)\n"]
                for i, rec in enumerate(top, 1):
                    score  = rec.get("anomaly_score", "?")
                    reason = rec.get("llm_reason", "")
                    loan   = rec.get("loan_amount", "?")
                    rate   = rec.get("interest_rate", "?")
                    cltv   = rec.get("combined_loan_to_value_ratio", "?")
                    try:
                        score = f"{float(score):.3f}"
                    except Exception:
                        pass
                    lines.append(
                        f"**#{i}** — Score: `{score}`\n"
                        f"  Loan: `${loan}` | Rate: `{rate}%` | CLTV: `{cltv}%`\n"
                        f"  ⚠️ _{reason}_\n"
                    )
                await _send(ws, "assistant", "\n".join(lines))

            # ── clusters ──────────────────────────────────────────────────────
            elif "cluster" in cmd:
                r = ctx["last_result"]
                if not r:
                    await _send(ws, "assistant", "Run the pipeline first.")
                    continue
                sizes = r.get("cluster_sizes", {})
                lines = ["**Anomaly Clusters**\n\n"
                         "Each cluster groups records with similar error patterns.\n"]
                for name, count in sizes.items():
                    lines.append(f"- `{name}`: **{count}** records")
                await _send(ws, "assistant", "\n".join(lines))

            # ── rules ─────────────────────────────────────────────────────────
            elif "rule" in cmd:
                rule_files = sorted(RESULTS_DIR.glob("rules_*.json"), reverse=True)
                if not rule_files:
                    await _send(ws, "assistant",
                                "No rules yet. Run the pipeline first.")
                    continue
                rules = json.loads(rule_files[0].read_text())
                lines = [f"**Validation Rules** — `{rule_files[0].name}`\n"]
                for i, rule in enumerate(rules, 1):
                    sev   = rule.get("severity", "?")
                    badge = "🔴" if sev == "high" else "🟡" if sev == "medium" else "🟢"
                    lines.append(
                        f"**{i}. {rule.get('rule_name','?')}** {badge} `{sev}`\n"
                        f"_{rule.get('description','')}_\n"
                        f"```python\n{rule.get('pandas_expr','')}\n```\n"
                        f"Expected flag rate: `{rule.get('expected_flag_rate','?')}`\n"
                    )
                await _send(ws, "assistant", "\n".join(lines))

            # ── report ────────────────────────────────────────────────────────
            elif "report" in cmd or "audit" in cmd:
                audit_files = sorted(RESULTS_DIR.glob("audit_*.txt"), reverse=True)
                if not audit_files:
                    await _send(ws, "assistant",
                                "No report yet. Run the pipeline first.")
                    continue
                report = audit_files[0].read_text()
                await _send(ws, "assistant",
                    f"**Audit Report** — `{audit_files[0].name}`\n\n{report}")

            # ── clean ─────────────────────────────────────────────────────────
            elif "clean" in cmd:
                r = ctx["last_result"]
                if not r:
                    await _send(ws, "assistant", "Run the pipeline first.")
                    continue
                clean = r["total"] - r["flagged"]
                await _send(ws, "assistant",
                    f"**Data Cleaning Summary**\n\n"
                    f"- Total records scored: **{r['total']:,}**\n"
                    f"- 🔴 Flagged (anomalous): **{r['flagged']}** "
                    f"({r['flag_rate']}%)\n"
                    f"- ✅ Clean records: **{clean}** "
                    f"({round(100 - r['flag_rate'], 1)}%)\n\n"
                    f"The clean subset is any row where `flagged == False` "
                    f"in `results/flagged_*.csv`."
                )

            # ── stats ─────────────────────────────────────────────────────────
            elif "stat" in cmd:
                cached = list(DATA_DIR.glob("*.csv"))
                if not cached:
                    await _send(ws, "assistant",
                                "No data cached. Run `run` to fetch HMDA data first.")
                    continue
                import pandas as pd
                df = pd.read_csv(cached[0], dtype=str, nrows=2000)
                lines = [f"**Dataset Stats** — `{cached[0].name}`\n\n"
                         f"- Rows (sample): **{len(df):,}**\n"
                         f"- Columns: **{len(df.columns)}**\n\n"
                         "**Numeric column summaries:**\n"]
                for col in ["loan_amount","income","property_value",
                            "interest_rate","combined_loan_to_value_ratio"]:
                    if col in df.columns:
                        s = pd.to_numeric(df[col], errors="coerce").dropna()
                        if len(s):
                            lines.append(
                                f"- **{col}**: mean=`{s.mean():.0f}`, "
                                f"std=`{s.std():.0f}`, "
                                f"range=[`{s.min():.0f}`, `{s.max():.0f}`]"
                            )
                await _send(ws, "assistant", "\n".join(lines))

            # ── unknown ───────────────────────────────────────────────────────
            else:
                await _send(ws, "assistant",
                    f"I didn't understand `{msg}`.\n\nType `help` for all commands.")

    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    print("\n  MortgageIQ — HMDA Data Quality Chatbot")
    print("  → http://localhost:8000")
    print("  → API docs: http://localhost:8000/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
# run.py
# Single entry point. Run with: python run.py
# Validates config, runs the full pipeline, prints a final summary.

import asyncio
import json
import sys

from config import validate, OPENAI_MODEL, ALPHA, ANOMALY_THRESHOLD, SAMPLE_SIZE
from pipeline import run_pipeline


def print_banner():
    print("""
╔══════════════════════════════════════════════════════╗
║     HMDA Mortgage Data Quality Validation Pipeline   ║                                                     
╚══════════════════════════════════════════════════════╝""")
    print(f"  Model     : {OPENAI_MODEL}")
    print(f"  Formula   : A(x) = {ALPHA}×f_stat + {1-ALPHA}×f_llm")
    print(f"  Threshold : τ = {ANOMALY_THRESHOLD}")
    print(f"  Sample    : {SAMPLE_SIZE} records")
    print(f"  Dataset   : HMDA 2022 (CFPB public API)")


def print_summary(summary: dict):
    print("""
╔══════════════════════════════════════════════════════╗
║                   PIPELINE COMPLETE                  ║
╚══════════════════════════════════════════════════════╝""")
    print(f"  Records analysed  : {summary['total']:,}")
    print(f"  Anomalies flagged : {summary['flagged']}  ({summary['flag_rate_pct']}%)")
    print(f"  Clusters found    : {summary['clusters']}")
    print(f"  Rules generated   : {summary['rules_generated']}")
    print(f"\n  Output files:")
    for label, path in summary["paths"].items():
        print(f"    [{label}]  {path}")


async def main():
    print_banner()

    try:
        validate()
    except EnvironmentError as e:
        print(e)
        sys.exit(1)

    summary = await run_pipeline(log=print)
    print_summary(summary)


if __name__ == "__main__":
    asyncio.run(main())
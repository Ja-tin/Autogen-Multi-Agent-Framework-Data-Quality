# data_loader.py
# Fetches HMDA 2022 mortgage data from the official CFPB public API.
# Paper reference [27]: https://ffiec.cfpb.gov/data-publication/
#
# What happens when you run python run.py:
#   1. Checks if data/hmda_2022_CA.csv already exists (cache)
#   2. If not — hits CFPB API, streams CSV, saves to disk
#   3. Dask reads CSV in parallel 64MB chunks
#   4. Returns cleaned Pandas DataFrame of SAMPLE_SIZE records
#
# API columns confirmed from live response (99 total fields):
#   loan_amount, interest_rate, property_value, income,
#   debt_to_income_ratio, combined_loan_to_value_ratio,
#   loan_term, loan_type, loan_purpose, action_taken,
#   state_code, occupancy_type ... and 87 more

import math
import numpy as np
import pandas as pd
import dask.dataframe as dd
import requests

from config import (
    HMDA_STATE, HMDA_YEAR, HMDA_API_URL,
    CACHE_CSV, DATA_DIR, NUMERIC_COLS, SAMPLE_SIZE,
)


def _parse_dti(val) -> float:
    """
    HMDA stores DTI as range strings like '20%-<30%' → midpoint 25.0
    Also handles plain numeric strings. Returns NaN for Exempt/missing.
    """
    try:
        s = str(val).strip()
        if s in ("", "Exempt", "NA", "nan", "None", "na"):
            return np.nan
        s = s.replace("%", "").replace("<", "").replace(">", "").replace("=", "")
        if "-" in s:
            lo, hi = s.split("-")
            return (float(lo.strip()) + float(hi.strip())) / 2.0
        return float(s)
    except Exception:
        return np.nan


def fetch_hmda() -> None:
    """
    Downloads HMDA CSV from CFPB Data Browser API and caches to data/.
    
    URL used (confirmed working, no auth required):
      https://ffiec.cfpb.gov/v2/data-browser-api/view/csv
        ?states=CA&years=2022&actions_taken=1&limit=2000
    
    actions_taken=1  → originated loans only (cleanest subset)
    limit=2000       → avoid downloading hundreds of MB
    
    Safe to call multiple times — skips if cache already exists.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_CSV.exists():
        size_kb = CACHE_CSV.stat().st_size // 1024
        print(f"  [data] Cache exists: {CACHE_CSV.name} ({size_kb:,} KB) — skipping download")
        return

    # Add limit so we don't download the entire state (could be 500MB+)
    url = HMDA_API_URL + f"&limit={SAMPLE_SIZE * 6}"

    print(f"  [data] Downloading HMDA {HMDA_YEAR} — state: {HMDA_STATE}")
    print(f"  [data] URL: {url}")

    try:
        resp = requests.get(url, stream=True, timeout=120)
        resp.raise_for_status()

        chunks   = []
        received = 0

        for chunk in resp.iter_content(chunk_size=131072):  # 128KB chunks
            chunks.append(chunk)
            received += len(chunk)
            print(f"  [data] Downloaded {received // 1024:,} KB...", end="\r")

        raw = b"".join(chunks)
        CACHE_CSV.write_bytes(raw)
        print(f"\n  [data] Saved → {CACHE_CSV}  ({len(raw) // 1024:,} KB)")

    except requests.RequestException as e:
        raise RuntimeError(
            f"\n  [data] Download failed: {e}\n"
            f"  Tried URL: {url}\n"
            f"  Check internet connection or change HMDA_STATE in .env\n"
        )


def load_dataframe() -> pd.DataFrame:
    """
    Full data loading pipeline:
      1. fetch_hmda()  — download + cache CSV
      2. Dask reads CSV in parallel 64MB blocks (scalable to millions of rows)
      3. Coerce numeric columns, parse DTI ranges
      4. Drop rows where ALL numeric cols are null
      5. Return Pandas sample of exactly SAMPLE_SIZE records

    Returns: cleaned pd.DataFrame ready for profiling and scoring.
    """
    fetch_hmda()

    print(f"  [data] Reading with Dask (blocksize=64MB)...")

    ddf = dd.read_csv(
        str(CACHE_CSV),
        dtype=str,
        blocksize="64MB",
        assume_missing=True,
    )

    # Pull more than needed so we have enough after dropping nulls
    df = ddf.head(SAMPLE_SIZE * 4)

    if df.empty:
        raise RuntimeError(
            f"  [data] CSV loaded but DataFrame is empty.\n"
            f"  Check {CACHE_CSV} — may be malformed or empty response."
        )

    print(f"  [data] Columns in dataset ({len(df.columns)} total):")
    print(f"  [data]   {', '.join(df.columns[:15])}...")

    # ── Coerce numeric columns ────────────────────────────────────────────────
    for col in NUMERIC_COLS:
        if col not in df.columns:
            print(f"  [data] WARNING: expected column '{col}' not found — skipping")
            continue
        if col == "debt_to_income_ratio":
            df[col] = df[col].apply(_parse_dti)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Drop rows where ALL numeric cols are null ─────────────────────────────
    present_numeric = [c for c in NUMERIC_COLS if c in df.columns]
    df = df.dropna(subset=present_numeric, how="all")

    # ── Trim to exact sample size ─────────────────────────────────────────────
    df = df.head(SAMPLE_SIZE).reset_index(drop=True)

    print(f"  [data] {len(df):,} records loaded and ready")
    print(f"  [data] Numeric columns confirmed: {[c for c in NUMERIC_COLS if c in df.columns]}")

    return df
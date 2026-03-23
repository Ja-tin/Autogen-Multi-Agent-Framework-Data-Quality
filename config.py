# config.py
# Single source of truth for all configuration.
# Reads from .env — no secrets ever hardcoded here.

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── OpenAI ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ── Pipeline tuning ───────────────────────────────────────────────────────────
ANOMALY_THRESHOLD = float(os.getenv("ANOMALY_THRESHOLD", 0.50))
ALPHA             = float(os.getenv("ALPHA", 0.40))   # α in paper formula
SAMPLE_SIZE       = int(os.getenv("SAMPLE_SIZE", 200))
N_CLUSTERS        = int(os.getenv("N_CLUSTERS", 5))

# ── HMDA Dataset (paper reference [27]) ──────────────────────────────────────
# Official CFPB Data Browser API — free, no auth, no login
# Docs: https://ffiec.cfpb.gov/documentation/api/data-browser/
HMDA_STATE = os.getenv("HMDA_STATE", "CA")
HMDA_YEAR  = os.getenv("HMDA_YEAR", "2022")
HMDA_API_URL = (
    f"https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
    f"?states={HMDA_STATE}&years={HMDA_YEAR}&actions_taken=1"
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
CACHE_CSV   = DATA_DIR / f"hmda_{HMDA_YEAR}_{HMDA_STATE}.csv"

# ── HMDA column names (exact names returned by the API) ──────────────────────
NUMERIC_COLS = [
    "loan_amount",
    "income",
    "property_value",
    "interest_rate",
    "debt_to_income_ratio",
    "combined_loan_to_value_ratio",
    "loan_term",
]

CATEGORICAL_COLS = [
    "loan_type",
    "loan_purpose",
    "action_taken",
    "occupancy_type",
    "state_code",
]

ALL_COLS = NUMERIC_COLS + CATEGORICAL_COLS

# ── Validation on startup ─────────────────────────────────────────────────────
def validate():
    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("sk-your"):
        raise EnvironmentError(
            "\n\n  ERROR: OPENAI_API_KEY not set.\n"
            "  Edit .env and add your real key:\n"
            "  OPENAI_API_KEY=sk-...\n"
        )
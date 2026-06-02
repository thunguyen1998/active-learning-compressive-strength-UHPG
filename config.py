"""
Central configuration — edit this file to change paths, seeds, or AL settings.
"""
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
SEC_PATH = "data/2nd_data.xlsx"
ORG_PATH = "data/Origin_data.xlsx"
OUT_DIR  = "outputs"

# ── Features / Target ─────────────────────────────────────────────────────────
FEATURES = [
    "FA", "GGBS", "SF", "Fib", "SS", "Ms-SS",
    "SH", "M-SH", "B/A", "B/L", "Agg", "CT", "Age",
]
TARGET = "CS"

# ── Experiment settings ────────────────────────────────────────────────────────
BASE_SEED  = 42
N_SEEDS    = 20
N_RESTARTS = 2      # GPR optimizer restarts (increase for better fit)

# ── AL loop settings ──────────────────────────────────────────────────────────
VAL_SIZE   = 10     # samples from Origin held out for validation
SEC_SPLIT  = 0.30   # fraction of Secondary data held out as test set
MAX_ITERS  = 30     # maximum AL iterations
BATCH_SIZE = 1      # default batch size

# ── Batch-size sweep (for learning curve comparison) ──────────────────────────
BATCH_SIZES = [1, 2, 3, 5, 10]

# ── Strategies ────────────────────────────────────────────────────────────────
STRATEGIES = ["uncertainty", "greedy_x", "greedy_y", "random"]

# ── Plot aesthetics ───────────────────────────────────────────────────────────
COLORS = {
    "uncertainty": "#1f77b4",
    "greedy_x":    "#d62728",
    "greedy_y":    "#2ca02c",
    "random":      "#ff7f0e",
}
LABELS = {
    "uncertainty": "Uncertainty",
    "greedy_x":    "Greedy X",
    "greedy_y":    "Greedy Y",
    "random":      "Random",
}
MARKERS = {
    "uncertainty": "o",
    "greedy_x":    "s",
    "greedy_y":    "^",
    "random":      "D",
}

os.makedirs(OUT_DIR, exist_ok=True)
"""
Aggregate results across seeds and run statistical tests.
"""

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import wilcoxon


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean ± std of R2, MAE, RMSE, MAPE grouped by
    (Strategy, BatchSize, Iter, Split).
    """
    metrics = ["R2", "MAE", "RMSE", "MAPE"]
    agg = {m: ["mean", "std"] for m in metrics}
    summary = (
        df.groupby(["Strategy", "BatchSize", "Iter", "Split"])
        .agg(agg)
        .reset_index()
    )
    summary.columns = [
        "_".join(c).strip("_") for c in summary.columns
    ]
    return summary


def wilcoxon_tests(df: pd.DataFrame,
                   split: str = "Validation",
                   batch_size: int = 1) -> pd.DataFrame:
    """
    Pairwise Wilcoxon signed-rank test on the *final-iteration* R²
    for each seed, using the specified split and batch_size.

    Returns
    -------
    pd.DataFrame: strategy_A, strategy_B, statistic, p_value, significant
    """
    sub = df[(df["Split"] == split) & (df["BatchSize"] == batch_size)]

    # Final iteration per seed per strategy
    final = (
        sub.groupby(["Strategy", "Seed"])
        .apply(lambda g: g.loc[g["Iter"].idxmax(), "R2"])
        .reset_index(name="final_R2")
    )

    strategies = final["Strategy"].unique()
    rows = []

    for s_a, s_b in combinations(strategies, 2):
        a = final[final["Strategy"] == s_a]["final_R2"].values
        b = final[final["Strategy"] == s_b]["final_R2"].values
        if np.allclose(a, b):
            stat, p = np.nan, np.nan
        else:
            stat, p = wilcoxon(a, b)
        rows.append({
            "strategy_A":  s_a,
            "strategy_B":  s_b,
            "statistic":   round(stat, 4) if not np.isnan(stat) else np.nan,
            "p_value":     round(p,    6) if not np.isnan(p)    else np.nan,
            "significant": "Yes" if (not np.isnan(p) and p < 0.05) else "No",
        })

    return pd.DataFrame(rows)
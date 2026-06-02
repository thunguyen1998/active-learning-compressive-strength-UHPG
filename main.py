"""
Active Learning Benchmark — entry point.

Reproduces all results and figures from:
    "An Active Learning Framework for Modeling Compressive Strength of
     Concrete: A case study on Ultra-high Performance Geopolymer"

Run
---
    python main.py
"""

import os
import time
import numpy as np
import pandas as pd

from config import (OUT_DIR, N_SEEDS, BASE_SEED, BATCH_SIZE, BATCH_SIZES,
                    STRATEGIES, FEATURES)
from src.data_loader import load_and_validate, make_splits
from src.model import build_gpr
from src.al_loop import run_experiment, run_al_loop
from src.aggregation import summarise, wilcoxon_tests
from src.plotting import (plot_learning_curves, plot_batch_comparison,
                           plot_pca_tsne, plot_shap, plot_pdp)


def main():
    t0 = time.time()
    print("=" * 65)
    print(" Active Learning Benchmark — UHPGC Compressive Strength")
    print("=" * 65)

    # ── 1. Load data ───────────────────────────────────────────────
    sec_df, org_df = load_and_validate()

    # ── 2. Main experiment: 20 seeds × 4 strategies (batch=1) ─────
    print(f"\n[Phase 1] Main experiment  "
          f"({N_SEEDS} seeds × {len(STRATEGIES)} strategies × batch=1)")
    df_main = run_experiment(sec_df, org_df, batch_size=BATCH_SIZE)
    df_main.to_excel(os.path.join(OUT_DIR, "results_main.xlsx"), index=False)

    summary_main = summarise(df_main)
    summary_main.to_excel(os.path.join(OUT_DIR, "summary_main.xlsx"), index=False)

    # ── 3. Wilcoxon tests ──────────────────────────────────────────
    print("\n[Phase 2] Wilcoxon signed-rank tests")
    wdf = wilcoxon_tests(df_main, split="Validation", batch_size=BATCH_SIZE)
    wdf.to_excel(os.path.join(OUT_DIR, "wilcoxon_tests.xlsx"), index=False)
    print("\n" + wdf.to_string(index=False))

    # ── 4. Batch-size sweep ────────────────────────────────────────
    print(f"\n[Phase 3] Batch-size sweep  {BATCH_SIZES}")
    frames = [df_main]   # batch=1 already done
    for bs in BATCH_SIZES:
        if bs == BATCH_SIZE:
            continue
        print(f"  batch_size = {bs}")
        df_bs = run_experiment(sec_df, org_df, batch_size=bs)
        frames.append(df_bs)

    df_all     = pd.concat(frames, ignore_index=True)
    summary_all = summarise(df_all)
    df_all.to_excel(os.path.join(OUT_DIR, "results_all_batches.xlsx"), index=False)

    # ── 5. Plots ───────────────────────────────────────────────────
    print("\n[Phase 4] Plotting")

    # 5a. Learning curves — all strategies
    plot_learning_curves(summary_main, batch_size=BATCH_SIZE)

    # 5b. Batch comparison — Uncertainty & Greedy Y
    plot_batch_comparison(summary_all, split="Validation")

    # 5c. PCA & t-SNE — collect queried indices from seed 0
    queried_indices = _collect_queried_indices(sec_df, org_df, seed_idx=0)
    _, _, _, _, X_pool_raw, _, _, _, scaler = make_splits(
        sec_df, org_df, seed=BASE_SEED
    )
    # inverse-transform to get original feature space for PCA/t-SNE
    from sklearn.preprocessing import MinMaxScaler
    X_pool_original = scaler.inverse_transform(X_pool_raw)
    plot_pca_tsne(X_pool_original, queried_indices)

    # 5d. SHAP & PDP — train final Uncertainty model on seed 0
    (X_train, y_train, X_test, y_test,
     X_pool, y_pool, X_val, y_val, scaler) = make_splits(
        sec_df, org_df, seed=BASE_SEED
    )
    final_model = _train_final_uncertainty_model(
        X_train, y_train, X_pool, y_pool
    )
    plot_shap(final_model, X_train, feature_names=FEATURES)
    plot_pdp(final_model,  X_train, feature_names=FEATURES)

    # ── 6. Done ────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"All outputs saved to:  {OUT_DIR}/")
    print(f"Total time:            {(time.time()-t0)/60:.1f} min")
    print("=" * 65)


# ── helpers ────────────────────────────────────────────────────────────────────

def _collect_queried_indices(sec_df, org_df, seed_idx: int = 0) -> dict:
    """
    Re-run one seed and record query order for PCA/t-SNE visualisation.
    Returns {strategy: [pool_idx_iter1, pool_idx_iter2, ...]}
    """
    from src.strategies import STRATEGY_FNS
    from src.model import build_gpr

    seed = BASE_SEED + seed_idx
    (X_train, y_train, X_test, y_test,
     X_pool, y_pool, X_val, y_val, _) = make_splits(sec_df, org_df, seed)

    result = {}
    for strategy in STRATEGIES:
        rng       = np.random.default_rng(seed)
        fn        = STRATEGY_FNS[strategy]
        X_lab     = X_train.copy()
        y_lab     = y_train.copy()
        used      = np.zeros(len(X_pool), dtype=bool)
        order     = []

        for it in range(1, 6):   # only first 5 for visualisation
            avail = np.where(~used)[0]
            if not len(avail):
                break
            model = build_gpr(seed + it)
            model.fit(X_lab, y_lab)
            local = fn(model, X_pool[avail], X_lab, y_lab, None, 1, rng)
            g     = avail[local[0]]
            order.append(int(g))
            used[g] = True
            X_lab = np.vstack([X_lab, X_pool[g:g+1]])
            y_lab = np.concatenate([y_lab, y_pool[g:g+1]])

        result[strategy] = order

    return result


def _train_final_uncertainty_model(X_train, y_train, X_pool, y_pool):
    """Train Uncertainty model on full labeled set (train + all pool)."""
    from src.model import build_gpr
    X_all = np.vstack([X_train, X_pool])
    y_all = np.concatenate([y_train, y_pool])
    model = build_gpr(BASE_SEED)
    model.fit(X_all, y_all)
    return model


if __name__ == "__main__":
    main()
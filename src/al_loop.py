"""
Core active learning loop and experiment runner.
"""

import numpy as np
import pandas as pd

from config import (BASE_SEED, N_SEEDS, MAX_ITERS, BATCH_SIZE,
                    STRATEGIES, FEATURES, TARGET)
from src.data_loader import load_and_validate, make_splits
from src.model import build_gpr, compute_metrics
from src.strategies import STRATEGY_FNS


def run_al_loop(
    X_train:  np.ndarray,
    y_train:  np.ndarray,
    X_test:   np.ndarray,
    y_test:   np.ndarray,
    X_pool:   np.ndarray,
    y_pool:   np.ndarray,
    X_val:    np.ndarray,
    y_val:    np.ndarray,
    strategy: str,
    seed:     int,
    batch_size: int = BATCH_SIZE,
    max_iters:  int = MAX_ITERS,
) -> list[dict]:
    """
    Run one full AL loop for a given strategy and seed.

    No leakage: scaler was already applied upstream in make_splits().
    The model sees only X_train + queried pool points at each step.

    Returns
    -------
    List of dicts, one per (iteration, split) combination.
    Keys: Seed, Strategy, BatchSize, Iter, Split, R2, MAE, RMSE, MAPE
    """
    rng = np.random.default_rng(seed)
    strategy_fn = STRATEGY_FNS[strategy]

    X_labeled = X_train.copy()
    y_labeled = y_train.copy()
    used_pool = np.zeros(len(X_pool), dtype=bool)
    records   = []

    for it in range(1, max_iters + 1):
        avail = np.where(~used_pool)[0]
        if len(avail) < batch_size:
            break

        # Query
        chosen_local = strategy_fn(
            model     = _fit(X_labeled, y_labeled, seed + it),
            X_pool    = X_pool[avail],
            X_labeled = X_labeled,
            y_labeled = y_labeled,
            scaler    = None,   # data already scaled
            k         = batch_size,
            rng       = rng,
        )
        chosen_global = avail[chosen_local]
        used_pool[chosen_global] = True

        # Update labeled set
        X_labeled = np.vstack([X_labeled, X_pool[chosen_global]])
        y_labeled = np.concatenate([y_labeled, y_pool[chosen_global]])

        # Fit final model for this iteration
        model = _fit(X_labeled, y_labeled, seed + it)

        # Evaluate on both splits
        for split_name, X_eval, y_eval in [
            ("Test",       X_test, y_test),
            ("Validation", X_val,  y_val),
        ]:
            m = compute_metrics(y_eval, model.predict(X_eval))
            records.append({
                "Seed":      seed,
                "Strategy":  strategy,
                "BatchSize": batch_size,
                "Iter":      it,
                "Split":     split_name,
                **m,
            })

    return records


def _fit(X, y, seed):
    """Convenience: build and fit a fresh GPR."""
    gpr = build_gpr(seed)
    gpr.fit(X, y)
    return gpr


def run_experiment(sec_df, org_df, batch_size: int = BATCH_SIZE) -> pd.DataFrame:
    """
    Run all seeds × strategies for a given batch_size.

    Returns
    -------
    pd.DataFrame with columns:
        Seed, Strategy, BatchSize, Iter, Split, R2, MAE, RMSE, MAPE
    """
    all_records = []
    total = N_SEEDS * len(STRATEGIES)
    done  = 0

    for seed_idx in range(N_SEEDS):
        seed = BASE_SEED + seed_idx

        (X_train, y_train,
         X_test,  y_test,
         X_pool,  y_pool,
         X_val,   y_val,
         _) = make_splits(sec_df, org_df, seed)

        for strategy in STRATEGIES:
            done += 1
            print(f"  [{done:3d}/{total}]  seed={seed_idx:2d}  "
                  f"strategy={strategy:<12}  batch={batch_size}")

            records = run_al_loop(
                X_train, y_train,
                X_test,  y_test,
                X_pool,  y_pool,
                X_val,   y_val,
                strategy=strategy,
                seed=seed,
                batch_size=batch_size,
            )
            all_records.extend(records)

    return pd.DataFrame(all_records)
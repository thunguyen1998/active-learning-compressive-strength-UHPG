"""
All plotting functions.

Figures produced
----------------
1. Learning curves — all 4 strategies (R2, MAE, RMSE, MAPE) for Test & Validation
2. Learning curves — batch size comparison for Uncertainty & Greedy Y
3. PCA & t-SNE — queried sample visualisation (first 5 iterations)
4. SHAP beeswarm
5. PDP (partial dependence plots)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.inspection import partial_dependence
import shap

from config import (FEATURES, TARGET, OUT_DIR, COLORS, LABELS, MARKERS,
                    STRATEGIES, BATCH_SIZES, N_SEEDS)

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"]  = ["Times New Roman", "DejaVu Serif"]


# ── 1. Learning curves — all strategies ───────────────────────────────────────

def plot_learning_curves(summary: pd.DataFrame,
                         batch_size: int = 1,
                         save_dir: str = OUT_DIR):
    """2×2 grid: R², MAE, RMSE, MAPE for Test and Validation splits."""
    metric_cfg = [
        ("R2",   r"$R^2$",      r"$R^2$"),
        ("MAE",  "MAE (MPa)",   "MAE"),
        ("RMSE", "RMSE (MPa)",  "RMSE"),
        ("MAPE", "MAPE (%)",    "MAPE"),
    ]

    sub = summary[summary["BatchSize"] == batch_size]

    for split in ["Test", "Validation"]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes = axes.flatten()

        for ax, (metric, ylabel, title) in zip(axes, metric_cfg):
            for strategy in STRATEGIES:
                d = sub[
                    (sub["Strategy"] == strategy) &
                    (sub["Split"]    == split)
                ].sort_values("Iter")

                if d.empty:
                    continue

                x   = d["Iter"].values
                mu  = d[f"{metric}_mean"].values
                sig = d[f"{metric}_std"].values
                c   = COLORS[strategy]
                mk  = MARKERS[strategy]

                ax.plot(x, mu, color=c, marker=mk,
                        markevery=max(1, len(x) // 10),
                        markersize=5, linewidth=1.8,
                        label=LABELS[strategy], zorder=3)
                ax.fill_between(x, mu - sig, mu + sig,
                                color=c, alpha=0.15, zorder=2)

            ax.set_title(f"{title} — {split} Set",
                         fontsize=12, fontweight="bold")
            ax.set_xlabel("Number of queried samples", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.legend(fontsize=9, framealpha=0.85)
            ax.grid(True, alpha=0.3, linewidth=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.suptitle(
            f"Learning Curves — {split} Set  "
            f"(mean ± std, {N_SEEDS} seeds)",
            fontsize=13, fontweight="bold", y=1.01,
        )
        plt.tight_layout()
        path = os.path.join(save_dir, f"learning_curves_{split.lower()}.pdf")
        plt.savefig(path, dpi=400, bbox_inches="tight")
        plt.close()
        print(f"[SAVED] {path}")


# ── 2. Batch-size comparison ───────────────────────────────────────────────────

def plot_batch_comparison(summary: pd.DataFrame,
                          split: str = "Validation",
                          save_dir: str = OUT_DIR):
    """
    Line plots of R² vs iteration for Uncertainty and Greedy Y,
    one line per batch size.
    """
    batch_colors = {
        1:  "#1f77b4",
        2:  "#ff7f0e",
        3:  "#2ca02c",
        5:  "#d62728",
        10: "#9467bd",
    }

    target_strategies = ["uncertainty", "greedy_y"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, strategy in zip(axes, target_strategies):
        for bs in BATCH_SIZES:
            d = summary[
                (summary["Strategy"]  == strategy) &
                (summary["BatchSize"] == bs) &
                (summary["Split"]     == split)
            ].sort_values("Iter")

            if d.empty:
                continue

            x   = d["Iter"].values
            mu  = d["R2_mean"].values
            sig = d["R2_std"].values
            c   = batch_colors.get(bs, "gray")

            ax.plot(x, mu, color=c, linewidth=1.8,
                    label=f"Batch {bs}", zorder=3)
            ax.fill_between(x, mu - sig, mu + sig,
                            color=c, alpha=0.12, zorder=2)

        ax.set_title(f"{LABELS[strategy]} — {split} Set",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of queried samples", fontsize=10)
        ax.set_ylabel(r"$R^2$", fontsize=10)
        ax.legend(fontsize=9, framealpha=0.85)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        f"Batch Size Comparison — {split} Set (mean ± std, {N_SEEDS} seeds)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    path = os.path.join(save_dir, f"batch_comparison_{split.lower()}.pdf")
    plt.savefig(path, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


# ── 3. PCA & t-SNE ────────────────────────────────────────────────────────────

def plot_pca_tsne(X_pool_raw: np.ndarray,
                  queried_per_strategy: dict,
                  n_show: int = 5,
                  save_dir: str = OUT_DIR):
    """
    PCA (top row) and t-SNE (bottom row) for the first n_show queried samples
    across all strategies.

    Parameters
    ----------
    X_pool_raw           : raw (unscaled) pool feature matrix
    queried_per_strategy : {strategy: list of pool indices in query order}
    n_show               : how many queried points to highlight
    """
    iter_colors = {
        1: "#f5c542", 2: "#f5a623", 3: "#e05c00",
        4: "#c0392b", 5: "#7b0000",
    }

    # Fit reducers on full pool
    pca  = PCA(n_components=2, random_state=0).fit(X_pool_raw)
    tsne = TSNE(n_components=2, random_state=0, perplexity=min(30, len(X_pool_raw) - 1))
    X_pca  = pca.transform(X_pool_raw)
    X_tsne = tsne.fit_transform(X_pool_raw)

    fig, axes = plt.subplots(2, len(STRATEGIES), figsize=(4 * len(STRATEGIES), 8))

    for col, strategy in enumerate(STRATEGIES):
        queried = queried_per_strategy.get(strategy, [])[:n_show]

        for row, (X_2d, xlabel, ylabel) in enumerate([
            (X_pca,  "PC 1",     "PC 2"),
            (X_tsne, "t-SNE 1",  "t-SNE 2"),
        ]):
            ax = axes[row][col]
            # Background pool
            ax.scatter(X_2d[:, 0], X_2d[:, 1],
                       c="lightgray", s=18, alpha=0.5, zorder=1)
            # Queried points coloured by iteration
            for rank, idx in enumerate(queried, start=1):
                c = iter_colors.get(rank, "#333333")
                ax.scatter(X_2d[idx, 0], X_2d[idx, 1],
                           c=c, s=80, zorder=3,
                           label=f"Iter {rank}" if col == 0 else "")

            if row == 0:
                ax.set_title(LABELS[strategy], fontsize=11, fontweight="bold")
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    # Shared legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=iter_colors[i], markersize=8,
                   label=f"Iter {i}")
        for i in range(1, n_show + 1)
    ]
    handles += [plt.Line2D([0], [0], marker="o", color="w",
                           markerfacecolor="lightgray", markersize=8,
                           label="Pool")]
    fig.legend(handles=handles, loc="lower center",
               ncol=n_show + 1, fontsize=9, framealpha=0.85,
               bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("PCA and t-SNE — First 5 Queried Samples per Strategy",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(save_dir, "pca_tsne_queried.pdf")
    plt.savefig(path, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


# ── 4. SHAP beeswarm ──────────────────────────────────────────────────────────

def plot_shap(model, X_train: np.ndarray,
              feature_names: list = FEATURES,
              save_dir: str = OUT_DIR):
    """
    SHAP beeswarm for the final Uncertainty model.
    Uses KernelExplainer (model-agnostic, safe for GPR).
    """
    print("Computing SHAP values (may take a few minutes) ...")
    background = shap.kmeans(X_train, 10)
    explainer  = shap.KernelExplainer(model.predict, background)
    shap_vals  = explainer.shap_values(X_train, nsamples=100)

    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(
        shap_vals, X_train,
        feature_names=feature_names,
        show=False,
        plot_type="dot",
    )
    plt.xlabel("SHAP value (impact on model output)", fontsize=11)
    plt.title("SHAP Values of Input Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_beeswarm.pdf")
    plt.savefig(path, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


# ── 5. PDP ────────────────────────────────────────────────────────────────────

def plot_pdp(model, X_train: np.ndarray,
             feature_names: list = FEATURES,
             save_dir: str = OUT_DIR):
    """
    Partial Dependence Plots for all features using the final Uncertainty model.
    """
    n_cols  = 5
    n_rows  = int(np.ceil(len(feature_names) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()

    for i, feat in enumerate(feature_names):
        feat_idx = feature_names.index(feat)
        pd_result = partial_dependence(
            model, X_train,
            features=[feat_idx],
            kind="average",
            grid_resolution=50,
        )
        grid   = pd_result["grid_values"][0]
        values = pd_result["average"][0]

        axes[i].plot(grid, values, color="#1f77b4", linewidth=1.8)
        axes[i].set_xlabel(feat, fontsize=9)
        axes[i].set_ylabel("CS (MPa)", fontsize=9)
        axes[i].grid(True, alpha=0.3)
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)

    # Hide empty subplots
    for j in range(len(feature_names), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Partial Dependence Plots", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(save_dir, "pdp.pdf")
    plt.savefig(path, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")
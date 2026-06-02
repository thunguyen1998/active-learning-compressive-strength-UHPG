"""
GPR model factory and evaluation metrics.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from config import N_RESTARTS


def build_gpr(seed: int) -> GaussianProcessRegressor:
    """Return a fresh GPR with RationalQuadratic + White noise kernel."""
    kernel = (
        RationalQuadratic(
            length_scale=1.0,
            alpha=1.0,
            length_scale_bounds=(1e-2, 1e3),
            alpha_bounds=(1e-3, 1e3),
        )
        + WhiteKernel(
            noise_level=0.5,
            noise_level_bounds=(1e-10, 1e1),
        )
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=N_RESTARTS,
        normalize_y=True,
        random_state=seed,
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return R², MAE, RMSE, MAPE."""
    r2   = float(max(-1.0, r2_score(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100)
    return {"R2": r2, "MAE": mae, "RMSE": rmse, "MAPE": mape}
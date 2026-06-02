"""
Data loading and validation.


"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from config import FEATURES, TARGET, SEC_PATH, ORG_PATH, VAL_SIZE, SEC_SPLIT


def load_and_validate(sec_path: str = SEC_PATH,
                      org_path: str = ORG_PATH):
    """
    Load both Excel files, verify required columns, drop NaN rows.

    Returns
    -------
    sec_df : pd.DataFrame  cleaned Secondary dataset
    org_df : pd.DataFrame  cleaned Origin dataset
    """
    sec_df = pd.read_excel(sec_path)
    org_df = pd.read_excel(org_path)

    required = FEATURES + [TARGET]
    for name, df in [("Secondary", sec_df), ("Origin", org_df)]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"[{name}] missing columns: {missing}")

    sec_df = sec_df[required].dropna().reset_index(drop=True)
    org_df = org_df[required].dropna().reset_index(drop=True)

    min_rows = VAL_SIZE + 1
    if len(org_df) < min_rows:
        raise ValueError(
            f"Origin dataset has only {len(org_df)} rows; "
            f"need at least {min_rows}."
        )

    print(f"Data loaded  →  Secondary: {len(sec_df)} | Origin: {len(org_df)}")
    return sec_df, org_df


def make_splits(sec_df: pd.DataFrame,
                org_df: pd.DataFrame,
                seed: int):
    """
    Create train / test / pool / val splits for one experiment seed.

    Splitting logic
    ---------------
    Secondary data  →  70% train  |  30% test  (scaler fit on train only)
    Origin data     →  (n - VAL_SIZE) pool  |  VAL_SIZE validation

    The scaler is fit exclusively on X_sec_train so no information from
    the test, pool, or validation sets can influence feature scaling.

    Returns
    -------
    X_sec_train, y_sec_train  : scaled secondary training set
    X_sec_test,  y_sec_test   : scaled secondary test set
    X_pool,      y_pool       : scaled Origin pool (unlabelled during AL)
    X_val,       y_val        : scaled Origin validation set
    scaler                    : fitted MinMaxScaler (for inverse transforms)
    """
    X_sec_raw = sec_df[FEATURES].values.astype(float)
    y_sec      = sec_df[TARGET].values.astype(float)
    X_org_raw = org_df[FEATURES].values.astype(float)
    y_org      = org_df[TARGET].values.astype(float)

    # Secondary split
    X_sec_train_raw, X_sec_test_raw, y_sec_train, y_sec_test = train_test_split(
        X_sec_raw, y_sec, test_size=SEC_SPLIT, random_state=seed
    )

    # Origin split  (val size fixed; rest goes to pool)
    X_pool_raw, X_val_raw, y_pool, y_val = train_test_split(
        X_org_raw, y_org, test_size=VAL_SIZE, random_state=seed
    )

    # Scaler fit on secondary train ONLY
    scaler = MinMaxScaler()
    scaler.fit(X_sec_train_raw)

    X_sec_train = scaler.transform(X_sec_train_raw)
    X_sec_test  = scaler.transform(X_sec_test_raw)
    X_pool      = scaler.transform(X_pool_raw)
    X_val       = scaler.transform(X_val_raw)

    return (X_sec_train, y_sec_train,
            X_sec_test,  y_sec_test,
            X_pool,      y_pool,
            X_val,       y_val,
            scaler)
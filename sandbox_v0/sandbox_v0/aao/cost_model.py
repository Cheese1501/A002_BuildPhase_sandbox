"""Hiệu chỉnh số giây mỗi thao tác từ log (M31) và ước lượng theo batch (M48)."""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

OP_COLS = ["n_ver", "n_adj", "n_del", "n_draw", "n_cls"]


def fit_op_seconds(df: pd.DataFrame, time_col="time_AIH") -> pd.Series:
    """time ≈ b0 + Σ b_k * count_k, hệ số không âm (NNLS).
    Dùng trên ~300 ảnh có log CVAT thật để ra giây/thao tác."""
    A = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in OP_COLS])
    beta, _ = nnls(A, df[time_col].to_numpy(float))
    return pd.Series(beta, index=["b0_mo_anh"] + OP_COLS)


def batch_errors(pred, actual, batch_size=50, seed=0):
    """WAPE và MAPE ở mức batch (M48)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pred))
    P, A = [], []
    for k in range(0, len(idx) - batch_size + 1, batch_size):
        b = idx[k:k + batch_size]
        P.append(pred[b].sum()); A.append(actual[b].sum())
    P, A = np.array(P), np.array(A)
    return {"n_batches": len(P), "WAPE": np.abs(P - A).sum() / A.sum(),
            "MAPE": np.mean(np.abs(P - A) / A)}

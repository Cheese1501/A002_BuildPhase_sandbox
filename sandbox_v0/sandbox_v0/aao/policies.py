"""Chính sách chọn luồng + chọn ngưỡng có kiểm soát rủi ro.

Mọi chính sách dạng ngưỡng đều chọn ngưỡng bằng cùng một quy tắc
(conformal risk control, bản đơn giản) trên tập calib, để so công bằng.
"""
import numpy as np
from .schema import ROUTES

IDX = {r: i for i, r in enumerate(ROUTES)}


def crc_threshold(score, loss_ai, loss_else, eps, bound=1.0):
    """Chọn ngưỡng t lớn nhất sao cho luồng AI cho ảnh có score <= t
    vẫn giữ rủi ro điều chỉnh <= eps:

        n/(n+1) * mean_loss(t) + bound/(n+1) <= eps

    Đây là công thức Conformal Risk Control (Angelopoulos et al., ICLR 2024).
    Đảm bảo chặt cần loss đơn điệu theo t; v0 kiểm tra lại trên tập test.
    Trả về -inf nếu không ngưỡng nào đạt (=> không ảnh nào đi AI).
    """
    n = len(score)
    order = np.argsort(score)
    s_sorted = score[order]
    base = loss_else.sum()
    delta = np.cumsum((loss_ai - loss_else)[order])  # loss khi k ảnh đầu đi AI
    risk = (base + delta) / n
    adj = n / (n + 1) * risk + bound / (n + 1)
    ok = np.where(adj <= eps)[0]
    if len(ok) == 0:
        return -np.inf
    k = ok.max()
    return s_sorted[k]


def route_threshold(score, t, else_route):
    """AI nếu score <= t, ngược lại else_route (chuỗi hoặc mảng)."""
    r = np.where(score <= t, "AI", else_route)
    return r


def oracle_routes(Y, eps):
    """Oracle: biết kết quả thật, chọn argmin(time + lam*loss) với lam nhỏ nhất đạt eps."""
    T = np.column_stack([Y[f"time_{r}"] for r in ROUTES])
    L = np.column_stack([Y[f"loss_{r}"] for r in ROUTES])
    lo, hi = 0.0, 1e6
    for _ in range(60):
        lam = (lo + hi) / 2
        pick = (T + lam * L).argmin(1)
        if L[np.arange(len(L)), pick].mean() <= eps:
            hi = lam
        else:
            lo = lam
    pick = (T + hi * L).argmin(1)
    return np.array(ROUTES)[pick]


def evaluate_routes(Y, routes):
    i = np.array([IDX[r] for r in routes])
    T = np.column_stack([Y[f"time_{r}"] for r in ROUTES])[np.arange(len(Y)), i]
    L = np.column_stack([Y[f"loss_{r}"] for r in ROUTES])[np.arange(len(Y)), i]
    E = np.column_stack([Y[f"err_{r}"] for r in ROUTES])[np.arange(len(Y)), i]
    accepted = L <= 0.05
    return {
        "hours": T.sum() / 3600,
        "sec_per_image": T.mean(),
        "image_escape": L.mean(),                 # trung bình theo ảnh (đại lượng được kiểm soát)
        "object_error_rate": E.sum() / Y["n_gt"].clip(lower=1).sum(),
        "accepted_share": accepted.mean(),
        "sec_per_accepted": T.sum() / max(accepted.sum(), 1),
        "share_AI": (i == 0).mean(), "share_AIH": (i == 1).mean(), "share_MAN": (i == 2).mean(),
    }

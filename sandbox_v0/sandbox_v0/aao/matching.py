"""Ghép pre-label với nhãn chuẩn và đếm thao tác sửa (dùng được cho dữ liệu thật).

Quy tắc (xem tài liệu, phần Ground truth):
1. Hungarian trên chi phí 1 - IoU, KHÔNG xét class.
2. Cặp IoU < iou_match  -> coi như không ghép được.
3. Prediction không ghép  -> xóa (FP).  GT không ghép -> vẽ thêm (FN).
4. Cặp ghép: IoU >= iou_ok -> chỉ xác nhận; ngược lại -> chỉnh box.
5. Cặp ghép sai class -> đổi class (đếm thêm).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

OPS = ["n_ver", "n_adj", "n_del", "n_draw", "n_cls"]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def edit_ops(pred: np.ndarray, gt: np.ndarray, iou_match=0.5, iou_ok=0.85) -> dict:
    """Trả về số thao tác sửa + chỉ số GT bị thiếu/sai (để mô phỏng người bắt lỗi)."""
    P, G = len(pred), len(gt)
    res = {k: 0 for k in OPS}
    res.update(missed_idx=np.arange(G), wrongcls_idx=np.array([], int), loc_idx=np.array([], int))
    if P == 0:
        res["n_draw"] = G
        return res
    if G == 0:
        res["n_del"] = P
        return res
    iou = iou_matrix(pred[:, :4], gt[:, :4])
    r, c = linear_sum_assignment(1 - iou)
    keep = iou[r, c] >= iou_match
    r, c = r[keep], c[keep]
    m_iou = iou[r, c]
    res["n_del"] = P - len(r)
    res["n_draw"] = G - len(c)
    res["n_ver"] = int((m_iou >= iou_ok).sum())
    res["n_adj"] = int((m_iou < iou_ok).sum())
    wrong = pred[r, 4].astype(int) != gt[c, 4].astype(int)
    res["n_cls"] = int(wrong.sum())
    res["missed_idx"] = np.setdiff1d(np.arange(G), c)
    res["wrongcls_idx"] = c[wrong]
    res["loc_idx"] = c[m_iou < iou_ok]
    return res

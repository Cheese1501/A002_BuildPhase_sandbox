"""Kiểm tra nhanh các hàm lõi:  python -m pytest -q"""
import numpy as np
from aao.matching import edit_ops, iou_matrix
from aao.policies import crc_threshold
from aao.io_cvat import working_time_per_job, demo_events


def test_iou_identity():
    b = np.array([[0, 0, 10, 10]], float)
    assert np.isclose(iou_matrix(b, b)[0, 0], 1.0)


def test_edit_ops_cases():
    gt = np.array([[0, 0, 100, 100, 0], [200, 200, 300, 300, 3], [400, 0, 450, 50, 1]], float)
    pred = np.array([
        [0, 0, 100, 100, 0, .9],      # đúng -> xác nhận
        [210, 210, 310, 310, 6, .8],  # lệch + sai class -> chỉnh + đổi class
        [600, 600, 650, 650, 0, .5],  # box thừa -> xóa
    ], float)
    ops = edit_ops(pred, gt)
    assert (ops["n_ver"], ops["n_adj"], ops["n_cls"], ops["n_del"], ops["n_draw"]) == (1, 1, 1, 1, 1)


def test_crc_respects_eps():
    rng = np.random.default_rng(0)
    score = rng.random(2000)
    loss_ai = (rng.random(2000) < score).astype(float)  # ảnh điểm cao dễ sai hơn
    loss_else = np.zeros(2000)
    t = crc_threshold(score, loss_ai, loss_else, eps=0.05)
    sel = score <= t
    assert loss_ai[sel].sum() / 2000 <= 0.05


def test_cvat_idle_gap():
    out = working_time_per_job(demo_events()).set_index("job_id")
    assert out.loc[1, "working_time_s"] == 40
    assert out.loc[2, "working_time_s"] == 13  # khoảng 292 s bị loại

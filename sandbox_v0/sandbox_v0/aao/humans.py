"""Giả lập người gán nhãn: thời gian và lỗi còn sót cho từng ảnh × từng luồng.

Trong dữ liệu thật, phần này được thay bằng:
- thời gian: log CVAT (io_cvat.py) + hồi quy beta (cost_model.fit_op_seconds)
- lỗi còn sót: so nhãn cuối với gold set đã phân xử

Các con số giây/thao tác bên dưới là GIẢ ĐỊNH để chạy thử (vẽ box ~25 s theo
Su et al. 2012; các thao tác khác chưa có nguồn, nhóm phải tự đo trong pilot).
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from .matching import edit_ops, OPS


@dataclass
class HumanConfig:
    seed: int = 11
    # giây cho mỗi thao tác (giả định "thật" của mô phỏng)
    t0_man: float = 12.0      # mở ảnh, quét toàn cảnh khi gán tay
    t_draw: float = 24.0      # vẽ một box
    t_draw_small: float = 8.0  # cộng thêm nếu box nhỏ
    t0_aih: float = 10.0      # mở ảnh, đọc pre-label
    t_ver: float = 2.0        # xác nhận một box đúng
    t_adj: float = 7.0        # chỉnh một box lệch
    t_del: float = 3.0        # xóa một box thừa
    t_cls: float = 4.0        # đổi class
    search_penalty: float = 0.35  # tìm object thiếu giữa nhiều box rác chậm hơn
    t_review0: float = 4.0    # QC: mở ảnh
    t_review_obj: float = 0.8  # QC: mỗi box
    t_infer: float = 0.05     # giây GPU quy đổi (rất nhỏ)
    qc_rate: float = 0.10     # tỉ lệ ảnh AI-only được QC lấy mẫu
    time_noise: float = 0.25  # độ nhiễu log-normal
    annotator_speed: list = field(default_factory=lambda: [0.85, 0.95, 1.0, 1.1, 1.3])


def _catch(p, n, rng):
    """Số lỗi người bắt được trong n lỗi, xác suất p mỗi lỗi."""
    return rng.binomial(n, np.clip(p, 0, 1)) if n > 0 else 0


def simulate_outcomes(samples, cfg: HumanConfig = HumanConfig()) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for s in samples:
        G = s.n_gt
        area = (s.gt[:, 2] - s.gt[:, 0]) * (s.gt[:, 3] - s.gt[:, 1])
        n_small = int((area < 2048).sum())
        ops = edit_ops(s.pred, s.gt)
        d = s.meta.get("true_difficulty", 0.3)
        ann = rng.integers(len(cfg.annotator_speed))
        speed = cfg.annotator_speed[ann]

        def noise():
            return rng.lognormal(0, cfg.time_noise)

        # ---- MAN: gán tay từ đầu
        t_man = (cfg.t0_man + G * cfg.t_draw + n_small * cfg.t_draw_small) * speed * noise()
        miss_man = rng.binomial(G, 0.01 + 0.02 * n_small / max(G, 1) + 0.02 * d) if G else 0
        loss_man = miss_man / max(G, 1)

        # ---- AIH: AI gán trước, người sửa
        clutter = 1 + cfg.search_penalty * min(ops["n_del"], 10) / 5
        t_aih = (cfg.t0_aih + ops["n_ver"] * cfg.t_ver + ops["n_adj"] * cfg.t_adj
                 + ops["n_del"] * cfg.t_del + ops["n_cls"] * cfg.t_cls
                 + ops["n_draw"] * (cfg.t_draw + cfg.t_draw_small * n_small / max(G, 1)) * clutter
                 ) * speed * noise()
        # neo vào pre-label: ảnh khó => người bỏ sót nhiều hơn
        miss_left = ops["n_draw"] - _catch(0.92 - 0.35 * d, ops["n_draw"], rng)
        cls_left = ops["n_cls"] - _catch(0.80 - 0.30 * d, ops["n_cls"], rng)
        fp_left = ops["n_del"] - _catch(0.96, ops["n_del"], rng)
        loss_aih = min(1.0, (miss_left + cls_left + fp_left) / max(G, 1))

        # ---- AI: chỉ pre-label, QC lấy mẫu q% (tính theo kỳ vọng)
        loss_pre = min(1.0, (ops["n_draw"] + ops["n_cls"] + ops["n_del"]) / max(G, 1))
        t_review = (cfg.t_review0 + cfg.t_review_obj * len(s.pred)) * speed
        t_ai = cfg.t_infer + cfg.qc_rate * (t_review + t_aih)
        loss_ai = (1 - cfg.qc_rate) * loss_pre + cfg.qc_rate * loss_aih

        rows.append(dict(
            id=s.id, slice=s.slice_key(), timeofday=s.timeofday, weather=s.weather,
            scene=s.scene, n_gt=G, n_pred=len(s.pred), annotator=int(ann),
            **{k: ops[k] for k in OPS},
            n_err_pre=ops["n_draw"] + ops["n_cls"] + ops["n_del"],
            time_AI=t_ai, time_AIH=t_aih, time_MAN=t_man,
            loss_AI=loss_ai, loss_AIH=loss_aih, loss_MAN=loss_man,
            err_AI=loss_ai * max(G, 1), err_AIH=loss_aih * max(G, 1), err_MAN=loss_man * max(G, 1),
        ))
    return pd.DataFrame(rows)

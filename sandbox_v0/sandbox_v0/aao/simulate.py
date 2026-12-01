"""Giả lập dataset kiểu BDD100K và một detector có lỗi phụ thuộc độ khó.

Đây KHÔNG phải dữ liệu thật. Mục đích: có đủ cấu trúc để chạy toàn bộ
pipeline, hiểu từng bước, rồi thay bằng BDD100K + detector thật (xem io_bdd.py).

Các giả định chính (chỉnh trong SimConfig):
- Ảnh đêm, mưa/tuyết/sương, đông object, object nhỏ hoặc bị che thì khó hơn.
- Detector bỏ sót, lệch box, nhầm class, sinh box thừa nhiều hơn khi khó.
- Ở ảnh đêm, confidence bị "quá tự tin" (domain shift) => lỗi confidence cao.
"""
from dataclasses import dataclass
import numpy as np
from .schema import Sample, CLASSES, IMG_W, IMG_H

TIMEOFDAY = (["daytime", "night", "dawn/dusk"], [0.55, 0.37, 0.08])
WEATHER = (["clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy", "undefined"],
           [0.50, 0.14, 0.09, 0.09, 0.06, 0.02, 0.10])
SCENE = (["city street", "highway", "residential"], [0.62, 0.25, 0.13])
SCENE_DENSITY = {"city street": 18, "highway": 9, "residential": 11}
CLASS_P = np.array([0.55, 0.14, 0.10, 0.10, 0.04, 0.02, 0.01, 0.01, 0.01, 0.002])
CLASS_P = CLASS_P / CLASS_P.sum()
# cặp class dễ nhầm
CONFUSE = {0: [4], 4: [0, 5], 5: [4], 3: [6], 6: [3], 7: [8], 8: [7], 1: [2], 2: [1]}


@dataclass
class SimConfig:
    n_images: int = 4000
    seed: int = 7
    pre_threshold: float = 0.30      # ngưỡng lọc pre-label
    night_overconfidence: float = 0.9  # độ "quá tự tin" ban đêm (logit)


def _boxes(rng, n):
    # kích thước theo log-normal: nhiều box nhỏ (đèn, biển báo, người ở xa)
    w = np.clip(rng.lognormal(np.log(60), 0.8, n), 8, 600)
    h = np.clip(w * rng.lognormal(np.log(0.9), 0.4, n), 8, 500)
    x1 = rng.uniform(0, IMG_W - w)
    y1 = rng.uniform(IMG_H * 0.25, IMG_H - h)
    return np.stack([x1, y1, x1 + w, y1 + h], 1)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def simulate(cfg: SimConfig = SimConfig()) -> list[Sample]:
    rng = np.random.default_rng(cfg.seed)
    out = []
    for i in range(cfg.n_images):
        tod = rng.choice(TIMEOFDAY[0], p=TIMEOFDAY[1])
        wea = rng.choice(WEATHER[0], p=WEATHER[1])
        sce = rng.choice(SCENE[0], p=SCENE[1])
        n = max(1, rng.poisson(SCENE_DENSITY[sce]))
        cls = rng.choice(len(CLASSES), size=n, p=CLASS_P)
        gt_xyxy = _boxes(rng, n)
        occ = rng.random(n) < 0.45
        area = (gt_xyxy[:, 2] - gt_xyxy[:, 0]) * (gt_xyxy[:, 3] - gt_xyxy[:, 1])
        small = area < 32 * 32 * 2

        # độ khó cấp ảnh
        d_img = (0.10 + 0.30 * (tod == "night") + 0.10 * (tod == "dawn/dusk")
                 + 0.20 * (wea in ("rainy", "snowy", "foggy")) + 0.012 * n)
        d_img += rng.normal(0, 0.08)
        d_obj = d_img + 0.45 * small + 0.30 * occ + rng.normal(0, 0.1, n)

        preds = []
        # True positives (có thể lệch box / sai class)
        p_detect = _sigmoid(4.4 - 3.8 * d_obj)
        detected = rng.random(n) < p_detect
        overconf = cfg.night_overconfidence if tod == "night" else 0.0
        for k in np.where(detected)[0]:
            b = gt_xyxy[k].copy()
            w, h = b[2] - b[0], b[3] - b[1]
            sd = 0.012 + 0.05 * max(d_obj[k], 0)
            b += rng.normal(0, sd, 4) * np.array([w, h, w, h])
            c = cls[k]
            if c in CONFUSE and rng.random() < 0.03 + 0.12 * max(d_obj[k], 0):
                c = rng.choice(CONFUSE[c])
            quality = 2.2 - 3.0 * d_obj[k] - 2.0 * (c != cls[k])
            conf = _sigmoid(quality + overconf + rng.normal(0, 0.6))
            preds.append([*b, c, conf])
            if rng.random() < 0.02 + 0.05 * max(d_obj[k], 0):  # box trùng
                b2 = b + rng.normal(0, 0.08, 4) * np.array([w, h, w, h])
                preds.append([*b2, c, conf * rng.uniform(0.6, 0.95)])
        # False positives (box nền)
        n_fp = rng.poisson(0.3 + 3.0 * max(d_img, 0) ** 1.5)
        if n_fp:
            fpb = _boxes(rng, n_fp)
            fpc = rng.choice(len(CLASSES), size=n_fp, p=CLASS_P)
            fconf = _sigmoid(rng.normal(-0.8 + overconf, 1.0, n_fp))
            for j in range(n_fp):
                preds.append([*fpb[j], fpc[j], fconf[j]])

        pred_raw = np.array(preds, float).reshape(-1, 6)
        pred_raw[:, [0, 2]] = pred_raw[:, [0, 2]].clip(0, IMG_W)
        pred_raw[:, [1, 3]] = pred_raw[:, [1, 3]].clip(0, IMG_H)
        pred = pred_raw[pred_raw[:, 5] >= cfg.pre_threshold]
        # đồng thuận TTA giả lập: giảm khi ảnh khó (detector thật: chạy lật/scale)
        tta = float(np.clip(0.95 - 0.6 * d_img + rng.normal(0, 0.07), 0, 1))
        out.append(Sample(
            id=f"sim_{i:05d}", timeofday=tod, weather=wea, scene=sce,
            gt=np.column_stack([gt_xyxy, cls]).astype(float), occ=occ,
            pred=pred, pred_raw=pred_raw, tta_consensus=tta,
            meta={"true_difficulty": float(d_img)},
        ))
    return out

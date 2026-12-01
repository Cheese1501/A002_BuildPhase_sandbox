"""Chuyển BDD100K thật + output detector thật về `Sample` (dùng ở v1).

Nhãn BDD100K detection (det_20 / det_v2, JSON): danh sách ảnh dạng
  {"name": "...jpg", "attributes": {"weather", "scene", "timeofday"},
   "labels": [{"category": "car", "box2d": {"x1","y1","x2","y2"},
               "attributes": {"occluded": bool, "truncated": bool}}]}
Detector: dict ảnh -> mảng (M, 6) [x1, y1, x2, y2, cls_id, conf] theo CLASSES.
"""
import json
import numpy as np
from .schema import Sample, CLS_ID

ALIASES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}


def load_bdd_labels(path: str, limit: int | None = None) -> dict:
    with open(path) as f:
        data = json.load(f)
    out = {}
    for item in data[:limit]:
        boxes, occ = [], []
        for lb in item.get("labels") or []:
            cat = ALIASES.get(lb["category"], lb["category"])
            if "box2d" not in lb or cat not in CLS_ID:
                continue
            b = lb["box2d"]
            boxes.append([b["x1"], b["y1"], b["x2"], b["y2"], CLS_ID[cat]])
            occ.append(bool(lb.get("attributes", {}).get("occluded", False)))
        out[item["name"]] = (item.get("attributes", {}), np.array(boxes, float).reshape(-1, 5), np.array(occ))
    return out


def to_samples(labels: dict, preds_raw: dict, pre_threshold=0.30, tta: dict | None = None) -> list[Sample]:
    samples = []
    for name, (attr, gt, occ) in labels.items():
        raw = np.asarray(preds_raw.get(name, np.zeros((0, 6))), float).reshape(-1, 6)
        samples.append(Sample(
            id=name, timeofday=attr.get("timeofday", "undefined"),
            weather=attr.get("weather", "undefined"), scene=attr.get("scene", "undefined"),
            gt=gt, occ=occ, pred=raw[raw[:, 5] >= pre_threshold], pred_raw=raw,
            tta_consensus=(tta or {}).get(name, float("nan"))))
    return samples

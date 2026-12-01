"""Thẻ trạng thái (state card) cho mỗi ảnh — đầu vào chung của mọi bộ chấm.

Chỉ dùng thứ có sẵn KHI CHƯA có nhãn: output detector + metadata ảnh.
Không được dùng GT ở đây (nếu không sẽ rò rỉ đáp án).
"""
import json
import numpy as np
import pandas as pd
from .schema import CLASSES

TOD = ["daytime", "night", "dawn/dusk"]
BAD_WEATHER = ("rainy", "snowy", "foggy")


def state_card(s) -> dict:
    p = s.pred
    raw = s.pred_raw if s.pred_raw is not None else p
    conf = p[:, 5] if len(p) else np.array([])
    area = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) if len(p) else np.array([])
    unc = np.sort(1 - conf)[::-1] if len(conf) else np.array([1.0])
    hist = np.histogram(conf, bins=[0.3, 0.5, 0.7, 0.9, 1.01])[0] if len(conf) else np.zeros(4)
    n_low = int(((raw[:, 5] > 0.1) & (raw[:, 5] < 0.3)).sum()) if len(raw) else 0
    mix = {c: int((p[:, 4] == i).sum()) for i, c in enumerate(CLASSES) if len(p) and (p[:, 4] == i).any()}
    return {
        "timeofday": s.timeofday, "weather": s.weather, "scene": s.scene,
        "n_pred": int(len(p)), "n_below_threshold": n_low,
        "conf_mean": round(float(conf.mean()), 3) if len(conf) else 0.0,
        "conf_min": round(float(conf.min()), 3) if len(conf) else 0.0,
        "conf_hist": [int(x) for x in hist],
        "top3_uncertainty": round(float(unc[:3].mean()), 3),
        "small_box_ratio": round(float((area < 2048).mean()), 3) if len(area) else 0.0,
        "tta_consensus": round(float(s.tta_consensus), 3),
        "class_mix": mix,
    }


def card_to_text(card: dict) -> str:
    """Dạng text gửi cho Jev / LLM kiểu Jev."""
    return json.dumps(card, ensure_ascii=False)


def card_to_row(card: dict) -> dict:
    """Dạng số cho bộ chấm GBM."""
    row = {k: card[k] for k in ("n_pred", "n_below_threshold", "conf_mean", "conf_min",
                                "top3_uncertainty", "small_box_ratio", "tta_consensus")}
    for i, v in enumerate(card["conf_hist"]):
        row[f"conf_hist_{i}"] = v
    for t in TOD:
        row[f"tod_{t}"] = int(card["timeofday"] == t)
    row["bad_weather"] = int(card["weather"] in BAD_WEATHER)
    row["scene_city"] = int(card["scene"] == "city street")
    row["scene_highway"] = int(card["scene"] == "highway")
    for c in ("car", "pedestrian", "traffic light", "traffic sign"):
        row[f"n_{c.replace(' ', '_')}"] = card["class_mix"].get(c, 0)
    return row


def build_features(samples) -> tuple[pd.DataFrame, list[dict]]:
    cards = [state_card(s) for s in samples]
    X = pd.DataFrame([card_to_row(c) for c in cards])
    X.insert(0, "id", [s.id for s in samples])
    return X, cards

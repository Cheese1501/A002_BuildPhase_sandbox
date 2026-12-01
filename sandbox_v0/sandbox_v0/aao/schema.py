"""Cấu trúc dữ liệu chung cho cả sandbox.

Mọi nguồn dữ liệu (giả lập, BDD100K thật, output detector thật) đều phải
chuyển về `Sample` để các module phía sau dùng chung.
"""
from dataclasses import dataclass, field
import numpy as np

CLASSES = [
    "car", "traffic sign", "traffic light", "pedestrian", "truck",
    "bus", "rider", "bicycle", "motorcycle", "train",
]
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
IMG_W, IMG_H = 1280, 720

ROUTES = ["AI", "AIH", "MAN"]  # AI + QC mẫu, AI + Human sửa, gán tay


@dataclass
class Sample:
    """Một ảnh.

    gt   : (N, 5) float  [x1, y1, x2, y2, cls]
    occ  : (N,)   bool   object bị che
    pred : (M, 6) float  [x1, y1, x2, y2, cls, conf]  (đã lọc theo ngưỡng pre-label)
    """
    id: str
    timeofday: str
    weather: str
    scene: str
    gt: np.ndarray
    occ: np.ndarray
    pred: np.ndarray
    pred_raw: np.ndarray | None = None  # trước ngưỡng, dùng cho feature
    tta_consensus: float = float("nan")  # đồng thuận TTA (detector thật tính được)
    meta: dict = field(default_factory=dict)

    @property
    def n_gt(self) -> int:
        return int(len(self.gt))

    def slice_key(self) -> str:
        night = "night" if self.timeofday == "night" else "day"
        bad = "bad_weather" if self.weather in ("rainy", "snowy", "foggy") else "clear"
        return f"{night}|{bad}"

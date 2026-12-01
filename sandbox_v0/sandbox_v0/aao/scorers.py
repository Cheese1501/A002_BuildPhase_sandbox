"""Các bộ chấm. Tất cả nhận cùng thẻ trạng thái, trả điểm cho tầng chính sách.

1. CostRiskGBM       — hồi quy chi phí ĉ và rủi ro r̂ cho từng luồng (chạy được).
2. JevStandIn        — bản "giả Jev" chạy local: chọn 1 trong 3 luồng + xác suất,
                       học từ nhãn oracle. Cùng interface với Jev thật.
3. TypeSafeJevClient — chỗ cắm Jev thật (cần early access; API chưa công khai).
4. OpenLLMJevStyle   — chỗ cắm LLM mở dùng kiểu Jev (đọc logprob 3 lựa chọn).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from .schema import ROUTES
from .features import card_to_text
from .matching import iou_matrix


def _xy(X):
    return X.drop(columns=["id"]).to_numpy(float)


class CostRiskGBM:
    """M31 (ĉ) + M29 (r̂)."""

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame):
        x = _xy(X)
        self.m = {}
        for r in ROUTES:
            self.m[f"c_{r}"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                             random_state=0).fit(x, np.log1p(Y[f"time_{r}"]))
            self.m[f"r_{r}"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                             random_state=0).fit(x, Y[f"loss_{r}"])
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        x = _xy(X)
        out = {}
        for r in ROUTES:
            out[f"c_{r}"] = np.expm1(self.m[f"c_{r}"].predict(x))
            out[f"r_{r}"] = np.clip(self.m[f"r_{r}"].predict(x), 0, 1)
        return pd.DataFrame(out, index=X.index)


class JevStandIn:
    """Giả lập cách dùng Jev ở chế độ 'chọn': input = thẻ trạng thái,
    output = phân phối xác suất trên {AI, AIH, MAN}.

    Nhãn huấn luyện = luồng tốt nhất theo oracle (chi phí + lam * rủi ro).
    Khi có Jev thật, thay class này bằng TypeSafeJevClient (cùng predict_proba).
    """

    def __init__(self, lam: float):
        self.lam = lam

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame):
        obj = np.column_stack([Y[f"time_{r}"] + self.lam * Y[f"loss_{r}"] for r in ROUTES])
        y = obj.argmin(1)
        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                random_state=0).fit(_xy(X), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.zeros((len(X), 3))
        p[:, self.m.classes_] = self.m.predict_proba(_xy(X))
        return p


class TypeSafeJevClient:
    """Chỗ cắm Jev thật (TypeSafe AI).

    Theo trang công bố (09/2026): input là text/trạng thái chương trình, output là
    giá trị có kiểu theo schema định trước kèm xác suất đã calibrate, tối đa 255
    lựa chọn. Chi tiết API chưa công khai -> điền khi nhóm có early access.
    """
    SCHEMA = {"type": "choice", "options": ROUTES}
    INSTRUCTION = ("Chọn luồng gán nhãn rẻ nhất mà vẫn giữ chất lượng cho ảnh giao thông này. "
                   "AI = để AI gán, chỉ QC lấy mẫu; AIH = AI gán, người sửa; MAN = người gán từ đầu.")

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key

    def predict_proba(self, cards: list[dict]) -> np.ndarray:
        raise NotImplementedError(
            "Cần early access Jev. Với mỗi card: gửi INSTRUCTION + card_to_text(card) "
            "với SCHEMA, đọc xác suất 3 lựa chọn theo thứ tự ROUTES.")

    @staticmethod
    def payload(card: dict) -> dict:
        return {"instruction": TypeSafeJevClient.INSTRUCTION, "state": card_to_text(card),
                "schema": TypeSafeJevClient.SCHEMA}


class OpenLLMJevStyle:
    """Chỗ cắm LLM mở dùng kiểu Jev: ép trả lời 1 token trong {AI, AIH, MAN},
    lấy softmax logprob của 3 token làm xác suất. Chưa chạy trong v0
    (sandbox không tải model). Gợi ý: Qwen/Llama 7–8B + transformers."""

    PROMPT = ("Bạn là bộ định tuyến gán nhãn. Trạng thái ảnh:\n{card}\n"
              "Trả lời đúng một từ: AI, AIH hoặc MAN.\nĐáp án:")

    def predict_proba(self, cards):
        raise NotImplementedError("Cài transformers + model, tính logprob của 3 đáp án.")


class PerClassCalibrator:
    """Cho baseline C3: calibrate confidence theo class bằng isotonic
    (P(box đúng vị trí + đúng class | conf, class)), học trên tập train có GT."""

    def fit(self, samples):
        by_cls = {}
        for s in samples:
            if len(s.pred) == 0:
                continue
            iou = iou_matrix(s.pred[:, :4], s.gt[:, :4]) if s.n_gt else np.zeros((len(s.pred), 0))
            best = iou.argmax(1) if iou.shape[1] else np.zeros(len(s.pred), int)
            ok = (iou.max(1) >= 0.5) if iou.shape[1] else np.zeros(len(s.pred), bool)
            ok &= s.gt[best, 4] == s.pred[:, 4] if iou.shape[1] else ok
            for c, conf, y in zip(s.pred[:, 4].astype(int), s.pred[:, 5], ok):
                by_cls.setdefault(c, ([], []))
                by_cls[c][0].append(conf); by_cls[c][1].append(float(y))
        self.iso = {c: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x, y)
                    for c, (x, y) in by_cls.items() if len(x) >= 30}
        return self

    def image_score(self, s) -> float:
        """Tỉ lệ box dự kiến sai sau calibration (cao = rủi ro cao)."""
        if len(s.pred) == 0:
            return 1.0
        p = np.array([self.iso[c].predict([v])[0] if c in self.iso else v
                      for c, v in zip(s.pred[:, 4].astype(int), s.pred[:, 5])])
        return float((1 - p).mean())

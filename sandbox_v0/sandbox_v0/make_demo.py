"""Sinh trang demo dễ hiểu (results/demo.html) từ các file kết quả trong results/.

Chạy sau run_sandbox.py:
    python make_demo.py
Rồi mở results/demo.html bằng trình duyệt (không cần mạng).
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
RES = ROOT / "results"
TEMPLATE = ROOT / "demo" / "demo_template.html"
OUT = RES / "demo.html"


def _code(name: str) -> str:
    if name.startswith("D "):
        return "D-GBM" if "GBM" in name else "D-Jev"
    return name.split(" ")[0]


def _num(pattern: str, text: str, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


def build_data() -> dict:
    report = (RES / "report.md").read_text(encoding="utf-8")
    summary = pd.read_csv(RES / "summary.csv", index_col=0)
    rows = []
    for name, r in summary.iterrows():
        rows.append({
            "code": _code(name), "name": name,
            "hours": float(r["hours"]), "sec_per_image": float(r["sec_per_image"]),
            "err": float(r["image_escape"]),
            "ai": float(r["share_AI"]), "aih": float(r["share_AIH"]), "man": float(r["share_MAN"]),
            "ok": bool(r["dat_eps"]),
        })
    slices = pd.read_csv(RES / "routing_by_slice.csv")
    cards = [json.loads(l) for l in (RES / "state_cards_sample.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {
        "eps": _num(r"ε = \*\*([0-9.]+)\*\*", report),
        "n_total": _num(r"(\d+) ảnh \(train", report, int),
        "n_train": _num(r"train (\d+)", report, int),
        "n_calib": _num(r"calib (\d+)", report, int),
        "n_test": _num(r"test (\d+)\)", report, int),
        "mae_gbm": _num(r"bộ chấm GBM \*\*([0-9.]+) s\*\*", report),
        "mae_naive": _num(r"baseline ngây thơ[^0-9]*([0-9.]+) s", report),
        "summary": rows,
        "slices": slices.to_dict(orient="records"),
        "cards": cards,
    }


def main():
    data = build_data()
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

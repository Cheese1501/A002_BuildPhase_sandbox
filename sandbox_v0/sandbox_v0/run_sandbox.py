"""Sandbox v0 — chạy toàn bộ pipeline Adaptive Annotation Orchestrator trên dữ liệu giả lập.

    python run_sandbox.py                 # mặc định 4000 ảnh
    python run_sandbox.py --n 8000 --eps 0.08

Kết quả: results/report.md, results/*.csv, results/*.png
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aao.simulate import simulate, SimConfig
from aao.humans import simulate_outcomes, HumanConfig
from aao.features import build_features
from aao.scorers import CostRiskGBM, JevStandIn, PerClassCalibrator
from aao.policies import crc_threshold, route_threshold, oracle_routes, evaluate_routes
from aao.cost_model import fit_op_seconds, batch_errors
from aao.io_cvat import working_time_per_job, demo_events

OUT = "results"


def split(n, seed=0, fr=(0.4, 0.2)):
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(fr[0] * n), int((fr[0] + fr[1]) * n)
    return idx[:a], idx[a:b], idx[b:]


def run_policies(eps, Yc, Yt, Xc, Xt, Sc, St, pc, pt, jc, jt, calib, lam_jev):
    """Trả về dict tên -> mảng route trên tập test."""
    R = {}
    n = len(Yt)
    R["A Manual 100%"] = np.full(n, "MAN")
    R["B AI + người sửa 100%"] = np.full(n, "AIH")
    R["B' AI-only + QC mẫu"] = np.full(n, "AI")

    # C1: ngưỡng confidence trung bình (thô)
    sc, st = 1 - Xc["conf_mean"].to_numpy(), 1 - Xt["conf_mean"].to_numpy()
    t = crc_threshold(sc, Yc["loss_AI"].to_numpy(), Yc["loss_AIH"].to_numpy(), eps)
    R["C1 Ngưỡng confidence"] = route_threshold(st, t, "AIH")

    # C3: confidence đã calibrate theo class
    sc = np.array([calib.image_score(s) for s in Sc]); st = np.array([calib.image_score(s) for s in St])
    t = crc_threshold(sc, Yc["loss_AI"].to_numpy(), Yc["loss_AIH"].to_numpy(), eps)
    R["C3 Ngưỡng đã calibrate"] = route_threshold(st, t, "AIH")
    c3_scores = (sc, st)

    # C4: hai ngưỡng trên confidence -> AI / AIH / MAN
    sc, st = 1 - Xc["conf_mean"].to_numpy(), 1 - Xt["conf_mean"].to_numpy()
    best = None
    for q in np.linspace(0.5, 1.0, 11):
        t_hi = np.quantile(sc, q)
        other_c = np.where(sc > t_hi, "MAN", "AIH")
        loss_else = np.where(other_c == "MAN", Yc["loss_MAN"], Yc["loss_AIH"])
        t = crc_threshold(sc, Yc["loss_AI"].to_numpy(), loss_else, eps)
        rc = route_threshold(sc, t, other_c)
        cost = evaluate_routes(Yc, rc)["hours"]
        if best is None or cost < best[0]:
            best = (cost, t_hi, t)
    _, t_hi, t = best
    R["C4 Hai ngưỡng, ba luồng"] = route_threshold(st, t, np.where(st > t_hi, "MAN", "AIH"))

    # D-GBM: ước lượng chi phí + rủi ro; AIH vs MAN theo chi phí kỳ vọng; AI theo CRC trên r̂_AI
    # λ (giây cho 1 đơn vị lỗi) quyết định khi nào trả thêm tiền cho MAN để "mua lại" ngân sách lỗi;
    # điểm cho AI = rủi ro tăng thêm / giây tiết kiệm (giống bài toán cái túi, tham lam).
    def d_routes(p, lam):
        man = p["c_MAN"] + lam * p["r_MAN"] < p["c_AIH"] + lam * p["r_AIH"]
        other = np.where(man, "MAN", "AIH")
        c_else = np.where(man, p["c_MAN"], p["c_AIH"]); r_else = np.where(man, p["r_MAN"], p["r_AIH"])
        score = (p["r_AI"] - r_else) / np.maximum(c_else - p["c_AI"], 1.0)
        return other, score.to_numpy() if hasattr(score, "to_numpy") else score

    best, nc = None, len(Yc)
    for lam in [0, 100, 300, 600, 1000, 2000, 4000, 8000, 16000]:
        oc, sc = d_routes(pc, lam)
        loss_else = np.where(oc == "MAN", Yc["loss_MAN"], Yc["loss_AIH"])
        t = crc_threshold(sc, Yc["loss_AI"].to_numpy(), loss_else, eps)
        m = evaluate_routes(Yc, route_threshold(sc, t, oc))
        feasible = nc / (nc + 1) * m["image_escape"] + 1 / (nc + 1) <= eps
        key = (not feasible, m["hours"] if feasible else m["image_escape"])
        if best is None or key < best[0]:
            best = (key, lam, t)
    _, lam, t = best
    ot, st = d_routes(pt, lam)
    R["D Router GBM (chi phí + rủi ro)"] = route_threshold(st, t, ot)

    # D-Jev (stand-in): xác suất 3 lựa chọn; AI theo CRC trên 1 - P(AI)
    oc = np.where(jc[:, 2] > jc[:, 1], "MAN", "AIH"); ot = np.where(jt[:, 2] > jt[:, 1], "MAN", "AIH")
    loss_else = np.where(oc == "MAN", Yc["loss_MAN"], Yc["loss_AIH"])
    t = crc_threshold(1 - jc[:, 0], Yc["loss_AI"].to_numpy(), loss_else, eps)
    R["D Router kiểu Jev (stand-in)"] = route_threshold(1 - jt[:, 0], t, ot)

    # R: ngẫu nhiên cùng tỉ lệ với D-GBM
    d = R["D Router GBM (chi phí + rủi ro)"]
    R["R Ngẫu nhiên (cùng tỉ lệ D)"] = np.random.default_rng(1).permutation(d)
    R["O Oracle (biết đáp án)"] = oracle_routes(Yt, eps)
    return R, c3_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--eps", type=float, default=None,
                    help="mức lỗi cho phép (trung bình theo ảnh). Mặc định = lỗi của B trên calib")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    # 1) Dữ liệu + pre-label (giả lập)
    S = simulate(SimConfig(n_images=a.n, seed=a.seed))
    # 2) Người: thời gian + lỗi còn sót cho cả 3 luồng (full-information)
    Y = simulate_outcomes(S, HumanConfig(seed=a.seed + 4))
    # 3) Thẻ trạng thái
    X, cards = build_features(S)
    with open(f"{OUT}/state_cards_sample.jsonl", "w") as f:
        for c in cards[:20]:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    tr, ca, te = split(len(S), a.seed)
    Xtr, Xc, Xt = X.iloc[tr].reset_index(drop=True), X.iloc[ca].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    Ytr, Yc, Yt = Y.iloc[tr].reset_index(drop=True), Y.iloc[ca].reset_index(drop=True), Y.iloc[te].reset_index(drop=True)
    Str, Sc, St = [S[i] for i in tr], [S[i] for i in ca], [S[i] for i in te]
    eps = a.eps if a.eps is not None else float(Yc["loss_AIH"].mean())

    # 4) Hiệu chỉnh giây/thao tác từ "log" (M31) — so với giá trị thật của mô phỏng
    beta = fit_op_seconds(Ytr)

    # 5) Bộ chấm
    gbm = CostRiskGBM().fit(Xtr, Ytr)
    pc, pt = gbm.predict(Xc), gbm.predict(Xt)
    lam_jev = 600.0  # 1 đơn vị lỗi (100% object sai) ~ 600 s công sửa lại: giả định
    jev = JevStandIn(lam=lam_jev).fit(Xtr, Ytr)
    jc, jt = jev.predict_proba(Xc), jev.predict_proba(Xt)
    calib = PerClassCalibrator().fit(Str)

    # 6) Chính sách tại mức eps
    R, (c3c, c3t) = run_policies(eps, Yc, Yt, Xc, Xt, Sc, St, pc, pt, jc, jt, calib, lam_jev)
    res = pd.DataFrame({k: evaluate_routes(Yt, v) for k, v in R.items()}).T
    res["dat_eps"] = res["image_escape"] <= eps + 1e-9
    res.to_csv(f"{OUT}/summary.csv")
    c3, d, o = (res.loc["C3 Ngưỡng đã calibrate", "hours"], res.loc["D Router GBM (chi phí + rủi ro)", "hours"],
                res.loc["O Oracle (biết đáp án)", "hours"])
    gap_closed = (c3 - d) / (c3 - o) if c3 > o else float("nan")

    # 7) Pareto: quét eps
    eps_grid = np.round(np.linspace(Yt["loss_MAN"].mean() + 0.01, Yt["loss_AIH"].mean() * 1.6, 9), 4)
    par = []
    for e in eps_grid:
        Re, _ = run_policies(e, Yc, Yt, Xc, Xt, Sc, St, pc, pt, jc, jt, calib, lam_jev)
        for k in ["C1 Ngưỡng confidence", "C3 Ngưỡng đã calibrate", "C4 Hai ngưỡng, ba luồng",
                  "D Router GBM (chi phí + rủi ro)", "D Router kiểu Jev (stand-in)", "O Oracle (biết đáp án)"]:
            m = evaluate_routes(Yt, Re[k]); par.append({"eps": e, "policy": k, **m})
    par = pd.DataFrame(par); par.to_csv(f"{OUT}/pareto.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for k, g in par.groupby("policy"):
        ax.plot(g["image_escape"], g["hours"], marker="o", label=k)
    for k in ["A Manual 100%", "B AI + người sửa 100%"]:
        ax.scatter(res.loc[k, "image_escape"], res.loc[k, "hours"], s=80, marker="s", label=k)
    ax.set_xlabel("Tỉ lệ lỗi lọt trung bình theo ảnh (tập test)")
    ax.set_ylabel("Giờ công người (tập test)")
    ax.set_title("Đường chi phí – chất lượng (càng gần góc dưới trái càng tốt)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/pareto.png", dpi=130); plt.close(fig)

    # 8) M31: sai số dự đoán thời gian sửa (luồng AIH)
    mae = float(np.abs(pt["c_AIH"] - Yt["time_AIH"]).mean())
    naive_rate = Ytr["time_AIH"].sum() / max(Ytr["n_pred"].sum(), 1)
    naive = Xt["n_pred"].to_numpy() * naive_rate
    mae_naive = float(np.abs(naive - Yt["time_AIH"]).mean())

    # 9) M48: ước lượng theo batch 50 ảnh
    b_gbm = batch_errors(pt["c_AIH"].to_numpy(), Yt["time_AIH"].to_numpy())
    b_naive = batch_errors(naive, Yt["time_AIH"].to_numpy())

    # 10) M13: recall lỗi pre-label khi review top 20% ảnh
    err = Yt["n_err_pre"].to_numpy(float)
    def recall_top(score, k=0.2):
        top = np.argsort(-score)[: int(k * len(score))]
        return err[top].sum() / err.sum()
    m13 = {
        "Ngẫu nhiên": recall_top(np.random.default_rng(3).random(len(err))),
        "Confidence thấp": recall_top(-Xt["conf_mean"].to_numpy()),
        "Calibrate theo class (C3)": recall_top(c3t),
        "r̂_AI × số box (bộ chấm GBM)": recall_top(pt["r_AI"].to_numpy() * np.maximum(Xt["n_pred"].to_numpy(), 1)),
    }

    # 11) Data mining: lát cắt bị đẩy sang người nhiều nhất
    dr = R["D Router GBM (chi phí + rủi ro)"]
    sl = Yt.assign(route=dr).groupby("slice").agg(
        so_anh=("id", "size"), ti_le_AI=("route", lambda r: (r == "AI").mean()),
        ti_le_MAN=("route", lambda r: (r == "MAN").mean()),
        loi_pre_label_tb=("loss_AI", "mean"), giay_AIH_tb=("time_AIH", "mean"), giay_MAN_tb=("time_MAN", "mean"))
    sl.to_csv(f"{OUT}/routing_by_slice.csv")

    # 12) Kiểm tra đọc log CVAT
    cv = working_time_per_job(demo_events())

    # ---- Báo cáo
    hc = HumanConfig()
    true_b = pd.Series([hc.t0_aih, hc.t_ver, hc.t_adj, hc.t_del, hc.t_draw, hc.t_cls], index=beta.index)
    L = []
    L.append("# Sandbox v0 — kết quả chạy thử\n")
    L.append(f"Dữ liệu **giả lập** kiểu BDD100K: {a.n} ảnh (train {len(tr)}, calib {len(ca)}, test {len(te)}). "
             f"Mức lỗi cho phép ε = **{eps:.3f}** (trung bình theo ảnh"
             f"{' — bằng mức lỗi của quy trình B hiện tại' if a.eps is None else ''}).\n")
    L.append("> Các con số dưới đây chỉ kiểm tra pipeline chạy đúng logic. Chúng KHÔNG phải kết quả nghiên cứu.\n")
    L.append("## 1. So sánh chính sách trên tập test\n")
    show = res[["hours", "sec_per_image", "image_escape", "object_error_rate", "sec_per_accepted",
                "share_AI", "share_AIH", "share_MAN", "dat_eps"]].copy()
    show.columns = ["Giờ công", "Giây/ảnh", "Lỗi lọt/ảnh", "Lỗi/object", "Giây/ảnh đạt chuẩn",
                    "% AI", "% AIH", "% MAN", "Đạt ε?"]
    for c in ["% AI", "% AIH", "% MAN"]:
        show[c] = (show[c] * 100).round(1)
    L.append(show.round(3).to_markdown() + "\n")
    L.append(f"**Gap closed** = (C3 − D) / (C3 − Oracle) = **{gap_closed:.2f}** "
             f"(D-GBM lấp được {gap_closed*100:.0f}% khoảng cách từ ngưỡng đã calibrate đến oracle).\n")
    L.append("![pareto](pareto.png)\n")
    piv = par.pivot_table(index="eps", columns="policy", values="hours")
    keep = ["C3 Ngưỡng đã calibrate", "D Router GBM (chi phí + rủi ro)", "D Router kiểu Jev (stand-in)", "O Oracle (biết đáp án)"]
    sav = (1 - piv[keep].div(res.loc["B AI + người sửa 100%", "hours"])) * 100
    esc = par.pivot_table(index="eps", columns="policy", values="image_escape")[keep]
    tab = sav.round(1).astype(str)
    for e in tab.index:
        for k in keep:
            if esc.loc[e, k] > e + 0.002:
                tab.loc[e, k] = f"không đạt ({esc.loc[e, k]:.3f})"
    L.append("Giờ công tiết kiệm so với B (%) ở từng mức ε trên tập test. ε nhỏ hơn mức lỗi của B nghĩa là đòi "
             "chất lượng cao hơn quy trình hiện tại; số âm = tốn hơn B; \"không đạt\" = lỗi thực tế trên test vượt ε:\n")
    L.append(tab.to_markdown() + "\n")
    L.append("## 2. M31 — dự đoán thời gian sửa (luồng AI + người sửa)\n")
    L.append(f"- MAE theo ảnh: bộ chấm GBM **{mae:.1f} s**, baseline ngây thơ (số box × giây trung bình) {mae_naive:.1f} s.\n")
    L.append("- Hiệu chỉnh giây/thao tác bằng hồi quy NNLS (so với giá trị thật của mô phỏng):\n")
    L.append(pd.DataFrame({"Ước lượng (s)": beta.round(1), "Giá trị mô phỏng (s)": true_b}).to_markdown() + "\n")
    L.append("  Lệch ở `b0`, `n_del`, `n_draw` là do mô phỏng có hệ số phạt khi nhiều box rác và nhiễu theo người — đúng loại lệch sẽ gặp với log thật.\n")
    L.append("## 3. M48 — ước lượng nhân lực theo batch 50 ảnh\n")
    L.append(pd.DataFrame({"Bộ chấm GBM": b_gbm, "Ngây thơ": b_naive}).T.round(3).to_markdown() + "\n")
    L.append("## 4. M13 — recall lỗi pre-label khi review top 20% ảnh\n")
    L.append(pd.Series(m13, name="Recall").round(3).to_frame().to_markdown() + "\n")
    L.append("## 5. Data mining — router đẩy nhóm ảnh nào sang người\n")
    L.append(sl.round(3).to_markdown() + "\n")
    L.append("## 6. Đọc log CVAT (log mẫu)\n")
    L.append(cv.to_markdown(index=False) + "\n")
    L.append("Job 2 có khoảng nghỉ 292 s > 100 s nên không tính vào working time, đúng quy tắc của CVAT.\n")
    with open(f"{OUT}/report.md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L[:6]))
    print(f"\nĐã ghi {OUT}/report.md")


if __name__ == "__main__":
    main()

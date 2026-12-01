# Adaptive Annotation Orchestrator — Sandbox v0

Bản chạy thử để **hiểu toàn bộ pipeline trước khi làm với dữ liệu thật**. Mọi thứ chạy
trên dữ liệu **giả lập kiểu BDD100K** trong khoảng 30 giây, không cần GPU, không cần
tải BDD100K, không cần CVAT hay Jev.

> Số liệu trong `results/` chỉ cho biết code chạy đúng logic. Đừng đưa chúng vào báo cáo
> như kết quả nghiên cứu: dữ liệu, detector và người gán nhãn đều là giả lập.

## Chạy

```bash
pip install numpy pandas scipy scikit-learn matplotlib tabulate pytest
python -m pytest -q            # 4 test lõi
python run_sandbox.py          # 4000 ảnh, ε = mức lỗi của quy trình B
python run_sandbox.py --n 8000 --eps 0.12 --seed 3
python make_demo.py            # trang demo cho người không chuyên → results/demo.html
```

Kết quả nằm trong `results/`:

| File | Nội dung |
| --- | --- |
| `report.md` | Báo cáo tổng hợp (đọc file này trước) |
| `summary.csv` | Bảng so sánh mọi chính sách ở mức ε mặc định |
| `pareto.png`, `pareto.csv` | Đường chi phí – chất lượng khi quét ε |
| `routing_by_slice.csv` | Router đẩy nhóm ảnh nào sang người (data mining) |
| `state_cards_sample.jsonl` | 20 thẻ trạng thái mẫu — đúng dạng sẽ gửi cho Jev |

## Pipeline chạy những gì

```
simulate.py   ảnh + nhãn chuẩn + pre-label có lỗi (đêm/mưa/đông/box nhỏ khó hơn)
   ↓
matching.py   Hungarian 1−IoU → đếm thao tác: xác nhận / chỉnh / xóa / vẽ thêm / đổi class
   ↓
humans.py     thời gian + lỗi còn sót cho cả 3 luồng AI, AIH, MAN (mỗi ảnh)
   ↓
features.py   thẻ trạng thái JSON (chỉ dùng output detector + metadata, KHÔNG dùng GT)
   ↓
scorers.py    bộ chấm: GBM (ĉ, r̂) · Jev stand-in (xác suất 3 luồng) · chỗ cắm Jev thật / LLM mở
   ↓
policies.py   chọn luồng + chọn ngưỡng bằng conformal risk control (lỗi ≤ ε)
   ↓
run_sandbox.py  chia train/calib/test, chạy baseline A–O, quét ε, báo cáo M31/M13/M48
```

`io_cvat.py` (đọc log CVAT → thời gian mỗi job) và `io_bdd.py` (đọc nhãn BDD100K +
output detector thật) đã viết sẵn cho v1.

## Ai đọc phần nào trước

| Người | Đọc / sửa | Bài tập làm quen |
| --- | --- | --- |
| TV1 — Router & Jev | `scorers.py`, `policies.py`, phần D trong `run_sandbox.py` | Đổi điểm cho luồng AI của D thành chỉ `r_AI`, chạy lại, xem giờ công thay đổi thế nào |
| TV2 — Model pre-label | `simulate.py`, `matching.py` | Tăng `night_overconfidence` lên 2.0: C1 (confidence thô) có tệ đi không? |
| TV3 — GT chi phí (M31, M48) | `humans.py`, `cost_model.py`, `io_cvat.py` | Đổi `t_draw` thành 35 s: tỉ lệ ảnh mà sửa đắt hơn vẽ thay đổi ra sao? |
| TV4 — GT chất lượng (M13, M29) | phần lỗi còn sót trong `humans.py`, mục M13 trong báo cáo | Giảm xác suất bắt lỗi khi neo vào pre-label: luồng AIH có còn đạt ε không? |
| TV5 — Đánh giá & mining | `run_sandbox.py`, `policies.evaluate_routes` | Thêm một lát cắt theo `scene` vào bảng data mining |

## Kết quả lần chạy mặc định (4000 ảnh giả lập, seed 7)

- **Gán tay (A)** tốn khoảng 437 s/ảnh, **AI + người sửa (B)** khoảng 226 s/ảnh với lỗi lọt 9,6%/ảnh.
  Đây là "quy trình hiện tại" làm mốc ε.
- Ở cùng mức lỗi với B, **ngưỡng confidence (C1, C3) không giao được ảnh nào cho AI**:
  pre-label một mình sai quá nhiều, nên chỉ có thể tiết kiệm nếu bù rủi ro bằng cách
  gửi vài ảnh khó sang gán tay. Router D làm đúng việc đó (3% AI, 4,8% MAN) và tiết kiệm
  khoảng 2%. Oracle cho thấy dư địa tối đa khoảng 19%.
- Khi nới ε, D tiết kiệm hơn C3 ở mọi mức đạt được (xem `pareto.png`). Ở ε chặt hơn B,
  C3 không đạt; D đạt nhưng phải trả thêm nhiều giờ gán tay.
- **M31:** sai số thời gian sửa 83 s/ảnh, so với 119 s của cách ngây thơ (số box × giây trung bình).
- **M13:** review 20% ảnh có điểm rủi ro cao nhất bắt được 33% lỗi pre-label, so với 20% nếu chọn ngẫu nhiên
  và 26% nếu chọn theo confidence thấp.
- **Data mining:** router đẩy 39% ảnh "đêm + thời tiết xấu" sang gán tay, so với 0,6% ảnh "ngày + quang".
- Có trường hợp chính sách đạt ε trên calib nhưng vượt nhẹ trên test. Đảm bảo của conformal
  là theo kỳ vọng, nên luôn phải kiểm lại trên tập test và theo từng lát cắt.

## Những giả định cần thay bằng dữ liệu thật

| Giả định trong v0 | Thay bằng gì ở v1 |
| --- | --- |
| Ảnh, nhãn, pre-label sinh ngẫu nhiên | BDD100K val (`io_bdd.load_bdd_labels`) + output YOLO/RT-DETR thật (`io_bdd.to_samples`) |
| Giây/thao tác (`HumanConfig`) | Pilot CVAT: `io_cvat.working_time_per_job` → `cost_model.fit_op_seconds` |
| Xác suất người bắt lỗi | Planted errors trên gold set |
| `tta_consensus` giả lập | Chạy detector với ảnh lật/scale, đo độ trùng box |
| Jev stand-in (GBM học nhãn oracle) | `TypeSafeJevClient` khi có early access, hoặc `OpenLLMJevStyle` |
| λ = 600 s cho 1 đơn vị lỗi | Hỏi mentor/doanh nghiệp: sửa lại một ảnh lỗi tốn bao nhiêu |

## Giới hạn đã biết

- Cả 3 luồng được "chạy" cho mọi ảnh (full-information). Ngoài đời mỗi ảnh chỉ đi một
  luồng, nên nghiên cứu người phải gán luồng ngẫu nhiên trong từng nhóm ảnh.
- Luồng AI tính chi phí và lỗi theo kỳ vọng của QC lấy mẫu 10%, chưa mô phỏng trả lại cả lô.
- Rủi ro đo theo ảnh (lỗi / số object, chặn trên 1) để dùng được công thức conformal;
  báo cáo kèm tỉ lệ lỗi theo object.
- Hiệu chỉnh NNLS lệch ở `b0`, `n_del`, `n_draw` vì mô phỏng có phạt "tìm object giữa
  nhiều box rác". Với log thật nên thêm số hạng tương tác hoặc dùng GBM.

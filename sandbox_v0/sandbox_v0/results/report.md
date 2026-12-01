# Sandbox v0 — kết quả chạy thử

Dữ liệu **giả lập** kiểu BDD100K: 4000 ảnh (train 1600, calib 800, test 1600). Mức lỗi cho phép ε = **0.099** (trung bình theo ảnh — bằng mức lỗi của quy trình B hiện tại).

> Các con số dưới đây chỉ kiểm tra pipeline chạy đúng logic. Chúng KHÔNG phải kết quả nghiên cứu.

## 1. So sánh chính sách trên tập test

|                                 |   Giờ công |   Giây/ảnh |   Lỗi lọt/ảnh |   Lỗi/object |   Giây/ảnh đạt chuẩn |   % AI |   % AIH |   % MAN | Đạt ε?   |
|:--------------------------------|-----------:|-----------:|--------------:|-------------:|---------------------:|-------:|--------:|--------:|:---------|
| A Manual 100%                   |    194.152 |    436.843 |         0.026 |        0.028 |              591.828 |    0   |     0   |   100   | True     |
| B AI + người sửa 100%           |    100.236 |    225.531 |         0.096 |        0.104 |              596.444 |    0   |   100   |     0   | True     |
| B' AI-only + QC mẫu             |     10.61  |     23.873 |         0.428 |        0.439 |             1364.19  |  100   |     0   |     0   | False    |
| C1 Ngưỡng confidence            |    100.236 |    225.531 |         0.096 |        0.104 |              596.444 |    0   |   100   |     0   | True     |
| C3 Ngưỡng đã calibrate          |    100.236 |    225.531 |         0.096 |        0.104 |              596.444 |    0   |   100   |     0   | True     |
| C4 Hai ngưỡng, ba luồng         |    100.376 |    225.846 |         0.096 |        0.104 |              594.331 |    0   |    99.4 |     0.6 | True     |
| D Router GBM (chi phí + rủi ro) |     98.369 |    221.33  |         0.098 |        0.11  |              566.606 |    3   |    92.2 |     4.8 | True     |
| D Router kiểu Jev (stand-in)    |     99.999 |    224.998 |         0.095 |        0.108 |              548.775 |    4.5 |    86.1 |     9.4 | True     |
| R Ngẫu nhiên (cùng tỉ lệ D)     |    102.081 |    229.683 |         0.103 |        0.111 |              601.461 |    3   |    92.2 |     4.8 | False    |
| O Oracle (biết đáp án)          |     80.871 |    181.96  |         0.099 |        0.126 |              365.29  |   16.8 |    64.8 |    18.5 | True     |

**Gap closed** = (C3 − D) / (C3 − Oracle) = **0.10** (D-GBM lấp được 10% khoảng cách từ ngưỡng đã calibrate đến oracle).

![pareto](pareto.png)

Giờ công tiết kiệm so với B (%) ở từng mức ε trên tập test. ε nhỏ hơn mức lỗi của B nghĩa là đòi chất lượng cao hơn quy trình hiện tại; số âm = tốn hơn B; "không đạt" = lỗi thực tế trên test vượt ε:

|    eps | C3 Ngưỡng đã calibrate   |   D Router GBM (chi phí + rủi ro) | D Router kiểu Jev (stand-in)   |   O Oracle (biết đáp án) |
|-------:|:-------------------------|----------------------------------:|:-------------------------------|-------------------------:|
| 0.0363 | không đạt (0.096)        |                             -62.3 | không đạt (0.082)              |                    -15.6 |
| 0.0509 | không đạt (0.096)        |                             -39.2 | không đạt (0.082)              |                     -4.3 |
| 0.0656 | không đạt (0.096)        |                             -18.5 | không đạt (0.082)              |                      4.1 |
| 0.0802 | không đạt (0.096)        |                              -6.4 | -5.0                           |                     11.2 |
| 0.0949 | 0.0                      |                               0   | -0.8                           |                     17.7 |
| 0.1095 | 2.1                      |                               5.6 | 3.4                            |                     23.5 |
| 0.1242 | không đạt (0.128)        |                              10.7 | 8.4                            |                     29   |
| 0.1388 | 8.7                      |                              12.4 | 14.7                           |                     34   |
| 0.1535 | 11.4                     |                              18.9 | 18.0                           |                     38.9 |

## 2. M31 — dự đoán thời gian sửa (luồng AI + người sửa)

- MAE theo ảnh: bộ chấm GBM **82.9 s**, baseline ngây thơ (số box × giây trung bình) 119.0 s.

- Hiệu chỉnh giây/thao tác bằng hồi quy NNLS (so với giá trị thật của mô phỏng):

|           |   Ước lượng (s) |   Giá trị mô phỏng (s) |
|:----------|----------------:|-----------------------:|
| b0_mo_anh |             1.8 |                     10 |
| n_ver     |             0.9 |                      2 |
| n_adj     |             7.1 |                      7 |
| n_del     |            14.1 |                      3 |
| n_draw    |            32.8 |                     24 |
| n_cls     |             4   |                      4 |

  Lệch ở `b0`, `n_del`, `n_draw` là do mô phỏng có hệ số phạt khi nhiều box rác và nhiễu theo người — đúng loại lệch sẽ gặp với log thật.

## 3. M48 — ước lượng nhân lực theo batch 50 ảnh

|             |   n_batches |   WAPE |   MAPE |
|:------------|------------:|-------:|-------:|
| Bộ chấm GBM |          32 |  0.083 |  0.079 |
| Ngây thơ    |          32 |  0.093 |  0.094 |

## 4. M13 — recall lỗi pre-label khi review top 20% ảnh

|                              |   Recall |
|:-----------------------------|---------:|
| Ngẫu nhiên                   |    0.205 |
| Confidence thấp              |    0.262 |
| Calibrate theo class (C3)    |    0.237 |
| r̂_AI × số box (bộ chấm GBM) |    0.327 |

## 5. Data mining — router đẩy nhóm ảnh nào sang người

| slice             |   so_anh |   ti_le_AI |   ti_le_MAN |   loi_pre_label_tb |   giay_AIH_tb |   giay_MAN_tb |
|:------------------|---------:|-----------:|------------:|-------------------:|--------------:|--------------:|
| day|bad_weather   |      171 |      0.023 |       0.07  |              0.497 |       254.075 |       406.658 |
| day|clear         |      825 |      0.036 |       0.006 |              0.323 |       182.292 |       439.858 |
| night|bad_weather |      106 |      0.009 |       0.387 |              0.689 |       361.704 |       454.846 |
| night|clear       |      498 |      0.026 |       0.038 |              0.521 |       258.375 |       438.381 |

## 6. Đọc log CVAT (log mẫu)

|   job_id |   user_id |   working_time_s |   wall_clock_s |   n_event_delete:object |   n_event_draw:object |   n_event_load:job |   n_event_save:job |   n_event_update:object |
|---------:|----------:|-----------------:|---------------:|------------------------:|----------------------:|-------------------:|-------------------:|------------------------:|
|        1 |         7 |               40 |             40 |                       0 |                     2 |                  1 |                  1 |                       1 |
|        2 |         7 |               13 |            305 |                       1 |                     1 |                  1 |                  1 |                       0 |

Job 2 có khoảng nghỉ 292 s > 100 s nên không tính vào working time, đúng quy tắc của CVAT.

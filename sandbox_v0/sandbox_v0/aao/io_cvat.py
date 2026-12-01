"""Đọc log events CVAT -> thời gian làm việc theo job (ground truth chi phí).

Theo tài liệu CVAT Analytics: server cộng khoảng cách giữa các event liên tiếp
nếu khoảng cách <= 100 s. Export: POST /api/events/export -> CSV.
Quy ước nhóm: mỗi ảnh một job => thời gian job = thời gian ảnh.
Cột tối thiểu cần có: job_id, user_id, timestamp, scope.
"""
import pandas as pd

IDLE_GAP_S = 100


def working_time_per_job(events: pd.DataFrame, idle_gap=IDLE_GAP_S) -> pd.DataFrame:
    ev = events.copy()
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], utc=True)
    ev = ev.sort_values(["job_id", "user_id", "timestamp"])
    gap = ev.groupby(["job_id", "user_id"])["timestamp"].diff().dt.total_seconds()
    ev["active_s"] = gap.where(gap <= idle_gap, 0).fillna(0)
    ops = ev.pivot_table(index="job_id", columns="scope", values="timestamp",
                         aggfunc="count", fill_value=0)
    out = ev.groupby("job_id").agg(user_id=("user_id", "first"),
                                   working_time_s=("active_s", "sum"),
                                   wall_clock_s=("timestamp", lambda t: (t.max() - t.min()).total_seconds()))
    return out.join(ops.add_prefix("n_event_")).reset_index()


def demo_events() -> pd.DataFrame:
    """Log mẫu nhỏ để kiểm tra hàm (không phải log thật)."""
    t0 = pd.Timestamp("2026-12-01T08:00:00Z")
    rows = []
    for job, secs, scopes in [(1, [0, 5, 20, 31, 40], ["load:job", "draw:object", "draw:object", "update:object", "save:job"]),
                              (2, [0, 8, 300, 305], ["load:job", "delete:object", "draw:object", "save:job"])]:
        for s, sc in zip(secs, scopes):
            rows.append({"job_id": job, "user_id": 7, "timestamp": t0 + pd.Timedelta(seconds=s), "scope": sc})
    return pd.DataFrame(rows)

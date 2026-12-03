"""Tăng cường dữ liệu trên landmark thô (chỉ dùng khi train).

Input/Output: lm (T,225) toạ độ chuẩn hoá theo ảnh 640x480 (0 = không thấy), ts_ms (T,)
Các phép (ngẫu nhiên mỗi lần gọi):
    1. Hình học: xoay ±10°, co giãn 0.9–1.1, dịch ±5% quanh tâm ảnh (trên pixel, giữ đúng tỉ lệ khung)
       -> mô phỏng người ký đứng lệch / xa gần / camera hơi nghiêng
    2. Cắt thời gian: bỏ ngẫu nhiên tới 10% đầu và 10% cuối video
    3. Bỏ frame: bỏ ngẫu nhiên 20% số frame (giữ frame đầu và cuối) -> nhịp frame không đều như trên Pi
    4. Mất tay: mỗi tay bị xoá (=0) ở ~10% số frame -> mô phỏng MediaPipe sót tay
"""
import numpy as np

W, H = 640.0, 480.0


def augment(lm, ts, rng, rot_deg=10, scale=(0.9, 1.1), shift=0.05, crop=0.1, drop=0.2, hand_drop=0.1):
    lm = np.asarray(lm, np.float32).copy()
    ts = np.asarray(ts).copy()
    T = len(ts)

    # 1. Hình học (trên pixel để xoay đúng góc), điểm = 0 (không thấy) giữ nguyên 0
    pts = lm.reshape(T, -1, 3)                                   # (T, 75, 3): 42 điểm tay + 33 pose
    seen = np.abs(pts).sum(-1) > 0
    a = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    s = rng.uniform(*scale)
    R = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.array([W / 2, H / 2])
    d = rng.uniform(-shift, shift, 2) * [W, H]
    xy = pts[..., :2] * [W, H]
    xy = (xy - c) @ R.T + c + d
    pts[..., :2] = np.where(seen[..., None], xy / [W, H], 0)
    pts[..., 2] *= np.where(seen, s, 0)

    # 4. Mất tay ngẫu nhiên
    for k in range(2):
        gone = rng.random(T) < hand_drop
        pts[gone, k * 21:(k + 1) * 21] = 0
    lm = pts.reshape(T, -1)

    # 2. Cắt đầu / cuối, 3. bỏ frame
    if T >= 10:
        a0 = int(rng.integers(0, int(crop * T) + 1))
        b0 = T - int(rng.integers(0, int(crop * T) + 1))
        keep = np.arange(a0, b0)
        mid = keep[1:-1][rng.random(len(keep) - 2) >= drop]
        keep = np.concatenate([[keep[0]], mid, [keep[-1]]])
        lm, ts = lm[keep], ts[keep]
    return lm, ts

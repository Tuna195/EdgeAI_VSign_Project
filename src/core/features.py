"""Đặc trưng từ landmark MediaPipe — DÙNG CHUNG cho train (Kaggle) và chạy thật (Pi).

Input : landmarks (T, 225) float32 theo bố cục extractor_config (tay 'Left' 0:63 | tay 'Right' 63:126 | pose 126:225),
        x, y chuẩn hoá theo ảnh 640x480 (sau letterbox), không thấy = 0
        ts_ms (T,) thời điểm từng frame (ms), tăng dần
Output: (N, F) float32, N frame lấy đều THEO THỜI GIAN, F = FEAT_DIM

Các bước (cho 1 video / 1 cửa sổ):
    1. Đổi x, y sang pixel (x*640, y*480): sửa tỉ lệ khung hình, ảnh vuông letterbox hay 4:3 đều đúng hình học
    2. Cờ có tay; nội suy tay bị mất NGẮN (<= max_gap_ms) giữa 2 frame có tay
    3. Chuẩn hoá theo cơ thể: gốc = trung điểm 2 vai, đơn vị = độ rộng vai (trung vị cả video)
    4. Hình bàn tay: toạ độ tay so với cổ tay, chia cho cỡ bàn tay (cổ tay -> gốc ngón giữa)
    5. Lấy mẫu lại về N điểm cách đều theo thời gian (nội suy tuyến tính)

Vector mỗi frame (F = 248):
    pose thân trên 17 điểm (0..16) x,y theo cơ thể              34
    2 tay x,y theo cơ thể (vị trí tay trong không gian ký)        84
    2 tay x,y,z theo cổ tay / cỡ bàn tay (hình bàn tay)          126
    cờ có tay [Left, Right]                                       2
    cờ có pose, cờ tay được nội suy (bất kỳ)                      2
"""
import numpy as np

IMG_W, IMG_H = 640, 480
N_HAND, N_POSE = 21, 33
POSE_UPPER = list(range(17))           # mặt, vai, khuỷu, cổ tay, bàn tay (pose)
L_SH, R_SH = 11, 12                    # vai trái / phải (theo nhãn pose)
WRIST, MID_MCP = 0, 9                  # cổ tay, gốc ngón giữa (hand)
FEAT_DIM = len(POSE_UPPER) * 2 + 2 * N_HAND * 2 + 2 * N_HAND * 3 + 2 + 2


def split_landmarks(lm):
    """(T,225) -> hands (T,2,21,3), pose (T,33,3), toạ độ x,y đổi sang pixel."""
    lm = np.asarray(lm, np.float32)
    hands = lm[:, :126].reshape(-1, 2, N_HAND, 3).copy()
    pose = lm[:, 126:].reshape(-1, N_POSE, 3).copy()
    for a in (hands, pose):
        a[..., 0] *= IMG_W
        a[..., 1] *= IMG_H
    return hands, pose


def fill_short_gaps(x, present, ts, max_gap_ms):
    """Nội suy tuyến tính các đoạn mất ngắn. x (T,...), present (T,) bool. Trả x mới, cờ đã nội suy."""
    x, filled = x.copy(), np.zeros(len(x), bool)
    idx = np.flatnonzero(present)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and ts[b] - ts[a] <= max_gap_ms:
            w = ((ts[a + 1:b] - ts[a]) / (ts[b] - ts[a]))[:, None, None]
            x[a + 1:b] = (1 - w) * x[a] + w * x[b]
            filled[a + 1:b] = True
    return x, filled


def resample(x, ts, n):
    """Nội suy (T, D) về n điểm cách đều theo thời gian."""
    if len(ts) == 1:
        return np.repeat(x[:1], n, 0)
    t = np.linspace(ts[0], ts[-1], n)
    return np.stack([np.interp(t, ts, x[:, j]) for j in range(x.shape[1])], 1).astype(np.float32)


def frame_features(lm, ts_ms, max_gap_ms=200):
    """(T,225), (T,) -> (T, FEAT_DIM) theo từng frame (chưa lấy mẫu lại)."""
    ts = np.asarray(ts_ms, np.float64)
    hands, pose = split_landmarks(lm)
    T = len(ts)

    # Cờ có tay / pose (không thấy = cả khối bằng 0)
    has_hand = np.abs(hands).reshape(T, 2, -1).sum(-1) > 0          # (T,2)
    has_pose = np.abs(pose).reshape(T, -1).sum(-1) > 0               # (T,)
    filled_any = np.zeros(T, bool)
    for k in range(2):
        hands[:, k], f = fill_short_gaps(hands[:, k], has_hand[:, k], ts, max_gap_ms)
        filled_any |= f
        has_hand[:, k] |= f

    # Chuẩn hoá theo cơ thể: gốc = giữa 2 vai, đơn vị = độ rộng vai (trung vị cả video)
    if has_pose.any():
        sh = pose[has_pose][:, [L_SH, R_SH], :2]                       # (Tp,2,2)
        center = np.median(sh.mean(1), 0)                              # (2,)
        width = float(np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1)))
    else:  # không có pose: dùng giữa ảnh, đơn vị 1/4 chiều cao ảnh
        center, width = np.array([IMG_W / 2, IMG_H / 2]), IMG_H / 4
    width = max(width, 1.0)

    pose_xy = (pose[:, POSE_UPPER, :2] - center) / width * has_pose[:, None, None]
    hand_xy = (hands[..., :2] - center) / width * has_hand[..., None, None]

    # Hình bàn tay: so với cổ tay, chia cho cỡ bàn tay (cổ tay -> gốc ngón giữa, tính trên x,y)
    rel = hands - hands[:, :, WRIST:WRIST + 1]
    size = np.linalg.norm(rel[:, :, MID_MCP, :2], axis=-1)            # (T,2)
    rel[..., :2] /= np.maximum(size, 1.0)[..., None, None]
    rel[..., 2] = hands[..., 2] - hands[:, :, WRIST:WRIST + 1, 2]      # z MediaPipe đã tương đối, giữ nguyên thang
    rel *= has_hand[..., None, None]

    return np.concatenate([
        pose_xy.reshape(T, -1), hand_xy.reshape(T, -1), rel.reshape(T, -1),
        has_hand.astype(np.float32), has_pose[:, None].astype(np.float32), filled_any[:, None].astype(np.float32),
    ], 1).astype(np.float32)


def video_features(lm, ts_ms, n_frames=32, max_gap_ms=200):
    """(T,225), (T,) -> (n_frames, FEAT_DIM): đầu vào của model."""
    f = frame_features(lm, ts_ms, max_gap_ms)
    return resample(f, np.asarray(ts_ms, np.float64), n_frames)


def simulate_pi(lm, ts_ms, rng, gap=(4, 6), pose_every=2):
    """Mô phỏng Pi (~5-6 fps) từ video 25 fps: giữ frame cách nhau ngẫu nhiên gap[0]..gap[1] frame;
    pose chỉ cập nhật mỗi pose_every frame giữ lại (giữa đó dùng pose gần nhất). Trả (lm, ts) đã thưa."""
    T = len(ts_ms)
    keep, i = [], int(rng.integers(0, gap[0]))
    while i < T:
        keep.append(i)
        i += int(rng.integers(gap[0], gap[1] + 1))
    keep = np.array(keep or [0])
    lm2 = np.asarray(lm, np.float32)[keep].copy()
    for j in range(len(keep)):
        if j % pose_every:
            lm2[j, 126:] = lm2[j - 1, 126:]
    return lm2, np.asarray(ts_ms)[keep]

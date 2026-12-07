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

Bộ đặc trưng (tham số feat), mỗi frame:
    raw            : chỉ đổi sang pixel rồi chia cho chiều cao ảnh (không chuẩn hoá theo cơ thể)
                     pose 17 điểm x,y (34) + 2 tay x,y,z (126) + cờ (4)                         = 164
    shoulder       : gốc = tâm 2 vai, đơn vị = độ rộng vai (trung vị cả video)
                     pose 17 điểm x,y (34) + 2 tay x,y theo vai, z giữ nguyên (126) + cờ (4)     = 164
    shoulder_wrist : shoulder + thêm 1 bản tay lấy cổ tay làm gốc, chia cho cỡ lòng bàn tay (126) = 290
    cờ (4) = có tay [Left, Right], có pose, có frame tay được nội suy
    use_z=False: bỏ trục z của tay (z MediaPipe ước lượng từ ảnh 2D, nhiễu) -> 122 / 122 / 206
"""
import numpy as np

IMG_W, IMG_H = 640, 480
N_HAND, N_POSE = 21, 33
POSE_UPPER = list(range(17))           # mặt, vai, khuỷu, cổ tay, bàn tay (pose)
L_SH, R_SH = 11, 12                    # vai trái / phải (theo nhãn pose)
WRIST, MID_MCP = 0, 9                  # cổ tay, gốc ngón giữa (hand)
FEAT_DIMS = {"raw": 164, "shoulder": 164, "shoulder_wrist": 290}
FEAT_DIM = FEAT_DIMS["shoulder_wrist"]


def feat_dim(feat="shoulder_wrist", use_z=True):
    n_hand_blocks = 2 if feat == "shoulder_wrist" else 1
    return FEAT_DIMS[feat] - (0 if use_z else n_hand_blocks * 2 * N_HAND)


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


def frame_features(lm, ts_ms, max_gap_ms=200, feat="shoulder_wrist", use_z=True):
    """(T,225), (T,) -> (T, feat_dim(feat, use_z)) theo từng frame (chưa lấy mẫu lại)."""
    hc = 3 if use_z else 2                                             # số trục giữ cho tay
    ts = np.asarray(ts_ms, np.float64)
    hands, pose = split_landmarks(lm)
    T = len(ts)

    # Cờ có tay / pose (không thấy = cả khối bằng 0); nội suy tay mất ngắn
    has_hand = np.abs(hands).reshape(T, 2, -1).sum(-1) > 0          # (T,2)
    has_pose = np.abs(pose).reshape(T, -1).sum(-1) > 0               # (T,)
    filled_any = np.zeros(T, bool)
    for k in range(2):
        hands[:, k], f = fill_short_gaps(hands[:, k], has_hand[:, k], ts, max_gap_ms)
        filled_any |= f
        has_hand[:, k] |= f

    if feat == "raw":  # chỉ đổi đơn vị: pixel / chiều cao ảnh, gốc ở góc trên trái
        center, width = np.zeros(2), float(IMG_H)
    elif has_pose.any():  # gốc = giữa 2 vai, đơn vị = độ rộng vai (trung vị cả video)
        sh = pose[has_pose][:, [L_SH, R_SH], :2]                       # (Tp,2,2)
        center = np.median(sh.mean(1), 0)
        width = float(np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1)))
    else:  # không có pose: giữa ảnh, đơn vị 1/4 chiều cao ảnh
        center, width = np.array([IMG_W / 2, IMG_H / 2]), IMG_H / 4
    width = max(width, 1.0)

    pose_xy = (pose[:, POSE_UPPER, :2] - center) / width * has_pose[:, None, None]
    hand = hands.copy()
    hand[..., :2] = (hands[..., :2] - center) / width
    hand *= has_hand[..., None, None]
    flags = np.concatenate([has_hand.astype(np.float32), has_pose[:, None].astype(np.float32),
                            filled_any[:, None].astype(np.float32)], 1)
    parts = [pose_xy.reshape(T, -1), hand[..., :hc].reshape(T, -1)]

    if feat == "shoulder_wrist":
        # Hình bàn tay: gốc = cổ tay, chia cho cỡ lòng bàn tay (cổ tay -> gốc ngón giữa, trên x,y)
        rel = hands - hands[:, :, WRIST:WRIST + 1]
        size = np.linalg.norm(rel[:, :, MID_MCP, :2], axis=-1)        # (T,2)
        rel[..., :2] /= np.maximum(size, 1.0)[..., None, None]
        rel *= has_hand[..., None, None]
        parts.append(rel[..., :hc].reshape(T, -1))
    elif feat not in ("raw", "shoulder"):
        raise ValueError(f"feat không hợp lệ: {feat}")
    return np.concatenate(parts + [flags], 1).astype(np.float32)


def video_features(lm, ts_ms, n_frames=32, max_gap_ms=200, feat="shoulder_wrist", use_z=True):
    """(T,225), (T,) -> (n_frames, feat_dim(feat, use_z)): đầu vào của model."""
    f = frame_features(lm, ts_ms, max_gap_ms, feat, use_z)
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

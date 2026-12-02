"""Pose VIDEO: chạy MỌI frame (như Kaggle) so với chạy THƯA, KHÔNG ĐỀU (như Pi) lệch bao nhiêu.

Chạy:
    python -m src.pi.pose_sparse --video data/videos/v3_gan_den.mp4
    python -m src.pi.pose_sparse --video ... --gap-min 8 --gap-max 12 --seeds 3

Cách làm:
    - Bản "đủ": pose VIDEO trên mọi frame (timestamp = frame_idx*1000/fps), giống Kaggle.
    - Bản "thưa": landmarker MỚI, chỉ đưa các frame cách nhau ngẫu nhiên gap-min..gap-max frame
      (giống Pi chạy song song, fps dao động), timestamp vẫn theo thời gian video.
    - So trên các frame chung: lệch TB thân trên (điểm 0-24) và riêng 2 cổ tay (15, 16),
      đơn vị px (ảnh 640x480) và % độ rộng vai (khoảng cách điểm 11-12).
    - Tách đoạn: "đứng yên" và "chuyển động nhanh".
      Có kịch bản (.json của record.py): đứng yên = đoạn "Giữ...", nhanh = đoạn "Ký..." có tốc độ
      cổ tay thuộc 25% cao nhất. Không có kịch bản: theo tốc độ cổ tay của bản đủ
      (đứng yên < 1 px/frame, nhanh = 25% cao nhất).
"""
import argparse
import json
import os

import cv2
import numpy as np

from src.pi.extract_landmark import IN_H, IN_W, fit_frame  # import này cũng đặt MPLBACKEND=Agg

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

SCALE = np.array([IN_W, IN_H], np.float32)
UPPER = list(range(25))
WRISTS = [15, 16]


def make_pose(model):
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO, num_poses=1, output_segmentation_masks=False))


def load_frames(video, fit):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fit_frame(f, fit), cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def run(frames, idxs, fps, model):
    lm = make_pose(model)
    out = np.zeros((len(frames), 33, 2), np.float32)
    has = np.zeros(len(frames), bool)
    for i in idxs:
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frames[i]),
                                int(round(i * 1000.0 / fps)))
        if r.pose_landmarks:
            out[i] = [[p.x, p.y] for p in r.pose_landmarks[0]]
            has[i] = True
    lm.close()
    return out * SCALE, has


def summarize(dev, sel):
    x = dev[sel]
    if x.size == 0:
        return None
    return {"n": int(x.size), "trung_vi": round(float(np.median(x)), 2),
            "p95": round(float(np.percentile(x, 95)), 2), "max": round(float(x.max()), 2)}


def main():
    ap = argparse.ArgumentParser(description="Lệch pose VIDEO: mọi frame vs thưa không đều")
    ap.add_argument("--video", required=True)
    ap.add_argument("--pose-model", default="data/models/pose_landmarker_lite.task")
    ap.add_argument("--fit", default="letterbox")
    ap.add_argument("--gap-min", type=int, default=8)
    ap.add_argument("--gap-max", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()

    print(f"Đọc {a.video} ...")
    frames, fps = load_frames(a.video, a.fit)
    T = len(frames)
    print(f"{T} frame, {fps:.1f} fps. Chạy pose VIDEO trên MỌI frame ...")
    full, has_full = run(frames, range(T), fps, a.pose_model)

    # Tốc độ cổ tay (px/frame) từ bản đủ, và độ rộng vai
    wr = full[:, WRISTS]
    speed = np.zeros(T)
    speed[1:] = np.linalg.norm(wr[1:] - wr[:-1], axis=-1).max(1)
    speed[~has_full] = np.nan
    shoulder = np.linalg.norm(full[:, 11] - full[:, 12], axis=-1)

    phases_path = os.path.splitext(a.video)[0] + ".json"
    phases = json.load(open(phases_path, encoding="utf-8")).get("phases", []) if os.path.exists(phases_path) else []
    idx = np.arange(T)
    fast_thr = np.nanpercentile(speed, 75)
    if phases:
        def in_ph(word):
            m = np.zeros(T, bool)
            for p in phases:
                if p["label"].startswith(word):
                    m |= (idx >= p["start_frame"]) & (idx < p["end_frame"])
            return m
        static = in_ph("Giữ")
        fast = in_ph("Ký") & (speed >= fast_thr)
        src = "theo kịch bản"
    else:
        static = speed < 1.0
        fast = speed >= fast_thr
        src = "theo tốc độ cổ tay"
    print(f"Đoạn ({src}): đứng yên {int(static.sum())} frame, nhanh {int(fast.sum())} frame "
          f"(tốc độ cổ tay >= {fast_thr:.1f} px/frame) | độ rộng vai trung vị {np.nanmedian(shoulder):.0f} px")

    rows = []
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        sel, i = [], 0
        while i < T:
            sel.append(i)
            i += int(rng.integers(a.gap_min, a.gap_max + 1))
        sparse, has_sp = run(frames, sel, fps, a.pose_model)
        common = np.zeros(T, bool)
        common[sel] = True
        common &= has_full & has_sp
        dev_up = np.linalg.norm(full[:, UPPER] - sparse[:, UPPER], axis=-1).mean(1)
        dev_wr = np.linalg.norm(full[:, WRISTS] - sparse[:, WRISTS], axis=-1).mean(1)
        pct_up = dev_up / np.maximum(shoulder, 1) * 100
        pct_wr = dev_wr / np.maximum(shoulder, 1) * 100
        for name, m in (("tất cả", common), ("đứng yên", common & static), ("nhanh", common & fast)):
            rows.append({"seed": seed, "doan": name,
                         "than_tren_px": summarize(dev_up, m), "co_tay_px": summarize(dev_wr, m),
                         "than_tren_pct_vai": summarize(pct_up, m), "co_tay_pct_vai": summarize(pct_wr, m)})
        print(f"  seed {seed}: {len(sel)} frame thưa (~{fps * len(sel) / T:.1f} fps)")

    print(f"\nLệch pose VIDEO: mọi frame vs thưa {a.gap_min}-{a.gap_max} frame (trung vị / p95)")
    print(f"{'seed':<5}{'đoạn':<10}{'thân trên px':>16}{'cổ tay px':>16}{'thân % vai':>14}{'cổ tay % vai':>16}")
    f = lambda s: "-" if s is None else f"{s['trung_vi']}/{s['p95']}"
    for r in rows:
        print(f"{r['seed']:<5}{r['doan']:<10}{f(r['than_tren_px']):>16}{f(r['co_tay_px']):>16}"
              f"{f(r['than_tren_pct_vai']):>14}{f(r['co_tay_pct_vai']):>16}")
    print("Tham khảo độ rung tự nhiên (đo trên v3): pose VIDEO ~0.5 px, pose IMAGE ~2.9 px")
    out_dir = "runs/pose_sparse"
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(a.video))[0] +
                       f"_g{a.gap_min}-{a.gap_max}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"video": a.video, "fps": fps, "gap": [a.gap_min, a.gap_max], "rows": rows,
                   "shoulder_px_median": float(np.nanmedian(shoulder))}, fh, ensure_ascii=False, indent=2)
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()

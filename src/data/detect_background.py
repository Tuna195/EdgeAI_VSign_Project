"""Dò loại phông của từng video VSL400: phông XANH (chroma) hay KHÁC.

Mỗi video lấy 1 frame ở giữa, đo tỉ lệ điểm ảnh màu xanh lá ở 2 dải mép trái + phải (mỗi dải 12% bề rộng)
và dải mép trên (8% chiều cao) — vùng thường là phông, ít khi có người.
    xanh lá: HSV với H trong [35, 85] (thang OpenCV 0..180), S >= 60, V >= 40
    bg = "green" nếu tỉ lệ >= --thr (mặc định 0.5), ngược lại "other"

Output: configs/data/video_bg.csv (video_id, signer_id, part, green_ratio, bg)
        <out_dir>/bg_check.html: mỗi (người ký, loại phông) vài ảnh nhỏ để kiểm tra bằng mắt
In: bảng người ký x loại phông, Part x loại phông, phân bố green_ratio.
Chạy (Kaggle): python -m src.data.detect_background --root <VSL400> --html-dir /kaggle/working/bg_check
"""
import argparse
import base64
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd


def green_ratio(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return np.nan, None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 2, 0))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return np.nan, None
    h, w = fr.shape[:2]
    bw, bh = int(0.12 * w), int(0.08 * h)
    strips = [fr[:, :bw], fr[:, w - bw:], fr[:bh, bw:w - bw]]
    tot = grn = 0
    for s in strips:
        hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
        m = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)
        grn += m.sum()
        tot += m.size
    thumb = cv2.resize(fr, (120, 120), interpolation=cv2.INTER_AREA)
    return grn / tot, thumb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--videos", default="configs/data/videos.csv")
    ap.add_argument("--out", default="configs/data/video_bg.csv")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--html-dir", default="", help="thư mục ghi bg_check.html (ảnh nhỏ để kiểm tra)")
    ap.add_argument("--per-cell", type=int, default=4, help="số ảnh mỗi (người ký, loại phông) trong html")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.videos, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    if a.limit:
        df = df.head(a.limit)
    paths = [os.path.join(a.root, p) for p in df.path]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(green_ratio, paths))
    df["green_ratio"] = [round(float(r[0]), 4) for r in res]
    df["bg"] = np.where(df.green_ratio.isna(), "unreadable", np.where(df.green_ratio >= a.thr, "green", "other"))
    df[["video_id", "signer_id", "part", "gloss", "green_ratio", "bg"]].to_csv(a.out, index=False, encoding="utf-8-sig")

    print("Phân bố green_ratio:")
    print(pd.cut(df.green_ratio, [-0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]).value_counts().sort_index().to_string())
    print("\nNgười ký x loại phông (số video):")
    print(pd.crosstab(df.signer_id, df.bg, margins=True).to_string())
    print("\nPart x loại phông:")
    print(pd.crosstab(df.part, df.bg).to_string())
    print(f"\nTổng: {df.bg.value_counts().to_dict()} -> {a.out}")

    if a.html_dir:
        os.makedirs(a.html_dir, exist_ok=True)
        thumbs = {vid: r[1] for vid, r in zip(df.video_id, res)}
        cells = []
        for (s, bg), g in df.groupby(["signer_id", "bg"]):
            imgs = ""
            for vid, gl, gr in zip(g.video_id[:a.per_cell], g.gloss[:a.per_cell], g.green_ratio[:a.per_cell]):
                t = thumbs.get(vid)
                if t is None:
                    continue
                b64 = base64.b64encode(cv2.imencode(".jpg", t)[1]).decode()
                imgs += (f'<figure><img src="data:image/jpeg;base64,{b64}"><figcaption>{vid} · {gl} · '
                         f'{gr:.2f}</figcaption></figure>')
            cells.append(f"<h3>Người ký {s} — {bg} ({len(g)} video)</h3><div class='r'>{imgs}</div>")
        page = ("<!doctype html><meta charset='utf-8'><title>Kiểm tra phông</title><style>"
                "body{font:14px system-ui;margin:16px;background:#fff;color:#222}"
                "@media(prefers-color-scheme:dark){body{background:#151517;color:#eee}}"
                ".r{display:flex;flex-wrap:wrap;gap:6px}figure{margin:0;width:120px}"
                "figcaption{font-size:11px;opacity:.7}img{border-radius:4px}</style>"
                f"<h1>Kiểm tra phông theo người ký</h1>{''.join(cells)}")
        open(os.path.join(a.html_dir, "bg_check.html"), "w", encoding="utf-8").write(page)
        print(f"Ảnh kiểm tra -> {a.html_dir}/bg_check.html")


if __name__ == "__main__":
    main()

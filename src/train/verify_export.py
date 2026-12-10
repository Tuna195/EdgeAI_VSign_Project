"""Kiểm tra gói xuất (ONNX + preprocess.json) trên val THẬT bằng đúng đường chạy của Pi (src/core/infer.py).

Kết quả phải khớp metrics lúc train (val_top1 / pi_top1 trong summary.csv), lệch ~0 (chỉ sai số float).
Chạy:
    python -m src.train.verify_export --export export/conv1d_pi --data <dir landmark> ...
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.core import features as FE
from src.core.infer import SignClassifier
from src.train.data import load_shards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="export/conv1d_pi")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--splits", default="configs/data/splits.csv")
    ap.add_argument("--split", default="val", help="val (mặc định). test: CHỈ chạy 1 lần khi đã chốt cấu hình")
    ap.add_argument("--pred-out", default="", help="lưu dự đoán từng video (csv) để phân tích lỗi")
    a = ap.parse_args()

    clf = SignClassifier(a.export)
    sp = pd.read_csv(a.splits, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    data = load_shards(a.data, set(sp.video_id))
    sp = sp[sp.video_id.isin(data)].reset_index(drop=True)  # cùng thứ tự với lúc train (data.build_features)
    lab2i = {g: i for i, g in enumerate(clf.labels)}

    rng = np.random.default_rng(0)  # cùng cách mô phỏng Pi như lúc train (seed 0, theo thứ tự splits.csv)
    rows, t_ms = [], []
    for vid, g, s, part in zip(sp.video_id, sp.gloss, sp.signer_id, sp.split):
        lm, ts = data[vid]
        lpi, tpi = FE.simulate_pi(lm, ts, rng)  # gọi cho MỌI video để chuỗi ngẫu nhiên giống hệt lúc train
        if part != a.split:
            continue
        y = lab2i[g]
        t0 = time.perf_counter()
        p25 = clf.predict_proba(lm, ts)
        t_ms.append((time.perf_counter() - t0) * 1e3)
        ppi = clf.predict_proba(lpi, tpi)
        rows.append(dict(video_id=vid, signer_id=s, gloss=g,
                         pred=clf.labels[p25.argmax()], pred_pi=clf.labels[ppi.argmax()],
                         top1=p25.argmax() == y, top5=y in np.argsort(-p25)[:5],
                         pi_top1=ppi.argmax() == y, pi_top5=y in np.argsort(-ppi)[:5],
                         conf=round(float(p25.max()), 4), conf_pi=round(float(ppi.max()), 4)))
    r = pd.DataFrame(rows)
    if a.pred_out:
        r.to_csv(a.pred_out, index=False, encoding="utf-8-sig")
        print(f"Đã lưu dự đoán từng video -> {a.pred_out}")
    print(f"{a.split}: {len(r)} video | 25 fps top-1 {r.top1.mean():.4f} top-5 {r.top5.mean():.4f} | "
          f"Pi top-1 {r.pi_top1.mean():.4f} top-5 {r.pi_top5.mean():.4f} | predict TB {np.mean(t_ms):.1f} ms/video")
    print("Theo người ký:\n" + r.groupby("signer_id")[["top1", "pi_top1"]].mean().round(3).to_string())
    ok = r.conf >= 0.5
    print(f"Ngưỡng tin cậy 0.5: giữ {ok.mean():.1%} video, top-1 trên phần giữ {r.top1[ok].mean():.4f}")


if __name__ == "__main__":
    main()

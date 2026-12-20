"""Tìm các cặp từ nghi KÝ GIỐNG NHAU bằng 2 nguồn bằng chứng độc lập.

(a) Theo model: nhầm qua lại CẢ HAI CHIỀU trên val (predictions csv của verify_export --pred-out).
    rate_ab = số video A bị đoán thành B / số lần chấm video A (25 fps + Pi)
(b) Không phụ thuộc model: quỹ đạo đặc trưng TRUNG BÌNH của mỗi từ (32 x F, video train, 25 fps,
    shoulder_wrist, bỏ z, chuẩn hoá theo cột, bỏ 4 cờ). Khoảng cách DTW giữa 2 quỹ đạo trung bình,
    chia cho độ phân tán trong lớp -> ratio. ratio nhỏ = 2 từ gần nhau bất thường so với chính độ dao động
    giữa các lần ký của mỗi từ.

Output: csv ~30 cặp (gloss_a, gloss_b, rate_ab, rate_ba, dtw_ratio, dtw_rank, evidence) để người dùng
        xem video và xác nhận; dùng với make_video_pack --pairs để tạo pairs.html.
Chạy: python -m src.train.similar_signs --pred predictions_val.csv --data <dir landmark> ... --out similar_pairs.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.train.data import build_features


def dtw(a, b):
    """DTW giữa 2 chuỗi (T,F): chi phí khung = khoảng cách Euclid; trả về chi phí TB theo đường đi."""
    C = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1))
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
            pi, pj = [(i - 1, j - 1), (i - 1, j), (i, j - 1)][k]
            D[i, j] = C[i - 1, j - 1] + D[pi, pj]
            L[i, j] = L[pi, pj] + 1
    return D[n, m] / L[n, m]


def confusion_pairs(pred):
    r = pd.read_csv(pred, encoding="utf-8-sig")
    n = r.groupby("gloss").size() * 2                       # mỗi video chấm 2 lần (25 fps, Pi)
    e = pd.concat([r.loc[r.pred != r.gloss, ["gloss", "pred"]],
                   r.loc[r.pred_pi != r.gloss, ["gloss", "pred_pi"]].rename(columns={"pred_pi": "pred"})])
    c = e.groupby(["gloss", "pred"]).size()
    rows = {}
    for (a, b), k in c.items():
        key = tuple(sorted((a, b)))
        d = rows.setdefault(key, {"gloss_a": key[0], "gloss_b": key[1], "n_ab": 0, "n_ba": 0})
        d["n_ab" if a == key[0] else "n_ba"] += k
    p = pd.DataFrame(rows.values())
    p["rate_ab"] = (p.n_ab / p.gloss_a.map(n)).round(3)
    p["rate_ba"] = (p.n_ba / p.gloss_b.map(n)).round(3)
    p["mutual"] = (p.n_ab > 0) & (p.n_ba > 0)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--splits", default="configs/data/splits.csv")
    ap.add_argument("--out", default="similar_pairs.csv")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--cache-dir", default="/tmp/feat_cache")
    a = ap.parse_args()

    # (a) theo model
    cp = confusion_pairs(a.pred)
    print(f"(a) {len(cp)} cặp có nhầm, {cp.mutual.sum()} cặp nhầm cả 2 chiều")

    # (b) không phụ thuộc model: quỹ đạo trung bình mỗi từ trên video train
    X, df = build_features(a.data, a.splits, "", 32, feat="shoulder_wrist", use_z=False,
                           cache=f"{a.cache_dir}/all_{os.path.splitext(os.path.basename(a.splits))[0]}_n32_shoulder_wrist_z0_25fps")
    tr = (df.split == "train").to_numpy()
    X, g = X[tr][..., :-4], df.gloss[tr].to_numpy()       # bỏ 4 cột cờ
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    X = (X - mu) / sd
    gl = sorted(set(g))
    M = np.stack([X[g == w].mean(0) for w in gl])           # (C, 32, F)
    spread = np.array([np.linalg.norm(X[g == w] - M[i], axis=-1).mean() for i, w in enumerate(gl)])
    flat = M.reshape(len(gl), -1) / np.sqrt(M.shape[1])
    d2 = ((flat[:, None] - flat[None]) ** 2).sum(-1) ** 0.5   # khoảng cách Euclid để lọc sơ bộ
    iu = np.triu_indices(len(gl), 1)
    order = np.argsort(d2[iu])[:300]
    cand = {(gl[iu[0][k]], gl[iu[1][k]]) for k in order}
    cand |= {(r.gloss_a, r.gloss_b) for r in cp[cp.mutual].itertuples()}
    idx = {w: i for i, w in enumerate(gl)}
    rows = []
    for x, y in cand:
        i, j = idx[x], idx[y]
        dd = dtw(M[i], M[j])
        rows.append(dict(gloss_a=x, gloss_b=y, dtw=round(dd, 3), dtw_ratio=round(dd / ((spread[i] + spread[j]) / 2), 3)))
    dp = pd.DataFrame(rows).sort_values("dtw_ratio").reset_index(drop=True)
    dp["dtw_rank"] = np.arange(1, len(dp) + 1)
    print(f"(b) DTW trên {len(dp)} cặp ứng viên; độ phân tán trong lớp TB {spread.mean():.3f}")

    # Gộp: điểm = tỉ lệ nhầm 2 chiều (a) + độ gần (b)
    p = dp.merge(cp, on=["gloss_a", "gloss_b"], how="outer")
    p[["rate_ab", "rate_ba"]] = p[["rate_ab", "rate_ba"]].fillna(0)
    p["mutual"] = p["mutual"].fillna(False).astype(bool)
    p["dtw_rank"] = p["dtw_rank"].fillna(len(dp) + 1)
    p["score"] = (p.rate_ab + p.rate_ba) + p.mutual * 0.2 + (1 - p.dtw_rank / (len(dp) + 1)) * 0.5
    p = p.sort_values("score", ascending=False).head(a.n).reset_index(drop=True)
    p["evidence"] = [f"nhầm A→B {r.rate_ab:.0%}, B→A {r.rate_ba:.0%}"
                     + (f" | DTW hạng {int(r.dtw_rank)}, ratio {r.dtw_ratio:.2f}" if r.dtw_rank <= len(dp) else "")
                     for r in p.itertuples()]
    cols = ["gloss_a", "gloss_b", "rate_ab", "rate_ba", "mutual", "dtw_ratio", "dtw_rank", "evidence"]
    p[cols].to_csv(a.out, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(f"\n{len(p)} cặp nghi trùng -> {a.out}")
    print(p[cols].to_string(index=False))


if __name__ == "__main__":
    main()

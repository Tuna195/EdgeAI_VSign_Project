"""Chọn tập con K từ cố định theo seed -> configs/data/subset_<K>.txt (mỗi dòng 1 gloss).

Chỉ chọn trong các từ mà MỌI người ký đều có (để từ nào cũng có ở train/val/test).
Chạy: python -m src.data.make_subset --k 100 --seed 42
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="configs/data/videos.csv")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    df = pd.read_csv(args.videos, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    n_signer = df["signer_id"].nunique()
    per_gloss = df.groupby("gloss")["signer_id"].nunique()
    pool = sorted(per_gloss.index[per_gloss == n_signer])
    pick = sorted(np.random.default_rng(args.seed).choice(pool, args.k, replace=False))
    out = f"configs/data/subset_{args.k}.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(pick) + "\n")
    n = df["gloss"].isin(pick).sum()
    print(f"Chọn {args.k}/{len(pool)} từ (đủ {n_signer} người ký) -> {out}; {n} video")


if __name__ == "__main__":
    main()

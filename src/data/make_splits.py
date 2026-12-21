"""Chia dữ liệu VSL400 → splits.csv.

Input : configs/data/videos.csv
Output: configs/data/splits.csv, 1 dòng / video:
    video_id, signer_id, gloss, label,
    split        : train / val / test / excluded  (chia THEO NGƯỜI KÝ, cố định bằng seed)
    random_split : train / val / test / excluded  (chia ngẫu nhiên 70/15/15 phân tầng theo từ, bỏ qua người ký; cho E1)

Luật chia theo người ký:
    - val, test chọn ngẫu nhiên (seed) trong số người ký ĐỦ mọi từ, trừ người bị ép vào train (--force-train)
    - còn lại là train (kể cả người thiếu từ)
    - video hỏng (không có file / không đọc được header) -> excluded

Chạy:
    python -m src.data.make_splits --seed 42 --n-val 4 --n-test 4
"""
import argparse

import numpy as np
import pandas as pd


def signer_split(df, n_val, n_test, force_train, seed):
    n_gloss = df["gloss"].nunique()
    per_signer = df.groupby("signer_id")["gloss"].nunique()
    full = sorted(per_signer.index[per_signer == n_gloss])
    cand = [s for s in full if s not in force_train]
    rng = np.random.default_rng(seed)
    pick = list(rng.permutation(cand))
    val, test = sorted(pick[:n_val]), sorted(pick[n_val:n_val + n_test])
    m = {s: "train" for s in per_signer.index}
    m.update({s: "val" for s in val})
    m.update({s: "test" for s in test})
    return m, full


def random_split(df, seed, frac_val=0.15, frac_test=0.15):
    """Phân tầng theo từ: mỗi từ chia 70/15/15 -> từ nào cũng có ở cả 3 tập."""
    rng = np.random.default_rng(seed)
    out = pd.Series("train", index=df.index)
    for _, idx in df.groupby("label").groups.items():
        idx = rng.permutation(np.array(idx))
        n_val, n_test = round(len(idx) * frac_val), round(len(idx) * frac_test)
        out[idx[:n_val]] = "val"
        out[idx[n_val:n_val + n_test]] = "test"
    return out


def check(df, col):
    d = df[df[col] != "excluded"]
    print(f"\n--- Kiểm tra cột {col} ---")
    t = d.groupby(col).agg(n_video=("video_id", "size"), n_signer=("signer_id", "nunique"),
                           n_gloss=("label", "nunique"))
    t["pct_video"] = (100 * t["n_video"] / t["n_video"].sum()).round(1)
    print(t.reindex(["train", "val", "test"]).to_string())
    cnt = pd.crosstab(d["label"], d[col])
    print("Số mẫu mỗi từ trong mỗi tập (min / trung vị / max):")
    print(cnt.agg(["min", "median", "max"]).reindex(columns=["train", "val", "test"]).to_string())
    print("Số từ có 0 mẫu:", {c: int((cnt[c] == 0).sum()) for c in ["train", "val", "test"]})
    # Người ký nằm ở nhiều hơn 1 tập
    multi = d.groupby("signer_id")[col].nunique()
    print(f"Người ký nằm ở >1 tập: {int((multi > 1).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="configs/data/videos.csv")
    ap.add_argument("--out", default="configs/data/splits.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--force-train", nargs="*", default=["024", "026"],
                    help="người ký luôn ở train (024, 026 có gấp đôi số video)")
    ap.add_argument("--bg", default="", help="configs/data/video_bg.csv: chỉ giữ video phông xanh (còn lại -> excluded)")
    ap.add_argument("--keep-assignment", default="",
                    help="splits.csv cũ: giữ NGUYÊN người ký nào ở train/val/test (chỉ lọc video), để so được với kết quả cũ")
    args = ap.parse_args()

    df = pd.read_csv(args.videos, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    bad = ~df["exists"] | df["vid_width"].isna()
    if args.bg:
        bg = pd.read_csv(args.bg, dtype={"video_id": str}, encoding="utf-8-sig").set_index("video_id")["bg"]
        not_green = df.video_id.map(bg).ne("green")
        print(f"Lọc phông: bỏ {int((not_green & ~bad).sum())} video không phông xanh")
        bad |= not_green

    if args.keep_assignment:
        old = pd.read_csv(args.keep_assignment, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
        old = old[old.split != "excluded"].groupby("signer_id")["split"].first()
        m, full = old.to_dict(), []
        kept = df[~bad]
        per = kept.groupby("signer_id")["gloss"].nunique()
        print("Số từ mỗi người ký sau khi lọc:", per.to_dict())
    else:
        m, full = signer_split(df[~bad], args.n_val, args.n_test, set(args.force_train), args.seed)
    df["split"] = df["signer_id"].map(m)
    df["random_split"] = "excluded"
    df.loc[~bad, "random_split"] = random_split(df[~bad], args.seed)
    df.loc[bad, "split"] = "excluded"

    print(f"Người ký đủ {df['gloss'].nunique()} từ ({len(full)}): {full}")
    print(f"Ép vào train: {args.force_train}")
    for s in ["train", "val", "test"]:
        print(f"{s:5s} ({sum(v == s for v in m.values())} người): {sorted(k for k, v in m.items() if v == s)}")
    ex = df.loc[bad, "video_id"].tolist()
    print(f"Video excluded ({len(ex)}): {ex[:10]}{' ...' if len(ex) > 10 else ''}")

    check(df, "split")
    check(df, "random_split")

    df[["video_id", "signer_id", "gloss", "label", "split", "random_split"]].to_csv(
        args.out, index=False, encoding="utf-8-sig")
    print(f"\nĐã ghi {len(df)} dòng → {args.out}")


if __name__ == "__main__":
    main()

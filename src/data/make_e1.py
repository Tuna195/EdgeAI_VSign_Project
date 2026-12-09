"""E1 (sửa lại): chia đôi video của 4 người ký VAL thành nửa A và nửa B, theo từng (người ký, từ).

Mục đích: so 2 model trên CÙNG nửa B
    signer : train = 18 người train                 -> chưa từng gặp người ký trong B
    seen   : train = 18 người train + nửa A của val -> đã gặp người ký (nhưng không gặp chính video B)
Chênh lệch top-1 trên B = lợi thế "đã gặp người ký" = mức ảo của cách chia ngẫu nhiên.

Luật chia: mỗi (người ký, từ) có n lần ký -> floor(n/2) lần vào A, phần còn lại vào B (n = 1 -> chỉ có B).
Output: configs/data/e1_split.csv (video_id, signer_id, gloss, e1 = A | B)
Chạy: python -m src.data.make_e1 --seed 0
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="configs/data/splits.csv")
    ap.add_argument("--out", default="configs/data/e1_split.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sp = pd.read_csv(a.splits, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    va = sp[sp.split == "val"].copy()
    rng = np.random.default_rng(a.seed)
    va["e1"] = "B"
    for _, idx in va.groupby(["signer_id", "gloss"]).groups.items():
        idx = rng.permutation(np.array(idx))
        va.loc[idx[:len(idx) // 2], "e1"] = "A"
    va[["video_id", "signer_id", "gloss", "e1"]].to_csv(a.out, index=False, encoding="utf-8-sig")
    print(va.groupby(["signer_id", "e1"]).size().unstack().to_string())
    print(f"A {int((va.e1 == 'A').sum())} | B {int((va.e1 == 'B').sum())} | "
          f"từ có trong B: {va[va.e1 == 'B'].gloss.nunique()} | từ có trong A: {va[va.e1 == 'A'].gloss.nunique()}")
    print(f"Đã ghi {a.out}")


if __name__ == "__main__":
    main()

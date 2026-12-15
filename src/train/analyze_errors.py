"""Phân tích lỗi từ dự đoán từng video (output --pred-out của verify_export) + chọn từ dễ demo.

Input : predictions csv (video_id, signer_id, gloss, pred, pred_pi, top1, pi_top1, conf, conf_pi, ...)
Output: in ra màn hình (từ khó nhất, cặp hay nhầm, theo người ký) và
        configs/model/conv1d_pi/demo_words.csv: ~20 từ dễ demo kèm video mẫu của người ký train
Luật chọn từ demo:
    - đúng 100% trên val ở CẢ 25 fps và tốc độ Pi (mọi video của 4 người val)
    - không dính cặp nhầm nào (không bị đoán nhầm thành từ khác, không từ khác bị đoán thành nó)
    - không thuộc nhóm từ cùng cách ký (configs/data/sign_groups.csv, nếu có)
    - xếp theo độ tin cậy trung bình (Pi) giảm dần
Chạy: python -m src.train.analyze_errors --pred predictions_val.csv
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--splits", default="configs/data/splits.csv")
    ap.add_argument("--videos", default="configs/data/videos.csv")
    ap.add_argument("--out", default="configs/model/conv1d_pi/demo_words.csv")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--groups", default="configs/data/sign_groups.csv",
                    help="nhóm từ cùng cách ký (gloss, group); có thì tính thêm top-1 theo nhóm và loại khỏi danh sách demo")
    a = ap.parse_args()
    r = pd.read_csv(a.pred, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")

    w = r.groupby("gloss").agg(n=("video_id", "size"), acc=("top1", "mean"), acc_pi=("pi_top1", "mean"),
                               conf=("conf", "mean"), conf_pi=("conf_pi", "mean"))
    print(f"{len(r)} video, {len(w)} từ | top-1 {r.top1.mean():.4f} | Pi {r.pi_top1.mean():.4f}")
    print(f"Số từ đúng 100% (25 fps): {(w.acc == 1).sum()} | (Pi): {(w.acc_pi == 1).sum()} | cả hai: {((w.acc == 1) & (w.acc_pi == 1)).sum()}")
    import os
    grp = {}
    if a.groups and os.path.exists(a.groups):
        gdf = pd.read_csv(a.groups, encoding="utf-8-sig")
        grp = dict(zip(gdf.gloss, gdf.group))
        gid = lambda x: grp.get(x, x)  # từ không thuộc nhóm nào = nhóm riêng của nó
        g25 = (r.gloss.map(gid) == r.pred.map(gid)).mean()
        gpi = (r.gloss.map(gid) == r.pred_pi.map(gid)).mean()
        print(f"Top-1 THEO NHÓM ({gdf.group.nunique()} nhóm, {len(gdf)} từ): 25 fps {g25:.4f} | Pi {gpi:.4f}")
    print("\n15 từ khó nhất (theo Pi):")
    print(w.sort_values(["acc_pi", "acc"]).head(15).round(3).to_string())

    # Cặp nhầm: (từ thật -> từ đoán) gộp cả 25 fps và Pi
    err = pd.concat([r.loc[~r.top1, ["gloss", "pred"]], r.loc[~r.pi_top1, ["gloss", "pred_pi"]]
                     .rename(columns={"pred_pi": "pred"})])
    pairs = err.groupby(["gloss", "pred"]).size().sort_values(ascending=False).rename("lần")
    print("\n20 cặp hay nhầm nhất (thật -> đoán, cộng 25 fps + Pi):")
    print(pairs.head(20).to_string())
    print("\nTheo người ký:\n" + r.groupby("signer_id")[["top1", "pi_top1", "conf"]].mean().round(3).to_string())
    ok, bad = r[r.top1].conf, r[~r.top1].conf
    print(f"\nĐộ tin cậy TB: đoán đúng {ok.mean():.3f} | đoán sai {bad.mean():.3f}")

    # Từ dễ demo
    confused = set(err.gloss) | set(err.pred)
    cand = w[(w.acc == 1) & (w.acc_pi == 1) & ~w.index.isin(confused) & ~w.index.isin(list(grp))]
    cand = cand.sort_values("conf_pi", ascending=False)
    sp = pd.read_csv(a.splits, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    vd = pd.read_csv(a.videos, dtype={"video_id": str}, encoding="utf-8-sig").set_index("video_id")["path"]
    tr = sp[sp.split == "train"]
    rows = []
    for g, x in cand.head(a.n).iterrows():
        ex = tr[tr.gloss == g].drop_duplicates("signer_id").head(2)
        rows.append(dict(gloss=g, val_acc=round(x.acc, 3), val_acc_pi=round(x.acc_pi, 3),
                         conf_pi=round(x.conf_pi, 3), n_val=int(x.n),
                         example_1=f"{ex.iloc[0].signer_id}:{vd[ex.iloc[0].video_id]}" if len(ex) > 0 else "",
                         example_2=f"{ex.iloc[1].signer_id}:{vd[ex.iloc[1].video_id]}" if len(ex) > 1 else ""))
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"\n{len(cand)} từ đạt luật chọn; lưu {len(d)} từ -> {a.out}")
    print(d[["gloss", "conf_pi", "example_1"]].to_string(index=False))


if __name__ == "__main__":
    main()

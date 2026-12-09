"""Chạy lưới thí nghiệm: model x bộ đặc trưng x fps khi train x seed, rồi in bảng trung bình ± độ lệch chuẩn.

Chạy:
    python -m src.train.run_grid --data <dir1> <dir2> ... \
        --models mlp gru conv1d --feats raw shoulder shoulder_wrist --train-fps 25 pi --seeds 42 43 44
    python -m src.train.run_grid --summary-only          # chỉ in bảng từ runs/summary.csv
Run đã có trong summary.csv (trùng tên) thì bỏ qua -> chạy lại được khi bị ngắt.
"""
import argparse
import os
import subprocess
import sys

import pandas as pd


def summarize(path):
    s = pd.read_csv(path)
    if "feat" not in s:
        print("summary.csv chưa có cột feat (run cũ)")
        return
    s = s[s.run.str.startswith("g_")]
    cols = ["val_top1", "val_top5", "val_macro_f1", "pi_top1", "pi_top5", "pi_macro_f1"]
    keys = ["subset", "feat", "use_z", "aug", "model", "train_fps"]
    g = s.groupby(keys)
    t = g[cols].mean().mul(100).round(1)
    sd = g[["val_top1", "pi_top1"]].std().mul(100).round(1)
    t["val_top1_sd"], t["pi_top1_sd"] = sd["val_top1"], sd["pi_top1"]
    t["n_seed"] = g.size()
    t["params"] = g["params"].first()
    t["n_feat"] = g["n_feat"].first()
    t["best_epoch"] = g["best_epoch"].mean().round(0)
    print("\nBảng kết quả (val, %): trung bình qua các seed; *_sd = độ lệch chuẩn giữa các seed")
    print(t.reset_index().to_string(index=False))
    t.reset_index().to_csv(os.path.join(os.path.dirname(path), "grid_table.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--subset", default="configs/data/subset_100.txt")
    ap.add_argument("--models", nargs="+", default=["mlp", "gru", "conv1d"])
    ap.add_argument("--feats", nargs="+", default=["raw", "shoulder", "shoulder_wrist"])
    ap.add_argument("--train-fps", nargs="+", default=["25", "pi"])
    ap.add_argument("--zs", nargs="+", type=int, default=[1], help="1 = giữ z, 0 = bỏ z")
    ap.add_argument("--augs", nargs="+", type=int, default=[0], help="số bản tăng cường (0 = không)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--extra", action="append", default=[], help="tham số thêm cho train.py, lặp lại được: --extra=--epochs=3")
    a = ap.parse_args()
    summ = os.path.join(a.runs, "summary.csv")
    if not a.summary_only:
        done = set(pd.read_csv(summ).run) if os.path.exists(summ) else set()
        jobs = [(f, m, fps, z, ag, sd) for f in a.feats for z in a.zs for ag in a.augs for fps in a.train_fps
                for m in a.models for sd in a.seeds]
        for i, (f, m, fps, z, ag, sd) in enumerate(jobs, 1):
            sub = os.path.splitext(os.path.basename(a.subset))[0].replace("subset_", "w") or "w400"
            name = f"g_{sub}_{f}_z{z}_a{ag}_{m}_{fps}_s{sd}"
            if name in done:
                continue
            print(f"\n##### [{i}/{len(jobs)}] {name}", flush=True)
            r = subprocess.run([sys.executable, "-m", "src.train.train", "--data", *a.data, "--subset", a.subset,
                                "--model", m, "--feat", f, "--train-fps", fps, "--seed", str(sd), "--aug", str(ag),
                                *([] if z else ["--no-z"]),
                                "--run-name", name, "--runs", a.runs, *a.extra], capture_output=True, text=True)
            lines = (r.stdout + r.stderr).splitlines()
            print("\n".join(l for l in lines if l.startswith(("Model", "KẾT QUẢ", "Dừng", "Traceback", "  File")) or "Error" in l))
    summarize(summ)


if __name__ == "__main__":
    main()

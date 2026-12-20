"""Train + đánh giá 1 model trên landmark VSL400.

Chạy (Kaggle, sau khi có các thư mục lm/ từ extract_kaggle):
    python -m src.train.train --data /kaggle/input/a/lm /kaggle/input/b/lm --subset configs/data/subset_100.txt \
        --model gru --split-col split --run-name gru_sub100

Luồng: landmark -> features.video_features (N, F) -> chuẩn hoá theo mean/std của train -> model -> logits
Early stopping theo top-1 của val. Báo cáo trên val (test để dành).
Lưu runs/<run-name>/: best.pt, metrics.json, per_signer.csv, log.csv; thêm 1 dòng vào runs/summary.csv
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.train import models
from src.train.data import build_features


def metrics(logits, y, n_class):
    """top-1, top-5, macro-F1 (trung bình F1 của từng lớp)."""
    top5 = logits.topk(min(5, n_class), 1).indices
    pred = top5[:, 0]
    out = {"top1": (pred == y).float().mean().item(), "top5": (top5 == y[:, None]).any(1).float().mean().item()}
    f1 = []
    for c in range(n_class):
        tp = ((pred == c) & (y == c)).sum().item()
        fp = ((pred == c) & (y != c)).sum().item()
        fn = ((pred != c) & (y == c)).sum().item()
        if tp + fn:  # chỉ tính lớp có mặt trong tập
            f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    out["macro_f1"] = float(np.mean(f1))
    return out, pred


@torch.no_grad()
def predict(model, X, device, bs=512):
    model.eval()
    return torch.cat([model(X[i:i + bs].to(device)).cpu() for i in range(0, len(X), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="thư mục chứa shard_*.npz + manifest.csv")
    ap.add_argument("--splits", default="configs/data/splits.csv")
    ap.add_argument("--subset", default="configs/data/subset_100.txt", help='"" = đủ 400 từ')
    ap.add_argument("--split-col", default="split", choices=["split", "random_split"])
    ap.add_argument("--model", default="gru", choices=["mlp", "gru", "bigru", "conv1d"])
    ap.add_argument("--n-frames", type=int, default=32)
    ap.add_argument("--feat", default="shoulder_wrist", choices=["raw", "shoulder", "shoulder_wrist"])
    ap.add_argument("--no-z", action="store_true", help="bỏ trục z của tay")
    ap.add_argument("--aug", type=int, default=0, help="số bản tăng cường thêm cho mỗi video train (0 = không)")
    ap.add_argument("--train-fps", default="25", choices=["25", "pi"],
                    help="train trên 25 fps hay mô phỏng Pi ~5.75 fps. Luôn đánh giá trên CẢ HAI (val 25 và val Pi)")
    ap.add_argument("--e1", default="", choices=["", "signer", "seen"],
                    help="E1: đánh giá trên nửa B của val; seen = thêm nửa A của val vào train (configs/data/e1_split.csv)")
    ap.add_argument("--e1-csv", default="configs/data/e1_split.csv")
    ap.add_argument("--min-hand-ratio", type=float, default=0.0,
                    help="bỏ video TRAIN có tỉ lệ frame thấy tay < ngưỡng (val vẫn đánh giá đủ)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cache-dir", default="/tmp/feat_cache")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = a.run_name or f"{a.model}_{a.split_col}_{time.strftime('%m%d_%H%M%S')}"
    out = os.path.join(a.runs, name)
    os.makedirs(out, exist_ok=True)

    # ---- Dữ liệu: đặc trưng 25 fps và (nếu cần) mô phỏng Pi ----
    # Mô phỏng Pi dùng seed cố định 0 -> mọi run đánh giá trên CÙNG một val Pi
    use_z = not a.no_z
    sp_tag = "" if os.path.basename(a.splits) == "splits.csv" else "_" + os.path.splitext(os.path.basename(a.splits))[0]
    tag = f"{os.path.basename(a.subset) or 'all'}{sp_tag}_n{a.n_frames}_{a.feat}_z{int(use_z)}"
    kw = dict(feat=a.feat, use_z=use_z)
    X25, df = build_features(a.data, a.splits, a.subset, a.n_frames, cache=f"{a.cache_dir}/{tag}_25fps", **kw)
    Xpi, _ = build_features(a.data, a.splits, a.subset, a.n_frames, pi_sim=True, seed=0,
                            cache=f"{a.cache_dir}/{tag}_pisim0", **kw)
    Xtr_all = Xpi if a.train_fps == "pi" else X25
    Xev_all = Xtr_all  # early stopping trên val cùng chế độ với train

    tr = (df[a.split_col] == "train").to_numpy().copy()
    va = (df[a.split_col] == "val").to_numpy().copy()
    if a.e1:
        e1 = df.video_id.map(pd.read_csv(a.e1_csv, dtype={"video_id": str}, encoding="utf-8-sig")
                             .set_index("video_id")["e1"]).to_numpy()
        if a.e1 == "seen":
            tr |= va & (e1 == "A")
        va &= (e1 == "B")
        print(f"E1 ({a.e1}): train {tr.sum()} video, đánh giá trên nửa B: {va.sum()} video")
    n_tr_all = tr.sum()
    if a.min_hand_ratio > 0:
        tr &= (df["ratio_ge1_hand"].fillna(0) >= a.min_hand_ratio).values
    n_class = int(df["y"].max()) + 1
    print(f"Thiết bị {device} | {n_class} lớp | train {tr.sum()} (bỏ {n_tr_all - tr.sum()} vì ít tay) | val {va.sum()}")

    # Chuẩn hoá đặc trưng: mean/std tính trên train, áp dụng cho mọi tập (lưu lại để dùng trên Pi)
    mean = Xtr_all[tr].reshape(-1, Xtr_all.shape[-1]).mean(0)
    std = Xtr_all[tr].reshape(-1, Xtr_all.shape[-1]).std(0) + 1e-6
    # 4 cột cuối là cờ 0/1: KHÔNG chuẩn hoá (cờ gần như hằng ở train -> std rất nhỏ -> val/Pi bị phóng đại)
    mean[-4:], std[-4:] = 0.0, 1.0
    Xtr_np, ytr_np = [Xtr_all[tr]], [df["y"].values[tr]]
    for k in range(a.aug):  # bản tăng cường thứ k của các video train (cố định theo k, dùng chung mọi seed)
        Xa, da = build_features(a.data, a.splits, a.subset, a.n_frames, pi_sim=a.train_fps == "pi", seed=1000 + k,
                                aug=True, ids=df.video_id[tr], cache=f"{a.cache_dir}/{tag}_aug{k}_{a.train_fps}{'_e1' + a.e1 if a.e1 == 'seen' else ''}", **kw)
        Xtr_np.append(Xa)
        ytr_np.append(da["y"].values)
    Xtr = torch.tensor((np.concatenate(Xtr_np) - mean) / std)  # (Ntr*(1+aug), N, F)
    ytr = torch.tensor(np.concatenate(ytr_np), dtype=torch.long)
    if a.aug:
        print(f"Tăng cường: train {tr.sum()} -> {len(Xtr)} mẫu")
    Xva = torch.tensor((Xev_all[va] - mean) / std)
    Xva25 = torch.tensor((X25[va] - mean) / std)
    Xvapi = torch.tensor((Xpi[va] - mean) / std)
    yva = torch.tensor(df["y"].values[va], dtype=torch.long)

    model = models.build(a.model, a.n_frames, Xtr.shape[-1], n_class).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    # Kiểm tra: loss ban đầu ~ ln(C) (model chưa học -> đoán đều các lớp); model không có softmax ở cuối
    with torch.no_grad():
        l0 = loss_fn(predict(model, Xva, device), yva).item()
    print(f"Model {a.model}: {n_param:,} tham số | loss ban đầu {l0:.3f} (ln({n_class}) = {math.log(n_class):.3f})")

    best, best_ep, log = -1, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            if len(idx) < 2:
                continue
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        lv = predict(model, Xva, device)
        m, _ = metrics(lv, yva, n_class)
        vloss = loss_fn(lv, yva).item()
        log.append(dict(epoch=ep, train_loss=tot / len(Xtr), val_loss=vloss, **m))
        if m["top1"] > best:
            best, best_ep = m["top1"], ep
            torch.save({"model": model.state_dict(), "mean": mean, "std": std, "args": vars(a)}, f"{out}/best.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"ep {ep:3d} | train {tot / len(Xtr):.3f} | val loss {vloss:.3f} top1 {m['top1']:.3f} "
                  f"top5 {m['top5']:.3f} F1 {m['macro_f1']:.3f} | best {best:.3f}@{best_ep}", flush=True)
        if ep - best_ep >= a.patience:
            print(f"Dừng sớm ở epoch {ep} (val top-1 không tăng {a.patience} epoch)")
            break
    pd.DataFrame(log).to_csv(f"{out}/log.csv", index=False)

    # ---- Đánh giá model tốt nhất trên val ----
    model.load_state_dict(torch.load(f"{out}/best.pt", weights_only=False)["model"])
    m, pred = metrics(predict(model, Xva25, device), yva, n_class)      # val 25 fps
    mpi, _ = metrics(predict(model, Xvapi, device), yva, n_class)       # val mô phỏng Pi
    dva = df[va].copy()
    dva["correct"] = (pred == yva).numpy()   # theo val 25 fps
    per_signer = dva.groupby("signer_id")["correct"].agg(["mean", "size"]).round(3)
    per_signer.to_csv(f"{out}/per_signer.csv")
    res = dict(run=name, model=a.model, split_col=a.split_col, subset=os.path.basename(a.subset) or "all",
               n_class=n_class, n_frames=a.n_frames, feat=a.feat, n_feat=int(Xtr.shape[-1]), train_fps=a.train_fps,
               seed=a.seed, splits=os.path.basename(a.splits), e1=a.e1 or "none", use_z=use_z, aug=a.aug, min_hand_ratio=a.min_hand_ratio,
               n_train=int(tr.sum()), n_val=int(va.sum()), params=n_param, best_epoch=best_ep,
               loss0=round(l0, 3), val_top1=round(m["top1"], 4), val_top5=round(m["top5"], 4),
               val_macro_f1=round(m["macro_f1"], 4), pi_top1=round(mpi["top1"], 4), pi_top5=round(mpi["top5"], 4),
               pi_macro_f1=round(mpi["macro_f1"], 4), minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
    summ = os.path.join(a.runs, "summary.csv")
    pd.DataFrame([res]).to_csv(summ, mode="a", header=not os.path.exists(summ), index=False)
    print("\nKẾT QUẢ (val):", json.dumps(res, ensure_ascii=False))
    print("Accuracy theo người ký (val 25 fps):\n" + per_signer.to_string())


if __name__ == "__main__":
    main()

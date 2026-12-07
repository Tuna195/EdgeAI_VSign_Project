"""Đọc landmark (shard .npz của extract_kaggle) + splits.csv -> mảng đặc trưng cho train.

build_features(...) trả về:
    X   (V, N, F) float32 : đặc trưng mỗi video (N frame lấy đều theo thời gian)
    df  DataFrame V dòng  : video_id, signer_id, gloss, y (nhãn 0..C-1 trong tập từ đang dùng),
                            split, random_split, ratio_ge1_hand, n_same_label, n_frames
Kết quả được cache ra <cache>.npz + <cache>.csv để lần sau không phải tính lại.
"""
import glob
import os

import numpy as np
import pandas as pd

from src.core import features as FE
from src.train.augment import augment


def load_shards(dirs, keep_ids=None):
    """Đọc mọi shard_*.npz dưới các thư mục -> {video_id: (landmarks (T,225), ts_ms (T,))}."""
    out = {}
    files = sorted({f for d in dirs for f in glob.glob(os.path.join(d, "**", "shard_*.npz"), recursive=True)
                    if not f.endswith(".tmp.npz")})
    for f in files:
        z = np.load(f)
        lm, ts = z["landmarks"], z["ts_ms"]
        for vid, o, n in zip(z["video_id"], z["offset"], z["length"]):
            if keep_ids is None or vid in keep_ids:
                out[str(vid)] = (lm[o:o + n], ts[o:o + n])
    print(f"Đọc {len(files)} shard -> {len(out)} video")
    return out


def load_manifest(dirs):
    ms = [pd.read_csv(f, dtype={"video_id": str})
          for d in dirs for f in glob.glob(os.path.join(d, "**", "manifest.csv"), recursive=True)]
    m = pd.concat(ms)
    return m[m.status == "ok"].drop_duplicates("video_id", keep="last").set_index("video_id")


def build_features(dirs, splits_csv="configs/data/splits.csv", subset_txt="", n_frames=32,
                   pi_sim=False, seed=0, cache="", feat="shoulder_wrist", use_z=True, aug=False, ids=None):
    """aug=True: tăng cường dữ liệu (augment.py) trước khi tính đặc trưng; ids: chỉ lấy các video này."""
    if cache and os.path.exists(cache + ".npz"):
        print(f"Dùng cache {cache}.npz")
        return np.load(cache + ".npz")["X"], pd.read_csv(cache + ".csv", dtype={"video_id": str, "signer_id": str})

    sp = pd.read_csv(splits_csv, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    if subset_txt:
        keep = set(open(subset_txt, encoding="utf-8").read().split("\n")) - {""}
        sp = sp[sp.gloss.isin(keep)]
    # Nhãn 0..C-1 theo thứ tự nhãn gốc (label của videos.csv)
    sp["y"] = sp["label"].map({l: i for i, l in enumerate(sorted(sp["label"].unique()))})
    if ids is not None:
        sp = sp[sp.video_id.isin(set(ids))]

    data = load_shards(dirs, set(sp.video_id))  # dữ liệu thô
    man = load_manifest(dirs)
    sp = sp[sp.video_id.isin(data.keys())].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    X = np.zeros((len(sp), n_frames, FE.feat_dim(feat, use_z)), np.float32)
    for i, vid in enumerate(sp.video_id):
        lm, ts = data[vid]
        if aug:
            lm, ts = augment(lm, ts, rng)
        if pi_sim:
            lm, ts = FE.simulate_pi(lm, ts, rng)
        X[i] = FE.video_features(lm, ts, n_frames, feat=feat, use_z=use_z)
        if (i + 1) % 1000 == 0:
            print(f"  đặc trưng {i + 1}/{len(sp)}", flush=True)
    for c in ["ratio_ge1_hand", "ratio_2_hands", "n_same_label", "n_frames"]:
        sp[c] = sp.video_id.map(man[c]) if c in man else np.nan
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.savez_compressed(cache + ".npz", X=X)
        sp.to_csv(cache + ".csv", index=False)
    return X, sp

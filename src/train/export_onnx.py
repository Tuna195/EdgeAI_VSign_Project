"""Xuất model đã train (best.pt) -> gói triển khai cho Pi.

Chạy:
    python -m src.train.export_onnx --ckpt runs/<run>/best.pt --out export/conv1d_pi --name conv1d_pi

Output trong --out:
    model.onnx       đầu vào "x" (B, N, F) float32 ĐÃ chuẩn hoá mean/std; đầu ra "logits" (B, C)
    preprocess.json  cấu hình đặc trưng (feat, use_z, n_frames, max_gap_ms) + mean, std (F số) + thông tin train
    labels.txt       C dòng: gloss theo đúng thứ tự chỉ số đầu ra
Kiểm tra sau khi xuất: PyTorch và onnxruntime cho cùng kết quả (lệch < 1e-4), đo thời gian 1 lần dự đoán.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from src.core import features as FE
from src.train import models


def load_ckpt(path):
    torch.serialization.add_safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                                          np.dtypes.Float32DType])
    return torch.load(path, weights_only=True, map_location="cpu")


def labels_for(args, videos_csv):
    """Gloss theo thứ tự nhãn y của lúc train (y = thứ tự của label gốc trong tập từ đang dùng)."""
    df = pd.read_csv(videos_csv, encoding="utf-8-sig")
    lab = df.drop_duplicates("label").set_index("label")["gloss"]
    if args["subset"]:
        keep = set(open(args["subset"], encoding="utf-8").read().split("\n")) - {""}
        lab = lab[lab.isin(keep)]
    return list(lab.sort_index().values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="export/conv1d_pi")
    ap.add_argument("--name", default="")
    ap.add_argument("--videos", default="configs/data/videos.csv")
    ap.add_argument("--metrics", default="", help="metrics.json của run (ghi kèm vào preprocess.json)")
    a = ap.parse_args()

    ck = load_ckpt(a.ckpt)
    args = ck["args"]
    use_z = not args["no_z"]
    n_feat = FE.feat_dim(args["feat"], use_z)
    labels = labels_for(args, a.videos)
    model = models.build(args["model"], args["n_frames"], n_feat, len(labels))
    model.load_state_dict(ck["model"])
    model.eval()

    os.makedirs(a.out, exist_ok=True)
    x = torch.randn(1, args["n_frames"], n_feat)
    torch.onnx.export(model, (x,), f"{a.out}/model.onnx", input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "B"}, "logits": {0: "B"}}, opset_version=17, dynamo=False)
    pre = dict(
        name=a.name or os.path.basename(os.path.dirname(a.ckpt)),
        model=args["model"], feat=args["feat"], use_z=use_z, n_frames=args["n_frames"], max_gap_ms=200,
        n_feat=n_feat, n_class=len(labels),
        mean=np.asarray(ck["mean"], float).round(6).tolist(), std=np.asarray(ck["std"], float).round(6).tolist(),
        train=dict(seed=args["seed"], train_fps=args["train_fps"], aug=args["aug"], subset=args["subset"] or "all",
                   split=args["split_col"]),
        input="x (B, n_frames, n_feat) = (features.video_features(lm, ts_ms, n_frames, max_gap_ms, feat, use_z) - mean) / std",
        output="logits (B, n_class); softmax -> xác suất; chỉ số i ứng với dòng i của labels.txt",
    )
    if a.metrics and os.path.exists(a.metrics):
        pre["val_metrics"] = json.load(open(a.metrics))
    json.dump(pre, open(f"{a.out}/preprocess.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(f"{a.out}/labels.txt", "w", encoding="utf-8").write("\n".join(labels) + "\n")

    # Kiểm tra PyTorch vs onnxruntime
    import onnxruntime as ort
    sess = ort.InferenceSession(f"{a.out}/model.onnx", providers=["CPUExecutionProvider"])
    xb = torch.randn(16, args["n_frames"], n_feat)
    with torch.no_grad():
        ref = model(xb).numpy()
    got = sess.run(None, {"x": xb.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    same = float((ref.argmax(1) == got.argmax(1)).mean())
    x1 = xb[:1].numpy()
    for _ in range(10):
        sess.run(None, {"x": x1})
    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, {"x": x1})
    ms = (time.perf_counter() - t0) * 10
    size = os.path.getsize(f"{a.out}/model.onnx") / 1e6
    print(f"Xuất {a.out}: {args['model']} {args['feat']} use_z={use_z} -> vào (B,{args['n_frames']},{n_feat}), "
          f"ra (B,{len(labels)}) | {size:.2f} MB")
    print(f"Kiểm tra: lệch PyTorch-ONNX tối đa {diff:.2e} | argmax trùng {same:.0%} | 1 lần dự đoán {ms:.2f} ms (CPU máy này)")
    if diff > 1e-4 or same < 1:
        raise SystemExit("LỖI: ONNX không khớp PyTorch")


if __name__ == "__main__":
    main()

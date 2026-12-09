"""Dự đoán từ ký hiệu từ landmark — dùng trên Pi (và laptop). Chỉ cần numpy + onnxruntime.

Cách dùng:
    from src.core.infer import SignClassifier
    clf = SignClassifier("export/conv1d_pi")          # thư mục có model.onnx, preprocess.json, labels.txt
    top = clf.predict(lm, ts_ms, k=5)                # lm (T,225) như extractor_config, ts_ms (T,) tăng dần
    # -> [("Anh", 0.91), ("Em", 0.03), ...]

Luồng: landmark -> features.video_features (cùng cấu hình lúc train) -> (x - mean)/std -> ONNX -> softmax -> top-k
Lưu ý: 1 lần predict = 1 ĐOẠN KÝ (1 từ). Việc cắt đoạn từ luồng camera liên tục làm ở phía gọi.
"""
import json
import os

import numpy as np

from src.core import features as FE


class SignClassifier:
    def __init__(self, export_dir, threads=1):
        import onnxruntime as ort
        self.cfg = json.load(open(os.path.join(export_dir, "preprocess.json"), encoding="utf-8"))
        self.labels = open(os.path.join(export_dir, "labels.txt"), encoding="utf-8").read().splitlines()
        self.mean = np.asarray(self.cfg["mean"], np.float32)
        self.std = np.asarray(self.cfg["std"], np.float32)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(os.path.join(export_dir, "model.onnx"), so,
                                         providers=["CPUExecutionProvider"])

    def features(self, lm, ts_ms):
        """(T,225), (T,) -> (n_frames, n_feat) đã chuẩn hoá."""
        c = self.cfg
        f = FE.video_features(lm, ts_ms, c["n_frames"], c["max_gap_ms"], feat=c["feat"], use_z=c["use_z"])
        return (f - self.mean) / self.std

    def predict_proba(self, lm, ts_ms):
        x = self.features(lm, ts_ms)[None].astype(np.float32)
        logits = self.sess.run(None, {"x": x})[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def predict(self, lm, ts_ms, k=5):
        p = self.predict_proba(lm, ts_ms)
        idx = np.argsort(-p)[:k]
        return [(self.labels[i], float(p[i])) for i in idx]

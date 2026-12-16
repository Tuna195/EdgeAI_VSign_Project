"""Đường trích landmark cho live_demo: tuần tự (1 tiến trình) hoặc SONG SONG (cấu hình Pi đã chốt).

Song song (giống src/pi/bench_parallel.py, đo được ~5.75 fps trên Pi 4):
    tiến trình chính : đọc camera, letterbox, gửi frame, gom kết quả, tách cử chỉ, dự đoán, vẽ
    N tiến trình hand (IMAGE): frame nào tới, tiến trình nào rảnh thì nhận
    1 tiến trình pose (VIDEO): chỉ chạy ở frame i % pose_every == 0, theo đúng thứ tự;
                     frame giữa dùng lại pose gần nhất (giống features.simulate_pi lúc train)
    Tối đa N + 1 frame đang xử lý cùng lúc; kết quả được XẾP LẠI THEO THỨ TỰ frame (= theo timestamp)
    trước khi trả về.
Mỗi tiến trình dùng đúng Extractor.process của extract_landmark (cấu hình 1.0), chỉ thay model không dùng
bằng model rỗng, nên vector 225 giống hệt chạy tuần tự.
Đặt lại bộ bám pose: gửi lệnh "reset" vào hàng đợi pose (áp dụng cho các frame gửi SAU lệnh).
"""
import multiprocessing as mproc
import queue
import signal
from types import SimpleNamespace

import numpy as np

from src.pi.extract_landmark import BaseOptions, Extractor, vision


def reset_pose(ext):
    """Tạo PoseLandmarker mới (MediaPipe không cho đặt lại timestamp của bộ bám VIDEO)."""
    cfg, tp = ext.cfg, ext.cfg["pose_thresholds"]
    ext.pose.close()
    ext.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=cfg["pose_model"]),
        running_mode=vision.RunningMode[cfg["pose_mode"]], num_poses=1,
        min_pose_detection_confidence=tp["detection"],
        min_pose_presence_confidence=tp["presence"],
        min_tracking_confidence=tp["tracking"],
        output_segmentation_masks=False))


class _NoHand:
    def detect(self, img):
        return SimpleNamespace(hand_landmarks=[], handedness=[], hand_world_landmarks=[])

    detect_for_video = lambda self, img, ts: self.detect(img)  # noqa: E731

    def close(self):
        pass


class _NoPose:
    def detect_for_video(self, img, ts):
        return SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])

    detect = lambda self, img: self.detect_for_video(img, 0)  # noqa: E731

    def close(self):
        pass


def _worker(kind, cfg, task_q, res_q):
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl+C do tiến trình chính xử lý, rồi gửi lệnh dừng
    ext = Extractor(cfg)
    if kind == "hand":
        ext.pose.close()
        ext.pose, ext.pose_video = _NoPose(), True
    else:
        ext.hand.close()
        ext.hand, ext.hand_video = _NoHand(), False
    res_q.put(("ready", -1, None))
    while True:
        item = task_q.get()
        if item is None:
            break
        if item == "reset":
            reset_pose(ext)
            continue
        i, img, ts = item
        r = ext.process(img, ts)
        if kind == "hand":
            out = {"hvec": r["vec"][:126], "score": r["score"], "n_hands": r["n_hands"], "hand_ms": r["hand_ms"]}
        else:
            out = {"pvec": r["vec"][126:], "pose_vis": r["pose_vis"], "pose_ms": r["pose_ms"]}
        res_q.put((kind, i, out))
    ext.close()


class SerialPipe:
    """1 tiến trình: hand + pose mỗi frame (laptop)."""
    max_inflight = 1

    def __init__(self, cfg):
        self.ext = Extractor(cfg)
        self.out = []

    @property
    def inflight(self):
        return len(self.out)

    def submit(self, i, img, ts):
        self.out.append((i, self.ext.process(img, ts)))

    def collect(self):
        out, self.out = self.out, []
        return out

    def reset_pose(self):
        reset_pose(self.ext)

    def close(self):
        self.ext.close()


class ParallelPipe:
    def __init__(self, cfg, hand_workers=2, pose_every=2):
        ctx = mproc.get_context("spawn")
        self.res_q, self.hand_q, self.pose_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
        self.procs = [ctx.Process(target=_worker, args=("hand", cfg, self.hand_q, self.res_q), daemon=True)
                      for _ in range(hand_workers)]
        self.procs.append(ctx.Process(target=_worker, args=("pose", cfg, self.pose_q, self.res_q), daemon=True))
        for p in self.procs:
            p.start()
        print(f"Song song: {hand_workers} tiến trình hand (IMAGE) + 1 pose (VIDEO, mỗi {pose_every} frame). "
              "Đang nạp model...")
        for _ in self.procs:
            self.res_q.get(timeout=120)
        self.max_inflight = hand_workers + 1
        self.pose_every = pose_every
        self.parts, self.need = {}, {}
        self.next_emit = None
        self.last_pvec = np.zeros(99, np.float32)
        self.last_vis = np.zeros(33, np.float32)

    @property
    def inflight(self):
        return len(self.need)

    def submit(self, i, img, ts):
        if self.next_emit is None:
            self.next_emit = i
        self.hand_q.put((i, img, ts))
        self.need[i] = 1
        if i % self.pose_every == 0:
            self.pose_q.put((i, img, ts))
            self.need[i] = 2
        self.parts[i] = {}

    def collect(self, timeout=10.0):
        """Chờ tới khi có ít nhất 1 frame xong ĐÚNG THỨ TỰ; trả [(i, r)] theo thứ tự frame."""
        out = []
        while not out and self.need:
            try:
                kind, i, res = self.res_q.get(timeout=timeout)
            except queue.Empty:
                raise RuntimeError(f"Quá {timeout:.0f} s không có kết quả từ tiến trình hand/pose")
            self.parts[i][kind] = res
            while self.next_emit in self.need and len(self.parts[self.next_emit]) == self.need[self.next_emit]:
                j = self.next_emit
                p = self.parts.pop(j)
                self.need.pop(j)
                if "pose" in p:
                    self.last_pvec, self.last_vis = p["pose"]["pvec"], p["pose"]["pose_vis"]
                h = p["hand"]
                out.append((j, {"vec": np.concatenate([h["hvec"], self.last_pvec]).astype(np.float32),
                                "score": h["score"], "n_hands": h["n_hands"], "pose_vis": self.last_vis,
                                "hand_ms": h["hand_ms"],
                                "pose_ms": p["pose"]["pose_ms"] if "pose" in p else 0.0}))
                self.next_emit = j + 1
        return out

    def reset_pose(self):
        self.pose_q.put("reset")

    def close(self):
        for _ in self.procs[:-1]:
            self.hand_q.put(None)
        self.pose_q.put(None)
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

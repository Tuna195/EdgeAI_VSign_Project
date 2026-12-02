"""Trích landmark HAND + POSE cho VSL400 front_view trên Kaggle, 1 lượt (giải mã video 1 lần).

Mỗi video gọi NGUYÊN P.extract_video(video, cfg) của nhánh P (src/pi/extract_landmark.py):
hand IMAGE, pose VIDEO, mọi frame, letterbox 640x480 -> landmark giống hệt Pi.
Script lưu MỌI mảng theo frame mà extract_video trả về (landmarks (T,225), n_hands, hand_score, ...),
nên khi nhánh P thêm trường mới (visibility, presence, world_landmarks, timestamp...) thì tự được lưu.

Chạy:
    python -m src.data.extract_kaggle --root <VSL400> --model-dir /tmp/models --out-dir /kaggle/working/lm \
        [--sample 200] [--resume-from <output cũ> ...] [--time-budget-hours 11]

Đầu ra trong --out-dir:
    shard_<run>_<k>.npz : ~--shard-size video/shard, mảng theo frame NỐI LIỀN các video:
        video_id (V,) str, offset (V,) int64, length (V,) int32   -> video i = [offset[i], offset[i]+length[i])
        ts_ms (ΣT,) int32 : timestamp từng frame = round(frame_idx*1000/fps)
        <mọi mảng theo frame của extract_video>, ví dụ landmarks (ΣT,225), hand_score (ΣT,2), pose_vis (ΣT,33) ...
        video_meta (V,) str : JSON meta của extract_video (fps, kích thước gốc, phiên bản, sha256 model)
    manifest.csv : 1 dòng / video (kể cả lỗi)
    meta_<run>.json : phiên bản, cấu hình, tham số
"""
import argparse
import csv
import json
import multiprocessing as mp_
import os
import platform
import time
from pathlib import Path

# Kernel Kaggle đặt MPLBACKEND=module://matplotlib_inline..., venv không có -> mediapipe lỗi khi import
os.environ["MPLBACKEND"] = "Agg"

import cv2
import numpy as np

from src.pi import extract_landmark as P

MANIFEST_COLS = ["video_id", "part", "path", "in_json", "status", "error", "shard", "n_frames",
                 "fps", "ratio_ge1_hand", "ratio_2_hands", "ratio_pose", "n_same_label",
                 "hand_px_p50", "hand_ms_p50", "pose_ms_p50", "seconds"]

_CFG = None


def _init_worker(cfg):
    global _CFG
    cv2.setNumThreads(1)  # song song theo video, tránh tranh nhân CPU
    _CFG = cfg


def process_video(task):
    t0 = time.perf_counter()
    info = dict(video_id=task["video_id"], part=task["part"], path=task["rel"], in_json=task["in_json"])
    try:
        res = P.extract_video(task["path"], _CFG, log_every=0)
        T = len(res["frame_idx"])
        if T == 0:
            raise RuntimeError("không đọc được frame nào")
    except Exception as e:  # ghi lỗi vào manifest, không dừng cả lượt
        return dict(info, status="error", error=str(e)[:200], seconds=round(time.perf_counter() - t0, 2))
    meta = json.loads(res.pop("meta"))
    fps = meta["src_fps"]
    # Mảng theo frame: mọi mảng numpy có chiều đầu = T
    frames = {k: v for k, v in res.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T}
    frames.setdefault("ts_ms", np.round(res["frame_idx"] * 1000.0 / fps).astype(np.int32))
    nh = res["n_hands"]
    hp = res["hand_px"][res["hand_px"] > 0]
    meta.pop("config", None)  # cấu hình chung ghi 1 lần trong meta_<run>.json
    return dict(
        info, status="ok", error="", n_frames=T, fps=fps, frames=frames,
        video_meta=json.dumps(meta, ensure_ascii=False),
        ratio_ge1_hand=round(float((nh >= 1).mean()), 4), ratio_2_hands=round(float((nh == 2).mean()), 4),
        ratio_pose=round(float((res["pose_vis"].max(1) > 0).mean()), 4),
        n_same_label=int(res["same_label"].sum()),
        hand_px_p50=round(float(np.median(hp)), 1) if hp.size else 0.0,
        hand_ms_p50=round(float(np.median(res["hand_ms"])), 1),
        pose_ms_p50=round(float(np.median(res["pose_ms"])), 1),
        seconds=round(time.perf_counter() - t0, 2))


def write_shard(out_dir, name, results):
    lengths = np.array([r["n_frames"] for r in results], np.int32)
    arrays = dict(
        video_id=np.array([r["video_id"] for r in results]),
        offset=np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64),
        length=lengths,
        video_meta=np.array([r["video_meta"] for r in results]),
    )
    for k in results[0]["frames"]:
        arrays[k] = np.concatenate([r["frames"][k] for r in results])
    tmp = out_dir / f"{name}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_dir / f"{name}.npz")  # ghi xong mới đổi tên -> không có shard dở


def append_manifest(out_dir, rows):
    f = out_dir / "manifest.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def done_ids(dirs):
    ids = set()
    for d in dirs:
        for m in Path(d).rglob("manifest.csv"):
            with open(m, encoding="utf-8") as fh:
                ids |= {r["video_id"] for r in csv.DictReader(fh) if r["status"] == "ok"}
    return ids


def build_tasks(root, videos_csv):
    """Ưu tiên 1: video trong front_view.json (videos.csv). Ưu tiên 2: mp4 còn lại trong front_view/."""
    tasks, seen = [], set()
    with open(videos_csv, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            tasks.append(dict(video_id=r["video_id"], part=int(r["part"]), rel=r["path"],
                              path=str(root / r["path"]), in_json=True, gloss=r["gloss"]))
            seen.add(r["path"])
    extra = []
    for p in sorted(root.glob("Part_*/split_*/front_view/*.mp4")):
        rel = p.relative_to(root).as_posix()
        if rel not in seen:
            part = int(p.parts[-4].split("_")[1])
            extra.append(dict(video_id=f"x{part}_{p.stem}", part=part, rel=rel, path=str(p), in_json=False))
    return tasks, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("VSL_ROOT", ""), help="thư mục VSL400")
    ap.add_argument("--videos", default="configs/data/videos.csv")
    ap.add_argument("--config", default="configs/extractor_config.json")
    ap.add_argument("--model-dir", default="data/models")
    ap.add_argument("--out-dir", default="/kaggle/working/lm")
    ap.add_argument("--resume-from", nargs="*", default=[], help="thư mục output cũ: bỏ qua video đã xong")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--time-budget-hours", type=float, default=11.0)
    ap.add_argument("--sample", type=int, default=0, help="chạy thử N video rải đều (mọi Part, mọi người ký)")
    ap.add_argument("--subset", default="", help="file danh sách gloss (vd configs/data/subset_100.txt): chỉ trích các từ này")
    ap.add_argument("--slice", default="", help="k/n: chỉ lấy video thứ k, k+n, k+2n... (chia việc cho n notebook chạy song song)")
    ap.add_argument("--no-extra", action="store_true", help="không trích mp4 ngoài front_view.json")
    ap.add_argument("--log-every-sec", type=float, default=120)
    args = ap.parse_args()
    if not args.root:
        raise SystemExit("Cần --root hoặc VSL_ROOT")
    t_start = time.time()
    budget = args.time_budget_hours * 3600

    cfg = P.load_config(args.config, args.model_dir)  # kiểm sha256 2 file .task
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    import mediapipe
    meta = dict(versions=dict(python=platform.python_version(), mediapipe=mediapipe.__version__,
                              opencv=cv2.__version__, numpy=np.__version__),
                config=cfg, cpu_count=os.cpu_count(), args=vars(args))
    with open(out_dir / f"meta_{run_id}.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("Phiên bản:", meta["versions"], "| workers:", args.workers, flush=True)

    tasks, extra = build_tasks(root, args.videos)
    n_json = len(tasks)
    if args.subset:  # chỉ các từ trong tập con (mọi người ký), không lấy mp4 ngoài json
        keep = set(open(args.subset, encoding="utf-8").read().split("\n")) - {""}
        tasks = [t for t in tasks if t["gloss"] in keep]
        print(f"Tập con {args.subset}: {len(keep)} từ, {len(tasks)} video", flush=True)
    if args.slice:
        k, n = map(int, args.slice.split("/"))
        tasks = tasks[k::n]
        print(f"Lát {k}/{n}: {len(tasks)} video", flush=True)
    if args.sample:  # rải đều theo video_id -> có mọi Part và mọi người ký
        tasks = [tasks[i] for i in np.linspace(0, n_json - 1, args.sample).round().astype(int)]
    elif not args.no_extra and not args.subset:
        tasks += extra
    done = done_ids([out_dir, *args.resume_from])
    todo = [t for t in tasks if t["video_id"] not in done]
    print(f"Trong json {n_json}, ngoài json {len(extra)} | danh sách lượt này {len(tasks)}, "
          f"đã xong {len(done)}, cần trích {len(todo)}", flush=True)
    if not todo:
        print("Không còn gì để trích.")
        return

    buf, n_ok, n_err, n_frames, k_shard = [], 0, 0, 0, 0
    t_last, stopped = time.time(), False

    def flush():
        nonlocal buf, k_shard
        if not buf:
            return
        ok = [r for r in buf if r["status"] == "ok"]
        name = f"shard_{run_id}_{k_shard:03d}"
        if ok:
            write_shard(out_dir, name, ok)
            k_shard += 1
        for r in buf:
            r["shard"] = name if r["status"] == "ok" else ""
        append_manifest(out_dir, buf)
        buf = []

    pool = mp_.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(cfg,))
    try:
        for r in pool.imap_unordered(process_video, todo, chunksize=1):
            buf.append(r)
            if r["status"] == "ok":
                n_ok += 1
                n_frames += r["n_frames"]
            else:
                n_err += 1
                print(f"  LỖI {r['path']}: {r['error']}", flush=True)
            if len(buf) >= args.shard_size:
                flush()
            el = time.time() - t_start
            n = n_ok + n_err
            if time.time() - t_last >= args.log_every_sec or n == len(todo):
                t_last = time.time()
                rate = n / el * 60
                print(f"[{el / 60:6.1f} phút] {n}/{len(todo)} video (lỗi {n_err}) | {rate:.1f} video/phút | "
                      f"{n_frames / el:.0f} frame/s | còn ~{(len(todo) - n) / max(rate, 1e-9) / 60:.1f} giờ",
                      flush=True)
            if el > budget:
                print(f"Hết ngân sách {args.time_budget_hours} giờ -> dừng, lưu phần đã xong.", flush=True)
                stopped = True
                break
    finally:
        flush()
        pool.terminate() if stopped else pool.close()
        pool.join()

    el = time.time() - t_start
    print(f"\nXONG lượt: {n_ok} ok, {n_err} lỗi, {n_frames} frame trong {el / 60:.1f} phút "
          f"({n_frames / max(el, 1e-9):.0f} frame/s). Chưa trích: {len(todo) - n_ok - n_err} video.")


if __name__ == "__main__":
    main()

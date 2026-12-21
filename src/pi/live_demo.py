"""Demo nhận diện ký hiệu trực tiếp: ký TỪNG TỪ trước camera -> hiện top-3. Dùng chung laptop và Pi.

Chạy (từ thư mục gốc repo, trong venv Python 3.12):
    python -m src.pi.live_demo                          # webcam laptop (mặc định)
    python -m src.pi.live_demo --source rpicam --web --scale 1   # camera Pi qua SSH: xem ở http://<IP Pi>:8000
    python -m src.pi.live_demo --source file --video data/videos/000000.mp4 --no-window

Cần: configs/extractor_config.json (1.0) + data/models/*.task, và export/conv1d_pi/ (model.onnx,
preprocess.json, labels.txt).

Hai chế độ tách cử chỉ (phím m để đổi):
  VẠCH  : vạch ngang trên màn hình (mặc định = vai + line_k * độ rộng vai, tự theo khoảng cách ngồi).
          NGHỈ --một cổ tay lên trên vạch (quá margin)--> ĐANG KÝ
          ĐANG KÝ --cả hai cổ tay dưới vạch liên tục end_ms--> dự đoán --> KẾT QUẢ --> NGHỈ
          Đoạn ký được nối thêm pre_ms frame TRƯỚC lúc vượt vạch (lúc giơ tay, clip VSL400 có phần này)
          và cắt đuôi: chỉ giữ post_ms sau lúc tay xuống dưới vạch.
  SPACE : Space --> ĐẾM NGƯỢC 3 s --> ĐANG KÝ --(Space | hết max_ms | đã giơ tay rồi hạ dưới vạch)--> dự đoán
Đoạn có thời gian ký thật (từ lúc bắt đầu đến lúc hạ tay) ngắn hơn min_ms bị bỏ.

Quyết định đã chọn:
  - Ảnh xử lý KHÔNG lật; chỉ ảnh hiển thị được lật gương. Letterbox về 640x480 như cấu hình 1.0.
  - Timestamp = lúc chụp frame (đồng hồ monotonic, ms); file video: frame_idx * 1000 / fps.
  - Đặt lại bộ bám pose (tạo PoseLandmarker mới) ngay khi một đoạn ký kết thúc (sang KẾT QUẢ).
    Bộ bám mới chạy suốt lúc KẾT QUẢ + NGHỈ, nên đoạn ký sau bắt đầu với bộ bám "tươi" đã chạy vài
    giây, giống clip Kaggle (mỗi clip một bộ bám mới), sai lệch không cộng dồn.
  - Cổ tay lấy từ hand landmark (điểm 0) và cổ tay pose (15, 16, visibility > 0.5).
  - Ngưỡng tin cậy 0.5: dưới ngưỡng hiện "Không chắc" (top-3 màu xám).
  - Laptop: 1 tiến trình, chạy tuần tự. Pi (--source rpicam): mặc định SONG SONG theo cấu hình đã chốt
    (2 tiến trình hand IMAGE + 1 pose VIDEO mỗi 2 frame, xem live_parallel.py), kết quả xếp theo timestamp. Camera đọc ở luồng riêng, luôn lấy frame MỚI NHẤT (bỏ frame cũ)
    để không trễ dồn khi xử lý chậm hơn camera.

--web: không mở cửa sổ OpenCV mà phát hình MJPEG lên trang web (dùng khi SSH vào Pi, không có màn hình).
      Trên trang có nút và nhận phím của trình duyệt (Space, m, w/s, mũi tên, r).
Phím: m đổi chế độ | Space ghi (chế độ SPACE) | mũi tên lên/xuống hoặc w/s dời vạch | r đặt lại vạch | q/Esc thoát

Ghi log: runs/live/live_log.csv (mỗi lần nhận diện 1 dòng) + runs/live/seg/<thời điểm>.npz (landmark đoạn ký).
"""
import argparse
import csv
import os
import socket
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from src.pi.extract_landmark import IN_H, IN_W, fit_frame, load_config
from src.pi.live_parallel import ParallelPipe, SerialPipe

# ---------------------------------------------------------------- nguồn ảnh


class LiveSource:
    """Camera đọc ở luồng riêng; read() trả về frame MỚI NHẤT chưa xử lý (bỏ frame cũ)."""

    def __init__(self, reader, closer):
        self._read, self._close = reader, closer
        self._cv = threading.Condition()
        self._item, self._seq, self._got = None, 0, 0
        self.dropped = 0
        self.running = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while self.running:
            ok, frame = self._read()
            ts = time.monotonic() * 1000.0            # thời điểm chụp (ngay khi nhận được frame)
            with self._cv:
                if not ok:
                    self.running = False
                    self._cv.notify_all()
                    return
                if self._item is not None and self._seq > self._got:
                    self.dropped += 1
                self._item, self._seq = (frame, ts), self._seq + 1
                self._cv.notify_all()

    def read(self):
        with self._cv:
            while self.running and self._seq == self._got:
                self._cv.wait(1.0)
            if self._seq == self._got:
                return None
            self._got = self._seq
            return self._item

    def close(self):
        self.running = False
        self._close()


class FileSource:
    """File video: đọc tuần tự mọi frame, timestamp theo thời gian trong video."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Không mở được video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.idx = -1
        self.dropped = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.idx += 1
        return frame, self.idx * 1000.0 / self.fps

    def close(self):
        self.cap.release()


def open_source(a):
    if a.source == "file":
        if not a.video:
            raise SystemExit("--source file cần --video <đường dẫn>")
        return FileSource(a.video)
    if a.source == "rpicam":
        from src.pi.camera import RpicamSource
        cam = RpicamSource(a.cam_w, a.cam_h, a.cam_fps)
        return LiveSource(cam.read, cam.close)
    # Windows: DirectShow mở webcam nhanh hơn MSMF mặc định (MSMF có thể mất 10-30 s)
    api = cv2.CAP_DSHOW if (os.name == "nt" and not a.msmf) else cv2.CAP_ANY
    cap = cv2.VideoCapture(a.cam, api)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được webcam {a.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.cam_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.cam_h)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"Webcam: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
          f" @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps (letterbox về {IN_W}x{IN_H})")
    return LiveSource(cap.read, cap.release)


# ---------------------------------------------------------------- landmark -> cổ tay, vai

L_SH, R_SH, L_WR, R_WR = 11, 12, 15, 16


def body_info(r, vis_th=0.5):
    """-> (danh sách y cổ tay (pixel), (y vai, độ rộng vai) hoặc None)."""
    v = r["vec"]
    ys = []
    for s in (0, 1):                                   # cổ tay từ hand landmark
        if r["score"][s] > 0:
            ys.append(v[s * 63 + 1] * IN_H)
    pose = v[126:].reshape(33, 3)
    vis = r["pose_vis"]
    for k in (L_WR, R_WR):                             # cổ tay từ pose
        x, y = pose[k, 0], pose[k, 1]
        # bỏ cổ tay pose nằm NGOÀI ảnh: pose đoán vị trí ngoài khung (vd tay khuất mép trái/phải)
        # vẫn có thể có visibility > 0.5 -> từng làm bắt đầu đoạn ký nhầm khi tay đang nghỉ
        if vis[k] > vis_th and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            ys.append(y * IN_H)
    sh = None
    if vis[L_SH] > vis_th and vis[R_SH] > vis_th:
        a, b = pose[L_SH, :2] * (IN_W, IN_H), pose[R_SH, :2] * (IN_W, IN_H)
        sh = ((a[1] + b[1]) / 2, float(np.hypot(*(a - b))))
    return ys, sh


class Line:
    """Vạch hạ tay: y = vai + k * độ rộng vai (làm trơn) + độ lệch chỉnh bằng phím."""

    def __init__(self, k, alpha=0.1):
        self.k, self.alpha = k, alpha
        self.base = 0.75 * IN_H
        self.offset = 0.0

    def update(self, sh):
        if sh is not None and sh[1] > 10:
            target = sh[0] + self.k * sh[1]
            self.base += self.alpha * (target - self.base)

    @property
    def y(self):
        return float(np.clip(self.base + self.offset, 20, IN_H - 5))


# ---------------------------------------------------------------- tách cử chỉ

REST, COUNT, SIGN, RESULT = "NGHỈ", "ĐẾM NGƯỢC", "ĐANG KÝ", "KẾT QUẢ"


class Segmenter:
    def __init__(self, a):
        self.mode = a.mode
        self.pre, self.end, self.post = a.pre_ms, a.end_ms, a.post_ms
        self.min, self.max, self.max_line = a.min_ms, a.max_ms, a.max_line_ms
        self.margin, self.count_ms, self.result_ms = a.margin, a.countdown_ms, a.result_ms
        self.buf = deque()
        self._go(REST, 0.0)
        self.space = False

    def _go(self, state, ts):
        self.state, self.t_state = state, ts
        if state == SIGN:
            self.seg, self.below_since, self.seen_up = [], None, False
            if self.mode == "line":                    # nối vùng đệm trước
                self.seg = list(self.buf)
        if state in (REST, COUNT):
            self.buf.clear()

    def press_space(self):
        self.space = True

    def toggle_mode(self):
        self.mode = "space" if self.mode == "line" else "line"
        self._go(REST, self.t_state)

    def step(self, ts, vec, wrist_ys, line_y):
        """Trả về None, hoặc dict đoạn ký đã xong {lm, ts, reason, t_lower, dur_ms} (lm=None nếu quá ngắn)."""
        up = any(y < line_y - self.margin for y in wrist_ys)
        down = all(y > line_y for y in wrist_ys)       # không thấy cổ tay nào = coi như hạ
        space, self.space = self.space, False
        st = self.state

        if st == RESULT:
            if ts - self.t_state >= self.result_ms:
                self._go(REST, ts)
            st = self.state
        if st == REST:
            self.buf.append((ts, vec))
            while self.buf and ts - self.buf[0][0] > self.pre:
                self.buf.popleft()
            if self.mode == "line" and up:
                self._go(SIGN, ts)                     # đoạn = vùng đệm (đã gồm frame này)
                self.seen_up = True
                return None
            elif self.mode == "space" and space:
                self._go(COUNT, ts)
                return None
            return None
        elif st == COUNT:
            if ts - self.t_state >= self.count_ms:
                self._go(SIGN, ts)
            return None
        elif st != SIGN:
            return None

        # ĐANG KÝ
        self.seg.append((ts, vec))
        if up:
            self.seen_up = True
        self.below_since = (self.below_since if self.below_since is not None else ts) if down else None
        lowered = self.below_since is not None and ts - self.below_since >= self.end
        dur = ts - self.t_state
        reason = None
        if self.mode == "line":
            if lowered:
                reason = "ha_tay"
            elif dur >= self.max_line:
                reason = "qua_dai"
        else:
            if space:
                reason = "space"
            elif dur >= self.max:
                reason = "het_gio"
            elif self.seen_up and lowered:
                reason = "ha_tay"
        if reason is None:
            return None
        return self.finish(ts, reason)

    def finish(self, ts, reason):
        seg = self.seg
        t_lower = self.below_since if reason == "ha_tay" else ts
        active = t_lower - self.t_state                # thời gian ký thật (không tính đệm trước / đuôi)
        if reason == "ha_tay":                         # cắt đuôi: giữ post_ms sau lúc tay xuống dưới vạch
            seg = [x for x in seg if x[0] <= self.below_since + self.post]
        self._go(RESULT, ts)
        out = {"reason": reason, "t_lower": t_lower, "n": len(seg),
               "dur_ms": (seg[-1][0] - seg[0][0]) if seg else 0.0, "lm": None, "ts": None}
        if len(seg) >= 3 and active >= self.min:
            out["lm"] = np.stack([v for _, v in seg]).astype(np.float32)
            out["ts"] = np.array([t for t, _ in seg], np.float64)
        else:
            self._go(REST, ts)                         # quá ngắn: bỏ, không hiện kết quả
        return out


# ---------------------------------------------------------------- vẽ

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (15, 17), (15, 19), (16, 18), (16, 20), (0, 11), (0, 12)]
STATE_COLOR = {REST: (180, 180, 180), COUNT: (255, 200, 0), SIGN: (255, 60, 60), RESULT: (60, 220, 60)}


def find_font():
    cands = ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
             "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial Unicode.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    try:                                               # matplotlib (mediapipe kéo theo) có sẵn DejaVuSans
        import matplotlib
        cands.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
    except Exception:
        pass
    return next((p for p in cands if os.path.exists(p)), None)


class Painter:
    """Vẽ chữ tiếng Việt bằng Pillow (cv2.putText không có dấu)."""

    def __init__(self):
        from PIL import ImageFont
        path = find_font()
        self.fonts = {}
        for s in (16, 22, 30, 90):
            self.fonts[s] = ImageFont.truetype(path, s) if path else ImageFont.load_default()
        if not path:
            print("CẢNH BÁO: không tìm thấy font có dấu tiếng Việt")

    def text(self, img, items):
        """items: [(x, y, chuỗi, cỡ, màu RGB)]."""
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for x, y, s, size, col in items:
            d.text((x, y), s, font=self.fonts[size], fill=col, stroke_width=2, stroke_fill=(0, 0, 0))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# Ô 0 (nhãn 'Left') = tay TRÁI thật của người ký (đã kiểm chứng 2026-12-15) -> cam; ô 1 = tay PHẢI -> xanh dương
HAND_COLORS = ((0, (0, 200, 255)), (1, (255, 120, 0)))


def draw_skeleton(img, vec):
    for s, col in HAND_COLORS:
        h = vec[s * 63:(s + 1) * 63].reshape(21, 3)
        if not h.any():
            continue
        p = (h[:, :2] * (IN_W, IN_H)).astype(int)
        for i, j in HAND_EDGES:
            cv2.line(img, tuple(p[i]), tuple(p[j]), col, 2)
    pose = vec[126:].reshape(33, 3)
    if pose.any():
        p = (pose[:, :2] * (IN_W, IN_H)).astype(int)
        for i, j in POSE_EDGES:
            cv2.line(img, tuple(p[i]), tuple(p[j]), (200, 200, 200), 1)


def render(img, vec, seg, line, hud, painter, scale):
    """img: ảnh 640x480 KHÔNG lật. Vẽ xương -> lật gương -> phóng to -> vẽ chữ."""
    view = img.copy()
    draw_skeleton(view, vec)
    view = cv2.flip(view, 1)
    if scale != 1:
        view = cv2.resize(view, None, fx=scale, fy=scale)
    W = view.shape[1]
    ly = int(line.y * scale)
    lc = (60, 60, 255) if seg.state == SIGN else (0, 255, 255)
    cv2.line(view, (0, ly), (W, ly), lc, 2)
    cv2.line(view, (0, int((line.y - seg.margin) * scale)), (W, int((line.y - seg.margin) * scale)), lc, 1)

    T = []
    T.append((10, 8, f"{seg.state}", 30, STATE_COLOR[seg.state]))
    mode = "VẠCH" if seg.mode == "line" else "SPACE"
    T.append((10, 44, f"chế độ {mode} | {hud['fps']:.1f} fps | sáng {hud['bright']:.0f}", 16, (255, 255, 255)))
    if hud["bright"] < 100:
        T.append((10, 66, "ẢNH TỐI: cần thêm đèn (độ sáng < 100)", 22, (255, 80, 80)))
    if seg.state == COUNT:
        left = max(0.0, (seg.count_ms - (hud["ts"] - seg.t_state)) / 1000)
        T.append((W // 2 - 25, int(view.shape[0] * 0.35), f"{left:.0f}" if left >= 0.5 else "KÝ!", 90,
                  (255, 200, 0)))
    if seg.state == SIGN:
        T.append((W - 150, 8, f"REC {(hud['ts'] - seg.t_state) / 1000:.1f} s", 30, (255, 60, 60)))
    res = hud.get("result")
    if res:
        y0 = view.shape[0] - 150
        sure = res["top"][0][1] >= hud["conf"]
        T.append((10, y0, res["top"][0][0] if sure else "Không chắc", 30,
                  (60, 255, 60) if sure else (255, 180, 0)))
        for i, (w, p) in enumerate(res["top"][:3]):
            col = (255, 255, 255) if sure else (170, 170, 170)
            T.append((14, y0 + 40 + i * 24, f"{i + 1}. {w}  {p * 100:.0f}%", 22, col))
    legend = "cam = tay trái | xanh = tay phải"
    T.append((W - 10 - int(painter.fonts[16].getlength(legend)), 44, legend, 16, (255, 255, 255)))
    words = hud.get("words") or []
    if words:                                          # danh sách từ demo, cột bên phải; từ vừa đoán tô xanh
        top1 = res["top"][0][0] if res and res["top"][0][1] >= hud["conf"] else None
        x0 = W - 10 - max(int(painter.fonts[16].getlength(w)) for w in words)
        step = min(18, (view.shape[0] - 110) // len(words))
        for k, w in enumerate(words):
            T.append((x0, 70 + k * step, w, 16, (60, 255, 60) if w == top1 else (235, 235, 235)))
    hint = "m: chế độ | Space: ghi | w/s hoặc mũi tên: dời vạch | r: đặt lại vạch | q: thoát"
    T.append((10, view.shape[0] - 24, hint, 16, (220, 220, 220)))
    return painter.text(view, T)


# ---------------------------------------------------------------- log

LOG_COLS = ["thoi_diem", "nguon", "che_do", "ly_do", "dai_ms", "so_frame", "fps_doan", "top1", "p1", "top2",
            "p2", "top3", "p3", "chac_chan", "predict_ms", "tre_ms", "fps", "do_sang", "file_seg", "nhan_dung"]


def log_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, LOG_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------- chính

KEYS_UP = {2490368, 65362, 63232, ord("w")}
KEYS_DOWN = {2621440, 65364, 63233, ord("s")}


def cv_key_name(key):
    """Mã phím OpenCV -> tên lệnh ('up', 'down', 'space', 'm', 'r', 'q') hoặc None."""
    if key == -1:
        return None
    if key in KEYS_UP:
        return "up"
    if key in KEYS_DOWN:
        return "down"
    ch = key & 0xFF
    return {ord(" "): "space", ord("m"): "m", ord("r"): "r", ord("q"): "q", 27: "q"}.get(ch)


PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>VSign live</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
img{max-width:98vw;max-height:82vh;margin-top:6px;border:2px solid #444}
button{font-size:20px;padding:10px 18px;margin:8px 4px;border:0;border-radius:8px;background:#2a7;color:#fff}
#msg{color:#aaa;font-size:15px}</style></head><body>
<img src="/stream"><br>
<button onclick="k('space')">Space: ghi</button><button onclick="k('m')">m: đổi chế độ</button>
<button onclick="k('up')">Vạch lên</button><button onclick="k('down')">Vạch xuống</button>
<button onclick="k('r')">Đặt lại vạch</button>
<div id="msg">Phím trên bàn phím cũng dùng được: Space, m, w/s hoặc mũi tên, r</div>
<script>
function k(n){fetch('/key?k='+n,{method:'POST'});}
const M={' ':'space','m':'m','r':'r','w':'up','s':'down','ArrowUp':'up','ArrowDown':'down'};
document.addEventListener('keydown',e=>{const n=M[e.key];if(n){e.preventDefault();k(n);}});
</script></body></html>"""


class WebView:
    """Phát ảnh đã vẽ qua MJPEG (http://<IP>:port) và nhận lệnh phím từ trình duyệt."""

    def __init__(self, port):
        self.cv = threading.Condition()
        self.jpg, self.seq = None, 0
        self.keys = deque()
        view = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/":
                    body = PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    last = -1
                    try:
                        while True:
                            with view.cv:
                                view.cv.wait_for(lambda: view.seq != last, timeout=2.0)
                                jpg, last = view.jpg, view.seq
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                            self.wfile.write(jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path.startswith("/key?k="):
                    view.keys.append(self.path.split("=", 1)[1])
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_error(404)

        self.srv = ThreadingHTTPServer(("0.0.0.0", port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        print(f"Mở trình duyệt: http://{local_ip()}:{port}")

    def show(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cv:
                self.jpg, self.seq = buf.tobytes(), self.seq + 1
                self.cv.notify_all()

    def pop_keys(self):
        out = []
        while self.keys:
            out.append(self.keys.popleft())
        return out

    def close(self):
        self.srv.shutdown()


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))           # không gửi gói tin nào, chỉ để biết IP LAN
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(description="Demo nhận diện ký hiệu trực tiếp (laptop / Pi)")
    ap.add_argument("--source", choices=["webcam", "rpicam", "file"], default="webcam")
    ap.add_argument("--video", default="", help="cho --source file")
    ap.add_argument("--cam", type=int, default=0, help="chỉ số webcam")
    ap.add_argument("--msmf", action="store_true", help="Windows: dùng MSMF thay cho DirectShow")
    ap.add_argument("--cam-w", type=int, default=640)
    ap.add_argument("--cam-h", type=int, default=480)
    ap.add_argument("--cam-fps", type=int, default=30)
    ap.add_argument("--config", default="configs/extractor_config.json")
    ap.add_argument("--model-dir", default="data/models", help="thư mục chứa *.task của MediaPipe")
    ap.add_argument("--export", default="export/conv1d_pi_green",
                    help="thư mục model (model.onnx, preprocess.json, labels.txt); model cũ: export/conv1d_pi")
    ap.add_argument("--words", default="auto",
                    help="CSV danh sách từ demo (cột gloss) để hiện trên màn hình; auto = "
                         "configs/model/<tên thư mục model>/demo_words.csv nếu có; none = không hiện")
    ap.add_argument("--mode", choices=["line", "space"], default="line")
    ap.add_argument("--line-k", type=float, default=1.0, help="vạch = vai + k * độ rộng vai")
    ap.add_argument("--margin", type=float, default=24, help="px (ảnh 640x480): phải lên quá vạch bao nhiêu mới bắt đầu")
    ap.add_argument("--pre-ms", type=float, default=400, help="vùng đệm trước lúc vượt vạch")
    ap.add_argument("--end-ms", type=float, default=400, help="hạ dưới vạch bao lâu thì kết thúc")
    ap.add_argument("--post-ms", type=float, default=300, help="giữ bao nhiêu ms sau lúc tay xuống dưới vạch")
    ap.add_argument("--min-ms", type=float, default=500)
    ap.add_argument("--max-ms", type=float, default=4000, help="chế độ SPACE: thời lượng tối đa")
    ap.add_argument("--max-line-ms", type=float, default=8000, help="chế độ VẠCH: chặn trên an toàn")
    ap.add_argument("--countdown-ms", type=float, default=3000)
    ap.add_argument("--result-ms", type=float, default=1000, help="giữ trạng thái KẾT QUẢ (không bắt đầu đoạn mới)")
    ap.add_argument("--conf", type=float, default=0.5, help="ngưỡng tin cậy")
    ap.add_argument("--scale", type=float, default=1.5, help="phóng to cửa sổ hiển thị")
    ap.add_argument("--no-window", action="store_true", help="không mở cửa sổ (chỉ in kết quả)")
    ap.add_argument("--web", action="store_true", help="xem qua trình duyệt (MJPEG) thay cho cửa sổ OpenCV")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-pose-reset", action="store_true", help="tắt đặt lại bộ bám pose (để so sánh)")
    ap.add_argument("--log-dir", default="runs/live")
    ap.add_argument("--hand-workers", type=int, default=-1,
                    help="số tiến trình hand; 0 = tuần tự; -1 = tự chọn (rpicam: 2, còn lại: 0)")
    ap.add_argument("--pose-every", type=int, default=2, help="song song: chạy pose mỗi k frame")
    ap.add_argument("--no-monitor", action="store_true", help="không đo nhiệt độ / xung / %%CPU")
    a = ap.parse_args()

    from src.core.infer import SignClassifier
    cfg = load_config(a.config, model_dir=a.model_dir)
    nw = a.hand_workers if a.hand_workers >= 0 else (2 if a.source == "rpicam" else 0)
    pipe = ParallelPipe(cfg, nw, a.pose_every) if nw > 0 else SerialPipe(cfg)
    name = os.path.basename(os.path.normpath(a.export))
    for f in ("preprocess.json", "labels.txt"):        # zip chỉ có model.onnx -> lấy cấu hình từ git
        src_f, dst_f = os.path.join("configs", "model", name, f), os.path.join(a.export, f)
        if not os.path.exists(dst_f) and os.path.exists(src_f):
            import shutil
            shutil.copy(src_f, dst_f)
            print(f"Chép {src_f} -> {dst_f}")
    if not os.path.exists(os.path.join(a.export, "model.onnx")):
        raise SystemExit(f"Thiếu {a.export}/model.onnx: giải nén export_{name}.zip vào export/")
    clf = SignClassifier(a.export)
    words_csv = os.path.join("configs", "model", name, "demo_words.csv") if a.words == "auto" else a.words
    demo_words = []
    if a.words != "none" and os.path.exists(words_csv):
        with open(words_csv, encoding="utf-8-sig") as f:
            demo_words = [r["gloss"] for r in csv.DictReader(f)]
        print(f"Danh sách từ demo: {len(demo_words)} từ ({words_csv})")
    print(f"Model: {clf.cfg.get('name')} | {len(clf.labels)} từ | chế độ {a.mode}")
    os.makedirs(os.path.join(a.log_dir, "seg"), exist_ok=True)
    log_path = os.path.join(a.log_dir, "live_log.csv")

    src = open_source(a)
    seg = Segmenter(a)
    line = Line(a.line_k)
    if a.web:
        a.no_window = True
    painter = Painter() if (a.web or not a.no_window) else None
    web = WebView(a.port) if a.web else None
    hud = {"fps": 0.0, "bright": 0.0, "ts": 0.0, "result": None, "conf": a.conf, "words": demo_words}
    t0 = 0.0
    last_ts, last_wall = -1, None
    bright = 0.0

    def handle(done):
        if not a.no_pose_reset:
            pipe.reset_pose()
        if done["lm"] is None:
            print(f"[bỏ] đoạn quá ngắn: {done['dur_ms']:.0f} ms, {done['n']} frame")
        else:
            tp = time.perf_counter()
            top = clf.predict(done["lm"], done["ts"], k=3)
            pred_ms = (time.perf_counter() - tp) * 1e3
            shown = time.monotonic() * 1000.0
            # trễ = từ lúc tay xuống dưới vạch (thời điểm chụp) đến lúc có kết quả để hiện
            lag = (shown - (done["t_lower"] + t0)) if a.source != "file" else float("nan")
            hud["result"] = {"top": top}
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            seg_file = os.path.join(a.log_dir, "seg", f"{stamp}.npz")
            np.savez_compressed(seg_file, landmarks=done["lm"], timestamp_ms=done["ts"],
                                top=np.array([w for w, _ in top]), prob=np.array([p for _, p in top]))
            sure = top[0][1] >= a.conf
            row = {"thoi_diem": stamp, "nguon": a.source, "che_do": seg.mode, "ly_do": done["reason"],
                   "dai_ms": round(done["dur_ms"]), "so_frame": done["n"],
                   "fps_doan": round(1000 * (done["n"] - 1) / max(done["dur_ms"], 1), 2),
                   "chac_chan": int(sure), "predict_ms": round(pred_ms, 2),
                   "tre_ms": "" if lag != lag else round(lag), "fps": round(hud["fps"], 2),
                   "do_sang": round(bright), "file_seg": os.path.basename(seg_file), "nhan_dung": ""}
            for i, (w, p) in enumerate(top, 1):
                row[f"top{i}"], row[f"p{i}"] = w, round(p, 4)
            log_row(log_path, row)
            msg = ", ".join(f"{w} {p:.2f}" for w, p in top)
            stat["predict_ms"].append(pred_ms)
            if lag == lag:
                stat["lag_ms"].append(lag)
            print(f"[{done['reason']}] {done['dur_ms']:.0f} ms, {done['n']} frame -> "
                  f"{'' if sure else '(không chắc) '}{msg} | predict {pred_ms:.1f} ms"
                  + ("" if lag != lag else f" | trễ {lag:.0f} ms"))

    win = "VSign live"
    stat = {"ts": [], "predict_ms": [], "lag_ms": [], "wall": []}
    mon = None
    if a.source == "rpicam" and not a.no_monitor:
        try:
            from src.pi.benchmark import SystemMonitor
            mon = SystemMonitor()
            mon.start()
        except Exception as e:                         # thiếu psutil...: chạy tiếp, không đo
            print(f"(không đo nhiệt độ/CPU: {e})")

    def on_frame(img, bright_, ts_ms, r):
        """Xử lý 1 frame đã có landmark (theo đúng thứ tự). Trả False nếu người dùng thoát."""
        nonlocal bright, last_wall
        bright = bright_
        ys, sh = body_info(r)
        line.update(sh)
        done = seg.step(ts_ms, r["vec"], ys, line.y)

        now = time.monotonic() * 1000.0
        if last_wall is not None:
            inst = 1000.0 / max(now - last_wall, 1e-3)
            hud["fps"] = inst if hud["fps"] == 0 else 0.9 * hud["fps"] + 0.1 * inst
        last_wall = now
        hud.update(bright=bright, ts=ts_ms)
        stat["ts"].append(ts_ms)
        stat["wall"].append(now)

        if done is not None:
            handle(done)

        keys = []
        if web is not None:
            web.show(render(img, r["vec"], seg, line, hud, painter, a.scale))
            keys = web.pop_keys()
        elif not a.no_window:
            cv2.imshow(win, render(img, r["vec"], seg, line, hud, painter, a.scale))
            keys = [cv_key_name(cv2.waitKeyEx(1))]
        if "q" in keys:
            return False
        for k in keys:
            if k == "up":
                line.offset -= 10
            elif k == "down":
                line.offset += 10
            elif k == "r":
                line.offset = 0.0
            elif k == "space":
                seg.press_space()
            elif k == "m":
                seg.toggle_mode()
                print(f"Chế độ: {seg.mode}")
        return True

    pending = {}                                       # i -> (ảnh, độ sáng, ts) của frame đang xử lý
    i_next, eof, running = 0, False, True
    try:
        while running:
            while not eof and pipe.inflight < pipe.max_inflight:
                item = src.read()
                if item is None:
                    eof = True
                    break
                frame, ts = item
                if i_next == 0:
                    t0 = ts
                ts_ms = int(round(ts - t0))
                if ts_ms <= last_ts:                   # pose VIDEO cần timestamp tăng ngặt
                    ts_ms = last_ts + 1
                last_ts = ts_ms
                img = fit_frame(frame, cfg["fit"])
                pending[i_next] = (img, float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()), ts_ms)
                pipe.submit(i_next, img, ts_ms)
                i_next += 1
            if pipe.inflight == 0:
                break
            for j, r in pipe.collect():
                img, br, ts_ms = pending.pop(j)
                if not on_frame(img, br, ts_ms, r):
                    running = False
                    break
        if seg.state == SIGN:                          # hết nguồn khi đang ký: vẫn dự đoán phần đã có
            handle(seg.finish(last_ts, "het_nguon"))
    except KeyboardInterrupt:
        print("Dừng (Ctrl+C).")
    finally:
        if mon is not None:
            mon.stop()
        src.close()
        pipe.close()
        if web is not None:
            web.close()
        elif not a.no_window:
            cv2.destroyAllWindows()
        print(f"Frame camera bị bỏ (xử lý không kịp, bình thường khi chạy trực tiếp): {src.dropped}")
        summarize(a, stat, mon, nw, log_path)


def summarize(a, stat, mon, nw, log_path):
    """In và lưu số đo P3.3: fps thực, khoảng cách frame p50/p95, predict, độ trễ, nhiệt độ, xung, CPU."""
    import json

    def stats(x):
        x = np.asarray(x, float)
        if len(x) == 0:
            return None
        return {"n": int(len(x)), "mean": round(float(x.mean()), 1), "p50": round(float(np.percentile(x, 50)), 1),
                "p95": round(float(np.percentile(x, 95)), 1), "max": round(float(x.max()), 1)}
    ts = np.array(stat["ts"], float)
    if len(ts) < 3:
        return
    gaps = np.diff(ts)
    out = {"time": datetime.now().isoformat(timespec="seconds"), "source": a.source,
           "hand_workers": nw, "pose_every": a.pose_every if nw else 1, "frames": int(len(ts)),
           "fps_real": round((len(ts) - 1) / ((stat["wall"][-1] - stat["wall"][0]) / 1000), 2),
           "frame_gap_ms": stats(gaps), "predict_ms": stats(stat["predict_ms"]),
           "lag_ms": stats(stat["lag_ms"])}
    if mon is not None and mon.rows:
        from src.pi.benchmark import decode_throttled
        rows = mon.rows
        thr = 0
        for r in rows:
            if r["throttled"] != "na":
                thr |= int(r["throttled"], 16)
        cores = [k for k in rows[0] if k.startswith("core")]
        out.update({"temp_c": stats([r["temp_c"] for r in rows]),
                    "arm_mhz": stats([r["arm_mhz"] for r in rows]),
                    "arm_mhz_min": min(r["arm_mhz"] for r in rows),
                    "cpu_pct_all_cores": round(float(np.mean([[r[c] for c in cores] for r in rows])), 1),
                    "throttled_or": hex(thr), "throttled_meaning": decode_throttled(thr)})
    path = os.path.join(a.log_dir, f"summary_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("=" * 60)
    print(f"{out['frames']} frame | fps thực {out['fps_real']} | "
          f"khoảng cách frame p50 {out['frame_gap_ms']['p50']} / p95 {out['frame_gap_ms']['p95']} ms")
    for k, lab in (("predict_ms", "predict"), ("lag_ms", "trễ hạ tay -> chữ")):
        if out[k]:
            print(f"{lab}: TB {out[k]['mean']} | p50 {out[k]['p50']} | p95 {out[k]['p95']} ms ({out[k]['n']} lần)")
    if "temp_c" in out:
        print(f"nhiệt độ max {out['temp_c']['max']} °C | xung p50 {out['arm_mhz']['p50']:.0f}, "
              f"min {out['arm_mhz_min']:.0f} MHz"
              f" | CPU TB {out['cpu_pct_all_cores']}% | get_throttled {out['throttled_or']}: "
              f"{', '.join(out['throttled_meaning'])}")
    print(f"Log: {log_path} | số đo: {path}")


if __name__ == "__main__":
    main()

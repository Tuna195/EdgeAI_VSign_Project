"""Phát lặp video mẫu của các từ demo: vừa xem vừa ký trước webcam khi quay video demo.

Chương trình riêng, không liên quan live_demo.py (chạy song song ở cửa sổ khác).

Chạy (Windows PowerShell, từ thư mục gốc repo, trong venv):
    python -m src.pi.word_player --pack E:\\Downloads\\vsl400_video_pack
    python -m src.pi.word_player --pack <thư mục> --start 3 --size 480

Gói video: <pack>/NNN_<slug>_<người ký>.mp4 (có thể nằm trong thư mục con). NNN = chỉ số nhãn trong labels.txt.
Tên file đã bỏ dấu nên ánh xạ qua NNN; slug chỉ dùng để kiểm tra (tự nhận NNN đếm từ 0 hay từ 1).
Danh sách từ: cột gloss của demo_words.csv, đúng thứ tự trong file. Từ nào thiếu video thì báo và bỏ qua.

Điều khiển: nút Prev / Next (chuột) | n hoặc → : từ sau | p hoặc ← : từ trước | Space: tạm dừng
            s: tốc độ 1x / 0.5x | q hoặc Esc: thoát
Mỗi từ phát lặp liên tục; có 2 người ký thì phát xen kẽ. Không lật gương video mẫu.
"""
import argparse
import csv
import os
import re
import time
import unicodedata
from collections import defaultdict

import cv2
import numpy as np

FILE_RE = re.compile(r"^(\d+)_(.+)_([^_]+)\.mp4$", re.IGNORECASE)
KEYS_NEXT = {2555904, 65363, 63235, ord("n")}
KEYS_PREV = {2424832, 65361, 63234, ord("p")}
BAR_TOP, BAR_BOT = 64, 60


def plain(s):
    """Bỏ dấu, chỉ giữ chữ và số (để so tên file với nhãn)."""
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]", "", s.lower())


def scan_pack(pack, labels):
    """-> {chỉ số nhãn: [(người ký, đường dẫn)]}. Tự nhận NNN đếm từ 0 hay 1 nhờ so slug."""
    files = []
    for root, _, names in os.walk(pack):
        for n in names:
            m = FILE_RE.match(n)
            if m:
                files.append((int(m.group(1)), plain(m.group(2)), m.group(3), os.path.join(root, n)))
    if not files:
        raise SystemExit(f"Không thấy file dạng NNN_<slug>_<người ký>.mp4 trong {pack}")

    def hits(off):
        return sum(0 <= k - off < len(labels) and plain(labels[k - off]) == slug for k, slug, _, _ in files)
    off = max((0, 1), key=hits)
    if hits(off) < len(files):
        print(f"CẢNH BÁO: {len(files) - hits(off)}/{len(files)} file có tên không khớp nhãn số NNN "
              f"(NNN đếm từ {off}); vẫn dùng theo NNN")
    out = defaultdict(list)
    for k, _, signer, path in sorted(files, key=lambda f: (f[0], f[2])):
        out[k - off].append((signer, path))
    return out


def find_font():
    cands = ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
             "/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    try:
        import matplotlib
        cands.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
    except Exception:
        pass
    return next((p for p in cands if os.path.exists(p)), None)


class Painter:
    def __init__(self):
        from PIL import ImageFont
        path = find_font()
        self.fonts = {s: (ImageFont.truetype(path, s) if path else ImageFont.load_default()) for s in (16, 20, 30)}

    def text(self, img, items):
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for x, y, s, size, col, anchor in items:
            d.text((x, y), s, font=self.fonts[size], fill=col, anchor=anchor, stroke_width=2, stroke_fill=(0, 0, 0))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


class Player:
    def __init__(self, items, size, painter):
        self.items, self.size, self.painter = items, size, painter
        self.W, self.H = size, BAR_TOP + size + BAR_BOT
        bw = size // 2 - 15
        self.btn_prev = (10, self.H - BAR_BOT + 10, 10 + bw, self.H - 10)
        self.btn_next = (size - 10 - bw, self.H - BAR_BOT + 10, size - 10, self.H - 10)
        self.speed, self.paused = 1.0, False
        self.cap, self.frame = None, None
        self.go(0)

    def go(self, idx):
        self.idx = idx % len(self.items)
        self.vid = 0
        self.open()

    def open(self):
        if self.cap is not None:
            self.cap.release()
        _, vids = self.items[self.idx]
        self.cap = cv2.VideoCapture(vids[self.vid][1])
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0

    def step(self):
        """Đọc frame tiếp theo; hết video thì sang video kế (xen kẽ người ký) rồi lặp."""
        if self.paused and self.frame is not None:
            return
        ok, f = self.cap.read()
        if not ok:
            self.vid = (self.vid + 1) % len(self.items[self.idx][1])
            self.open()
            ok, f = self.cap.read()
        if ok:
            self.frame = f

    def compose(self):
        S = self.size
        canvas = np.full((self.H, self.W, 3), 30, np.uint8)
        if self.frame is not None:                      # vừa khung S x S, giữ tỉ lệ, KHÔNG lật
            fh, fw = self.frame.shape[:2]
            k = min(S / fw, S / fh)
            nw, nh = int(fw * k), int(fh * k)
            small = cv2.resize(self.frame, (nw, nh), interpolation=cv2.INTER_AREA)
            y0, x0 = BAR_TOP + (S - nh) // 2, (S - nw) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = small
        for (x1, y1, x2, y2) in (self.btn_prev, self.btn_next):
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 160, 40), -1)
        word, vids = self.items[self.idx]
        signer = vids[self.vid][0]
        state = (" | TẠM DỪNG" if self.paused else "") + (" | 0.5x" if self.speed < 1 else "")
        cx = lambda b: ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)  # noqa: E731
        T = [(S // 2, 22, word, 30, (255, 255, 120), "mm"),
             (10, 50, f"{self.idx + 1}/{len(self.items)}", 16, (230, 230, 230), "lm"),
             (S - 10, 50, f"người ký {signer} ({self.vid + 1}/{len(vids)}){state}", 16, (230, 230, 230), "rm"),
             (*cx(self.btn_prev), "< Prev (p)", 20, (255, 255, 255), "mm"),
             (*cx(self.btn_next), "Next (n) >", 20, (255, 255, 255), "mm")]
        return self.painter.text(canvas, T)

    def click(self, x, y):
        for b, d in ((self.btn_prev, -1), (self.btn_next, 1)):
            if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                self.go(self.idx + d)

    def close(self):
        if self.cap is not None:
            self.cap.release()


def main():
    ap = argparse.ArgumentParser(description="Phát lặp video mẫu các từ demo")
    ap.add_argument("--pack", required=True, help="thư mục vsl400_video_pack đã giải nén")
    ap.add_argument("--words", default="configs/model/conv1d_pi_green/demo_words.csv")
    ap.add_argument("--labels", default="configs/model/conv1d_pi_green/labels.txt")
    ap.add_argument("--size", type=int, default=540, help="cạnh khung video (px)")
    ap.add_argument("--start", type=int, default=1, help="bắt đầu từ từ thứ mấy (1 = đầu danh sách)")
    a = ap.parse_args()

    labels = open(a.labels, encoding="utf-8").read().splitlines()
    with open(a.words, encoding="utf-8-sig") as f:
        words = [r["gloss"] for r in csv.DictReader(f)]
    pack = scan_pack(a.pack, labels)
    items = []
    for w in words:
        if w not in labels:
            print(f"BỎ QUA '{w}': không có trong {a.labels}")
        elif not pack.get(labels.index(w)):
            print(f"BỎ QUA '{w}': không có video (nhãn số {labels.index(w)}) trong {a.pack}")
        else:
            items.append((w, pack[labels.index(w)]))
    if not items:
        raise SystemExit("Không có từ nào có video.")
    print(f"{len(items)}/{len(words)} từ có video. Phím: n/→ sau, p/← trước, Space dừng, s tốc độ, q thoát")

    pl = Player(items, a.size, Painter())
    pl.go(max(a.start - 1, 0))
    win = "VSign - video mau"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: pl.click(x, y) if ev == cv2.EVENT_LBUTTONDOWN else None)
    try:
        while True:
            t = time.perf_counter()
            pl.step()
            cv2.imshow(win, pl.compose())
            wait = 1000.0 / (pl.fps * pl.speed) - (time.perf_counter() - t) * 1000
            key = cv2.waitKeyEx(max(1, int(wait)))
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break                                    # bấm X đóng cửa sổ
            if key == -1:
                continue
            if key in KEYS_NEXT:
                pl.go(pl.idx + 1)
            elif key in KEYS_PREV:
                pl.go(pl.idx - 1)
            elif key & 0xFF == ord(" "):
                pl.paused = not pl.paused
            elif key & 0xFF == ord("s"):
                pl.speed = 0.5 if pl.speed == 1.0 else 1.0
            elif key & 0xFF in (ord("q"), 27):
                break
    finally:
        pl.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

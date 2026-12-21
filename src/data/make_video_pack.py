"""Gói video mẫu 400 từ để tập ký: mỗi từ 2 video (2 người ký khác nhau), nén 480x480 H.264 + index.html.

Input : configs/data/videos.csv, manifest.csv của landmark (tỉ lệ thấy tay), thư mục VSL400 gốc
Output: <out>/videos/NNN_<tu-khong-dau>_<nguoi-ky>.mp4   (NNN = chỉ số nhãn trong labels.txt)
        <out>/index.html   lưới 400 từ, ô tìm kiếm (gõ có dấu hay không dấu đều được), bấm để phát; mở offline
        <out>/pack.csv     danh sách video đã chọn
        (nếu có --pairs) <out>/pairs.html: các cặp từ nghi ký giống nhau, 2 bên phát cạnh nhau
Chọn video: ưu tiên người ký thuộc tập train, tỉ lệ thấy tay cao, độ dài gần trung vị của từ đó.

Chạy (Kaggle):
    python -m src.data.make_video_pack --root <VSL400> --lm <dir landmark> ... --out /kaggle/working/pack --estimate 20
    python -m src.data.make_video_pack --root <VSL400> --lm ... --out /kaggle/working/pack
"""
import argparse
import glob
import html
import json
import os
import shutil
import subprocess
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import pandas as pd


def slug(s):
    """'Cao (người)' -> 'cao-nguoi' (bỏ dấu, chỉ giữ chữ số và gạch nối)."""
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return "-".join("".join(c if c.isalnum() else " " for c in s).split())


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # pip install imageio-ffmpeg (có sẵn binary ffmpeg)
    return imageio_ffmpeg.get_ffmpeg_exe()


def pick(df, man, splits):
    """Mỗi nhãn chọn 2 video của 2 người ký khác nhau."""
    df = df[df.exists & df.vid_width.notna()].copy()
    df["hand"] = df.video_id.map(man["ratio_ge1_hand"]).fillna(0)
    df["is_train"] = df.video_id.map(splits.set_index("video_id")["split"]).eq("train")
    med = df.groupby("label")["num_frames"].transform("median")
    df["len_dev"] = (df.num_frames - med).abs() / med
    # điểm: thấy tay (quan trọng nhất), người ký train, độ dài bình thường
    df["score"] = df.hand - 0.5 * df.len_dev.clip(0, 1) + 0.1 * df.is_train
    rows = []
    for lab, g in df.sort_values("score", ascending=False).groupby("label", sort=True):
        rows.append(g.drop_duplicates("signer_id").head(2))
    return pd.concat(rows)


def encode(task):
    src, dst, exe, size, crf = task
    cmd = [exe, "-y", "-loglevel", "error", "-i", src, "-vf", f"scale={size}:{size}", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return dst, r.returncode, r.stderr[-300:]


PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--muted:#6b6b70;--card:#f4f4f6;--line:#d9d9de;--acc:#2563eb}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#ececef;--muted:#9a9aa2;--card:#222226;--line:#34343a;--acc:#6ea0ff}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:var(--muted);margin-bottom:12px}}
input{{width:100%;max-width:420px;padding:10px 12px;font-size:16px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin-top:12px}}
.it{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px;cursor:pointer}}
.it:hover,.it.on{{border-color:var(--acc)}} .n{{color:var(--muted);font-size:12px}}
#view{{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:none}}
.vids{{display:flex;flex-wrap:wrap;gap:8px}} .vids figure{{margin:0;flex:1 1 260px;max-width:360px}}
video{{width:100%;border-radius:8px;background:#000}} figcaption{{color:var(--muted);font-size:13px}}
.pair{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;margin:10px 0}}
</style></head><body>{body}</body></html>"""


def write_index(out, items, title):
    data = json.dumps(items, ensure_ascii=False)
    body = f"""<h1>{html.escape(title)}</h1><div class="sub">{len(items)} từ · mỗi từ 2 người ký · bấm vào từ để xem</div>
<input id="q" placeholder="Tìm từ (có dấu hoặc không dấu)…" autofocus>
<div id="view"><h2 id="vt" style="margin:4px 0"></h2><div class="vids" id="vv"></div></div><div class="grid" id="g"></div>
<script>
const D={data};
const norm=s=>s.normalize('NFD').replace(/[\\u0300-\\u036f]/g,'').replace(/đ/g,'d').replace(/Đ/g,'D').toLowerCase();
const g=document.getElementById('g'),q=document.getElementById('q');
function show(d,el){{document.querySelectorAll('.it.on').forEach(x=>x.classList.remove('on'));if(el)el.classList.add('on');
 document.getElementById('view').style.display='block';document.getElementById('vt').textContent=d.i+' · '+d.g;
 document.getElementById('vv').innerHTML=d.v.map(v=>`<figure><video src="videos/${{v.f}}" controls autoplay muted loop playsinline></video><figcaption>Người ký ${{v.s}}</figcaption></figure>`).join('');
 window.scrollTo({{top:0}});}}
function render(){{const t=norm(q.value.trim());g.innerHTML='';
 D.filter(d=>!t||norm(d.g).includes(t)).forEach(d=>{{const e=document.createElement('div');e.className='it';
 e.innerHTML=`<div class="n">${{d.i}}</div>${{d.g}}`;e.onclick=()=>show(d,e);g.appendChild(e);}});}}
q.oninput=render;render();
</script>"""
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(PAGE.format(title=title, body=body))


def write_pairs(out, items, pairs_csv):
    by_g = {d["g"]: d for d in items}
    p = pd.read_csv(pairs_csv, encoding="utf-8-sig")
    blocks = []
    for k, r in enumerate(p.itertuples(), 1):
        cols = []
        for g in (r.gloss_a, r.gloss_b):
            d = by_g.get(g)
            vids = "".join(f'<figure><video src="videos/{v["f"]}" controls muted loop playsinline preload="none"></video>'
                           f'<figcaption>{html.escape(g)} · người ký {v["s"]}</figcaption></figure>' for v in (d["v"] if d else []))
            cols.append(vids)
        info = html.escape(str(getattr(r, "evidence", "")))
        blocks.append(f'<div class="pair"><b>{k}. {html.escape(r.gloss_a)} ↔ {html.escape(r.gloss_b)}</b>'
                      f'<div class="sub">{info}</div><div class="vids">{cols[0]}{cols[1]}</div></div>')
    body = (f"<h1>Cặp từ nghi ký giống nhau</h1><div class='sub'>{len(p)} cặp · xem và ghi lại cặp nào đúng là "
            f"cùng cách ký</div>" + "".join(blocks))
    open(os.path.join(out, "pairs.html"), "w", encoding="utf-8").write(PAGE.format(title="Cặp từ giống nhau", body=body))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục VSL400 (chứa Part_1..Part_7)")
    ap.add_argument("--lm", nargs="*", default=[], help="thư mục landmark có manifest.csv (lấy tỉ lệ thấy tay)")
    ap.add_argument("--videos", default="configs/data/videos.csv")
    ap.add_argument("--splits", default="configs/data/splits.csv")
    ap.add_argument("--out", default="/kaggle/working/pack")
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--crf", type=int, default=28)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--estimate", type=int, default=0, help="chỉ nén N video đầu để ước lượng dung lượng")
    ap.add_argument("--bg", default="", help="configs/data/video_bg.csv: chỉ chọn video phông xanh")
    ap.add_argument("--pairs", default="", help="csv cặp nghi trùng (similar_signs.py) -> pairs.html")
    a = ap.parse_args()

    df = pd.read_csv(a.videos, dtype={"video_id": str, "signer_id": str}, encoding="utf-8-sig")
    sp = pd.read_csv(a.splits, dtype={"video_id": str}, encoding="utf-8-sig")
    ms = [pd.read_csv(f, dtype={"video_id": str}) for d in a.lm
          for f in glob.glob(os.path.join(d, "**", "manifest.csv"), recursive=True)]
    man = (pd.concat(ms).drop_duplicates("video_id", keep="last").set_index("video_id") if ms
           else pd.DataFrame(columns=["ratio_ge1_hand"]))
    if a.bg:
        bg = pd.read_csv(a.bg, dtype={"video_id": str}, encoding="utf-8-sig").set_index("video_id")["bg"]
        df = df[df.video_id.map(bg).eq("green")]
    sel = pick(df, man, sp)
    sel["file"] = [f"{l:03d}_{slug(g)}_{s}.mp4" for l, g, s in zip(sel.label, sel.gloss, sel.signer_id)]
    os.makedirs(os.path.join(a.out, "videos"), exist_ok=True)

    exe = ffmpeg_exe()
    todo = sel if not a.estimate else sel.head(a.estimate)
    tasks = [(os.path.join(a.root, p), os.path.join(a.out, "videos", f), exe, a.size, a.crf)
             for p, f in zip(todo.path, todo.file)]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(encode, tasks))
    bad = [r for r in res if r[1] != 0]
    size = sum(os.path.getsize(r[0]) for r in res if r[1] == 0)
    print(f"Nén {len(res) - len(bad)}/{len(res)} video trong {time.time() - t0:.0f} s | {size / 1e6:.1f} MB "
          f"(TB {size / max(len(res) - len(bad), 1) / 1e3:.0f} KB/video)")
    for r in bad[:5]:
        print("  LỖI", r[0], r[2])
    if a.estimate:
        print(f"Ước lượng toàn bộ {len(sel)} video: ~{size / max(len(res) - len(bad), 1) * len(sel) / 1e6:.0f} MB, "
              f"~{(time.time() - t0) / len(res) * len(sel) / 60:.1f} phút")
        return

    items = [dict(i=int(l), g=g, v=[dict(f=f, s=s) for f, s in zip(x.file, x.signer_id)])
             for (l, g), x in sel.groupby(["label", "gloss"], sort=True)]
    write_index(a.out, items, "VSL400 – video mẫu 400 từ")
    sel[["label", "gloss", "signer_id", "video_id", "file", "hand", "num_frames"]].to_csv(
        os.path.join(a.out, "pack.csv"), index=False, encoding="utf-8-sig")
    if a.pairs:
        write_pairs(a.out, items, a.pairs)
    print(f"Xong: {a.out}/index.html ({len(items)} từ)" + (" + pairs.html" if a.pairs else ""))


if __name__ == "__main__":
    main()

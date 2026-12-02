"""So 2 file .npz của CÙNG một video (vd Pi và Kaggle) do extract_landmark.py tạo ra.

Chạy:
    python -m src.pi.compare_extract --a pi.npz --b kaggle.npz --name-a Pi --name-b Kaggle

In ra:
    0. Cấu hình / phiên bản / sha256 model của 2 bên (khác nhau ở đâu)
    (a) Tỉ lệ khớp THẤY / KHÔNG THẤY theo frame: từng ô tay (Left, Right) và pose
    (b) Độ lệch landmark (px trên ảnh 640x480) ở các frame CẢ HAI cùng thấy:
        trung vị, p95, max; tách hand và pose
    (c) Tỉ lệ khớp ô trái/phải: tay ở bên A có nằm cùng ô với tay tương ứng (gần nhất) bên B
    So với độ rung tự nhiên đã đo trên Pi: hand ~0.8 px, pose VIDEO ~0.5 px.
Ngưỡng ĐẠT (đề xuất): khớp thấy/không thấy >= 0.98, khớp ô >= 0.98,
    trung vị lệch <= độ rung tự nhiên.
"""
import argparse
import json
import os

import numpy as np

IN_W, IN_H = 640, 480
SCALE = np.array([IN_W, IN_H], np.float32)
JITTER = {"hand": 0.8, "pose": 0.5}
NEAR_PX = 60


def stats(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return None
    return {"n": int(x.size), "trung_vi": round(float(np.median(x)), 3),
            "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3)}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description="So 2 file landmark .npz của cùng video")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--out", default="", help="file JSON kết quả (mặc định cạnh file --a)")
    a = ap.parse_args()
    A, B = dict(np.load(a.a)), dict(np.load(a.b))
    na, nb = a.name_a, a.name_b

    # 0. Cấu hình
    ma, mb = json.loads(str(A["meta"])), json.loads(str(B["meta"]))
    print(f"=== 0. Cấu hình  ({na} | {nb})")
    print(f"video: {ma['video']} | {mb['video']}")
    fa, fb = flat({"versions": ma["versions"], "sha": ma["model_sha256"], "cfg": ma["config"]}), \
        flat({"versions": mb["versions"], "sha": mb["model_sha256"], "cfg": mb["config"]})
    skip = ("cfg.hand_model", "cfg.pose_model", "versions.machine")   # đường dẫn/máy khác là bình thường
    diff = [k for k in sorted(set(fa) | set(fb)) if k not in skip and fa.get(k) != fb.get(k)]
    print(f"máy: {ma['versions'].get('machine')} | {mb['versions'].get('machine')}")
    if diff:
        for k in diff:
            print(f"  KHÁC {k}: {fa.get(k)} | {fb.get(k)}")
    else:
        print("  cấu hình, phiên bản thư viện, sha256 model: GIỐNG NHAU")

    # Ghép theo frame_idx
    ia = {int(f): i for i, f in enumerate(A["frame_idx"])}
    pairs = [(ia[int(f)], j) for j, f in enumerate(B["frame_idx"]) if int(f) in ia]
    if not pairs:
        print("Không có frame chung.")
        return
    ra, rb = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    print(f"frame chung: {len(pairs)} (A có {len(A['frame_idx'])}, B có {len(B['frame_idx'])})")
    LA, LB = A["landmarks"][ra], B["landmarks"][rb]
    hA = LA[:, :126].reshape(-1, 2, 21, 3)
    hB = LB[:, :126].reshape(-1, 2, 21, 3)
    pA = LA[:, 126:].reshape(-1, 33, 3)
    pB = LB[:, 126:].reshape(-1, 33, 3)
    hasA, hasB = np.abs(hA).sum((2, 3)) > 0, np.abs(hB).sum((2, 3)) > 0      # (T, 2)
    posA, posB = np.abs(pA).sum((1, 2)) > 0, np.abs(pB).sum((1, 2)) > 0       # (T,)

    # (a) Khớp thấy / không thấy
    agree_slot = (hasA == hasB).all(1)
    agree_any = hasA.any(1) == hasB.any(1)
    agree_pose = posA == posB
    print("\n=== (a) Khớp thấy / không thấy (tỉ lệ frame)")
    print(f"  hand cả 2 ô khớp: {agree_slot.mean():.4f} | có/không có tay: {agree_any.mean():.4f} "
          f"| pose: {agree_pose.mean():.4f}")
    print(f"  {na} thấy tay ở {hasA.any(1).mean():.3f} frame, {nb}: {hasB.any(1).mean():.3f}")

    # (b) Độ lệch px
    hand_dev = []
    for k in range(2):
        both = hasA[:, k] & hasB[:, k]
        d = np.linalg.norm((hA[both, k, :, :2] - hB[both, k, :, :2]) * SCALE, axis=-1).mean(1)
        hand_dev.extend(d.tolist())
    both_p = posA & posB
    pose_dev = np.linalg.norm((pA[both_p, :, :2] - pB[both_p, :, :2]) * SCALE, axis=-1).mean(1)
    sh, sp = stats(hand_dev), stats(pose_dev)
    print("\n=== (b) Độ lệch landmark (px, ảnh 640x480; TB các điểm trong 1 frame)")
    for lab, s, j in (("hand", sh, JITTER["hand"]), ("pose", sp, JITTER["pose"])):
        if s:
            print(f"  {lab}: trung vị {s['trung_vi']} | p95 {s['p95']} | max {s['max']} (n={s['n']}) "
                  f"| độ rung tự nhiên ~{j}")
        else:
            print(f"  {lab}: không có frame cả hai cùng thấy")
    world = {}
    if "hand_world" in A and "hand_world" in B:     # tham khảo: world_landmarks (mm)
        wa, wb = A["hand_world"][ra], B["hand_world"][rb]
        both = hasA & hasB
        world["hand_mm"] = stats((np.linalg.norm(wa - wb, axis=-1).mean(-1)[both] * 1000))
        both_p2 = posA & posB
        world["pose_mm"] = stats(np.linalg.norm(A["pose_world"][ra] - B["pose_world"][rb],
                                                axis=-1).mean(-1)[both_p2] * 1000)
        print(f"  (tham khảo world_landmarks, mm) hand trung vị "
              f"{world['hand_mm'] and world['hand_mm']['trung_vi']} | pose trung vị "
              f"{world['pose_mm'] and world['pose_mm']['trung_vi']}")

    # (c) Khớp ô trái/phải: mỗi tay bên A tìm tay bên B có cổ tay gần nhất
    match = swap = 0
    for t in range(len(pairs)):
        for k in range(2):
            if not hasA[t, k]:
                continue
            best, bd = None, NEAR_PX
            for m in range(2):
                if hasB[t, m]:
                    dd = np.linalg.norm((hA[t, k, 0, :2] - hB[t, m, 0, :2]) * SCALE)
                    if dd < bd:
                        best, bd = m, dd
            if best is None:
                continue
            match += best == k
            swap += best != k
    slot_ok = match / (match + swap) if match + swap else None
    print("\n=== (c) Khớp ô trái/phải")
    print(f"  tay ghép được: {match + swap} | cùng ô: {match} | đảo ô: {swap} | tỉ lệ khớp: "
          f"{'-' if slot_ok is None else round(slot_ok, 4)}")

    ok = (agree_slot.mean() >= 0.98 and agree_pose.mean() >= 0.98
          and (slot_ok is None or slot_ok >= 0.98)
          and (sh is None or sh["trung_vi"] <= JITTER["hand"])
          and (sp is None or sp["trung_vi"] <= JITTER["pose"]))
    print(f"\nKẾT LUẬN: {'ĐẠT' if ok else 'CHƯA ĐẠT'} "
          "(khớp thấy >= 0.98, khớp ô >= 0.98, trung vị lệch <= độ rung tự nhiên)")

    res = {"a": a.a, "b": a.b, "name_a": na, "name_b": nb, "config_diff": diff,
           "frames_common": len(pairs),
           "khop_hand_2_o": round(float(agree_slot.mean()), 4),
           "khop_co_tay": round(float(agree_any.mean()), 4),
           "khop_pose": round(float(agree_pose.mean()), 4),
           "lech_hand_px": sh, "lech_pose_px": sp, "lech_world": world,
           "khop_o_trai_phai": slot_ok, "o_dao": swap, "dat": bool(ok)}
    out = a.out or os.path.splitext(a.a)[0] + f"__vs_{nb}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()

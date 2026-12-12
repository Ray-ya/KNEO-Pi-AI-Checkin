"""自動人臉偵測、五官對齊 (112x112) 與同人分群工具

功能說明：
1. 掃描 `未分標/` 資料夾內的所有圖片（不修改任何原始照片）。
2. 使用 RetinaFace (1536px 高解析度推論) 偵測人臉並濾除背影、誤偵測與過小雜訊。
3. 使用精確 Umeyama 相似變換將五官對齊至標準 ArcFace 112x112 座標。
4. 使用水平翻轉增強 ArcFace 特徵向量 + 同張照片互斥約束 (Cannot-Link) 四階段聚類。
5. 產出純淨訓練集資料夾 (`已分群_人臉訓練集/person_XXX/`) 與對應視覺預覽圖 (`分群預覽圖/`)。
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import re
import shutil
import sys
from pathlib import Path

_extra_lib_dirs = [*(pathlib.Path(sys.prefix) / "Lib/site-packages/nvidia").rglob("bin")]
if env_torch_lib := os.environ.get("TORCH_LIB_DIR", ""):
    _extra_lib_dirs.insert(0, pathlib.Path(env_torch_lib))

for d in _extra_lib_dirs:
    if d.exists():
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(d))
        os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

if face_engine_dir := os.environ.get("FACE_ENGINE_DIR", ""):
    sys.path.insert(0, face_engine_dir)
import face_engine as fe

ort.set_default_logger_severity(3)

BASE_DIR = Path(os.environ.get("FACE_DATASET_BASE_DIR", str(Path(__file__).resolve().parent / "dataset_workspace")))
SRC_DIR = BASE_DIR / "未分標"
OUT_DATASET_DIR = BASE_DIR / "已分群_人臉訓練集"
OUT_PREVIEW_DIR = BASE_DIR / "分群預覽圖"
_win_fonts = Path(os.environ.get("SystemRoot", "")) / "Fonts" if os.environ.get("SystemRoot") else Path("/usr/share/fonts")
FONT_BOLD = os.environ.get("FONT_BOLD", str(_win_fonts / "msjhbd.ttc"))
FONT_REG = os.environ.get("FONT_REG", str(_win_fonts / "msjh.ttc"))

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    num, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / num
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.float64)
    U, S, Vt = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.eye(2, 3, dtype=np.float32)
    if rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            T[:dim, :dim] = U @ Vt
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ Vt
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ Vt
    var_src = np.var(src_demean, axis=0).sum()
    scale = 1.0 / (var_src + 1e-12) * np.sum(S * d)
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean)
    T[:dim, :dim] *= scale
    return T[:2, :].astype(np.float32)


def extract_photo_tag(filename: str, fallback_idx: int) -> str:
    m = re.search(r"_(\d+)\.[^.]+$", filename)
    if m:
        return f"p{int(m.group(1)):02d}"
    return f"p{fallback_idx:02d}"


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if Path(path).exists():
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_head_context_crop(bgr: np.ndarray, bbox: np.ndarray, out_size: int = 112) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0 - 0.08 * bh
    sz = max(bw, bh) * 1.95
    rx1, ry1 = int(round(cx - sz / 2.0)), int(round(cy - sz / 2.0))
    rx2, ry2 = int(round(cx + sz / 2.0)), int(round(cy + sz / 2.0))
    # Pad cleanly if crop touches border
    pad_l = max(0, -rx1)
    pad_t = max(0, -ry1)
    pad_r = max(0, rx2 - w)
    pad_b = max(0, ry2 - h)
    sub = bgr[max(0, ry1) : min(h, ry2), max(0, rx1) : min(w, rx2)]
    if pad_l or pad_t or pad_r or pad_b:
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    if sub.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    return cv2.resize(sub, (out_size, out_size), interpolation=cv2.INTER_CUBIC)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def save_pil_jpg(img: Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path), format="JPEG", quality=quality)


def build_cluster_preview(
    folder_name: str,
    member_indices: list[int],
    faces_data: list[dict],
    sim_to_cent: dict[int, float],
    out_path: Path,
) -> None:
    # Each tile shows: [head_context 112x112 | aligned 112x112] + bottom caption (38px)
    tile_w = 228
    tile_h = 154
    pad = 10
    cols = min(5, max(1, len(member_indices)))
    if len(member_indices) > 5:
        cols = 5
    rows = (len(member_indices) + cols - 1) // cols
    header_h = 54
    canvas_w = max(520, cols * (tile_w + pad) + pad)
    canvas_h = header_h + rows * (tile_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(FONT_BOLD, 22)
    f_sub = load_font(FONT_REG, 14)
    f_cap = load_font(FONT_BOLD, 13)
    f_cap2 = load_font(FONT_REG, 12)

    draw.rectangle([(0, 0), (canvas_w, header_h)], fill=(25, 42, 68))
    sims = [sim_to_cent[i] for i in member_indices]
    pxs = [faces_data[i]["size"] for i in member_indices]
    title_txt = f"{folder_name}  ｜  共 {len(member_indices)} 張  ｜  相似度 {min(sims):.2f}~{max(sims):.2f}  ｜  原始臉邊長 {min(pxs):.0f}~{max(pxs):.0f}px"
    draw.text((14, 14), title_txt, font=f_title if len(title_txt) < 55 else f_sub, fill=(255, 255, 255))

    for idx_pos, fi in enumerate(member_indices):
        d = faces_data[fi]
        r, c = divmod(idx_pos, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + pad)
        draw.rectangle([(x0, y0), (x0 + tile_w, y0 + tile_h)], fill=(255, 255, 255), outline=(210, 216, 224), width=1)
        canvas.paste(bgr_to_pil(d["head"]), (x0 + 2, y0 + 2))
        canvas.paste(bgr_to_pil(d["crop"]), (x0 + 114, y0 + 2))
        cap1 = f"{d['saved_name']}  ({d['photo_tag']})"
        cap2 = f"sim={sim_to_cent[fi]:.2f}  px={d['size']:.0f}  det={d['score']:.2f}"
        draw.text((x0 + 6, y0 + 116), cap1, font=f_cap, fill=(20, 30, 46))
        draw.text((x0 + 6, y0 + 134), cap2, font=f_cap2, fill=(58, 68, 82))

    save_pil_jpg(canvas, out_path, quality=92)


def build_master_index(
    cluster_infos: list[dict],
    faces_data: list[dict],
    out_path: Path,
) -> None:
    tile_w = 232
    tile_h = 152
    pad = 10
    cols = 6
    rows = (len(cluster_infos) + cols - 1) // cols
    header_h = 64
    canvas_w = cols * (tile_w + pad) + pad
    canvas_h = header_h + rows * (tile_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(FONT_BOLD, 24)
    f_cap = load_font(FONT_BOLD, 14)
    f_cap2 = load_font(FONT_REG, 12)

    draw.rectangle([(0, 0), (canvas_w, header_h)], fill=(18, 34, 58))
    total_faces = sum(c["count"] for c in cluster_infos)
    draw.text(
        (18, 18),
        f"人臉訓練集分群總覽  ｜  共 {len(cluster_infos)} 個資料夾  ｜  合計 {total_faces} 張 112x112 對齊人臉",
        font=f_title,
        fill=(255, 255, 255),
    )

    for idx, cinfo in enumerate(cluster_infos):
        fi = cinfo["best_face_idx"]
        d = faces_data[fi]
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + pad)
        bg = (255, 255, 255) if cinfo["count"] >= 2 else (255, 250, 240)
        bd = (195, 205, 218) if cinfo["count"] >= 2 else (230, 195, 140)
        draw.rectangle([(x0, y0), (x0 + tile_w, y0 + tile_h)], fill=bg, outline=bd, width=1)
        canvas.paste(bgr_to_pil(d["head"]), (x0 + 4, y0 + 4))
        canvas.paste(bgr_to_pil(d["crop"]), (x0 + 116, y0 + 4))
        draw.text((x0 + 8, y0 + 118), f"{cinfo['folder']}  ({cinfo['count']} 張)", font=f_cap, fill=(20, 30, 48))
        draw.text((x0 + 8, y0 + 135), f"代表: {d['photo_tag']} | px={d['size']:.0f}", font=load_font(FONT_REG, 13), fill=(58, 68, 82))

    save_pil_jpg(canvas, out_path, quality=92)


def build_rejected_preview(rejected_items: list[dict], out_path: Path) -> None:
    if not rejected_items:
        return
    tile_w, tile_h, pad = 128, 148, 8
    cols = 10
    rows = (len(rejected_items) + cols - 1) // cols
    header_h = 52
    canvas_w = cols * (tile_w + pad) + pad
    canvas_h = header_h + rows * (tile_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 244, 244))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(FONT_BOLD, 20)
    f_cap = load_font(FONT_REG, 11)
    draw.rectangle([(0, 0), (canvas_w, header_h)], fill=(90, 35, 35))
    draw.text(
        (14, 14),
        f"已自動過濾的非正臉／極小／雜訊偵測預覽（共 {len(rejected_items)} 筆，未放入訓練集）",
        font=f_title,
        fill=(255, 255, 255),
    )
    for idx, item in enumerate(rejected_items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + pad)
        draw.rectangle([(x0, y0), (x0 + tile_w, y0 + tile_h)], fill=(255, 255, 255), outline=(220, 195, 195))
        canvas.paste(bgr_to_pil(item["head"]), (x0 + 8, y0 + 4))
        draw.text((x0 + 6, y0 + 118), f"{item['photo_tag']} | {item['reason']}", font=f_cap, fill=(130, 30, 30))
        draw.text((x0 + 6, y0 + 132), f"det={item['score']:.2f} px={item['size']:.0f}", font=f_cap, fill=(90, 90, 90))
    save_pil_jpg(canvas, out_path, quality=90)


def main() -> None:
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"找不到未分標資料夾: {SRC_DIR}")

    imgs = sorted(
        [p for p in SRC_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")],
        key=lambda p: (int(m.group(1)) if (m := re.search(r"_(\d+)\.[^.]+$", p.name)) else 999999, p.name),
    )
    print(f"[1/5] 掃描到 {len(imgs)} 張來源照片：{SRC_DIR}")

    det = fe.RetinaFaceDetector(input_size=1536)
    swapper = fe.VideoFaceSwapper(load_swapper=False)

    faces_data: list[dict] = []
    rejected_items: list[dict] = []
    zero_face_photos: list[str] = []

    for pi, p in enumerate(imgs):
        im = fe.imread_unicode(p)
        h, w = im.shape[:2]
        ptag = extract_photo_tag(p.name, pi + 1)
        raw_dets = det.detect(im, score_thresh=0.45, nms_thresh=0.40)
        kept_this_photo = 0
        for fi, f in enumerate(raw_dets):
            x1, y1, x2, y2 = f["bbox"]
            bw, bh = x2 - x1, y2 - y1
            md = float(min(bw, bh))
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            score = float(f["score"])

            if not (0 <= cx < w and 0 <= cy < h):
                head = make_head_context_crop(im, f["bbox"], 112)
                rejected_items.append({"photo": p.name, "photo_tag": ptag, "score": score, "size": md, "reason": "出界", "head": head})
                continue

            if not ((score >= 0.65 and md >= 16.0) or (score >= 0.56 and md >= 28.0)):
                head = make_head_context_crop(im, f["bbox"], 112)
                rejected_items.append({"photo": p.name, "photo_tag": ptag, "score": score, "size": md, "reason": "低分/過小", "head": head})
                continue

            k = f["kps"]
            eye_vec = k[1] - k[0]
            eye_dist = float(np.linalg.norm(eye_vec))
            mouth_dist = float(np.linalg.norm(k[4] - k[3]))
            if eye_dist < 3.0 or mouth_dist < 1.5 or float(k[1][0] - k[0][0]) <= 1.0:
                head = make_head_context_crop(im, f["bbox"], 112)
                rejected_items.append({"photo": p.name, "photo_tag": ptag, "score": score, "size": md, "reason": "非正臉五官", "head": head})
                continue

            eye_mid = 0.5 * (k[0] + k[1])
            yaw_off = abs(float(np.dot(k[2] - eye_mid, eye_vec / eye_dist))) / eye_dist
            if yaw_off > 1.05:
                head = make_head_context_crop(im, f["bbox"], 112)
                rejected_items.append({"photo": p.name, "photo_tag": ptag, "score": score, "size": md, "reason": f"側偏({yaw_off:.1f})", "head": head})
                continue

            M = umeyama_similarity(k.astype(np.float64), ARCFACE_DST_112)
            crop = cv2.warpAffine(im, M, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0.0)
            b1 = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            b2 = cv2.dnn.blobFromImage(cv2.flip(crop, 1), 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            e1 = swapper.arc.run(None, {swapper.arc_in: b1})[0][0].astype(np.float32)
            e2 = swapper.arc.run(None, {swapper.arc_in: b2})[0][0].astype(np.float32)
            rn = float((np.linalg.norm(e1) + np.linalg.norm(e2)) / 2.0)

            if rn < 16.2:
                head = make_head_context_crop(im, f["bbox"], 112)
                rejected_items.append({"photo": p.name, "photo_tag": ptag, "score": score, "size": md, "reason": f"低特徵({rn:.1f})", "head": head})
                continue

            e = e1 / (np.linalg.norm(e1) + 1e-8) + e2 / (np.linalg.norm(e2) + 1e-8)
            emb = e / (np.linalg.norm(e) + 1e-8)
            head = make_head_context_crop(im, f["bbox"], 112)
            quality = md * score * min(1.2, rn / 22.0)

            faces_data.append(
                {
                    "photo_idx": pi,
                    "photo": p.name,
                    "photo_tag": ptag,
                    "face_idx_in_photo": fi + 1,
                    "bbox": [float(v) for v in f["bbox"]],
                    "kps": [[float(x), float(y)] for x, y in k],
                    "score": score,
                    "size": md,
                    "rn": rn,
                    "yaw": yaw_off,
                    "quality": quality,
                    "emb": emb,
                    "crop": crop,
                    "head": head,
                }
            )
            kept_this_photo += 1

        if kept_this_photo == 0:
            zero_face_photos.append(p.name)

    print(f"[2/5] 保留有效人臉: {len(faces_data)} 張，過濾雜訊: {len(rejected_items)} 筆，無人臉照片: {zero_face_photos}")

    embs = np.stack([d["emb"] for d in faces_data])
    N = len(faces_data)
    sim = embs @ embs.T

    # Stage 1: Cannot-link average-linkage clustering
    iu, ju = np.triu_indices(N, k=1)
    mask = sim[iu, ju] >= 0.47
    edges = sorted(zip(sim[iu, ju][mask], iu[mask], ju[mask]), reverse=True)
    parent = list(range(N))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    members: dict[int, list[int]] = {i: [i] for i in range(N)}
    cphotos: dict[int, set[int]] = {i: {faces_data[i]["photo_idx"]} for i in range(N)}
    csum: dict[int, np.ndarray] = {i: embs[i].copy() for i in range(N)}

    for _, u, v in edges:
        ru, rv = find(int(u)), find(int(v))
        if ru == rv or not cphotos[ru].isdisjoint(cphotos[rv]):
            continue
        sub = sim[np.ix_(members[ru], members[rv])]
        if float(sub.mean()) < 0.43 or float(sub.min()) < 0.25:
            continue
        if len(members[ru]) < len(members[rv]):
            ru, rv = rv, ru
        parent[rv] = ru
        members[ru].extend(members[rv])
        cphotos[ru].update(cphotos[rv])
        csum[ru] += csum[rv]
        del members[rv], cphotos[rv], csum[rv]

    # Stage 2: Denoised centroid merging with cannot-link
    while True:
        multi = [k for k, m in members.items() if len(m) >= 2]
        centroids = {k: csum[k] / np.linalg.norm(csum[k]) for k in members}
        best = None
        for i in range(len(multi)):
            for j in range(i + 1, len(multi)):
                k1, k2 = multi[i], multi[j]
                if not cphotos[k1].isdisjoint(cphotos[k2]):
                    continue
                csim = float(np.dot(centroids[k1], centroids[k2]))
                if csim >= 0.49:
                    avg_cross = float(sim[np.ix_(members[k1], members[k2])].mean())
                    if avg_cross >= 0.33 and (best is None or csim > best[0]):
                        best = (csim, k1, k2)
        if best is None:
            break
        _, k1, k2 = best
        if len(members[k1]) < len(members[k2]):
            k1, k2 = k2, k1
        members[k1].extend(members[k2])
        cphotos[k1].update(cphotos[k2])
        csum[k1] += csum[k2]
        del members[k2], cphotos[k2], csum[k2]

    # Stage 3: Conservative singleton assignment
    multi = [k for k, m in members.items() if len(m) >= 2]
    single = [k for k, m in members.items() if len(m) == 1]
    centroids = {k: csum[k] / np.linalg.norm(csum[k]) for k in multi}
    for sk in list(single):
        idx = members[sk][0]
        pidx = faces_data[idx]["photo_idx"]
        cands = sorted(
            [(float(np.dot(embs[idx], centroids[mk])), mk) for mk in multi if pidx not in cphotos[mk]],
            reverse=True,
        )
        if cands and cands[0][0] >= 0.50 and (len(cands) == 1 or cands[0][0] - cands[1][0] >= 0.05):
            mk = cands[0][1]
            med_p = float(np.median(sim[idx, members[mk]]))
            if med_p >= 0.38:
                members[mk].append(idx)
                cphotos[mk].add(pidx)
                csum[mk] += embs[idx]
                centroids[mk] = csum[mk] / np.linalg.norm(csum[mk])
                del members[sk], cphotos[sk], csum[sk]

    # Stage 4: Purity pruning for clusters >= 3
    next_id = max(members.keys()) + 1
    for k in list(members.keys()):
        while len(members[k]) >= 3:
            m = members[k]
            cent = np.mean([embs[i] for i in m], axis=0)
            cent /= np.linalg.norm(cent)
            scores = []
            for idx in m:
                sc = float(np.dot(embs[idx], cent))
                mp = float(np.median([sim[idx, j] for j in m if j != idx]))
                scores.append((sc, mp, idx))
            scores.sort()
            worst_sc, worst_mp, worst_idx = scores[0]
            if worst_sc < 0.54 or worst_mp < 0.36:
                members[k].remove(worst_idx)
                cphotos[k].discard(faces_data[worst_idx]["photo_idx"])
                members[next_id] = [worst_idx]
                cphotos[next_id] = {faces_data[worst_idx]["photo_idx"]}
                next_id += 1
            else:
                break

    raw_clusters = list(members.values())
    raw_clusters.sort(key=lambda c: (len(c), max(faces_data[i]["quality"] for i in c)), reverse=True)
    print(f"[3/5] 聚類完成：共 {len(raw_clusters)} 個人物資料夾 (多人組={sum(1 for c in raw_clusters if len(c)>=2)}，單張組={sum(1 for c in raw_clusters if len(c)==1)})")

    # Recreate output folders cleanly
    if OUT_DATASET_DIR.exists():
        shutil.rmtree(OUT_DATASET_DIR)
    if OUT_PREVIEW_DIR.exists():
        shutil.rmtree(OUT_PREVIEW_DIR)
    OUT_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    cluster_infos: list[dict] = []
    manifest_clusters: list[dict] = []

    print("[4/5] 寫出 112x112 訓練集資料夾與每群預覽拼接圖...")
    for ci, m in enumerate(raw_clusters, start=1):
        folder_name = f"person_{ci:03d}"
        folder_path = OUT_DATASET_DIR / folder_name
        folder_path.mkdir(parents=True, exist_ok=True)

        # Compute centroid & sort members by quality descending (best frontal face first)
        cent = np.mean([embs[i] for i in m], axis=0)
        cent /= np.linalg.norm(cent)
        sim_to_cent = {i: float(np.dot(embs[i], cent)) for i in m}
        m_sorted = sorted(m, key=lambda i: faces_data[i]["quality"], reverse=True)

        saved_files = []
        for rank, fi in enumerate(m_sorted, start=1):
            d = faces_data[fi]
            fname = f"{rank:03d}_{d['photo_tag']}_f{d['face_idx_in_photo']:02d}.jpg"
            d["saved_name"] = fname
            fe.imwrite_unicode(folder_path / fname, d["crop"], quality=95)
            saved_files.append(
                {
                    "filename": fname,
                    "source_photo": d["photo"],
                    "bbox": [round(v, 2) for v in d["bbox"]],
                    "det_score": round(d["score"], 4),
                    "min_face_px": round(d["size"], 2),
                    "raw_arc_norm": round(d["rn"], 2),
                    "sim_to_centroid": round(sim_to_cent[fi], 4),
                }
            )

        # Generate per-folder preview contact sheet
        preview_file = OUT_PREVIEW_DIR / f"{folder_name}_{len(m_sorted)}張.jpg"
        build_cluster_preview(folder_name, m_sorted, faces_data, sim_to_cent, preview_file)

        sims = [sim_to_cent[i] for i in m_sorted]
        pxs = [faces_data[i]["size"] for i in m_sorted]
        src_tags = sorted({faces_data[i]["photo_tag"] for i in m_sorted})
        cluster_infos.append(
            {
                "folder": folder_name,
                "count": len(m_sorted),
                "best_face_idx": m_sorted[0],
                "best_sample": faces_data[m_sorted[0]]["saved_name"],
                "min_px": min(pxs),
                "max_px": max(pxs),
                "mean_sim": float(np.mean(sims)),
                "min_sim": float(np.min(sims)),
                "source_tags": " ".join(src_tags),
            }
        )
        manifest_clusters.append(
            {
                "folder": folder_name,
                "count": len(m_sorted),
                "preview_image": str(preview_file),
                "mean_centroid_sim": round(float(np.mean(sims)), 4),
                "min_centroid_sim": round(float(np.min(sims)), 4),
                "faces": saved_files,
            }
        )

    build_master_index(cluster_infos, faces_data, OUT_PREVIEW_DIR / "00_全體人員總覽圖.jpg")
    build_rejected_preview(rejected_items, OUT_PREVIEW_DIR / "_已過濾雜訊與非人臉_預覽.jpg")

    # Write CSV summary & JSON manifest outside training folder
    csv_path = BASE_DIR / "分群清單與對照表.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["資料夾名稱", "圖片數量", "自訂人名(備註用)", "代表圖檔", "最小臉寬px", "最大臉寬px", "群內平均相似度", "群內最低相似度", "來源照片編號"])
        for c in cluster_infos:
            w.writerow(
                [
                    c["folder"],
                    c["count"],
                    "",
                    c["best_sample"],
                    round(c["min_px"], 1),
                    round(c["max_px"], 1),
                    round(c["mean_sim"], 4),
                    round(c["min_sim"], 4),
                    c["source_tags"],
                ]
            )

    manifest_path = BASE_DIR / "cluster_manifest.json"
    manifest = {
        "source_dir": str(SRC_DIR),
        "dataset_dir": str(OUT_DATASET_DIR),
        "preview_dir": str(OUT_PREVIEW_DIR),
        "source_image_count": len(imgs),
        "zero_face_photos": zero_face_photos,
        "kept_face_count": len(faces_data),
        "filtered_out_count": len(rejected_items),
        "cluster_count": len(cluster_infos),
        "multi_face_cluster_count": sum(1 for c in cluster_infos if c["count"] >= 2),
        "singleton_cluster_count": sum(1 for c in cluster_infos if c["count"] == 1),
        "clusters": manifest_clusters,
        "filtered_out_log": [
            {"photo": r["photo"], "score": round(r["score"], 4), "min_px": round(r["size"], 2), "reason": r["reason"]}
            for r in rejected_items
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5/5] 全部完成！訓練集位於：{OUT_DATASET_DIR}")
    print(f"      預覽圖位於：{OUT_PREVIEW_DIR}")
    print(f"      CSV 對照表：{csv_path}")


if __name__ == "__main__":
    main()

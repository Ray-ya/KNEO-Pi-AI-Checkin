import datetime
import glob
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

import db
from avatar_ui import CAM_RECT, ZOOM_EXIT_BTN, KioskRenderer, time_greeting
from npu_engine import EXPR_MAP, FaceGallery, VisionEngine, check_face_quality
from sound_fx import ensure_assets, play_sound
from web_app import WebDashboardServer

cv2.setNumThreads(2)


def find_uvc_camera() -> Optional[str]:
    """Locate real USB UVC camera, ignoring KNEO Pi internal vpl_voc nodes."""
    by_id = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
    for p in by_id:
        if Path(p).exists():
            return p
    try:
        out = subprocess.check_output(["v4l2-ctl", "--list-devices"], text=True, stderr=subprocess.STDOUT)
        blocks = out.strip().split("\n\n")
        for blk in blocks:
            if "vpl_voc" in blk:
                continue
            m = re.search(r"(/dev/video\d+)", blk)
            if m:
                return m.group(1)
    except Exception:
        pass
    return None


def open_camera(dev_path: str) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok = False
    for _ in range(5):
        ok, _ = cap.read()
    if not ok:
        cap.release()
        cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(3):
            ok, _ = cap.read()
        if not ok:
            cap.release()
            return None
    return cap


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-6 else 0.0


def _status_kind(status: str, is_registered: bool) -> str:
    if status == "準時":
        return "ontime"
    if status == "遲到":
        return "late"
    if status == "訪客打卡":
        return "guest"
    return "pending"


class KneoAttendanceApp:
    HOLD_SEC = 1.0

    def __init__(self, headless: bool = False) -> None:
        self.running = True
        self.headless = headless
        db.init_db()
        ensure_assets()

        self.engine = VisionEngine(det_w=320, det_h=240)
        self.gallery = FaceGallery(expected_dim=self.engine.embed_dim)
        self.renderer = KioskRenderer()

        # Camera producer state
        self._cam_cond = threading.Condition()
        self._cam_seq = 0
        self._latest_cam_frame: Optional[np.ndarray] = None

        # AI worker state
        self._ai_lock = threading.Lock()
        self._latest_face_row: Optional[np.ndarray] = None
        self._latest_tracked_faces: List[Dict[str, Any]] = []
        self._latest_cam_warning: str = ""
        self._latest_primary: Dict[str, Any] = {
            "sid": None,
            "name": "訪客",
            "code": "GUEST",
            "is_reg": False,
            "hold_progress": 0.0,
        }
        self._tracks: List[Dict[str, Any]] = []

        # Dual MJPEG stream buffers (Condition-notified, zero duplicate frames)
        self._kiosk_cond = threading.Condition()
        self._kiosk_seq = 0
        self._latest_kiosk_jpg: Optional[bytes] = None

        self._cam_stream_cond = threading.Condition()
        self._cam_stream_seq = 0
        self._latest_cam_jpg: Optional[bytes] = None

        # DB & Student memory cache
        self._db_lock = threading.Lock()
        self._db_cache_ts = 0.0
        self._db_bundle: Optional[Tuple[Dict[str, str], Dict[str, Any], List[Dict[str, Any]]]] = None
        self._students_by_id: Dict[int, Dict[str, Any]] = {}
        self._today_status_by_sid: Dict[int, str] = {}
        self._today_status_date: str = ""
        self._just_checked_in: Dict[str, Tuple[float, str]] = {}

        # Active tracking / engagement state
        self._fps = 0.0
        self._cam_fps = 0.0
        self._face_first_seen = 0.0
        self._last_landmarks: Optional[np.ndarray] = None
        self._motion_energy = 0.0
        self._last_checkin_by_key: Dict[str, float] = {}
        self._last_fer_submit_t = 0.0
        self._bubble_text = f"{time_greeting()}！請注視鏡頭約1秒，或點一下鏡頭立即放大簽到～"
        self._bubble_until = 0.0
        self._cam_zoomed = False
        self._manual_lock = threading.Lock()

        self._refresh_db_cache_locked(force=True)
        self.web = WebDashboardServer(self, host="0.0.0.0", port=8000)

    def _refresh_db_cache_locked(self, force: bool = False) -> Tuple[Dict[str, str], Dict[str, Any], List[Dict[str, Any]]]:
        now_t = time.time()
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        if force or self._db_bundle is None or (now_t - self._db_cache_ts) >= 2.5 or self._today_status_date != today:
            settings = db.get_settings()
            stats = db.get_today_stats(today)
            recent = db.get_records(limit=3)
            students = db.list_students()
            self._students_by_id = {int(s["id"]): s for s in students}
            if force or self._today_status_date != today:
                today_recs = db.get_records(date_str=today, limit=500)
                status_map: Dict[int, str] = {}
                for r in reversed(today_recs):
                    rsid = r.get("student_id")
                    if rsid is not None:
                        status_map[int(rsid)] = str(r.get("status", ""))
                self._today_status_by_sid = status_map
                self._today_status_date = today
            self._db_bundle = (settings, stats, recent)
            self._db_cache_ts = now_t
        return self._db_bundle

    def get_cached_db_bundle(self) -> Tuple[Dict[str, str], Dict[str, Any], List[Dict[str, Any]]]:
        with self._db_lock:
            return self._refresh_db_cache_locked(force=False)

    def invalidate_db_cache(self, refresh_today_map: bool = False) -> None:
        with self._db_lock:
            self._db_cache_ts = 0.0
            if refresh_today_map:
                self._today_status_date = ""
            self._refresh_db_cache_locked(force=True)

    def _get_student_cached(self, sid: Optional[int]) -> Optional[Dict[str, Any]]:
        if sid is None:
            return None
        with self._db_lock:
            stu = self._students_by_id.get(int(sid))
        if stu is not None:
            return stu
        return db.get_student(int(sid))

    def _telemetry(self) -> str:
        if self.engine.npu_active:
            mdl = "ArcFace+200E" if (self.engine.use_arcface and self.engine.adapter_active) else ("ArcFace" if self.engine.use_arcface else "SFace")
            return (
                f"KL730 NPU {mdl}: {self.engine.last_rec_ms:.1f}ms  |  "
                f"YuNet: {self.engine.last_det_ms:.1f}ms  |  "
                f"FER: {self.engine.last_fer_ms:.1f}ms"
            )
        return (
            f"CPU SFace: {self.engine.last_rec_ms:.1f}ms  |  "
            f"YuNet: {self.engine.last_det_ms:.1f}ms  |  "
            f"FER: {self.engine.last_fer_ms:.1f}ms"
        )

    def _perform_checkin(
        self,
        frame_bgr: np.ndarray,
        face_row: np.ndarray,
        sid: Optional[int],
        student_code: str,
        student_name: str,
        is_registered: bool,
        mood_key: str,
        mood_zh: str,
        mood_conf: float,
    ) -> Dict[str, Any]:
        settings, _, _ = self.get_cached_db_bundle()
        now_dt = datetime.datetime.now()
        status = db.compute_attendance_status(now_dt, settings.get("cutoff_time", "09:10"), is_registered)
        raw_name, card_name = self.renderer.save_checkin_photos(
            frame_bgr=frame_bgr,
            photos_dir=db.PHOTOS_DIR,
            student_code=student_code,
            student_name=student_name,
            checkin_time_str=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            status=status,
            mood_zh=mood_zh,
            mood_conf=mood_conf,
        )
        rec_id = db.insert_record(
            student_id=sid,
            student_code=student_code,
            student_name=student_name,
            checkin_dt=now_dt,
            status=status,
            mood_key=mood_key,
            mood_zh=mood_zh,
            mood_conf=mood_conf,
            raw_photo=raw_name,
            card_photo=card_name,
        )

        dedup_key = f"S{sid}" if is_registered and sid is not None else "GUEST"
        with self._db_lock:
            if is_registered and sid is not None:
                self._today_status_by_sid[int(sid)] = status
            self._just_checked_in[dedup_key] = (time.time() + 10.0, status)
        self.invalidate_db_cache(refresh_today_map=False)

        # Immediately update live overlay badges on tracked faces
        with self._ai_lock:
            for tf in self._latest_tracked_faces:
                t_sid = tf.get("sid")
                if (is_registered and sid is not None and t_sid == sid) or (not is_registered and not tf.get("is_reg")):
                    tf["name"] = student_name
                    tf["code"] = student_code
                    tf["status_text"] = status
                    tf["status_kind"] = _status_kind(status, is_registered)
                    tf["just_checked_in"] = True
                    tf["mood_key"] = mood_key
                    tf["mood_zh"] = mood_zh
                    tf["mood_conf"] = mood_conf

        self.renderer.trigger_flash(0.35)
        play_sound("checkin")
        msg = f"{student_name} 完成{status}！心情：{mood_zh}"
        self._bubble_text = f"打卡成功！歡迎 {student_name}（{status}），{EXPR_MAP.get(mood_key, EXPR_MAP['neutral'])['bubble']}"
        self._bubble_until = time.time() + 4.0
        return {
            "id": rec_id,
            "student_id": sid,
            "student_code": student_code,
            "student_name": student_name,
            "status": status,
            "mood_key": mood_key,
            "mood_zh": mood_zh,
            "mood_conf": round(float(mood_conf), 4),
            "checkin_time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "message": msg,
        }

    def _enroll_crop_variants(self, sid: int, crop: np.ndarray) -> Tuple[int, str]:
        """Enroll original + conservative alignment-safe variants + centroid for robust matching."""
        emb0 = self.engine.extract_embedding(crop)
        count, thumb_path = self.gallery.add_sample(sid, emb0, crop, suffix="orig")
        h, w = crop.shape[:2]
        variants = [
            ("rotp25", cv2.warpAffine(crop, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 2.5, 1.0), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)),
            ("rotn25", cv2.warpAffine(crop, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -2.5, 1.0), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)),
            ("brp10", np.clip(crop.astype(np.float32) * 1.10 + 4.0, 0, 255).astype(np.uint8)),
            ("brn10", np.clip(crop.astype(np.float32) * 0.90 - 4.0, 0, 255).astype(np.uint8)),
        ]
        all_v = [emb0]
        for tag, vimg in variants:
            ev = self.engine.extract_embedding(vimg)
            all_v.append(ev)
            count, _ = self.gallery.add_sample(sid, ev, vimg, suffix=tag)
        cent = np.mean(all_v, axis=0)
        cn = float(np.linalg.norm(cent))
        if cn > 1e-8:
            count, _ = self.gallery.add_sample(sid, (cent / cn).astype(np.float32), crop, suffix="centroid")
        return count, thumb_path

    def enroll_current_face(self, name: Optional[str] = None, student_code: Optional[str] = None) -> Dict[str, Any]:
        with self._cam_cond:
            frame = None if self._latest_cam_frame is None else self._latest_cam_frame.copy()
        with self._ai_lock:
            face = None if self._latest_face_row is None else self._latest_face_row.copy()
        if frame is not None and face is None:
            face = self.engine.detect_largest_face(frame)
        if frame is None or face is None:
            return {"ok": False, "error": "目前鏡頭中沒有偵測到清晰人臉"}
        crop = self.engine.align_for_recognition(frame, face)
        stu = db.create_student(name=name or None, student_code=student_code or None)
        count, thumb_path = self._enroll_crop_variants(stu["id"], crop)
        db.update_student_samples(stu["id"], count, thumb_path)
        stu["sample_count"] = count
        self.invalidate_db_cache()
        play_sound("register")
        self._bubble_text = f"歡迎加入！已成功建立 {stu['name']}（{stu['student_code']}）的人臉檔案～"
        self._bubble_until = time.time() + 4.0
        return {"ok": True, "student": stu}

    def enroll_from_base64(
        self, image_b64: str, name: Optional[str] = None, student_code: Optional[str] = None
    ) -> Dict[str, Any]:
        import base64

        try:
            raw = base64.b64decode(image_b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:
            return {"ok": False, "error": f"圖片解碼失敗：{exc}"}
        if frame is None:
            return {"ok": False, "error": "無法讀取上傳圖片"}
        faces = self.engine.detect_faces_adaptive(frame, max_side=640, score_thresh=0.48)
        if not faces:
            return {"ok": False, "error": "上傳圖片中沒有偵測到清晰人臉"}
        face = faces[0]
        crop = self.engine.align_for_recognition(frame, face)
        stu = db.create_student(name=name or None, student_code=student_code or None)
        count, thumb_path = self._enroll_crop_variants(stu["id"], crop)
        db.update_student_samples(stu["id"], count, thumb_path)
        stu["sample_count"] = count
        self.invalidate_db_cache()
        play_sound("register")
        return {"ok": True, "student": stu}

    def recognize_from_base64(self, image_b64: str) -> Dict[str, Any]:
        """Static image recognition test endpoint (supports single or multi-face photos)."""
        import base64

        t0 = time.perf_counter()
        try:
            raw = base64.b64decode(image_b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:
            return {"ok": False, "error": f"圖片解碼失敗：{exc}"}
        if frame is None:
            return {"ok": False, "error": "無法讀取上傳圖片"}

        settings, _, _ = self.get_cached_db_bundle()
        thresh = float(settings.get("match_threshold", "0.46"))
        faces = self.engine.detect_faces_adaptive(frame, max_side=1120, score_thresh=0.38)
        if not faces:
            return {"ok": False, "error": "圖片中未偵測到人臉（請確認人臉清晰且未過度裁切）"}

        stu_map = {s["id"]: s for s in db.list_students()}
        h, w = frame.shape[:2]
        scale = min(1.0, 960.0 / float(max(h, w)))
        vis_bgr = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame.copy()
        pil_vis = Image.fromarray(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_vis)

        results: List[Dict[str, Any]] = []
        for idx, f in enumerate(faces[:32]):
            crop = self.engine.align_for_recognition(frame, f)
            emb = self.engine.extract_embedding(crop)
            sid, score = self.gallery.match(emb, threshold=thresh)
            stu = stu_map.get(sid) if sid else None
            is_reg = stu is not None
            cname = stu["name"] if stu else "訪客"
            ccode = stu["student_code"] if stu else "GUEST"
            results.append({
                "index": idx + 1,
                "student_id": sid,
                "student_code": ccode,
                "name": cname,
                "score": round(float(score), 4),
                "is_registered": is_reg,
                "det_score": round(float(f[14]), 3),
                "box": [round(float(f[0]), 1), round(float(f[1]), 1), round(float(f[2]), 1), round(float(f[3]), 1)],
            })
            bx1 = int(round(f[0] * scale))
            by1 = int(round(f[1] * scale))
            bx2 = int(round((f[0] + f[2]) * scale))
            by2 = int(round((f[1] + f[3]) * scale))
            col = (52, 211, 153) if is_reg else (251, 191, 36)
            draw.rectangle([bx1, by1, bx2, by2], outline=col, width=3)
            lbl = f"{cname} ({score:.2f})" if is_reg else f"訪客 ({score:.2f})"
            ty = max(4, by1 - 24)
            tw = int(draw.textlength(lbl, font=self.renderer.f_small)) + 10
            draw.rectangle([bx1, ty, bx1 + tw, ty + 22], fill=(15, 23, 42))
            draw.text((bx1 + 5, ty + 2), lbl, font=self.renderer.f_small, fill=col)

        out_bgr = cv2.cvtColor(np.asarray(pil_vis), cv2.COLOR_RGB2BGR)
        ok_jpg, enc = cv2.imencode(".jpg", out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        ann_b64 = base64.b64encode(enc.tobytes()).decode("ascii") if ok_jpg else ""
        return {
            "ok": True,
            "threshold": thresh,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "faces": results,
            "annotated_b64": ann_b64,
        }

    def trigger_manual_checkin(self) -> Dict[str, Any]:
        with self._manual_lock:
            with self._cam_cond:
                frame = None if self._latest_cam_frame is None else self._latest_cam_frame.copy()
            with self._ai_lock:
                face = None if self._latest_face_row is None else self._latest_face_row.copy()
            if frame is None:
                return {"ok": False, "error": "尚未取得攝影機畫面"}
            if face is None:
                face = self.engine.detect_largest_face(frame)

            settings, _, _ = self.get_cached_db_bundle()
            thresh = float(settings.get("match_threshold", "0.46"))
            if face is not None:
                crop = self.engine.align_for_recognition(frame, face)
                emb = self.engine.extract_embedding(crop)
                sid, _ = self.gallery.match(emb, threshold=thresh)
                stu = self._get_student_cached(sid) if sid else None
                mood_key, mood_zh, mood_conf = self.engine.get_mood()
            else:
                sid, stu = None, None
                mood_key, mood_zh, mood_conf = "neutral", EXPR_MAP["neutral"]["zh"], 0.65
                face = np.zeros(15, dtype=np.float32)

            is_reg = stu is not None
            code = stu["student_code"] if stu else "GUEST"
            name = stu["name"] if stu else "訪客"
            rec = self._perform_checkin(frame, face, sid, code, name, is_reg, mood_key, mood_zh, mood_conf)
            return {"ok": True, "message": rec["message"], "record": rec}

    def delete_student(self, student_id: int) -> bool:
        self.gallery.remove_student(student_id)
        ok = db.delete_student(student_id)
        with self._db_lock:
            self._today_status_by_sid.pop(int(student_id), None)
        self.invalidate_db_cache(refresh_today_map=True)
        return ok

    def wait_next_kiosk_jpeg(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, Optional[bytes]]:
        with self._kiosk_cond:
            if self._kiosk_seq == last_seq and self.running:
                self._kiosk_cond.wait(timeout=timeout)
            return self._kiosk_seq, self._latest_kiosk_jpg

    def wait_next_cam_jpeg(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, Optional[bytes]]:
        with self._cam_stream_cond:
            if self._cam_stream_seq == last_seq and self.running:
                self._cam_stream_cond.wait(timeout=timeout)
            return self._cam_stream_seq, self._latest_cam_jpg

    def get_web_state(self) -> Dict[str, Any]:
        settings, stats, _ = self.get_cached_db_bundle()
        return {
            "board_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "telemetry": self._telemetry(),
            "fps": self._fps,
            "cam_fps": self._cam_fps,
            "settings": settings,
            "stats": stats,
            "students": db.list_students(),
            "records": db.get_records(limit=36),
        }

    def _cam_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        last_cam_probe = 0.0
        t_cfps = time.perf_counter()
        cfps_cnt = 0
        try:
            while self.running:
                now_t = time.time()
                if cap is None:
                    if now_t - last_cam_probe >= 1.5:
                        last_cam_probe = now_t
                        dev = find_uvc_camera()
                        if dev:
                            cap = open_camera(dev)
                            if cap is not None:
                                print(f"[CAM] Opened {dev}", flush=True)
                    if cap is None:
                        self._cam_fps = 0.0
                        with self._cam_cond:
                            self._latest_cam_frame = None
                            self._cam_seq += 1
                            self._cam_cond.notify_all()
                        time.sleep(0.25)
                        continue

                ok, f = cap.read()
                if ok and f is not None:
                    with self._cam_cond:
                        self._latest_cam_frame = f
                        self._cam_seq += 1
                        self._cam_cond.notify_all()
                    cfps_cnt += 1
                    now_p = time.perf_counter()
                    if now_p - t_cfps >= 1.0:
                        self._cam_fps = cfps_cnt / (now_p - t_cfps)
                        cfps_cnt = 0
                        t_cfps = now_p
                else:
                    cap.release()
                    cap = None
                    self._cam_fps = 0.0
                    with self._cam_cond:
                        self._latest_cam_frame = None
                        self._cam_seq += 1
                        self._cam_cond.notify_all()
                    time.sleep(0.2)
        finally:
            if cap is not None:
                cap.release()

    def _ai_loop(self) -> None:
        last_seq = -1
        last_ai_t = 0.0
        had_faces = False
        while self.running:
            min_dt = 0.10 if had_faces else 0.14
            dt_since = time.perf_counter() - last_ai_t
            if dt_since < min_dt:
                time.sleep(min_dt - dt_since)
            with self._cam_cond:
                if self._cam_seq == last_seq and self.running:
                    self._cam_cond.wait(timeout=0.5)
                if not self.running:
                    break
                seq = self._cam_seq
                frame = None if self._latest_cam_frame is None else self._latest_cam_frame.copy()
            last_seq = seq
            last_ai_t = time.perf_counter()

            now_t = time.time()
            if frame is None:
                with self._ai_lock:
                    self._latest_face_row = None
                    self._latest_tracked_faces = []
                    self._latest_cam_warning = ""
                    self._latest_primary = {
                        "sid": None,
                        "name": "訪客",
                        "code": "GUEST",
                        "is_reg": False,
                        "hold_progress": 0.0,
                    }
                    self._tracks = []
                self._face_first_seen = 0.0
                self._last_landmarks = None
                self.engine.reset_mood()
                continue

            cam_warning = ""
            mean_luma = float(frame.mean())
            if mean_luma < 12.0:
                cam_warning = "畫面過暗（均值 {:.1f}）：請確認鏡頭蓋已開啟或面向亮處".format(mean_luma)

            cand_faces = self.engine.detect_top_faces_live(frame, max_faces=4, score_thresh=0.52)
            had_faces = bool(cand_faces)
            settings, _, _ = self.get_cached_db_bundle()
            thresh = float(settings.get("match_threshold", "0.46"))

            face_row: Optional[np.ndarray] = None
            match_name, match_code, is_reg = "訪客", "GUEST", False
            sid: Optional[int] = None
            hold_progress = 0.0
            tracked_list: List[Dict[str, Any]] = []

            if cand_faces:
                used_prev = set()
                new_tracks: List[Dict[str, Any]] = []
                best_reg: Optional[Tuple[float, int, np.ndarray, Dict[str, Any]]] = None
                best_fallback: Optional[Tuple[np.ndarray, Dict[str, Any]]] = None

                for cf in cand_faces:
                    best_idx = -1
                    best_iou = 0.35
                    for ti, tr in enumerate(self._tracks):
                        if ti in used_prev:
                            continue
                        iou = _box_iou(cf, tr["face_row"])
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = ti

                    if best_idx >= 0:
                        used_prev.add(best_idx)
                        tr = self._tracks[best_idx]
                        smooth_row = (0.68 * cf + 0.32 * tr["face_row"]).astype(np.float32)
                        tr["face_row"] = smooth_row
                        tr["last_seen_t"] = now_t
                    else:
                        tr = {
                            "face_row": cf.astype(np.float32),
                            "sid": None,
                            "score": 0.0,
                            "is_reg": False,
                            "name": "訪客",
                            "code": "GUEST",
                            "last_rec_t": 0.0,
                            "last_seen_t": now_t,
                        }

                    need_rec = (
                        tr["last_rec_t"] == 0.0
                        or (tr["is_reg"] and (now_t - tr["last_rec_t"]) >= 0.85)
                        or ((not tr["is_reg"]) and (now_t - tr["last_rec_t"]) >= 0.40)
                    )
                    if need_rec:
                        crop_rec = self.engine.align_for_recognition(frame, tr["face_row"])
                        emb = self.engine.extract_embedding(crop_rec, flip_ensemble=True)
                        csid, cscore = self.gallery.match(emb, threshold=thresh)
                        tr["last_rec_t"] = now_t
                        tr["score"] = float(cscore)
                        if csid is not None:
                            stu = self._get_student_cached(csid)
                            if stu is not None:
                                tr["sid"] = int(csid)
                                tr["is_reg"] = True
                                tr["name"] = stu["name"]
                                tr["code"] = stu["student_code"]
                            else:
                                tr["sid"] = None
                                tr["is_reg"] = False
                                tr["name"] = "訪客"
                                tr["code"] = "GUEST"
                        else:
                            tr["sid"] = None
                            tr["is_reg"] = False
                            tr["name"] = "訪客"
                            tr["code"] = "GUEST"

                    new_tracks.append(tr)
                    q_ok_cf, _ = check_face_quality(frame, tr["face_row"])
                    if best_fallback is None and q_ok_cf:
                        best_fallback = (tr["face_row"], tr)
                    if tr["is_reg"] and tr["sid"] is not None:
                        if best_reg is None or tr["score"] > best_reg[0]:
                            best_reg = (tr["score"], int(tr["sid"]), tr["face_row"], tr)

                self._tracks = new_tracks

                if best_reg is not None:
                    _, sid, face_row, primary_tr = best_reg
                    is_reg = True
                    match_name = primary_tr["name"]
                    match_code = primary_tr["code"]
                else:
                    sid = None
                    if best_fallback is not None:
                        face_row, primary_tr = best_fallback
                    else:
                        face_row, primary_tr = cand_faces[0], new_tracks[0]

                q_ok, q_msg = check_face_quality(frame, face_row)
                if (now_t - self._last_fer_submit_t) >= 0.45:
                    self._last_fer_submit_t = now_t
                    crop_fer = self.engine.align_crop(frame, face_row)
                    self.engine.submit_mood_crop(crop_fer)

                mood_key, mood_zh, mood_conf = self.engine.get_mood()

                if not q_ok and not is_reg:
                    if not cam_warning:
                        cam_warning = q_msg
                    self._face_first_seen = 0.0
                    self._last_landmarks = None
                    if now_t > self._bubble_until:
                        self._bubble_text = f"{q_msg}～"
                else:
                    if self._face_first_seen == 0.0:
                        self._face_first_seen = now_t
                        self._motion_energy = 0.0
                    lm = face_row[4:14]
                    if self._last_landmarks is not None:
                        self._motion_energy += float(np.mean(np.abs(lm - self._last_landmarks)))
                    self._last_landmarks = lm.copy()

                    elapsed = now_t - self._face_first_seen
                    hold_progress = max(0.0, min(1.0, elapsed / self.HOLD_SEC))

                    cooldown = float(settings.get("cooldown_sec", "20"))
                    strict = settings.get("strict_liveness", "0") == "1"
                    dedup_key = f"S{sid}" if is_reg and sid is not None else "GUEST"
                    last_ok = self._last_checkin_by_key.get(dedup_key, 0.0)
                    liveness_ok = (not strict) or (self._motion_energy >= 3.5 or mood_key == "happy")

                    if hold_progress >= 1.0 and (now_t - last_ok) >= cooldown and liveness_ok:
                        self._last_checkin_by_key[dedup_key] = now_t
                        self._perform_checkin(
                            frame, face_row, sid, match_code, match_name, is_reg, mood_key, mood_zh, mood_conf
                        )
                        self._face_first_seen = now_t + 1.8
                    elif (now_t - last_ok) < cooldown and now_t > self._bubble_until:
                        rem = int(cooldown - (now_t - last_ok))
                        self._bubble_text = f"{match_name} 已經完成打卡囉！（冷卻 {rem} 秒）"
                    elif now_t > self._bubble_until:
                        self._bubble_text = EXPR_MAP.get(mood_key, EXPR_MAP["neutral"])["bubble"]

                # Snapshot status + mood badges for every tracked person
                with self._db_lock:
                    status_map = dict(self._today_status_by_sid)
                    expired_keys = [k for k, (exp, _) in self._just_checked_in.items() if now_t >= exp]
                    for ek in expired_keys:
                        self._just_checked_in.pop(ek, None)
                    just_map = dict(self._just_checked_in)

                for tr in new_tracks:
                    tsid = tr["sid"]
                    treg = bool(tr["is_reg"] and tsid is not None)
                    dkey = f"S{tsid}" if treg else "GUEST"
                    just_info = just_map.get(dkey)
                    if just_info is not None:
                        st_txt = just_info[1]
                        st_kind = _status_kind(st_txt, treg)
                        just_ok = True
                    elif treg and tsid in status_map:
                        st_txt = status_map[tsid]
                        st_kind = _status_kind(st_txt, True)
                        just_ok = False
                    else:
                        st_txt = "待簽到" if treg else "訪客(未簽)"
                        st_kind = "pending"
                        just_ok = False

                    is_primary_tr = (tr is primary_tr)
                    tracked_list.append({
                        "face_row": tr["face_row"].copy(),
                        "sid": tsid,
                        "is_reg": treg,
                        "name": tr["name"],
                        "code": tr["code"],
                        "status_text": st_txt,
                        "status_kind": st_kind,
                        "just_checked_in": just_ok,
                        "mood_key": mood_key if is_primary_tr else "neutral",
                        "mood_zh": mood_zh if is_primary_tr else EXPR_MAP["neutral"]["zh"],
                        "mood_conf": mood_conf if is_primary_tr else 0.70,
                        "hold_progress": hold_progress if is_primary_tr else 0.0,
                    })
            else:
                self._tracks = []
                self._face_first_seen = 0.0
                self._last_landmarks = None
                self.engine.reset_mood()
                if now_t > self._bubble_until:
                    self._bubble_text = f"{time_greeting()}！請注視鏡頭約1秒，或點一下鏡頭立即放大簽到～"

            with self._ai_lock:
                self._latest_face_row = None if face_row is None else face_row.copy()
                self._latest_tracked_faces = tracked_list
                self._latest_cam_warning = cam_warning
                self._latest_primary = {
                    "sid": sid,
                    "name": match_name,
                    "code": match_code,
                    "is_reg": is_reg,
                    "hold_progress": hold_progress,
                }

    def _on_kiosk_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if not self._cam_zoomed:
                if CAM_RECT[0] <= x <= CAM_RECT[2] and CAM_RECT[1] <= y <= CAM_RECT[3]:
                    self._cam_zoomed = True
                    threading.Thread(target=self.trigger_manual_checkin, daemon=True).start()
            else:
                if ZOOM_EXIT_BTN[0] <= x <= ZOOM_EXIT_BTN[2] and ZOOM_EXIT_BTN[1] <= y <= ZOOM_EXIT_BTN[3]:
                    self._cam_zoomed = False
                else:
                    threading.Thread(target=self.trigger_manual_checkin, daemon=True).start()
        elif event == cv2.EVENT_RBUTTONDOWN and self._cam_zoomed:
            self._cam_zoomed = False

    def run(self) -> None:
        self.web.start()
        if not self.headless and not os.environ.get("DISPLAY"):
            os.environ["DISPLAY"] = ":0"
        use_gui = (not self.headless) and bool(os.environ.get("DISPLAY"))
        if use_gui:
            try:
                cv2.namedWindow("KNEO_CHECKIN", cv2.WINDOW_NORMAL)
                cv2.setWindowProperty("KNEO_CHECKIN", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                cv2.setMouseCallback("KNEO_CHECKIN", self._on_kiosk_mouse)
            except Exception as exc:
                print(f"[GUI] Fallback to headless mode: {exc}", flush=True)
                use_gui = False

        cam_thread = threading.Thread(target=self._cam_loop, daemon=True)
        ai_thread = threading.Thread(target=self._ai_loop, daemon=True)
        cam_thread.start()
        ai_thread.start()

        print(
            f"[KNEO_CHECKIN] Started | NPU={self.engine.npu_active} ArcFace={self.engine.use_arcface} ({self.engine.npu_error or 'OK'}) | "
            f"GUI={use_gui} | Web=http://0.0.0.0:8000",
            flush=True,
        )

        last_cam_seq = -1
        last_render_t = 0.0
        t_fps = time.perf_counter()
        fps_cnt = 0

        try:
            while self.running:
                with self._cam_cond:
                    if self._cam_seq == last_cam_seq and self.running:
                        self._cam_cond.wait(timeout=0.06)
                    if not self.running:
                        break
                    cur_seq = self._cam_seq
                    frame = self._latest_cam_frame

                # Cap render rate around ~20 FPS to leave CPU headroom
                now_perf = time.perf_counter()
                dt_render = now_perf - last_render_t
                if cur_seq == last_cam_seq and dt_render < 0.08:
                    continue
                if dt_render < 0.045:
                    time.sleep(0.045 - dt_render)
                    with self._cam_cond:
                        cur_seq = self._cam_seq
                        frame = self._latest_cam_frame

                last_cam_seq = cur_seq
                last_render_t = time.perf_counter()

                with self._ai_lock:
                    face_row = self._latest_face_row
                    tracked_faces = [dict(tf) for tf in self._latest_tracked_faces]
                    cam_warning = self._latest_cam_warning
                    primary = dict(self._latest_primary)

                mood_key, mood_zh, mood_conf = self.engine.get_mood()
                settings, stats, recent = self.get_cached_db_bundle()

                need_kiosk_web = self.web.kiosk_clients > 0
                need_cam_web = self.web.cam_clients > 0
                kiosk_bgr: Optional[np.ndarray] = None

                if (use_gui and not self._cam_zoomed) or need_kiosk_web:
                    kiosk_bgr = self.renderer.render_frame(
                        cam_frame=frame,
                        face_row=face_row,
                        match_name=primary["name"],
                        match_code=primary["code"],
                        is_registered=primary["is_reg"],
                        mood_key=mood_key,
                        mood_zh=mood_zh,
                        mood_conf=mood_conf,
                        hold_progress=primary["hold_progress"],
                        bubble_text=self._bubble_text,
                        settings=settings,
                        stats=stats,
                        recent_records=recent,
                        photos_dir=db.PHOTOS_DIR,
                        telemetry_text=self._telemetry(),
                        cam_warning=cam_warning,
                        fps=self._fps,
                        tracked_faces=tracked_faces,
                    )

                if need_kiosk_web and kiosk_bgr is not None:
                    web_kiosk = cv2.resize(kiosk_bgr, (960, 540), interpolation=cv2.INTER_LINEAR)
                    ok_jpg, enc = cv2.imencode(".jpg", web_kiosk, [cv2.IMWRITE_JPEG_QUALITY, 78])
                    if ok_jpg:
                        with self._kiosk_cond:
                            self._latest_kiosk_jpg = enc.tobytes()
                            self._kiosk_seq += 1
                            self._kiosk_cond.notify_all()

                if need_cam_web:
                    cam_view = self.renderer.render_camera_stream(
                        cam_frame=frame,
                        tracked_faces=tracked_faces,
                        cam_warning=cam_warning,
                        fps=self._fps,
                        size=(640, 480),
                        kiosk_zoom=False,
                    )
                    ok_cam, enc_cam = cv2.imencode(".jpg", cam_view, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok_cam:
                        with self._cam_stream_cond:
                            self._latest_cam_jpg = enc_cam.tobytes()
                            self._cam_stream_seq += 1
                            self._cam_stream_cond.notify_all()

                if use_gui:
                    if self._cam_zoomed:
                        gui_frame = self.renderer.render_camera_stream(
                            cam_frame=frame,
                            tracked_faces=tracked_faces,
                            cam_warning=cam_warning,
                            fps=self._fps,
                            size=(1280, 720),
                            kiosk_zoom=True,
                        )
                    else:
                        gui_frame = kiosk_bgr
                    if gui_frame is not None:
                        cv2.imshow("KNEO_CHECKIN", gui_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        if self._cam_zoomed:
                            self._cam_zoomed = False
                        else:
                            break
                    elif key in (ord("q"), ord("Q")):
                        break
                    elif key in (ord("z"), ord("Z")):
                        self._cam_zoomed = not self._cam_zoomed
                    elif key in (ord("r"), ord("R")):
                        threading.Thread(target=self.enroll_current_face, daemon=True).start()
                    elif key == ord(" "):
                        threading.Thread(target=self.trigger_manual_checkin, daemon=True).start()

                fps_cnt += 1
                now_p = time.perf_counter()
                if now_p - t_fps >= 1.0:
                    self._fps = fps_cnt / (now_p - t_fps)
                    fps_cnt = 0
                    t_fps = now_p
        finally:
            self.running = False
            with self._cam_cond:
                self._cam_cond.notify_all()
            with self._kiosk_cond:
                self._kiosk_cond.notify_all()
            with self._cam_stream_cond:
                self._cam_stream_cond.notify_all()
            if use_gui:
                cv2.destroyAllWindows()
            self.web.stop()
            self.engine.close()


def main() -> None:
    headless = "--headless" in sys.argv
    app = KneoAttendanceApp(headless=headless)

    def _sig(_s: int, _f: Any) -> None:
        app.running = False

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    app.run()


if __name__ == "__main__":
    main()

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
FW_PATH = BASE_DIR / "firmware" / "kp_firmware.tar"
ARCFACE_NEF = MODELS_DIR / "arcface_r50_730.nef"
ARCFACE_ADAPTER_NPZ = MODELS_DIR / "arc_adapter_200ep.npz"
SFACE_NEF = MODELS_DIR / "sface_730.nef"
SFACE_ONNX = MODELS_DIR / "sface_fp32.onnx"
YUNET_ONNX = MODELS_DIR / "yunet.onnx"
FER_ONNX = MODELS_DIR / "fer_int8.onnx"
FACES_DIR = BASE_DIR / "data" / "faces"

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

EXPR_KEYS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]

EXPR_MAP: Dict[str, Dict[str, Any]] = {
    "happy": {
        "zh": "開心微笑",
        "color": (90, 220, 140),     # BGR green-mint
        "bubble": "心情看起來超好！保持微笑一起開啟充實的一天吧～",
        "avatar_mood": "happy",
    },
    "neutral": {
        "zh": "平靜專注",
        "color": (235, 195, 75),     # BGR sky-cyan
        "bubble": "精神穩定又專注！今日課程也請多多指教～",
        "avatar_mood": "neutral",
    },
    "surprised": {
        "zh": "驚喜充滿活力",
        "color": (70, 215, 250),     # BGR amber-gold
        "bubble": "哇，眼睛亮晶晶的！是不是遇到什麼驚喜的好事？",
        "avatar_mood": "surprised",
    },
    "sad": {
        "zh": "有點低落",
        "color": (220, 145, 110),    # BGR soft blue
        "bubble": "看起來有點累或心情低落喔，深呼吸一下，小助手幫你加油！",
        "avatar_mood": "sad",
    },
    "angry": {
        "zh": "緊繃嚴肅",
        "color": (95, 115, 245),     # BGR coral-red
        "bubble": "眉頭有點緊繃喔～放鬆肩膀，順順利利完成今天課堂！",
        "avatar_mood": "calm_care",
    },
    "fearful": {
        "zh": "緊張忐忑",
        "color": (210, 130, 215),    # BGR soft purple
        "bubble": "別緊張！你已經順利到場了，慢慢調整呼吸就好～",
        "avatar_mood": "calm_care",
    },
    "disgust": {
        "zh": "疲憊無奈",
        "color": (130, 165, 235),    # BGR warm orange
        "bubble": "趕課辛苦了！找時間喝口水休息一下再出發～",
        "avatar_mood": "sad",
    },
}


def align_arcface_112(frame_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    """Align a detected YuNet face_row (15 floats) to InsightFace/ArcFace 112x112 coordinates."""
    src = np.array(
        [
            [face_row[4], face_row[5]],
            [face_row[6], face_row[7]],
            [face_row[8], face_row[9]],
            [face_row[10], face_row[11]],
            [face_row[12], face_row[13]],
        ],
        dtype=np.float32,
    )
    M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST_112, method=cv2.LMEDS)
    if M is None:
        x1 = max(0, int(round(face_row[0])))
        y1 = max(0, int(round(face_row[1])))
        x2 = min(frame_bgr.shape[1], int(round(face_row[0] + face_row[2])))
        y2 = min(frame_bgr.shape[0], int(round(face_row[1] + face_row[3])))
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return np.zeros((112, 112, 3), dtype=np.uint8)
        return cv2.resize(roi, (112, 112), interpolation=cv2.INTER_CUBIC)
    return cv2.warpAffine(
        frame_bgr,
        M,
        (112, 112),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def check_face_quality(frame_bgr: np.ndarray, face_row: np.ndarray) -> Tuple[bool, str]:
    """Ensure face is sufficiently inside frame (both eyes visible) before auto check-in."""
    h, w = frame_bgr.shape[:2]
    bw, bh = float(face_row[2]), float(face_row[3])
    if bw < 38.0 or bh < 38.0:
        return False, "人臉太遠或過小，請靠近鏡頭一點"
    re_x, re_y = float(face_row[4]), float(face_row[5])
    le_x, le_y = float(face_row[6]), float(face_row[7])
    margin_x = 4.0
    margin_y = 4.0
    if (
        re_y < margin_y
        or le_y < margin_y
        or re_y > h - margin_y
        or le_y > h - margin_y
        or re_x < margin_x
        or le_x < margin_x
        or re_x > w - margin_x
        or le_x > w - margin_x
    ):
        return False, "雙眼未完整入鏡，請稍微退後或調整鏡頭仰角"
    if float(face_row[1]) < -28.0:
        return False, "額頭與眼部裁切過多，請調整位置讓正臉完整入鏡"
    return True, ""


class KL730SingleRunner:
    """Thread-safe KL730 GenericDataInference runner for a single compiled .nef model."""

    def __init__(self, fw_path: Path, nef_path: Path) -> None:
        import kp

        self._kp = kp
        self._lock = threading.Lock()
        devs = kp.core.scan_devices()
        if devs.device_descriptor_number == 0:
            raise RuntimeError("No KL730 NPU device found (is nnm-usb-loopback running as root?)")
        port_id = devs.device_descriptor_list[0].usb_port_id
        self.dg = kp.core.connect_devices([port_id])
        kp.core.set_timeout(self.dg, 8000)
        kp.core.load_firmware_from_file(self.dg, scpu_fw_path=str(fw_path), ncpu_fw_path="")
        desc = kp.core.load_model_from_file(self.dg, str(nef_path))
        self.model = desc.models[0]
        node = self.model.input_nodes[0]
        info = node.tensor_shape_info.v2
        self.shape = list(info.shape)
        fp = node.quantization_parameters.v1.quantized_fixed_point_descriptor_list
        self.factor = np.float32((2.0 ** fp[0].radix) * fp[0].scale.value)
        self.src_idx = self._calc_offsets(info.stride_onnx)
        self.dst_idx = self._calc_offsets(info.stride_npu)
        self.buf_size = max(n * s for n, s in zip(self.shape, info.stride_npu))

    def _calc_offsets(self, strides: List[int]) -> np.ndarray:
        off = np.zeros(self.shape, dtype=np.int64)
        for d, (n, s) in enumerate(zip(self.shape, strides)):
            idx = [1] * len(self.shape)
            idx[d] = n
            off += (np.arange(n, dtype=np.int64) * s).reshape(idx)
        return off.ravel()

    def infer(self, tensor_nchw: np.ndarray) -> np.ndarray:
        with self._lock:
            q = np.clip(np.round(tensor_nchw * self.factor), -128, 127).astype(np.int8).ravel()
            buf = np.zeros(self.buf_size, dtype=np.int8)
            buf[self.dst_idx] = q[self.src_idx]
            desc = self._kp.GenericDataInferenceDescriptor(
                model_id=self.model.id,
                inference_number=0,
                input_node_data_list=[self._kp.GenericInputNodeData(buffer=buf.tobytes())],
            )
            self._kp.inference.generic_data_inference_send(self.dg, desc)
            raw = self._kp.inference.generic_data_inference_receive(self.dg)
            out = self._kp.inference.generic_inference_retrieve_float_node(
                node_idx=0,
                generic_raw_result=raw,
                channels_ordering=self._kp.ChannelOrdering.KP_CHANNEL_ORDERING_DEFAULT,
            )
            return out.ndarray.ravel().astype(np.float32)

    def close(self) -> None:
        try:
            self._kp.core.disconnect_devices(self.dg)
        except Exception:
            pass


class FaceGallery:
    """In-memory L2-normalized embedding gallery backed by disk .npy files."""

    def __init__(self, faces_dir: Path = FACES_DIR, expected_dim: int = 512) -> None:
        self.faces_dir = faces_dir
        self.expected_dim = expected_dim
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.entries: List[Tuple[int, np.ndarray]] = []  # (student_id, unit_vec)
        self.reload()

    def reload(self) -> None:
        loaded: List[Tuple[int, np.ndarray]] = []
        if self.faces_dir.exists():
            for d in sorted(self.faces_dir.iterdir()):
                if not d.is_dir() or not d.name.startswith("student_"):
                    continue
                try:
                    sid = int(d.name.split("_", 1)[1])
                except ValueError:
                    continue
                for npy in sorted(d.glob("*.npy")):
                    try:
                        vec = np.load(str(npy)).astype(np.float32).ravel()
                        if self.expected_dim > 0 and vec.size != self.expected_dim:
                            continue
                        norm = float(np.linalg.norm(vec))
                        if norm > 1e-6:
                            loaded.append((sid, vec / norm))
                    except Exception:
                        pass
        with self._lock:
            self.entries = loaded

    def add_sample(
        self, student_id: int, emb: np.ndarray, crop_bgr: np.ndarray, suffix: str = ""
    ) -> Tuple[int, str]:
        sdir = self.faces_dir / f"student_{student_id}"
        sdir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        tag = f"{ts}_{suffix}" if suffix else f"{ts}"
        npy_path = sdir / f"emb_{tag}.npy"
        jpg_path = sdir / f"face_{tag}.jpg"
        norm = float(np.linalg.norm(emb))
        unit = (emb / norm).astype(np.float32) if norm > 1e-6 else emb.astype(np.float32)
        np.save(str(npy_path), unit)
        cv2.imwrite(str(jpg_path), crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        with self._lock:
            self.entries.append((student_id, unit))
            count = sum(1 for sid, _ in self.entries if sid == student_id)
        return count, str(jpg_path)

    def remove_student(self, student_id: int) -> None:
        sdir = self.faces_dir / f"student_{student_id}"
        if sdir.exists():
            for f in sdir.glob("*"):
                try:
                    f.unlink()
                except Exception:
                    pass
            try:
                sdir.rmdir()
            except Exception:
                pass
        with self._lock:
            self.entries = [(sid, v) for sid, v in self.entries if sid != student_id]

    def match(self, emb: np.ndarray, threshold: float = 0.42) -> Tuple[Optional[int], float]:
        norm = float(np.linalg.norm(emb))
        if norm < 1e-6:
            return None, 0.0
        unit = emb / norm
        best_sid: Optional[int] = None
        best_score = -1.0
        with self._lock:
            for sid, ref in self.entries:
                if ref.size != unit.size:
                    continue
                score = float(np.dot(unit, ref))
                if score > best_score:
                    best_score = score
                    best_sid = sid
        if best_sid is not None and best_score >= threshold:
            return best_sid, best_score
        return None, max(0.0, best_score)


class VisionEngine:
    """Hybrid KNEO Pi engine:
    - Face Detection + 5 landmarks: YuNet ONNX (320x240 live / adaptive on static photos)
    - Face Recognition: ArcFace ResNet50 INT8 on KL730 NPU (with flip ensemble)
    - Emotion Recognition: FER INT8 on async background CPU thread
    """

    def __init__(self, det_w: int = 320, det_h: int = 240) -> None:
        self.det_w = det_w
        self.det_h = det_h
        self._det_lock = threading.Lock()
        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET_ONNX), "", (det_w, det_h), 0.62, 0.3, 5000
        )
        self.sface_cv = cv2.FaceRecognizerSF.create(str(SFACE_ONNX), "")
        self.fer_net = cv2.dnn.readNetFromONNX(str(FER_ONNX))

        self.npu_runner: Optional[KL730SingleRunner] = None
        self.npu_active = False
        self.npu_error = ""
        self.use_arcface = False
        self.embed_dim = 128

        # Optional 200-epoch calibrated residual metric adapter (.npz)
        self._adapter: Optional[Dict[str, Any]] = None
        self.adapter_active = False
        if ARCFACE_ADAPTER_NPZ.exists():
            try:
                ad = np.load(str(ARCFACE_ADAPTER_NPZ))
                self._adapter = {
                    "alpha": float(ad["alpha"][0]),
                    "w1_w": ad["w1_w"].astype(np.float32),
                    "w1_b": ad["w1_b"].astype(np.float32),
                    "w2_w": ad["w2_w"].astype(np.float32),
                    "w2_b": ad["w2_b"].astype(np.float32),
                }
                self.adapter_active = True
            except Exception:
                self._adapter = None
                self.adapter_active = False

        try:
            if FW_PATH.exists() and ARCFACE_NEF.exists():
                self.npu_runner = KL730SingleRunner(FW_PATH, ARCFACE_NEF)
                self.npu_active = True
                self.use_arcface = True
                self.embed_dim = 512
            elif FW_PATH.exists() and SFACE_NEF.exists():
                self.npu_runner = KL730SingleRunner(FW_PATH, SFACE_NEF)
                self.npu_active = True
                self.use_arcface = False
                self.embed_dim = 128
        except Exception as exc:
            self.npu_error = str(exc)
            self.npu_active = False

        self.last_det_ms = 0.0
        self.last_rec_ms = 0.0
        self.last_fer_ms = 0.0

        # Async mood worker state
        self._fer_lock = threading.Lock()
        self._fer_pending_crop: Optional[np.ndarray] = None
        self._fer_event = threading.Event()
        self._fer_probs_ema: Optional[np.ndarray] = None
        self._last_mood: Tuple[str, str, float] = ("neutral", EXPR_MAP["neutral"]["zh"], 0.65)
        self._stop = False
        self._fer_thread = threading.Thread(target=self._fer_worker, daemon=True)
        self._fer_thread.start()

    def _fer_worker(self) -> None:
        while not self._stop:
            triggered = self._fer_event.wait(timeout=0.5)
            if not triggered:
                continue
            self._fer_event.clear()
            with self._fer_lock:
                crop = self._fer_pending_crop
                self._fer_pending_crop = None
            if crop is None:
                continue
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            blob = ((rgb / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
            self.fer_net.setInput(blob)
            logits = self.fer_net.forward().ravel().astype(np.float32)
            self.last_fer_ms = (time.perf_counter() - t0) * 1000.0
            exps = np.exp(logits - np.max(logits))
            probs = exps / np.sum(exps)
            with self._fer_lock:
                if self._fer_probs_ema is None:
                    self._fer_probs_ema = probs
                else:
                    self._fer_probs_ema = 0.55 * probs + 0.45 * self._fer_probs_ema
                idx = int(np.argmax(self._fer_probs_ema))
                key = EXPR_KEYS[idx]
                conf = float(self._fer_probs_ema[idx])
                self._last_mood = (key, EXPR_MAP[key]["zh"], conf)

    def submit_mood_crop(self, aligned_crop: np.ndarray) -> None:
        with self._fer_lock:
            self._fer_pending_crop = aligned_crop.copy()
        self._fer_event.set()

    def get_mood(self) -> Tuple[str, str, float]:
        with self._fer_lock:
            return self._last_mood

    def reset_mood(self) -> None:
        with self._fer_lock:
            self._fer_probs_ema = None
            self._last_mood = ("neutral", EXPR_MAP["neutral"]["zh"], 0.65)

    def detect_top_faces_live(
        self, frame_bgr: np.ndarray, max_faces: int = 4, score_thresh: float = 0.52
    ) -> List[np.ndarray]:
        """Detect up to max_faces in live webcam frames (handles held-up group/phone photos)."""
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self.det_w, self.det_h), interpolation=cv2.INTER_LINEAR)
        t0 = time.perf_counter()
        with self._det_lock:
            self.detector.setInputSize((self.det_w, self.det_h))
            self.detector.setScoreThreshold(score_thresh)
            _, faces = self.detector.detect(small)
        self.last_det_ms = (time.perf_counter() - t0) * 1000.0
        if faces is None or len(faces) == 0:
            return []
        sx = w / float(self.det_w)
        sy = h / float(self.det_h)
        out: List[np.ndarray] = []
        for f in faces:
            row = f.copy()
            for i in [0, 2, 4, 6, 8, 10, 12]:
                row[i] *= sx
            for i in [1, 3, 5, 7, 9, 11, 13]:
                row[i] *= sy
            out.append(row)
        out.sort(key=lambda r: float(r[2] * r[3]), reverse=True)
        return out[:max_faces]

    def detect_largest_face(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        faces = self.detect_top_faces_live(frame_bgr, max_faces=1, score_thresh=0.55)
        return faces[0] if faces else None

    def detect_faces_adaptive(
        self, frame_bgr: np.ndarray, max_side: int = 640, score_thresh: float = 0.50
    ) -> List[np.ndarray]:
        """Aspect-ratio-preserving multi-face detector for uploaded static photos."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h, w))) if max(h, w) > max_side else min(2.0, float(max_side) / float(max(h, w)))
        rw = max(160, int(round(w * scale)))
        rh = max(160, int(round(h * scale)))
        resized = cv2.resize(
            frame_bgr,
            (rw, rh),
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )
        with self._det_lock:
            self.detector.setInputSize((rw, rh))
            self.detector.setScoreThreshold(score_thresh)
            _, faces = self.detector.detect(resized)
            self.detector.setInputSize((self.det_w, self.det_h))
            self.detector.setScoreThreshold(0.62)
        if faces is None or len(faces) == 0:
            return []
        sx = w / float(rw)
        sy = h / float(rh)
        out: List[np.ndarray] = []
        for f in faces:
            row = f.copy()
            for i in [0, 2, 4, 6, 8, 10, 12]:
                row[i] *= sx
            for i in [1, 3, 5, 7, 9, 11, 13]:
                row[i] *= sy
            out.append(row)
        out.sort(key=lambda r: float(r[2] * r[3]), reverse=True)
        return out

    def align_crop(self, frame_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        """OpenCV SFace alignment (kept for FER mood model compatibility)."""
        with self._det_lock:
            return self.sface_cv.alignCrop(frame_bgr, face_row)

    def align_for_recognition(self, frame_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        if self.use_arcface:
            return align_arcface_112(frame_bgr, face_row)
        return self.align_crop(frame_bgr, face_row)

    def _infer_single(self, aligned_crop: np.ndarray) -> np.ndarray:
        if self.npu_active and self.npu_runner is not None:
            rgb = cv2.cvtColor(aligned_crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            if self.use_arcface:
                rgb = (rgb - 127.5) / 127.5
            blob = rgb.transpose(2, 0, 1)[None]
            vec = self.npu_runner.infer(blob)
        else:
            vec = self.sface_cv.feature(aligned_crop).ravel().astype(np.float32)
        n = float(np.linalg.norm(vec))
        return (vec / n).astype(np.float32) if n > 1e-8 else vec.astype(np.float32)

    def apply_adapter(self, emb: np.ndarray) -> np.ndarray:
        """Apply 200-epoch trained isometry residual adapter (in <0.1ms on CPU) if active."""
        v = emb.ravel().astype(np.float32)
        n0 = float(np.linalg.norm(v))
        if n0 > 1e-8:
            v = v / n0
        if not self.use_arcface or self._adapter is None or v.size != 512:
            return v
        ad = self._adapter
        h = ad["w1_w"] @ v + ad["w1_b"]
        # Exact GELU activation matching PyTorch F.gelu tanh-free or erf
        g = 0.5 * h * (1.0 + np.tanh(0.7978845608 * (h + 0.044715 * (h ** 3))))
        delta = ad["w2_w"] @ g + ad["w2_b"]
        z = v + ad["alpha"] * delta
        n = float(np.linalg.norm(z))
        return (z / n).astype(np.float32) if n > 1e-8 else v

    def extract_raw_embedding(self, aligned_crop: np.ndarray, flip_ensemble: bool = True) -> np.ndarray:
        """Extract L2-normalized ArcFace/SFace embedding BEFORE adapter projection."""
        t0 = time.perf_counter()
        try:
            e1 = self._infer_single(aligned_crop)
            if flip_ensemble:
                e2 = self._infer_single(cv2.flip(aligned_crop, 1))
                comb = e1 + e2
                n = float(np.linalg.norm(comb))
                emb = (comb / n).astype(np.float32) if n > 1e-8 else e1
            else:
                emb = e1
            self.last_rec_ms = (time.perf_counter() - t0) * 1000.0
            return emb
        except Exception as exc:
            self.npu_error = str(exc)
            self.npu_active = False
            self.use_arcface = False
            self.embed_dim = 128
            emb = self.sface_cv.feature(aligned_crop).ravel().astype(np.float32)
            self.last_rec_ms = (time.perf_counter() - t0) * 1000.0
            return emb

    def extract_embedding(self, aligned_crop: np.ndarray, flip_ensemble: bool = True) -> np.ndarray:
        raw_emb = self.extract_raw_embedding(aligned_crop, flip_ensemble=flip_ensemble)
        return self.apply_adapter(raw_emb)

    def close(self) -> None:
        self._stop = True
        self._fer_event.set()
        if self.npu_runner is not None:
            self.npu_runner.close()

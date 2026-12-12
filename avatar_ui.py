import datetime
import math
import re
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from npu_engine import EXPR_MAP

BASE_DIR = Path(__file__).resolve().parent
ICON_PATH = BASE_DIR / "assets" / "ai_checkin_icon.png"

FONT_BOLD_PATH = "/usr/share/fonts/adobe-source-han-sans/SourceHanSansTW-Bold.otf"
FONT_REG_PATH = "/usr/share/fonts/adobe-source-han-sans/SourceHanSansTW-Regular.otf"

# Interactive regions on 1280x720 HDMI Kiosk
CAM_RECT = (28, 102, 712, 612)
ZOOM_EXIT_BTN = (1116, 16, 1262, 56)

# High-contrast Japanese Washi RGB palette for light-paper Kiosk UI
WASHI_BG = (247, 244, 238)       # #F7F4EE
WASHI_DEEP = (239, 233, 221)     # #EFE9DD
PAPER_BG = (255, 253, 249)       # #FFFDF9
INK = (34, 41, 38)               # #222926
INK_SOFT = (82, 92, 87)          # #525C57
BORDER = (216, 206, 188)         # #D8CEBC
BORDER_STRONG = (196, 184, 163)  # #C4B8A3
INDIGO = (36, 62, 92)            # #243E5C
INDIGO_SOFT = (235, 241, 246)    # #EBF1F6
MATCHA = (66, 108, 78)           # #426C4E
MATCHA_SOFT = (235, 243, 237)    # #EBF3ED
SHU = (200, 75, 49)              # #C84B31
SHU_SOFT = (251, 236, 232)       # #FBECE8
KITSUNE = (166, 114, 24)         # #A67218
KITSUNE_SOFT = (251, 244, 228)   # #FBF4E4

WASHI_EXPR_RGB: Dict[str, Tuple[int, int, int]] = {
    "happy": MATCHA,
    "neutral": INDIGO,
    "surprised": KITSUNE,
    "sad": (68, 104, 146),
    "angry": SHU,
    "fearful": (122, 78, 145),
    "disgust": (158, 90, 40),
}

BADGE_EXPR_LIGHT_RGB: Dict[str, Tuple[int, int, int]] = {
    "happy": (134, 239, 172),
    "neutral": (147, 197, 253),
    "surprised": (253, 224, 71),
    "sad": (165, 180, 252),
    "angry": (252, 165, 165),
    "fearful": (216, 180, 254),
    "disgust": (253, 186, 116),
}


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    for p in (path, FONT_REG_PATH, "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def time_greeting() -> str:
    h = datetime.datetime.now().hour
    if h < 11:
        return "早安"
    if h < 17:
        return "午安"
    return "晚安"


def get_board_ip(fallback: str = "192.0.2.10") -> str:
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-br", "addr", "show", "eth0"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        m = re.search(r"\b(\d+\.\d+\.\d+\.\d+)/\d+", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return fallback


class KioskRenderer:
    """Renders the 1280x720 HDMI interactive kiosk UI, camera zoom view, and check-in watermarked card photos."""

    W = 1280
    H = 720

    def __init__(self) -> None:
        self.f_title = _load_font(FONT_BOLD_PATH, 26)
        self.f_big = _load_font(FONT_BOLD_PATH, 28)
        self.f_med = _load_font(FONT_BOLD_PATH, 19)
        self.f_body = _load_font(FONT_REG_PATH, 17)
        self.f_small = _load_font(FONT_REG_PATH, 14)
        self.f_badge_name = _load_font(FONT_BOLD_PATH, 15)
        self.f_badge_sub = _load_font(FONT_REG_PATH, 13)
        self.f_badge_name_lg = _load_font(FONT_BOLD_PATH, 18)
        self.f_badge_sub_lg = _load_font(FONT_REG_PATH, 15)

        self._icon_46: Optional[Image.Image] = None
        self._icon_56: Optional[Image.Image] = None
        if ICON_PATH.exists():
            try:
                ic = Image.open(str(ICON_PATH)).convert("RGBA")
                self._icon_46 = ic.resize((46, 46), Image.LANCZOS)
                self._icon_56 = ic.resize((56, 56), Image.LANCZOS)
            except Exception:
                self._icon_46 = None
                self._icon_56 = None

        self._base_pil = self._build_static_background()
        self._gaze_x = 0.0
        self._gaze_y = 0.0
        self._last_blink = time.time()
        self._flash_until = 0.0

        # Performance caches
        self._badge_cache: OrderedDict[Tuple[Any, ...], np.ndarray] = OrderedDict()
        self._warn_cache: OrderedDict[Tuple[str, int], np.ndarray] = OrderedDict()
        self._zoom_exit_bgra: Optional[np.ndarray] = None
        self._zoom_hint_bgra: Optional[np.ndarray] = None
        self._thumb_cache_path: str = ""
        self._thumb_cache_bgr: Optional[np.ndarray] = None
        self._chrome_key: Optional[Tuple[Any, ...]] = None
        self._chrome_bgr: Optional[np.ndarray] = None
        self._clock_key: Optional[Tuple[Any, ...]] = None
        self._avatar_key: Optional[Tuple[Any, ...]] = None
        self._last_avatar_ts: float = 0.0
        self._cached_board_ip: str = get_board_ip()
        self._last_ip_check_ts: float = time.time()

    def trigger_flash(self, duration: float = 0.35) -> None:
        self._flash_until = time.time() + duration

    def _build_static_background(self) -> Image.Image:
        img = Image.new("RGB", (self.W, self.H), WASHI_BG)
        draw = ImageDraw.Draw(img)

        for y in range(20, self.H, 28):
            for x in range(20, self.W, 28):
                draw.point((x, y), fill=(224, 216, 202))

        draw.rectangle([0, 0, 640, 4], fill=INDIGO)
        draw.rectangle([640, 0, 1080, 4], fill=MATCHA)
        draw.rectangle([1080, 0, self.W, 4], fill=SHU)

        draw.rounded_rectangle([18, 14, 1262, 80], radius=14, fill=PAPER_BG, outline=BORDER_STRONG, width=2)
        draw.rounded_rectangle([18, 92, 722, 622], radius=16, fill=PAPER_BG, outline=BORDER_STRONG, width=2)
        draw.rounded_rectangle([18, 634, 722, 706], radius=14, fill=PAPER_BG, outline=BORDER_STRONG, width=2)
        draw.rounded_rectangle([738, 92, 1262, 434], radius=16, fill=PAPER_BG, outline=BORDER_STRONG, width=2)
        draw.rounded_rectangle([738, 446, 1262, 706], radius=16, fill=PAPER_BG, outline=BORDER_STRONG, width=2)
        return img

    @staticmethod
    def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
        no_start = set("，。！？～、：；）」』】…,.!?;:)]}")
        lines: List[str] = []
        cur = ""
        for ch in text:
            if ch == "\n":
                if cur.strip():
                    lines.append(cur.strip())
                cur = ""
                continue
            cand = (cur + ch) if cur else ch.lstrip()
            if draw.textlength(cand, font=font) > max_w and cur and ch not in no_start:
                lines.append(cur.rstrip())
                cur = ch.lstrip()
            else:
                cur = cand
        if cur.strip():
            lines.append(cur.strip())
        return lines

    @staticmethod
    def _alpha_blit(dst_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int) -> None:
        dh, dw = dst_bgr.shape[:2]
        sh, sw = src_bgra.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(dw, x + sw)
        y2 = min(dh, y + sh)
        if x1 >= x2 or y1 >= y2:
            return
        sx1 = x1 - x
        sy1 = y1 - y
        sx2 = sx1 + (x2 - x1)
        sy2 = sy1 + (y2 - y1)

        roi = dst_bgr[y1:y2, x1:x2]
        overlay = src_bgra[sy1:sy2, sx1:sx2]
        alpha = overlay[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
        blended = overlay[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        dst_bgr[y1:y2, x1:x2] = blended.astype(np.uint8)

    def _get_person_badge_bgra(
        self,
        name: str,
        code: str,
        status_text: str,
        status_kind: str,
        mood_key: str,
        mood_zh: str,
        mood_pct: int,
        just_checked_in: bool,
        big_font: bool,
        pointer_dir: str,
    ) -> np.ndarray:
        pct_bucket = int(round(mood_pct / 5.0) * 5)
        key = (
            name,
            code,
            status_text,
            status_kind,
            mood_key,
            mood_zh,
            pct_bucket,
            bool(just_checked_in),
            bool(big_font),
            pointer_dir,
        )
        cached = self._badge_cache.get(key)
        if cached is not None:
            self._badge_cache.move_to_end(key)
            return cached

        f_name = self.f_badge_name_lg if big_font else self.f_badge_name
        f_sub = self.f_badge_sub_lg if big_font else self.f_badge_sub

        name_line = f"{name} ({code})" if code and code != "GUEST" else f"{name} (訪客)"
        if just_checked_in:
            pill_txt = f"✓ 簽到成功 · {status_text}"
        elif status_kind in ("ontime", "late", "guest"):
            pill_txt = f"✓ 已簽到 · {status_text}"
        else:
            pill_txt = status_text or "待簽到"

        mood_line = f"心情：{mood_zh} ({pct_bucket}%)"

        if status_kind == "ontime":
            pill_bg = (46, 125, 82, 245)
            border_rgba = (110, 231, 183, 255) if just_checked_in else (94, 168, 120, 235)
        elif status_kind == "late":
            pill_bg = (190, 62, 42, 245)
            border_rgba = (252, 165, 165, 255) if just_checked_in else (225, 110, 90, 235)
        elif status_kind == "guest":
            pill_bg = (166, 114, 24, 245)
            border_rgba = (253, 224, 71, 255) if just_checked_in else (218, 168, 72, 235)
        else:
            pill_bg = (68, 88, 114, 235)
            border_rgba = (148, 174, 204, 215)

        mood_rgb = BADGE_EXPR_LIGHT_RGB.get(mood_key, (147, 197, 253))
        bg_rgba = (24, 42, 62, 228) if just_checked_in else (24, 38, 54, 212)

        dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dummy)
        nw = dd.textlength(name_line, font=f_name)
        pw = dd.textlength(pill_txt, font=f_sub)
        mw = dd.textlength(mood_line, font=f_sub)

        pad_x = 12 if big_font else 10
        pad_y = 8 if big_font else 6
        gap_x = 9 if big_font else 7
        pill_pad_x = 8 if big_font else 7
        pill_h = 22 if big_font else 19
        row1_h = 24 if big_font else 20
        row2_h = 20 if big_font else 17
        row_gap = 4 if big_font else 3

        pill_box_w = int(math.ceil(pw)) + pill_pad_x * 2
        row1_w = int(math.ceil(nw)) + gap_x + pill_box_w
        inner_w = max(row1_w, int(math.ceil(mw)))
        box_w = inner_w + pad_x * 2
        box_h = pad_y * 2 + row1_h + row_gap + row2_h
        tri_h = 7
        total_h = box_h + tri_h

        pil_badge = Image.new("RGBA", (box_w, total_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(pil_badge)

        by0 = tri_h if pointer_dir == "up" else 0
        by1 = by0 + box_h - 1
        rad = 11 if big_font else 9
        d.rounded_rectangle([0, by0, box_w - 1, by1], radius=rad, fill=bg_rgba, outline=border_rgba, width=2 if just_checked_in else 1)

        cx = box_w // 2
        if pointer_dir == "down":
            d.polygon([(cx - 7, by1 - 1), (cx + 7, by1 - 1), (cx, by1 + tri_h)], fill=bg_rgba)
            d.line([(cx - 7, by1), (cx, by1 + tri_h), (cx + 7, by1)], fill=border_rgba, width=1)
        elif pointer_dir == "up":
            d.polygon([(cx - 7, by0 + 1), (cx + 7, by0 + 1), (cx, 0)], fill=bg_rgba)
            d.line([(cx - 7, by0), (cx, 0), (cx + 7, by0)], fill=border_rgba, width=1)

        # Row 1: Name + Status Pill
        d.text((pad_x, by0 + pad_y - 1), name_line, font=f_name, fill=(255, 253, 249, 255))
        px0 = pad_x + int(math.ceil(nw)) + gap_x
        py0 = by0 + pad_y + (row1_h - pill_h) // 2
        d.rounded_rectangle([px0, py0, px0 + pill_box_w, py0 + pill_h], radius=pill_h // 2, fill=pill_bg)
        d.text((px0 + pill_pad_x, py0 + (1 if big_font else 1)), pill_txt, font=f_sub, fill=(255, 255, 255, 255))

        # Row 2: Mood
        d.text((pad_x, by0 + pad_y + row1_h + row_gap - 1), mood_line, font=f_sub, fill=(*mood_rgb, 255))

        bgra = cv2.cvtColor(np.asarray(pil_badge), cv2.COLOR_RGBA2BGRA)
        self._badge_cache[key] = bgra
        while len(self._badge_cache) > 64:
            self._badge_cache.popitem(last=False)
        return bgra

    def _get_warning_bgra(self, cam_warning: str, max_w: int) -> np.ndarray:
        key = (cam_warning, max_w)
        cached = self._warn_cache.get(key)
        if cached is not None:
            return cached
        h = 38
        pil_w = Image.new("RGBA", (max_w, h), (0, 0, 0, 0))
        dw = ImageDraw.Draw(pil_w)
        dw.rounded_rectangle([0, 0, max_w - 1, h - 1], radius=9, fill=(251, 244, 228, 236), outline=(166, 114, 24, 255), width=2)
        dw.text((14, 8), cam_warning, font=self.f_body, fill=(112, 74, 12, 255))
        bgra = cv2.cvtColor(np.asarray(pil_w), cv2.COLOR_RGBA2BGRA)
        self._warn_cache[key] = bgra
        while len(self._warn_cache) > 16:
            self._warn_cache.popitem(last=False)
        return bgra

    def _get_zoom_overlays(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._zoom_exit_bgra is None:
            bw = ZOOM_EXIT_BTN[2] - ZOOM_EXIT_BTN[0]
            bh = ZOOM_EXIT_BTN[3] - ZOOM_EXIT_BTN[1]
            pil_btn = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
            db = ImageDraw.Draw(pil_btn)
            db.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=12, fill=(200, 75, 49, 235), outline=(255, 253, 249, 230), width=2)
            lbl = "✕ 縮小返回"
            lw = db.textlength(lbl, font=self.f_med)
            db.text(((bw - lw) / 2, 8), lbl, font=self.f_med, fill=(255, 253, 249, 255))
            self._zoom_exit_bgra = cv2.cvtColor(np.asarray(pil_btn), cv2.COLOR_RGBA2BGRA)

        if self._zoom_hint_bgra is None:
            hw, hh = 500, 38
            pil_h = Image.new("RGBA", (hw, hh), (0, 0, 0, 0))
            dh = ImageDraw.Draw(pil_h)
            dh.rounded_rectangle([0, 0, hw - 1, hh - 1], radius=10, fill=(24, 38, 54, 212), outline=(148, 174, 204, 180), width=1)
            dh.text((14, 8), "點擊畫面：立即拍照簽到  |  ESC / 右鍵 / 右上角按鈕：縮小返回", font=self.f_small, fill=(255, 253, 249, 255))
            self._zoom_hint_bgra = cv2.cvtColor(np.asarray(pil_h), cv2.COLOR_RGBA2BGRA)

        return self._zoom_exit_bgra, self._zoom_hint_bgra

    def draw_faces_on_camera(
        self,
        cam_bgr: np.ndarray,
        src_shape: Tuple[int, int],
        tracked_faces: List[Dict[str, Any]],
        flash_active: bool = False,
        cam_warning: str = "",
        big_font: bool = False,
    ) -> None:
        """Draw corner brackets, landmarks, progress bar, and direct on-person identity/status/mood badges."""
        dh, dw = cam_bgr.shape[:2]
        fh, fw = src_shape
        sx = dw / float(max(1, fw))
        sy = dh / float(max(1, fh))

        for tf in tracked_faces:
            face_row = tf.get("face_row")
            if face_row is None:
                continue
            bx = int(round(float(face_row[0]) * sx))
            by = int(round(float(face_row[1]) * sy))
            bw = int(round(float(face_row[2]) * sx))
            bh = int(round(float(face_row[3]) * sy))
            if bw <= 4 or bh <= 4:
                continue

            status_kind = str(tf.get("status_kind", "pending"))
            just_ok = bool(tf.get("just_checked_in", False))
            mood_key = str(tf.get("mood_key", "neutral"))
            mood_zh = str(tf.get("mood_zh", EXPR_MAP["neutral"]["zh"]))
            mood_pct = int(round(float(tf.get("mood_conf", 0.65)) * 100))

            if just_ok or status_kind == "ontime":
                col = (95, 215, 130)    # BGR matcha bright
            elif status_kind == "late":
                col = (95, 115, 245)    # BGR coral-shu
            elif status_kind == "guest":
                col = (70, 200, 245)    # BGR amber
            else:
                col = EXPR_MAP.get(mood_key, EXPR_MAP["neutral"])["color"]

            thickness = 3 if just_ok else 2
            cv2.rectangle(cam_bgr, (bx, by), (bx + bw, by + bh), col, thickness)
            cl = max(14, min(30, bw // 5))
            corner_th = 5 if just_ok else 4
            for (px, py, dx, dy) in [
                (bx, by, 1, 1), (bx + bw, by, -1, 1),
                (bx, by + bh, 1, -1), (bx + bw, by + bh, -1, -1),
            ]:
                cv2.line(cam_bgr, (px, py), (px + dx * cl, py), col, corner_th)
                cv2.line(cam_bgr, (px, py), (px, py + dy * cl), col, corner_th)

            for li in range(5):
                lx = int(round(float(face_row[4 + 2 * li]) * sx))
                ly = int(round(float(face_row[5 + 2 * li]) * sy))
                cv2.circle(cam_bgr, (lx, ly), 3, (255, 253, 249), -1)

            hold_progress = float(tf.get("hold_progress", 0.0))
            if hold_progress > 0.01:
                bar_w = max(60, bw)
                fill_w = int(bar_w * min(1.0, hold_progress))
                bar_y = max(6, by - 10)
                cv2.rectangle(cam_bgr, (bx, bar_y), (bx + bar_w, bar_y + 6), (36, 62, 92), -1)
                cv2.rectangle(cam_bgr, (bx, bar_y), (bx + fill_w, bar_y + 6), col, -1)

            # Determine badge placement directly on/above person without clipping
            est_h = 62 if big_font else 54
            if by - est_h - 12 >= 6:
                p_dir = "down"
            else:
                p_dir = "up"

            badge_bgra = self._get_person_badge_bgra(
                name=str(tf.get("name", "訪客")),
                code=str(tf.get("code", "GUEST")),
                status_text=str(tf.get("status_text", "待簽到")),
                status_kind=status_kind,
                mood_key=mood_key,
                mood_zh=mood_zh,
                mood_pct=mood_pct,
                just_checked_in=just_ok,
                big_font=big_font,
                pointer_dir=p_dir,
            )
            bh_px, bw_px = badge_bgra.shape[:2]
            cx = bx + bw // 2
            tx = max(6, min(dw - bw_px - 6, cx - bw_px // 2))
            if p_dir == "down":
                offset_y = 16 if hold_progress > 0.01 else 8
                ty = max(6, by - bh_px - offset_y)
            else:
                # Anchor directly on upper chest / chin below the face box
                ty = min(dh - bh_px - 6, max(6, by + bh + 6))
            self._alpha_blit(cam_bgr, badge_bgra, tx, ty)

        if cam_warning:
            warn_w = min(dw - 24, 660)
            warn_bgra = self._get_warning_bgra(cam_warning, warn_w)
            self._alpha_blit(cam_bgr, warn_bgra, 12, 12)

        if flash_active:
            cv2.rectangle(cam_bgr, (0, 0), (dw - 1, dh - 1), (247, 244, 238), 10)

    def render_camera_stream(
        self,
        cam_frame: Optional[np.ndarray],
        tracked_faces: List[Dict[str, Any]],
        cam_warning: str = "",
        fps: float = 0.0,
        size: Tuple[int, int] = (800, 600),
        kiosk_zoom: bool = False,
    ) -> np.ndarray:
        """Render clean enlarged camera view with direct on-person info cards (for Web zoom & HDMI zoom)."""
        out_w, out_h = size
        now_t = time.time()
        flash_active = now_t < self._flash_until

        if kiosk_zoom:
            canvas = np.full((out_h, out_w, 3), (38, 30, 24), dtype=np.uint8)
            if cam_frame is not None:
                fh, fw = cam_frame.shape[:2]
                scale = min(out_w / float(fw), out_h / float(fh))
                rw = int(round(fw * scale))
                rh = int(round(fh * scale))
                ox = (out_w - rw) // 2
                oy = (out_h - rh) // 2
                disp_cam = cv2.resize(cam_frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
                self.draw_faces_on_camera(
                    disp_cam,
                    src_shape=(fh, fw),
                    tracked_faces=tracked_faces,
                    flash_active=flash_active,
                    cam_warning=cam_warning,
                    big_font=True,
                )
                canvas[oy:oy + rh, ox:ox + rw] = disp_cam
            else:
                pil_off = Image.new("RGB", (out_w, out_h), WASHI_BG)
                d_off = ImageDraw.Draw(pil_off)
                t1 = "未偵測到 USB 攝影機"
                w1 = d_off.textlength(t1, font=self.f_big)
                d_off.text(((out_w - w1) / 2, out_h // 2 - 20), t1, font=self.f_big, fill=SHU)
                canvas = cv2.cvtColor(np.asarray(pil_off), cv2.COLOR_RGB2BGR)

            exit_bgra, hint_bgra = self._get_zoom_overlays()
            self._alpha_blit(canvas, exit_bgra, ZOOM_EXIT_BTN[0], ZOOM_EXIT_BTN[1])
            self._alpha_blit(canvas, hint_bgra, 18, out_h - 54)
            return canvas

        if cam_frame is None:
            pil_off = Image.new("RGB", (out_w, out_h), WASHI_BG)
            d_off = ImageDraw.Draw(pil_off)
            t1 = "未偵測到 USB 攝影機"
            t2 = "請確認 USB 2.0 攝影機接線（自動重連中）"
            w1 = d_off.textlength(t1, font=self.f_big)
            w2 = d_off.textlength(t2, font=self.f_body)
            d_off.text(((out_w - w1) / 2, out_h // 2 - 28), t1, font=self.f_big, fill=SHU)
            d_off.text(((out_w - w2) / 2, out_h // 2 + 16), t2, font=self.f_body, fill=INK_SOFT)
            return cv2.cvtColor(np.asarray(pil_off), cv2.COLOR_RGB2BGR)

        fh, fw = cam_frame.shape[:2]
        if (fw, fh) == (out_w, out_h):
            disp_cam = cam_frame.copy()
        else:
            disp_cam = cv2.resize(cam_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        self.draw_faces_on_camera(
            disp_cam,
            src_shape=(fh, fw),
            tracked_faces=tracked_faces,
            flash_active=flash_active,
            cam_warning=cam_warning,
            big_font=(out_w >= 800),
        )
        return disp_cam

    def _draw_avatar(
        self,
        draw: ImageDraw.ImageDraw,
        cx: int,
        cy: int,
        mood_key: str,
        has_face: bool,
        target_gx: float,
        target_gy: float,
        progress: float,
        now_t: float,
    ) -> None:
        self._gaze_x += (target_gx - self._gaze_x) * 0.28
        self._gaze_y += (target_gy - self._gaze_y) * 0.28

        info = EXPR_MAP.get(mood_key, EXPR_MAP["neutral"])
        accent_rgb = WASHI_EXPR_RGB.get(mood_key, INDIGO)
        avatar_mood = info["avatar_mood"]

        bob = int(round(math.sin(now_t * 2.3) * 3.0))
        hx = cx + int(round(self._gaze_x * 9.0))
        hy = cy - 10 + bob + int(round(self._gaze_y * 5.0))

        draw.ellipse([cx - 104, cy - 104, cx + 104, cy + 104], fill=WASHI_BG, outline=BORDER, width=2)
        for r_off, alpha_mix in [(104, 0.35), (96, 0.65)]:
            ring_col = tuple(int(247 + (c - 247) * alpha_mix) for c in accent_rgb)
            draw.ellipse([cx - r_off, cy - r_off, cx + r_off, cy + r_off], outline=ring_col, width=3)

        if progress > 0.02:
            end_deg = -90 + int(360 * min(1.0, progress))
            draw.arc([cx - 100, cy - 100, cx + 100, cy + 100], start=-90, end=end_deg, fill=MATCHA, width=6)

        draw.rounded_rectangle([cx - 48, cy + 36, cx + 48, cy + 76], radius=22, fill=INDIGO, outline=(24, 42, 64), width=2)
        draw.polygon([(cx - 18, cy + 36), (cx + 18, cy + 36), (cx, cy + 68)], fill=PAPER_BG)
        draw.ellipse([cx - 7, cy + 44, cx + 7, cy + 58], fill=SHU)

        draw.rounded_rectangle([hx - 62, hy - 12, hx - 47, hy + 18], radius=7, fill=WASHI_DEEP, outline=accent_rgb, width=2)
        draw.rounded_rectangle([hx + 47, hy - 12, hx + 62, hy + 18], radius=7, fill=WASHI_DEEP, outline=accent_rgb, width=2)

        draw.ellipse([hx - 55, hy - 57, hx + 55, hy + 47], fill=INDIGO)
        draw.ellipse([hx - 49, hy - 46, hx + 49, hy + 46], fill=(255, 228, 208), outline=(228, 184, 158), width=2)

        draw.chord([hx - 51, hy - 57, hx + 51, hy - 6], start=180, end=360, fill=INDIGO)
        draw.polygon([(hx - 32, hy - 28), (hx - 12, hy - 14), (hx - 2, hy - 32)], fill=INDIGO)
        draw.polygon([(hx + 2, hy - 32), (hx + 14, hy - 12), (hx + 34, hy - 28)], fill=INDIGO)
        draw.line([(hx, hy - 56), (hx, hy - 72)], fill=accent_rgb, width=3)
        draw.ellipse([hx - 6, hy - 79, hx + 6, hy - 67], fill=SHU)

        draw.ellipse([hx - 37, hy + 8, hx - 19, hy + 19], fill=(246, 174, 168))
        draw.ellipse([hx + 19, hy + 8, hx + 37, hy + 19], fill=(246, 174, 168))

        dt_blink = now_t - self._last_blink
        if dt_blink > 3.2:
            self._last_blink = now_t
            dt_blink = 0.0
        is_blinking = dt_blink < 0.14

        px_off = int(round(self._gaze_x * 5.0))
        py_off = int(round(self._gaze_y * 3.5))

        for side in (-1, 1):
            ex = hx + side * 21
            ey = hy - 2
            if avatar_mood in ("sad", "calm_care"):
                draw.line([(ex - 10, ey - 16 + (3 if side < 0 else 0)), (ex + 10, ey - 16 + (0 if side < 0 else 3))], fill=INDIGO, width=3)
            elif avatar_mood == "surprised":
                draw.arc([ex - 10, ey - 23, ex + 10, ey - 12], start=190, end=350, fill=INDIGO, width=3)
            else:
                draw.line([(ex - 10, ey - 16), (ex + 10, ey - 16)], fill=INDIGO, width=3)

            if is_blinking:
                draw.line([(ex - 10, ey), (ex + 10, ey)], fill=INDIGO, width=3)
            elif avatar_mood == "happy" and has_face:
                draw.arc([ex - 10, ey - 7, ex + 10, ey + 9], start=195, end=345, fill=INDIGO, width=4)
            else:
                draw.ellipse([ex - 10, ey - 10, ex + 10, ey + 10], fill=(255, 255, 255), outline=INDIGO, width=2)
                draw.ellipse([ex - 5 + px_off, ey - 6 + py_off, ex + 5 + px_off, ey + 6 + py_off], fill=(42, 78, 128))
                draw.ellipse([ex - 2 + px_off, ey - 2 + py_off, ex + 2 + px_off, ey + 2 + py_off], fill=(20, 30, 48))
                draw.ellipse([ex - 3 + px_off, ey - 5 + py_off, ex + px_off, ey - 1 + py_off], fill=(255, 255, 255))

        mx, my = hx, hy + 24
        if avatar_mood == "happy":
            draw.chord([mx - 14, my - 7, mx + 14, my + 11], start=0, end=180, fill=(214, 92, 86), outline=(128, 48, 46), width=2)
        elif avatar_mood == "surprised":
            draw.ellipse([mx - 6, my - 3, mx + 6, my + 9], fill=(214, 92, 86), outline=(128, 48, 46), width=2)
        elif avatar_mood == "sad":
            draw.arc([mx - 10, my + 1, mx + 10, my + 12], start=200, end=340, fill=(130, 72, 72), width=3)
        else:
            draw.arc([mx - 10, my - 3, mx + 10, my + 7], start=15, end=165, fill=(135, 76, 76), width=3)

    def _get_cached_thumb(self, latest: Optional[Dict[str, Any]], photos_dir: Path) -> Optional[np.ndarray]:
        if not latest:
            return None
        thumb_file = photos_dir / latest.get("card_photo", "")
        if not thumb_file.exists():
            thumb_file = photos_dir / latest.get("raw_photo", "")
        tstr = str(thumb_file)
        if tstr == self._thumb_cache_path and self._thumb_cache_bgr is not None:
            return self._thumb_cache_bgr
        if thumb_file.exists():
            th = cv2.imread(tstr)
            if th is not None:
                self._thumb_cache_path = tstr
                self._thumb_cache_bgr = cv2.resize(th, (192, 144), interpolation=cv2.INTER_AREA)
                return self._thumb_cache_bgr
        return None

    def _update_clock_patch(
        self,
        cam_present: bool,
        cutoff: str,
        telemetry_text: str,
        fps: float,
        now_str: str,
    ) -> None:
        if self._chrome_bgr is None:
            return
        pw, ph = 502, 58
        ox, oy = 750, 18
        pil_p = Image.new("RGB", (pw, ph), PAPER_BG)
        draw = ImageDraw.Draw(pil_p)
        clock_txt = f"時間：{now_str}   截止：{cutoff}"
        cw = draw.textlength(clock_txt, font=self.f_body)
        draw.text((1244 - ox - cw, 20 - oy), clock_txt, font=self.f_body, fill=INDIGO)

        if cam_present:
            tele_line = f"{telemetry_text}  |  {fps:.1f} FPS"
        else:
            npu_tag = telemetry_text.split(":", 1)[0] if ":" in telemetry_text else "KL730 NPU"
            tele_line = f"{npu_tag}: 就緒  |  YuNet: 待命  |  FER: 待命  |  鏡頭離線"
        tw = draw.textlength(tele_line, font=self.f_small)
        draw.text((1244 - ox - tw, 49 - oy), tele_line, font=self.f_small, fill=INK_SOFT)
        self._chrome_bgr[oy:oy + ph, ox:ox + pw] = cv2.cvtColor(np.asarray(pil_p), cv2.COLOR_RGB2BGR)

    def _update_avatar_patch(
        self,
        effective_mood: str,
        has_face: bool,
        gx: float,
        gy: float,
        hold_progress: float,
        now_t: float,
    ) -> None:
        if self._chrome_bgr is None:
            return
        aw, ah = 220, 220
        ox, oy = 754, 150
        pil_a = Image.new("RGB", (aw, ah), PAPER_BG)
        draw = ImageDraw.Draw(pil_a)
        self._draw_avatar(
            draw=draw,
            cx=864 - ox,
            cy=260 - oy,
            mood_key=effective_mood,
            has_face=has_face,
            target_gx=gx,
            target_gy=gy,
            progress=hold_progress,
            now_t=now_t,
        )
        self._chrome_bgr[oy:oy + ah, ox:ox + aw] = cv2.cvtColor(np.asarray(pil_a), cv2.COLOR_RGB2BGR)

    def _rebuild_chrome(
        self,
        cam_present: bool,
        has_face: bool,
        match_name: str,
        match_code: str,
        is_registered: bool,
        mood_key: str,
        mood_zh: str,
        mood_conf: float,
        bubble_text: str,
        settings: Dict[str, str],
        stats: Dict[str, Any],
        latest: Optional[Dict[str, Any]],
        photos_dir: Path,
        cam_warning: str,
    ) -> np.ndarray:
        pil_img = self._base_pil.copy()

        if self._icon_46 is not None:
            pil_img.paste(self._icon_46, (30, 24), self._icon_46)

        if not cam_present:
            d_off = ImageDraw.Draw(pil_img)
            d_off.rounded_rectangle([28, 102, 712, 612], radius=12, fill=WASHI_BG, outline=BORDER, width=1)

        draw = ImageDraw.Draw(pil_img)

        course_name = settings.get("course_name", "AI來點名")
        title_x = 88 if self._icon_46 is not None else 34
        draw.text((title_x, 22), course_name, font=self.f_title, fill=INDIGO)
        draw.text((title_x, 54), "KL730 邊緣 NPU 智慧人像點名與情緒互動系統", font=self.f_small, fill=INK_SOFT)

        if not cam_present:
            draw.rounded_rectangle([136, 286, 604, 412], radius=14, fill=SHU_SOFT, outline=SHU, width=2)
            t1 = "未偵測到 USB 攝影機"
            t2 = "請將攝影機接上 USB 2.0 孔（系統自動重連中）"
            w1 = draw.textlength(t1, font=self.f_big)
            w2 = draw.textlength(t2, font=self.f_small)
            draw.text((136 + (468 - w1) / 2, 314), t1, font=self.f_big, fill=SHU)
            draw.text((136 + (468 - w2) / 2, 364), t2, font=self.f_small, fill=INK)
            draw.rounded_rectangle([18, 634, 28, 706], radius=4, fill=SHU)
            draw.text((38, 646), "攝影機待機中……", font=self.f_med, fill=SHU)
            draw.text((38, 676), "請確認 USB 攝影機已接妥，畫面連上後將自動恢復點名偵測", font=self.f_small, fill=INK_SOFT)
        elif cam_warning and not has_face:
            draw.rounded_rectangle([18, 634, 28, 706], radius=4, fill=KITSUNE)
            draw.text((38, 644), "鏡頭畫面過暗或構圖待調整……", font=self.f_med, fill=KITSUNE)
            draw.text((38, 676), "請打開鏡頭蓋或面向亮處保持雙眼完整入鏡，即可自動打卡", font=self.f_small, fill=INK_SOFT)
        elif has_face:
            tag_col = MATCHA if is_registered else KITSUNE
            draw.rounded_rectangle([18, 634, 28, 706], radius=4, fill=tag_col)
            id_text = f"{match_name}（{match_code}）" if is_registered else "未建檔訪客（可在網頁或按 R 建檔）"
            draw.text((38, 644), f"辨識對象：{id_text}", font=self.f_med, fill=tag_col)
            m_rgb = WASHI_EXPR_RGB.get(mood_key, INDIGO)
            draw.text(
                (38, 676),
                f"偵測心情：{mood_zh}（信心 {mood_conf * 100:.0f}%）   點一下鏡頭即可放大並立即簽到",
                font=self.f_small,
                fill=m_rgb,
            )
        else:
            draw.rounded_rectangle([18, 634, 28, 706], radius=4, fill=INDIGO)
            draw.text((38, 644), "等待同學進入鏡頭範圍……", font=self.f_med, fill=INDIGO)
            draw.text((38, 676), "點一下鏡頭畫面可放大並拍照簽到（亦支援正臉注視 1 秒自動打卡）", font=self.f_small, fill=INK_SOFT)

        draw.text((756, 104), "AI來點名 · 小K 智慧助教（眼神與情緒互動）", font=self.f_med, fill=INDIGO)
        draw.line([(756, 134), (1244, 134)], fill=BORDER, width=1)

        bx1, by1, bx2, by2 = 990, 152, 1244, 368
        draw.rounded_rectangle([bx1, by1, bx2, by2], radius=14, fill=WASHI_BG, outline=BORDER_STRONG, width=2)
        draw.polygon([(bx1 + 2, 248), (bx1 - 14, 260), (bx1 + 2, 272)], fill=WASHI_BG)
        draw.line([(bx1, 248), (bx1 - 14, 260), (bx1, 272)], fill=BORDER_STRONG, width=2)

        if not cam_present:
            status_lbl = "狀態：等待攝影機"
            disp_bubble = "目前找不到鏡頭耶～\n請檢查 USB 2.0 接線\n是否已經插穩喔！"
            lbl_col = SHU
        elif cam_warning and not has_face:
            status_lbl = "狀態：畫面過暗提醒"
            disp_bubble = "鏡頭畫面暗暗的，\n是不是鏡頭蓋還沒打開\n或光線太暗呢？"
            lbl_col = KITSUNE
        elif has_face:
            status_lbl = f"狀態：{mood_zh}"
            disp_bubble = bubble_text
            lbl_col = WASHI_EXPR_RGB.get(mood_key, INDIGO)
        else:
            status_lbl = "狀態：待機迎賓"
            disp_bubble = bubble_text
            lbl_col = INDIGO

        draw.text((1008, 168), status_lbl, font=self.f_med, fill=lbl_col)
        wrapped = self._wrap_text(draw, disp_bubble, self.f_body, max_w=212)
        line_h = 27
        text_area_top = 204
        text_area_h = (by2 - 12) - text_area_top
        total_h = min(len(wrapped), 5) * line_h
        start_y = text_area_top + max(0, (text_area_h - total_h) // 2)
        for idx, wline in enumerate(wrapped[:5]):
            draw.text((1008, start_y + idx * line_h), wline, font=self.f_body, fill=INK)

        draw.text((756, 396), f"R：快速建檔  |  Space：拍照  |  Web：{self._cached_board_ip}:8000", font=self.f_small, fill=INK_SOFT)

        total = stats.get("total_checkins", 0)
        ontime = stats.get("ontime", 0)
        late = stats.get("late", 0)
        reg = stats.get("registered_students", 0)
        draw.text((756, 460), f"今日打卡（已簽 {total} | 準時 {ontime} | 遲到 {late} | 建檔 {reg} 人）", font=self.f_med, fill=INDIGO)
        draw.line([(754, 492), (1246, 492)], fill=BORDER, width=1)

        if latest:
            draw.text((756, 506), "最新打卡照片與紀錄：", font=self.f_small, fill=INK_SOFT)
            draw.rounded_rectangle([752, 542, 948, 690], radius=8, outline=BORDER_STRONG, width=2)
            st = latest.get("status", "")
            st_col = MATCHA if st == "準時" else (KITSUNE if st == "訪客打卡" else SHU)
            draw.text((964, 544), f"{latest.get('student_name', '')} ({latest.get('student_code', '')})", font=self.f_med, fill=INK)
            draw.text((964, 576), f"狀態：{st}", font=self.f_body, fill=st_col)
            draw.text((964, 604), f"心情：{latest.get('mood_zh', '')} ({float(latest.get('mood_conf', 0)) * 100:.0f}%)", font=self.f_body, fill=INDIGO)
            draw.text((964, 634), f"時間：{latest.get('checkin_time', '')[-8:]}", font=self.f_body, fill=INK_SOFT)
            draw.text((964, 664), f"日期：{latest.get('date_str', '')}", font=self.f_small, fill=INK_SOFT)
        else:
            empty_msg = "尚無打卡紀錄，請站在攝影機前完成第一筆打卡！"
            ew = draw.textlength(empty_msg, font=self.f_body)
            draw.text((738 + (524 - ew) / 2, 584), empty_msg, font=self.f_body, fill=INK_SOFT)

        chrome_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        if latest:
            th_bgr = self._get_cached_thumb(latest, photos_dir)
            if th_bgr is not None:
                chrome_bgr[544:688, 754:946] = th_bgr
        return chrome_bgr

    def render_frame(
        self,
        cam_frame: Optional[np.ndarray],
        face_row: Optional[np.ndarray],
        match_name: str,
        match_code: str,
        is_registered: bool,
        mood_key: str,
        mood_zh: str,
        mood_conf: float,
        hold_progress: float,
        bubble_text: str,
        settings: Dict[str, str],
        stats: Dict[str, Any],
        recent_records: List[Dict[str, Any]],
        photos_dir: Path,
        telemetry_text: str,
        cam_warning: str = "",
        fps: float = 0.0,
        tracked_faces: Optional[List[Dict[str, Any]]] = None,
    ) -> np.ndarray:
        now_t = time.time()
        if (now_t - self._last_ip_check_ts) >= 5.0:
            self._cached_board_ip = get_board_ip()
            self._last_ip_check_ts = now_t
        cam_present = cam_frame is not None
        has_face = (face_row is not None) or bool(tracked_faces)
        latest = recent_records[0] if recent_records else None

        gx, gy = 0.0, 0.0
        if face_row is not None and cam_frame is not None:
            fh, fw = cam_frame.shape[:2]
            fcx = (face_row[0] + face_row[2] * 0.5) / max(1.0, float(fw))
            fcy = (face_row[1] + face_row[3] * 0.5) / max(1.0, float(fh))
            gx = max(-1.0, min(1.0, (fcx - 0.5) * 2.2))
            gy = max(-1.0, min(1.0, (fcy - 0.5) * 2.2))

        course_name = settings.get("course_name", "AI來點名")
        cutoff = settings.get("cutoff_time", "09:10")
        ckey = (
            cam_present,
            has_face,
            match_name if has_face else "",
            match_code if has_face else "",
            is_registered if has_face else False,
            mood_key if has_face else "",
            int(round(mood_conf * 10)) if has_face else 0,
            bubble_text,
            course_name,
            cutoff,
            stats.get("total_checkins", 0),
            stats.get("ontime", 0),
            stats.get("late", 0),
            stats.get("registered_students", 0),
            latest.get("id") if latest else None,
            latest.get("card_photo") if latest else "",
            cam_warning,
            self._cached_board_ip,
        )
        chrome_rebuilt = False
        if self._chrome_bgr is None or ckey != self._chrome_key:
            self._chrome_bgr = self._rebuild_chrome(
                cam_present=cam_present,
                has_face=has_face,
                match_name=match_name,
                match_code=match_code,
                is_registered=is_registered,
                mood_key=mood_key,
                mood_zh=mood_zh,
                mood_conf=mood_conf,
                bubble_text=bubble_text,
                settings=settings,
                stats=stats,
                latest=latest,
                photos_dir=photos_dir,
                cam_warning=cam_warning,
            )
            self._chrome_key = ckey
            chrome_rebuilt = True

        now_sec = int(now_t)
        clock_key = (now_sec, int(round(fps)), cam_present, cutoff, telemetry_text)
        if chrome_rebuilt or clock_key != self._clock_key:
            self._update_clock_patch(
                cam_present=cam_present,
                cutoff=cutoff,
                telemetry_text=telemetry_text,
                fps=fps,
                now_str=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
            self._clock_key = clock_key

        effective_mood = "sad" if (not cam_present or cam_warning) and not has_face else mood_key
        avatar_key = (
            effective_mood,
            has_face,
            int(round(hold_progress * 20)),
            int(round(gx * 5)),
            int(round(gy * 5)),
        )
        av_throttle = 0.12 if hold_progress > 0.02 else 0.35
        if (
            chrome_rebuilt
            or avatar_key != self._avatar_key
            or (now_t - self._last_avatar_ts) >= av_throttle
        ):
            self._update_avatar_patch(
                effective_mood=effective_mood,
                has_face=has_face,
                gx=gx,
                gy=gy,
                hold_progress=hold_progress,
                now_t=now_t,
            )
            self._avatar_key = avatar_key
            self._last_avatar_ts = now_t

        canvas = self._chrome_bgr.copy()
        if cam_frame is not None:
            cam_x1, cam_y1, cam_w, cam_h = 28, 102, 684, 510
            fh, fw = cam_frame.shape[:2]
            disp_cam = cv2.resize(cam_frame, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)
            if tracked_faces is None and face_row is not None:
                faces_to_draw = [{
                    "face_row": face_row,
                    "name": match_name,
                    "code": match_code,
                    "status_text": "已建檔" if is_registered else "訪客",
                    "status_kind": "ontime" if is_registered else "guest",
                    "mood_key": mood_key,
                    "mood_zh": mood_zh,
                    "mood_conf": mood_conf,
                    "hold_progress": hold_progress,
                    "just_checked_in": False,
                }]
            else:
                faces_to_draw = tracked_faces or []

            self.draw_faces_on_camera(
                disp_cam,
                src_shape=(fh, fw),
                tracked_faces=faces_to_draw,
                flash_active=(now_t < self._flash_until),
                cam_warning=cam_warning,
                big_font=False,
            )
            canvas[cam_y1:cam_y1 + cam_h, cam_x1:cam_x1 + cam_w] = disp_cam

        return canvas

    def save_checkin_photos(
        self,
        frame_bgr: np.ndarray,
        photos_dir: Path,
        student_code: str,
        student_name: str,
        checkin_time_str: str,
        status: str,
        mood_zh: str,
        mood_conf: float,
    ) -> Tuple[str, str]:
        photos_dir.mkdir(parents=True, exist_ok=True)
        stamp = checkin_time_str.replace("-", "").replace(":", "").replace(" ", "_")
        safe_code = "".join(c for c in student_code if c.isalnum() or c in ("_", "-")) or "GUEST"
        raw_name = f"raw_{stamp}_{safe_code}.jpg"
        card_name = f"card_{stamp}_{safe_code}.jpg"

        cv2.imwrite(str(photos_dir / raw_name), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

        h, w = frame_bgr.shape[:2]
        banner_h = 86
        card_rgb = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
        card_rgb[:h, :] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        card_rgb[h:, :] = WASHI_BG

        pil_card = Image.fromarray(card_rgb)
        if self._icon_56 is not None:
            pil_card.paste(self._icon_56, (16, h + 16), self._icon_56)

        draw = ImageDraw.Draw(pil_card)
        draw.rectangle([0, h, w, h + 4], fill=INDIGO)
        tx = 84 if self._icon_56 is not None else 18
        st_col = MATCHA if status == "準時" else (KITSUNE if status == "訪客打卡" else SHU)
        draw.text((tx, h + 14), f"{student_name} ({student_code})  ·  {status}", font=self.f_med, fill=st_col)
        draw.text(
            (tx, h + 48),
            f"AI來點名  |  {checkin_time_str}  |  心情：{mood_zh} ({mood_conf * 100:.0f}%)",
            font=self.f_small,
            fill=INK_SOFT,
        )
        out_bgr = cv2.cvtColor(np.asarray(pil_card), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(photos_dir / card_name), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return raw_name, card_name

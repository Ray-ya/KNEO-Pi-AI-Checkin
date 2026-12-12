import datetime
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PHOTOS_DIR = BASE_DIR / "photos"
MODELS_DIR = BASE_DIR / "models"
FACES_DIR = DATA_DIR / "faces"
DB_PATH = DATA_DIR / "checkin.db"

_DB_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    sample_count INTEGER DEFAULT 0,
                    thumb_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER,
                    student_code TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    checkin_time TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    status TEXT NOT NULL,
                    mood_key TEXT NOT NULL,
                    mood_zh TEXT NOT NULL,
                    mood_conf REAL DEFAULT 0.0,
                    raw_photo TEXT NOT NULL,
                    card_photo TEXT NOT NULL,
                    note TEXT DEFAULT ''
                )
                """
            )
            defaults = {
                "course_name": "AI來點名",
                "cutoff_time": "09:10",
                "cooldown_sec": "20",
                "strict_liveness": "0",
                "match_threshold": "0.46",
            }
            for k, v in defaults.items():
                cur.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v)
                )
            conn.commit()
        finally:
            conn.close()


def get_settings() -> Dict[str, str]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            return {r["key"]: r["value"] for r in rows}
        finally:
            conn.close()


def set_setting(key: str, value: str) -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
            conn.commit()
        finally:
            conn.close()


def create_student(name: Optional[str] = None, student_code: Optional[str] = None) -> Dict[str, Any]:
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.cursor()
            row = cur.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM students").fetchone()
            next_id = int(row["next_id"])
            if not student_code:
                student_code = f"S{next_id:03d}"
            if not name:
                name = f"同學 #{next_id:02d}"
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cur.execute(
                "INSERT INTO students (student_code, name, sample_count, thumb_path, created_at) "
                "VALUES (?, ?, 0, '', ?)",
                (student_code, name, now_str),
            )
            sid = cur.lastrowid
            conn.commit()
            return {
                "id": sid,
                "student_code": student_code,
                "name": name,
                "sample_count": 0,
                "thumb_path": "",
                "created_at": now_str,
            }
        finally:
            conn.close()


def update_student_samples(student_id: int, sample_count: int, thumb_path: str) -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE students SET sample_count = ?, thumb_path = ? WHERE id = ?",
                (sample_count, thumb_path, student_id),
            )
            conn.commit()
        finally:
            conn.close()


def rename_student(student_id: int, name: str, student_code: Optional[str] = None) -> bool:
    with _DB_LOCK:
        conn = _connect()
        try:
            if student_code:
                cur = conn.execute(
                    "UPDATE students SET name = ?, student_code = ? WHERE id = ?",
                    (name, student_code, student_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE students SET name = ? WHERE id = ?",
                    (name, student_id),
                )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def get_student(student_id: int) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            r = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
            return dict(r) if r else None
        finally:
            conn.close()


def list_students() -> List[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute("SELECT * FROM students ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def delete_student(student_id: int) -> bool:
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def delete_record(record_id: int) -> bool:
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def compute_attendance_status(now: datetime.datetime, cutoff_str: str, is_registered: bool) -> str:
    if not is_registered:
        return "訪客打卡"
    try:
        hh, mm = map(int, cutoff_str.strip().split(":"))
        cutoff_dt = now.replace(hour=hh, minute=mm, second=59, microsecond=0)
        return "準時" if now <= cutoff_dt else "遲到"
    except Exception:
        return "準時"


def insert_record(
    student_id: Optional[int],
    student_code: str,
    student_name: str,
    checkin_dt: datetime.datetime,
    status: str,
    mood_key: str,
    mood_zh: str,
    mood_conf: float,
    raw_photo: str,
    card_photo: str,
    note: str = "",
) -> int:
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO records (
                    student_id, student_code, student_name, checkin_time, date_str,
                    status, mood_key, mood_zh, mood_conf, raw_photo, card_photo, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    student_code,
                    student_name,
                    checkin_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    checkin_dt.strftime("%Y-%m-%d"),
                    status,
                    mood_key,
                    mood_zh,
                    float(mood_conf),
                    os.path.basename(raw_photo),
                    os.path.basename(card_photo),
                    note,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()


def get_records(date_str: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            if date_str:
                rows = conn.execute(
                    "SELECT * FROM records WHERE date_str = ? ORDER BY id DESC LIMIT ?",
                    (date_str, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM records ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def get_today_stats(date_str: Optional[str] = None) -> Dict[str, Any]:
    if not date_str:
        date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT status, mood_zh, mood_key FROM records WHERE date_str = ?",
                (date_str,),
            ).fetchall()
            total = len(rows)
            ontime = sum(1 for r in rows if r["status"] == "準時")
            late = sum(1 for r in rows if r["status"] == "遲到")
            guest = sum(1 for r in rows if r["status"] == "訪客打卡")
            mood_counts: Dict[str, int] = {}
            for r in rows:
                mz = r["mood_zh"]
                mood_counts[mz] = mood_counts.get(mz, 0) + 1
            student_total = conn.execute("SELECT COUNT(*) AS c FROM students").fetchone()["c"]
            return {
                "date": date_str,
                "total_checkins": total,
                "ontime": ontime,
                "late": late,
                "guest": guest,
                "registered_students": int(student_total),
                "mood_counts": mood_counts,
            }
        finally:
            conn.close()

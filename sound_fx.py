import math
import shutil
import struct
import subprocess
import threading
import wave
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _write_chime_wav(path: Path, notes_hz: list[tuple[float, float]]) -> None:
    sample_rate = 22050
    frames = bytearray()
    for freq, dur in notes_hz:
        n_samples = int(sample_rate * dur)
        for i in range(n_samples):
            t = i / sample_rate
            env = min(1.0, t / 0.015) * math.exp(-5.0 * t / max(dur, 0.05))
            val = 0.35 * env * (
                math.sin(2.0 * math.pi * freq * t)
                + 0.25 * math.sin(4.0 * math.pi * freq * t)
            )
            sample = max(-32767, min(32767, int(val * 32767)))
            frames.extend(struct.pack("<h", sample))

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def ensure_assets() -> None:
    checkin_wav = ASSETS_DIR / "checkin_ok.wav"
    register_wav = ASSETS_DIR / "register_ok.wav"
    if not checkin_wav.exists():
        _write_chime_wav(checkin_wav, [(523.25, 0.11), (659.25, 0.11), (783.99, 0.22)])
    if not register_wav.exists():
        _write_chime_wav(register_wav, [(587.33, 0.12), (880.00, 0.24)])


def play_sound(kind: str = "checkin") -> None:
    ensure_assets()
    wav_path = ASSETS_DIR / ("checkin_ok.wav" if kind == "checkin" else "register_ok.wav")
    player = shutil.which("aplay") or shutil.which("paplay")
    if not player or not wav_path.exists():
        return

    def _run() -> None:
        try:
            cmd = [player, "-q", str(wav_path)] if player.endswith("aplay") else [player, str(wav_path)]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()

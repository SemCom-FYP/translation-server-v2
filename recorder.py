# coding: utf-8
"""
Opt-in (--save-audio): keep each utterance, so that two recognisers can be
compared on the same sound. This stores people's voices: only record people who
have agreed, and delete the folder when you are done.

    recordings/<time>_<n>_<lang>_<name>.wav   what the recogniser was given
    recordings/manifest.tsv                   file, language, reference, live text

Fill in the "reference" column with what was really said, for example to check how well speech is recognised.
"""

import re
import threading
import time
import wave
from pathlib import Path

import numpy as np

HEADER = "file\tlang\treference\tlive_text\n"


def _safe(text: str, default: str) -> str:
    """Names and language codes come from the network: never let them shape a path."""
    return re.sub(r"[^\w-]", "", text or "")[:24] or default


class Recorder:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.manifest = self.folder / "manifest.tsv"
        if not self.manifest.exists():
            self.manifest.write_text(HEADER, encoding="utf-8")
        self.count = 0
        self._lock = threading.Lock()

    def save(self, name: str, lang: str, audio: np.ndarray, live_text: str) -> str:
        with self._lock:
            self.count += 1
            lang = _safe(lang, "und")
            file = (f"{time.strftime('%Y%m%d-%H%M%S')}_{self.count:03d}_{lang}_"
                    f"{_safe(name, 'speaker')}.wav")
            write_wav(self.folder / file, audio)
            live = " ".join(live_text.split())          # no tabs or new lines
            with self.manifest.open("a", encoding="utf-8") as f:
                f.write(f"{file}\t{lang}\t\t{live}\n")
        return file


def write_wav(path, audio: np.ndarray, rate: int = 24000):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())

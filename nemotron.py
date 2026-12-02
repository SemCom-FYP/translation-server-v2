# coding: utf-8
"""
Nemotron 3.5 ASR Streaming 0.6B, run by NeMo-Speech.cpp.

It is run by NeMo-Speech.cpp (no PyTorch): this module starts `nemo-speech serve`
on a private local port and talks to its live WebSocket. Audio is streamed in
as it is spoken and text comes back on its own:

    asr.start() / asr.check() / asr.stop()
    session = await asr.open(lang, on_text)   per utterance
    await session.send(pcm)                   float32, 24 kHz
    await session.finish() -> str             the final transcript
    session.text                              the transcript so far
    on_text(new_piece)                        called as text arrives
"""

import asyncio
import atexit
import ctypes
import json
import logging
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from aiohttp import ClientError, ClientSession, WSMsgType

log = logging.getLogger("nemotron.asr")

RATE = 24000
BINARY = Path.home() / ".local/share/nemo-speech/bin/nemo-speech"
MODEL = Path.home() / "models/nemotron/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"

# Our code -> the model's. The model card calls the first group "transcription
# ready" and the second "broad coverage". Left out: languages it says need
# fine-tuning first, and any the translator has no code for here.
LOCALES = {
    "eng": "en-US", "spa": "es-ES", "fra": "fr-FR", "ita": "it-IT", "por": "pt-BR",
    "nld": "nl-NL", "deu": "de-DE", "tur": "tr-TR", "rus": "ru-RU", "arb": "ar-AR",
    "hin": "hi-IN", "jpn": "ja-JP", "kor": "ko-KR", "vie": "vi-VN", "ukr": "uk-UA",
    "pol": "pl-PL", "swe": "sv-SE", "ces": "cs-CZ", "dan": "da-DK", "bul": "bg-BG",
    "fin": "fi-FI", "hrv": "hr-HR", "slk": "sk-SK", "cmn": "zh-CN", "hun": "hu-HU",
    "ron": "ro-RO", "est": "et-EE",
}
_LANGUAGE_TAG = re.compile(r"\s*<[a-z]{2,3}-[A-Z]{2}>")       # added with "auto"


def _die_with_parent():
    """Linux: stop nemo-speech if the server is killed without a chance to tidy up."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)                 # PR_SET_PDEATHSIG


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _join(*parts) -> str:
    return " ".join(p.strip() for p in parts if p.strip())


class Session:
    """One utterance on one WebSocket."""

    def __init__(self, ws, on_text):
        self.ws, self.on_text = ws, on_text
        self._finals, self._partial = "", ""
        self._committed = False
        self._reader = asyncio.create_task(self._read())

    @property
    def text(self) -> str:
        return _LANGUAGE_TAG.sub("", _join(self._finals, self._partial))

    async def _read(self):
        async for message in self.ws:
            if message.type != WSMsgType.TEXT:
                break
            event = json.loads(message.data)
            kind = event.get("type", "")
            if kind.endswith("transcription.delta"):
                piece = event.get("delta", "")
                self._partial += piece
                self._tell(piece)
            elif kind.endswith("transcription.completed"):
                # the final text replaces the partial one (it may add punctuation)
                self._finals = _join(self._finals, event.get("transcript", ""))
                self._partial = ""
            elif kind == "input_audio_buffer.committed":
                self._committed = True                          # sent after the final
                return
            elif kind == "error":
                raise RuntimeError(f"nemo-speech: {event.get('code')}: {event.get('message')}")

    def _tell(self, piece):
        if piece and self.on_text:
            try:
                self.on_text(piece)
            except Exception:
                log.exception("could not handle recognised text")

    def _check(self):
        if self._reader.done():
            self._reader.result()                               # raises the server's error
            raise RuntimeError("nemo-speech closed the connection")

    async def send(self, pcm: np.ndarray):
        self._check()
        await self.ws.send_bytes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())

    async def finish(self, timeout: float = 20.0) -> str:
        try:
            self._check()
            await self.ws.send_json({"type": "input_audio_buffer.commit"})
            await asyncio.wait_for(asyncio.shield(self._reader), timeout)
            if not self._committed:
                raise RuntimeError("nemo-speech closed the connection before finishing")
            return self.text
        finally:
            await self.close()

    async def close(self):
        self._reader.cancel()
        await asyncio.gather(self._reader, return_exceptions=True)
        await self.ws.close()


class NemotronASR:
    streaming = True
    languages = tuple(LOCALES)

    def __init__(self, binary=BINARY, model=MODEL, device: str = "cuda", right_context: int = 6,
                 auto_language: bool = False, log_path=None):
        self.binary, self.model = Path(binary), Path(model)
        self.device, self.right_context = device, right_context
        self.auto_language = auto_language
        self.log_path = Path(log_path or Path(__file__).with_name("nemo-speech.log"))
        self.process = None
        self.port = None
        self._http = None

    # ── the nemo-speech process ──────────────────────────────────────────────

    def command(self):
        return [str(self.binary), "serve", "--asr-model", str(self.model),
                "--host", "127.0.0.1", "--port", str(self.port), "--no-ui",
                "--device", self.device,
                "--asr.streaming.rnnt_right_context", str(self.right_context)]

    def start(self, timeout: float = 300.0):
        for path, what in ((self.binary, "NeMo-Speech.cpp"), (self.model, "the Nemotron model")):
            if not path.is_file():
                raise RuntimeError(f"{what} not found at {path}; see README.md, Setup")
        self.port = _free_port()
        with open(self.log_path, "w") as out:
            self.process = subprocess.Popen(
                self.command(), stdout=out, stderr=subprocess.STDOUT,
                preexec_fn=_die_with_parent if sys.platform == "linux" else None)
        atexit.register(self.stop)
        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-1500:]
                raise RuntimeError(f"nemo-speech stopped while starting:\n{tail}")
            try:
                with local.open(f"http://127.0.0.1:{self.port}/v1/models", timeout=5):
                    return
            except OSError:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"nemo-speech did not become ready; see {self.log_path}")

    def stop(self):
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    # ── recognising ──────────────────────────────────────────────────────────

    async def open(self, lang, on_text=None) -> Session:
        if self._http is None or self._http.closed:
            self._http = ClientSession()
        locale = "auto" if self.auto_language else LOCALES[lang]
        try:
            ws = await self._http.ws_connect(
                f"ws://127.0.0.1:{self.port}/v1/audio/transcriptions/realtime", timeout=10)
            await ws.send_json({"type": "session.update",
                                "session": {"sample_rate": RATE, "language": locale}})
        except (ClientError, asyncio.TimeoutError, ConnectionError) as exc:
            raise RuntimeError(f"cannot reach nemo-speech ({exc}); see {self.log_path}") from exc
        return Session(ws, on_text)

    async def close(self):
        if self._http is not None:
            await self._http.close()
            self._http = None

    def check(self):
        """Prove at startup that a whole session works."""
        async def run():
            session = await self.open("eng")
            await session.send(np.zeros(RATE, np.float32))
            await session.finish()
            await self.close()

        asyncio.run(run())

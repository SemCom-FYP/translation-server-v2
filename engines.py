# coding: utf-8
"""
The translator and the voice, and mock stand-ins for all three stages. (The
recogniser, Nemotron, is in nemotron.py.)

    mt.translate(text, src, tgt) -> str                      (blocking)
    tts.speak(text, lang, emit, cancelled)   emit(float32 @ 24 kHz) per piece
    tts.languages
"""

import asyncio
import logging
import threading
import time
from pathlib import Path

import numpy as np

from .languages import NLLB, SOURCE_LANGS, SUPERTONIC

log = logging.getLogger("nemotron.engines")


class NLLBTranslator:
    """NLLB-200 through CTranslate2: int8 weights, with float16 compute on the GPU.
    The model's licence is CC-BY-NC 4.0 (non-commercial)."""

    def __init__(self, ct2_dir: str, tokenizer_name: str, device: str = "cpu", threads: int = 4):
        import ctranslate2
        from transformers import AutoTokenizer
        if not Path(ct2_dir).is_dir():
            raise RuntimeError(f"{ct2_dir} not found: run setup_wsl.sh to convert the model")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.translator = ctranslate2.Translator(
            ct2_dir, device=device, compute_type="int8" if device == "cpu" else "int8_float16",
            intra_threads=threads)
        self._lock = threading.Lock()       # the tokenizer's src_lang is shared state

    def translate(self, text: str, src: str, tgt: str) -> str:
        with self._lock:
            self.tokenizer.src_lang = NLLB[src]
            tokens = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(text))
            result = self.translator.translate_batch(
                [tokens], target_prefix=[[NLLB[tgt]]], beam_size=2,
                max_decoding_length=256, no_repeat_ngram_size=4)
            output = result[0].hypotheses[0][1:]            # drop the language token
            return self.tokenizer.decode(
                self.tokenizer.convert_tokens_to_ids(output), skip_special_tokens=True).strip()


class SupertonicTTS:
    """Supertonic 3 on the CPU through ONNX Runtime: 31 languages, no GPU memory.
    Model licence: OpenRAIL-M (use restrictions). Downloads itself on first use.
    It makes a whole sentence at once, so emit() is called once."""

    def __init__(self, voice: str = "F1", steps: int = 8, speed: float = 1.05):
        from supertonic import TTS

        self.tts = TTS(model="supertonic-3", auto_download=True)
        if voice not in self.tts.voice_style_names:
            raise RuntimeError(f"no Supertonic voice {voice!r}; choose from "
                               f"{', '.join(sorted(self.tts.voice_style_names))}")
        self.style = self.tts.get_voice_style(voice)
        self.steps, self.speed = steps, speed
        self.languages = tuple(sorted(SUPERTONIC))

    def speak(self, text: str, lang: str, emit, cancelled):
        from scipy.signal import resample_poly

        if cancelled():
            return
        valid, unknown = self.tts.model.text_processor.validate_text(text)
        if not valid:                   # it refuses the whole text over one such character
            log.warning("Supertonic cannot read %s; left out", " ".join(map(repr, unknown)))
            text = "".join(c for c in text if c not in unknown)
        if not any(c.isalnum() for c in text):
            return
        wav, _ = self.tts.synthesize(text, voice_style=self.style, lang=SUPERTONIC[lang],
                                     total_steps=self.steps, speed=self.speed)
        rate = int(self.tts.sample_rate)
        common = int(np.gcd(rate, 24000))
        pcm = resample_poly(wav.reshape(-1), 24000 // common, rate // common).astype(np.float32)
        if not cancelled():
            emit(np.clip(pcm, -1.0, 1.0))


# ── mocks: test the server without any model ─────────────────────────────────

class MockSession:
    """Writes "test sentence N." for every second of audio it is given."""

    def __init__(self, on_text):
        self.on_text, self.samples, self.said = on_text, 0, 0
        self._text = ""

    @property
    def text(self):
        return self._text

    async def send(self, pcm):
        self.samples += len(pcm)
        while self.samples >= (self.said + 1) * 24000:
            self.said += 1
            piece = f"test sentence {self.said}. "
            self._text += piece
            if self.on_text:
                self.on_text(piece)

    async def finish(self):
        return self._text.strip()

    async def close(self):
        pass


class MockASR:
    streaming = True
    languages = SOURCE_LANGS

    async def open(self, lang, on_text=None):
        await asyncio.sleep(0)
        return MockSession(on_text)


class MockMT:
    def translate(self, text, src, tgt):
        return f"[{src}->{tgt}] {text}"


class MockTTS:
    languages = tuple(sorted(SUPERTONIC))

    def speak(self, text, lang, emit, cancelled):
        t = np.arange(4800) / 24000
        for _ in range(4):
            if cancelled():
                return
            emit((0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
            time.sleep(0.02)

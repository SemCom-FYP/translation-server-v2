# coding: utf-8
"""
One speaker's voice through the stages.

    audio -> noise filter -> Nemotron (streams text back while the person speaks)
          -> sentences -> translate (once per target language)
          -> voice (once per language) -> every listener who wants that language

Recognition and speaking run in separate tasks, so a long translation being
spoken never stops the server from listening.
"""

import asyncio
import itertools
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import text as textlib
from .vad import Segmenter

log = logging.getLogger("nemotron.pipeline")

MAX_PENDING_SENTENCES = 4


class Models:
    """The three engines, and a thread each for translating and for speaking."""

    def __init__(self, asr, mt, tts):
        self.asr, self.mt, self.tts = asr, mt, tts
        self.recorder = None                # set by --save-audio
        self.translate_pool = ThreadPoolExecutor(1, thread_name_prefix="translate")
        self.voice_pool = ThreadPoolExecutor(1, thread_name_prefix="voice")

    async def run(self, pool, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)


class SpeakerPipeline:
    """`room` provides:
        targets(speaker) -> {language: [listeners]}
        send_text(listener, kind, **fields)
        send_voice(speaker, listener, pcm | None, t_ms)    None = sentence over
    """

    def __init__(self, models: Models, room, speaker, vad, **vad_options):
        self.models, self.room, self.speaker = models, room, speaker
        self.segmenter = Segmenter(vad, **vad_options)
        self.audio: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self.sentences: asyncio.Queue = asyncio.Queue()
        self.ids = itertools.count(1)
        self.closed = False
        self.session = None
        self._new_utterance()
        self.tasks = [asyncio.create_task(self._recognise()), asyncio.create_task(self._speak())]

    def _new_utterance(self):
        if self.session is not None:            # left over after an error
            asyncio.create_task(self.session.close())
        self.session = None                     # the recogniser's connection
        self.failed = False                     # ignore the rest of a broken utterance
        self.raw = ""
        self.heard_audio = []       # the utterance so far, kept only when recording
        self.consumed = 0           # characters of the cleaned transcript already queued
        self.t_ms = None

    def feed(self, pcm: np.ndarray, t_ms: int):
        if not self.closed:
            try:
                self.audio.put_nowait((pcm, t_ms))
            except asyncio.QueueFull:
                pass                # far behind: drop audio rather than grow without limit

    async def close(self):
        self.closed = True
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.session is not None:
            await self.session.close()
            self.session = None

    async def _recognise(self):
        while True:
            pcm, t_ms = await self.audio.get()
            try:
                events = self.segmenter.push(pcm)
            except Exception:
                log.exception("[%s] the noise filter failed", self.speaker.name)
                continue
            for kind, value in events:
                try:
                    if kind == "audio":
                        await self._hear(value, t_ms)
                    else:
                        await self._end_of_speech()
                except Exception:
                    log.exception("[%s] recognition failed", self.speaker.name)
                    if kind == "audio":
                        self.failed = True      # skip the rest of this utterance
                    await self._report("asr_error",
                                       "speech recognition failed; see the server log")

    async def _hear(self, audio, t_ms):
        if self.t_ms is None:
            self.t_ms = t_ms
            log.info("[%s] 1 speech detected", self.speaker.name)
        if self.models.recorder:
            self.heard_audio.append(audio)
        if self.failed:
            return
        if self.session is None:
            self.session = await self.models.asr.open(self.speaker.speaks, self._on_text)
        await self.session.send(audio)

    async def _end_of_speech(self):
        log.info("[%s] 1 speech ended", self.speaker.name)
        try:
            if not self.failed:
                await self._finish()
            self._record()
        finally:
            self._new_utterance()       # even after an error: the next one starts clean

    def _record(self):
        if not (self.models.recorder and self.heard_audio):
            return
        try:
            file = self.models.recorder.save(
                self.speaker.name, self.speaker.speaks, np.concatenate(self.heard_audio),
                textlib.clean(self.raw))
            log.info("[%s] recorded %s", self.speaker.name, file)
        except OSError:
            log.exception("could not save the recording")

    def _on_text(self, piece):
        """The recogniser has written more."""
        if self.session is None:
            return
        log.info("[%s] 2 ASR partial (%s): %r", self.speaker.name,
                 self.speaker.speaks or "?", piece)
        self._revise(self.session.text)
        self._queue_sentences(final=False)

    def _revise(self, raw):
        """Take the newest transcript, which may have changed punctuation in text
        already passed on."""
        cleaned, done = textlib.clean(raw), textlib.clean(self.raw)[:self.consumed]
        if not cleaned.startswith(done):
            self.consumed = textlib.align(cleaned, done)
        self.raw = raw

    async def _finish(self):
        if self.session is None:
            return
        started = time.perf_counter()
        final = await self.session.finish()
        log.info("[%s] 2 ASR final (%s, %.2fs after speech ended): %r", self.speaker.name,
                 self.speaker.speaks or "?", time.perf_counter() - started, final)
        self.session = None
        self._revise(final)
        self._queue_sentences(final=True)

    def _queue_sentences(self, final: bool):
        cleaned = textlib.clean(self.raw)
        sentences, rest = textlib.split_sentences(cleaned[self.consumed:], final)
        self.consumed = len(cleaned) - len(rest)
        for sentence in sentences:
            number = next(self.ids)
            log.info("[%s] 3 sentence #%d: %s", self.speaker.name, number, sentence)
            self.sentences.put_nowait((number, sentence, self.t_ms or 0))
        while self.sentences.qsize() > MAX_PENDING_SENTENCES:
            number, sentence, _ = self.sentences.get_nowait()
            log.warning("[%s] behind; skipping: %s", self.speaker.name, sentence)
            for listeners in self.room.targets(self.speaker).values():
                for listener in listeners:
                    asyncio.create_task(self.room.send_text(
                        listener, "dropped", speaker=self.speaker.peer_id,
                        utterance=number, reason="backlog"))

    async def _speak(self):
        while True:
            number, sentence, t_ms = await self.sentences.get()
            for lang in list(self.room.targets(self.speaker)):
                try:
                    await self._say(number, sentence, t_ms, lang)
                except Exception:
                    log.exception("[%s] translating into %s failed", self.speaker.name, lang)
                    await self._report("engine_error", "translation failed; see the server log")

    async def _say(self, number, sentence, t_ms, lang):
        models, speaker = self.models, self.speaker
        started = time.perf_counter()
        translated = await models.run(models.translate_pool, models.mt.translate,
                                      sentence, speaker.speaks, lang)
        log.info("[%s] 4 translation #%d %s -> %s (%.1fs with waiting): %s", speaker.name,
                 number, speaker.speaks, lang, time.perf_counter() - started, translated)
        translated = textlib.for_speech(translated)
        if not translated:
            log.info("[%s] #%d: nothing left to say", speaker.name, number)
            return

        def listeners():            # looked up each time: people join, leave and switch
            return self.room.targets(speaker).get(lang, [])

        async def tell(kind, final):
            for listener in listeners():
                await self.room.send_text(
                    listener, kind, speaker=speaker.peer_id, utterance=number,
                    source_text=sentence, target_text=translated, final=final)

        await tell("text", False)
        loop = asyncio.get_running_loop()
        pieces: list = []

        def work():
            started, samples = time.perf_counter(), 0

            def emit(pcm):
                nonlocal samples
                samples += len(pcm)
                pieces.append(pcm)

            models.tts.speak(translated, lang, emit, lambda: self.closed or not listeners())
            took = max(time.perf_counter() - started, 1e-6)
            log.info("[%s] 5 voice #%d %s: %.1fs of audio made in %.1fs (%.2fx real time)",
                     speaker.name, number, lang, samples / 24000, took, samples / 24000 / took)

        # A sentence's voice is sent once it is complete, so it plays without gaps.
        await loop.run_in_executor(models.voice_pool, work)
        heard = set()
        try:
            if pieces:
                pcm = np.concatenate(pieces)
                for listener in listeners():
                    heard.add(listener)
                    await self.room.send_voice(speaker, listener, pcm, t_ms)
                if heard:
                    log.info("[%s] 6 sent #%d %s to %s", speaker.name, number, lang,
                             ", ".join(sorted(x.name for x in heard)))
        finally:
            for listener in heard:
                await self.room.send_voice(speaker, listener, None, t_ms)
        await tell("utterance_end", True)

    async def _report(self, code, message):
        for listeners in self.room.targets(self.speaker).values():
            for listener in listeners:
                await self.room.send_text(listener, "error", code=code, message=message)

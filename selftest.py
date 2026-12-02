# coding: utf-8
"""Checks the server with mock models:  python -m nemotron_server.selftest"""

import asyncio
import json
import struct
import sys

import numpy as np
from aiohttp import ClientSession, WSMsgType, web

from . import engines, text
from .opus import OpusDecoder, OpusEncoder
from .pipeline import Models, SpeakerPipeline
from .server import Server
from .vad import FRAME, EnergyVAD, Segmenter

failed = 0


def check(ok, what):
    global failed
    failed += not ok
    print(("PASS " if ok else "FAIL ") + what)


class Scripted:
    """A detector that returns a prepared probability for each frame."""

    def __init__(self, values):
        self.values = iter(values)

    def __call__(self, frame):
        return next(self.values, 0.0)

    def reset(self):
        pass


def segment(probabilities):
    seg = Segmenter(Scripted(probabilities))
    return seg.push(np.ones(FRAME * len(probabilities), np.float32))


def unit_checks():
    check(segment([0.9] * 5 + [0.0] * 40) == [], "a short noise never reaches the recogniser")
    check(segment([0.5] * 60) == [], "unsure sound cannot start speech")
    events = segment([0.9] * 20 + [0.5] * 10 + [0.0] * 40)
    audio = np.concatenate([v for k, v in events if k == "audio"])
    check([v for k, v in events if k == "end"] == ["silence"], "speech ends after silence")
    check(audio.size == FRAME * 51, "all frames up to the end of the utterance are kept")
    check(np.all(audio[:FRAME * 36] == 1) and np.allclose(audio[-FRAME * 10:], 0.1),
          "speech and its margins are untouched; trailing noise is turned down")

    check(text.clean("Speaker 0: Hello there. [Silence]") == "Hello there.", "labels, tags removed")
    check(text.clean('[{"Speaker":0,"Content":"Hi."}]') == "Hi.", "JSON-shaped output handled")
    check(text.clean("[Noise]") == "", "noise-only output is empty")
    check(text.split_sentences("One. Two 3.", False) == (["One."], "Two 3."), "waits at a final dot")
    check(text.split_sentences("你好。再见", True) == (["你好。", "再见"], ""), "CJK sentences")
    check("Hello there. Next"[text.align("Hello there. Next", "Hello there"):] == " Next",
          "alignment: punctuation added by a final transcript")
    check("안녕하세요. 반가워요."[text.align("안녕하세요. 반가워요.", "안녕하세요."):] == " 반가워요.",
          "alignment: Korean")


class Script:
    """A recogniser whose every utterance follows a script: the pieces that arrive
    while speaking, then the final transcript (None = failing to finish)."""
    streaming = True
    languages = ("eng",)

    def __init__(self, plans):
        self.plans = list(plans)

    async def open(self, lang, on_text):
        plan = self.plans.pop(0)
        if plan == "no-connection":
            raise RuntimeError("cannot reach")

        class Session:
            text, sent = "", 0

            async def send(self, pcm):
                self.sent += 1
                if self.sent <= len(plan[0]):
                    self.text += plan[0][self.sent - 1]
                    on_text(plan[0][self.sent - 1])

            async def finish(self):
                if plan[1] is None:
                    raise RuntimeError("finish failed")
                self.text = plan[1]
                return plan[1]

            async def close(self):
                pass

        return Session()


class FakeRoom:
    def __init__(self):
        self.errors = []

    def targets(self, speaker):
        return {"fra": ["someone"]}

    async def send_text(self, listener, kind, **fields):
        if kind == "error":
            self.errors.append(fields["code"])


class FakeSpeaker:
    name, speaks, peer_id = "t", "eng", "t"


class Events:
    """Stands in for the noise filter: each push is one prepared event."""

    def push(self, event):
        return [event]


async def recogniser_failures():
    plans = [
        (["One two.", " Three", " four"], "One, two. Three four?"),   # final adds punctuation
        "no-connection",                                              # cannot open
        (["lost"], None),                                             # fails as speech ends
        (["After", " errors"], "After errors."),
    ]
    asr, room = Script(plans), FakeRoom()
    pipe = SpeakerPipeline(Models(asr, engines.MockMT(), engines.MockTTS()), room,
                           FakeSpeaker(), lambda f: 0.0)
    pipe.tasks[1].cancel()                  # keep the sentences in the queue to inspect them
    pipe.segmenter = Events()
    audio = ("audio", np.zeros(480, np.float32))
    for _ in plans:
        for _ in range(3):
            pipe.feed(audio, 1)
        pipe.feed(("end", "silence"), 1)
    await asyncio.sleep(0.3)
    got = []
    while not pipe.sentences.empty():
        got.append(pipe.sentences.get_nowait()[1])
    check(got == ["One two.", "Three four?", "After errors."],
          "sentences: none repeated or cut, and the next utterance works after errors")
    check(room.errors == ["asr_error", "asr_error"], "one error report per broken utterance")
    await pipe.close()


async def end_to_end():
    server = Server(Models(engines.MockASR(), engines.MockMT(), engines.MockTTS()), EnergyVAD,
                    token="t")
    runner = web.AppRunner(server.app())
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 18772).start()
    base = "http://127.0.0.1:18772/v1/conf?room=r&token=t"
    got = {"a": [], "b": [], "c": []}

    async def read(name, ws):
        async for m in ws:
            got[name].append(json.loads(m.data) if m.type == WSMsgType.TEXT else m.data)

    async with ClientSession() as http:
        socks = {}
        for name, speaks, hear in (("a", "eng", "eng"), ("b", "spa", "spa"), ("c", "eng", "")):
            socks[name] = await http.ws_connect(f"{base}&peer={name}&speaks={speaks}&hear={hear}")
        readers = [asyncio.create_task(read(n, w)) for n, w in socks.items()]
        encoder = OpusEncoder(24)
        t = np.arange(480) / 24000
        tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        for i in range(300):                        # 4 s of sound, 2 s of silence
            frame = tone if i < 200 else tone * 0
            await socks["a"].send_bytes(struct.pack("<BBHI", 85, 1, i, i * 20)
                                        + encoder.encode(frame))
            await asyncio.sleep(0.005)
        await asyncio.sleep(2)

        def voice(name, translated):
            return [d for d in got[name] if isinstance(d, bytes) and d[2] == translated]

        def events(name, kind):
            return [d for d in got[name] if isinstance(d, dict) and d["type"] == kind]

        check(len(voice("c", 0)) == 300 and not voice("c", 1), "originals pass through untouched")
        check(len(voice("b", 1)) > 20 and not voice("b", 0), "other language gets translated voice")
        ends = events("b", "utterance_end")
        check(len(ends) >= 2 and ends[0]["target_text"] == "eng- spa test sentence 1."
              and ends[0]["speaker"] == "a", "captions name the speaker and the translation")
        packet = voice("b", 1)[0] if voice("b", 1) else b""
        check(bool(packet) and OpusDecoder().decode(packet[10 + packet[3]:]).size == 480,
              "translated packets are valid 20 ms Opus")
        check(not voice("a", 1) and not events("a", "utterance_end"), "nothing returns to speaker")
        check(not any(events(n, "error") for n in got), "no errors")
        health = await (await http.get("http://127.0.0.1:18772/health")).json()
        check("cmn" in health["source_langs"] and "cmn" not in health["target_langs"]
              and "kor" in health["target_langs"],
              "health lists what can be understood and what can be spoken")

        await socks["a"].close()
        await asyncio.sleep(0.3)
        check(bool(events("b", "peer_left")), "leaving is announced")
        bad = await http.ws_connect(f"{base}&peer=z&speaks=eng&hear=cmn")
        check((await bad.receive_json())["code"] == "unsupported_language",
              "a language the voice cannot speak is refused")
        for ws in [*socks.values(), bad]:
            await ws.close()
        for task in readers:
            task.cancel()
    await runner.cleanup()


if __name__ == "__main__":
    unit_checks()
    asyncio.run(recogniser_failures())
    asyncio.run(end_to_end())
    print(f"{failed} failed" if failed else "ALL PASSED")
    sys.exit(bool(failed))

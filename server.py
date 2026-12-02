# coding: utf-8
"""
Translation server: Nemotron 3.5 ASR Streaming (speech recognition) + NLLB-200
(translation) + Supertonic 3 (voice).

    python -m nemotron_server.server            # real models
    python -m nemotron_server.server --mock     # no models, for testing

It speaks the same /health and /v1/conf protocol as translation_server and
vibevoice_server, so voice_conference_web works with it unchanged
(--translator http://host:8772).
"""

import argparse
import asyncio
import hmac
import json
import logging
import os
import struct
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from . import engines, nemotron
from .languages import normalise
from .opus import FRAME_MS, FRAME_SAMPLES, OpusDecoder, OpusEncoder
from .pipeline import Models, SpeakerPipeline
from .recorder import Recorder
from .vad import EnergyVAD, SileroVAD

log = logging.getLogger("nemotron.server")

MAX_MEMBERS = 8
_UP = struct.Struct("<BBHI")          # 'U', version, seq, t_ms
_DOWN = struct.Struct("<BBBBHI")      # 'V', version, flags, id_len, seq, t_ms


def pack_down(speaker_id, flags, seq, t_ms, opus):
    sid = speaker_id.encode()[:255]
    return _DOWN.pack(ord("V"), 1, flags, len(sid), seq & 0xFFFF, t_ms & 0xFFFFFFFF) + sid + opus


class Member:
    def __init__(self, peer_id, name, speaks, hear, ws):
        self.peer_id, self.name, self.speaks, self.hear, self.ws = peer_id, name, speaks, hear, ws
        self.lock = asyncio.Lock()
        self.decoder = None
        self.pipeline = None
        self.voices = {}              # speaker id -> translated Opus stream to this member

    async def send(self, data):
        if self.ws.closed:
            return
        async with self.lock:
            try:
                if isinstance(data, str):
                    await self.ws.send_str(data)
                else:
                    await self.ws.send_bytes(data)
            except (ConnectionError, RuntimeError):
                pass


class VoiceStream:
    """Translated PCM -> 20 ms Opus packets."""

    def __init__(self):
        self.encoder = OpusEncoder(24.0)
        self.buffer = np.zeros(0, np.float32)
        self.seq = 0
        self.sent_ms = 0

    def packets(self, speaker_id, pcm, t_ms):
        if pcm is None:               # sentence over: pad and flush
            if self.buffer.size:
                pcm = np.zeros(FRAME_SAMPLES - self.buffer.size, np.float32)
            else:
                pcm = self.buffer
        self.buffer = np.concatenate([self.buffer, pcm])
        while self.buffer.size >= FRAME_SAMPLES:
            frame, self.buffer = self.buffer[:FRAME_SAMPLES], self.buffer[FRAME_SAMPLES:]
            self.seq += 1
            self.sent_ms += FRAME_MS
            yield pack_down(speaker_id, 1, self.seq, t_ms + self.sent_ms,
                            self.encoder.encode(frame))


class Room:
    def __init__(self, source_langs):
        self.members = {}
        self.source_langs = source_langs      # what the recogniser can take

    def needs_translation(self, speaker, listener):
        return bool(listener.hear) and speaker.speaks != listener.hear

    def targets(self, speaker):
        """{language: [listeners who need this speaker translated into it]}"""
        out = {}
        if speaker.speaks in self.source_langs and self.members.get(speaker.peer_id) is speaker:
            for listener in self.members.values():
                if listener is not speaker and self.needs_translation(speaker, listener):
                    out.setdefault(listener.hear, []).append(listener)
        return out

    async def send_text(self, listener, kind, **fields):
        await listener.send(json.dumps({"type": kind, **fields}, ensure_ascii=False))

    async def send_voice(self, speaker, listener, pcm, t_ms):
        stream = listener.voices.setdefault(speaker.peer_id, VoiceStream())
        for packet in stream.packets(speaker.peer_id, pcm, t_ms):
            await listener.send(packet)

    async def explain_unsupported(self):
        """Tell listeners why someone is not being translated."""
        for speaker in self.members.values():
            if speaker.speaks in self.source_langs:
                continue
            for listener in list(self.members.values()):
                if listener is not speaker and listener.hear:
                    await self.send_text(
                        listener, "error", code="unknown_source", speaker=speaker.peer_id,
                        message=f"{speaker.name} must choose a supported 'I speak' language to "
                                "be translated; playing the original voice")


class Server:
    def __init__(self, models, make_vad, token="", vad_options=None, name="nemotron"):
        self.models, self.make_vad, self.token, self.name = models, make_vad, token, name
        self.vad_options = vad_options or {}
        self.rooms = {}

    @property
    def target_langs(self):
        return sorted(self.models.tts.languages)

    @property
    def source_langs(self):
        return sorted(self.models.asr.languages)

    def app(self):
        app = web.Application()
        if hasattr(self.models.asr, "close"):
            async def close_recogniser(_):
                await self.models.asr.close()
            app.on_cleanup.append(close_recogniser)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/conf", self.conference)
        return app

    async def health(self, request):
        return web.json_response({
            "status": "ok", "engine": self.name, "voice_clone": None,
            "target_langs": self.target_langs, "source_langs": self.source_langs,
            "conference": {n: [m.name for m in r.members.values()]
                           for n, r in self.rooms.items()}})

    def _authorised(self, request):
        if not self.token:
            return True
        given = request.query.get("token", "")
        header = request.headers.get("Authorization", "")
        if header.startswith("Bearer "):
            given = header[7:]
        return hmac.compare_digest(given.encode(), self.token.encode())

    async def conference(self, request):
        if not self._authorised(request):
            return web.Response(status=401, text="bad or missing token\n")
        q = request.query
        peer_id = q.get("peer", "")[:64]
        if not peer_id:
            return web.Response(status=400, text="peer= is required\n")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(request)
        member = Member(peer_id, (q.get("name") or peer_id)[:32], normalise(q.get("speaks")),
                        normalise(q.get("hear")) or None, ws)

        async def refuse(code, message):
            await ws.send_json({"type": "error", "code": code, "message": message})
            await ws.close()
            return ws

        if member.hear and member.hear not in self.target_langs:
            return await refuse("unsupported_language", f"this server cannot speak {member.hear!r}")
        room_name = q.get("room", "demo")[:64]
        room = self.rooms.setdefault(room_name, Room(self.source_langs))
        if peer_id in room.members:
            return await refuse("duplicate_peer", "already in the room")
        if len(room.members) >= MAX_MEMBERS:
            return await refuse("room_full", "the room is full")

        others = list(room.members.values())
        room.members[peer_id] = member
        try:
            member.pipeline = SpeakerPipeline(self.models, room, member, self.make_vad(),
                                              **self.vad_options)
            await room.send_text(member, "joined", room=room_name, peer=peer_id,
                                 peers=[{"peer": m.peer_id, "name": m.name} for m in others])
            for other in others:
                await room.send_text(other, "peer_joined", peer=peer_id, name=member.name)
            await room.explain_unsupported()
            log.info("[%s] %s joined (speaks %s, hears %s)", room_name, member.name,
                     member.speaks or "?", member.hear or "originals")
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    await self._audio(room, member, msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        control = json.loads(msg.data)
                        kind = control["type"]
                    except (ValueError, KeyError, TypeError):
                        continue
                    if kind == "leave":
                        break
                    if kind == "ping":
                        await room.send_text(member, "pong", t=control.get("t"))
                    elif kind == "configure":
                        hear = normalise(control.get("hear")) or None
                        if hear and hear not in self.target_langs:
                            await room.send_text(member, "error", code="unsupported_language",
                                                 message=f"cannot speak {hear!r}")
                        else:
                            member.hear = hear
                            await room.send_text(member, "configured", hear=hear)
                else:
                    break
        finally:
            room.members.pop(peer_id, None)
            if member.pipeline is not None:
                await member.pipeline.close()
            for other in list(room.members.values()):
                other.voices.pop(peer_id, None)
                await room.send_text(other, "peer_left", peer=peer_id, name=member.name)
            if not room.members and self.rooms.get(room_name) is room:
                del self.rooms[room_name]
            log.info("[%s] %s left", room_name, member.name)
        return ws

    async def _audio(self, room, speaker, data):
        if len(data) <= _UP.size or data[0] != ord("U"):
            return
        _, _, seq, t_ms = _UP.unpack_from(data)
        opus = data[_UP.size:]
        translate = False
        for listener in list(room.members.values()):
            if listener is speaker:
                continue
            if room.needs_translation(speaker, listener) and speaker.speaks in room.source_langs:
                translate = True
            else:
                await listener.send(pack_down(speaker.peer_id, 0, seq, t_ms, opus))
        if translate:
            try:
                if speaker.decoder is None:
                    speaker.decoder = OpusDecoder()
                speaker.pipeline.feed(speaker.decoder.decode(opus), t_ms)
            except ValueError:
                pass


def parse_args(argv=None):
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(prog="python -m nemotron_server.server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8772)
    p.add_argument("--token", default=os.environ.get("TRANSLATION_TOKEN", ""))
    p.add_argument("--mock", action="store_true", help="no models")
    p.add_argument("--nemotron-bin", default=str(nemotron.BINARY))
    p.add_argument("--nemotron-model", default=str(nemotron.MODEL))
    p.add_argument("--nemotron-device", default="cuda", help="cuda or cpu")
    p.add_argument("--nemotron-right-context", type=int, choices=[0, 1, 3, 6, 13], default=6,
                   help="look-ahead in 80 ms frames: lower answers sooner, higher hears more")
    p.add_argument("--auto-language", action="store_true",
                   help="let the recogniser detect the language, ignoring \"I speak\"")
    p.add_argument("--mt-dir", default=str(here / "models" / "nllb-ct2"))
    p.add_argument("--mt-tokenizer", default="facebook/nllb-200-distilled-600M")
    p.add_argument("--mt-device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--supertonic-voice", default="F1", help="F1-F5 or M1-M5")
    p.add_argument("--supertonic-steps", type=int, default=8,
                   help="more is slower and may sound better")
    p.add_argument("--save-audio", nargs="?", const=str(here / "recordings"), default=None,
                   metavar="DIR", help="save each utterance (off by default; "
                   "only record people who agree)")
    p.add_argument("--vad", choices=["silero", "energy"], default="silero")
    p.add_argument("--vad-start", type=float, default=0.65)
    p.add_argument("--vad-keep", type=float, default=0.35)
    p.add_argument("--min-speech-ms", type=int, default=400)
    p.add_argument("--end-silence-ms", type=int, default=700)
    p.add_argument("--max-utterance-s", type=float, default=20.0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(name)-18s %(message)s",
                        datefmt="%H:%M:%S")
    make_vad = SileroVAD if args.vad == "silero" else EnergyVAD
    make_vad()      # fail now, not when the first person joins
    if args.mock:
        models = Models(engines.MockASR(), engines.MockMT(), engines.MockTTS())
        name = "mock"
    else:
        log.info("loading the translator (%s)", args.mt_device)
        mt = engines.NLLBTranslator(args.mt_dir, args.mt_tokenizer, args.mt_device)
        log.info("loading the voice model (supertonic)")
        tts = engines.SupertonicTTS(args.supertonic_voice, args.supertonic_steps)
        log.info("loading the recogniser (nemotron, %s, right context %d)",
                 args.nemotron_device, args.nemotron_right_context)
        asr = nemotron.NemotronASR(args.nemotron_bin, args.nemotron_model,
                                   args.nemotron_device, args.nemotron_right_context,
                                   args.auto_language)
        asr.start()
        models = Models(asr, mt, tts)
        name = "nemotron-supertonic"
        log.info("warming up")      # also proves the three stages run before anyone connects
        asr.check()
        mt.translate("Hello, how are you?", "eng", "kor")
        tts.speak("This is a warm up sentence.", "eng", lambda pcm: None, lambda: False)
    if args.save_audio:
        models.recorder = Recorder(args.save_audio)
        log.warning("RECORDING is on: speakers' voices are saved in %s. "
                    "Only record people who agree.", args.save_audio)
    server = Server(models, make_vad, args.token, dict(
        start=args.vad_start, keep=args.vad_keep, min_speech_ms=args.min_speech_ms,
        end_silence_ms=args.end_silence_ms, max_s=args.max_utterance_s), name)
    print(f"Nemotron translation server ({name}) on http://{args.host}:{args.port}", flush=True)
    try:
        web.run_app(server.app(), host=args.host, port=args.port, access_log=None, print=None)
    finally:
        if hasattr(models.asr, "stop"):
            models.asr.stop()


if __name__ == "__main__":
    main()

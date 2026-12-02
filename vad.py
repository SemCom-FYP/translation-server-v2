# coding: utf-8
"""
Cuts a 24 kHz voice stream into utterances and keeps noise away from the
recogniser:

  * two thresholds: a higher one to start speech, a lower one to continue it
  * an utterance reaches the recogniser only after enough real speech
  * non-speech inside an utterance is turned down (short margins are kept)
"""

from collections import deque

import numpy as np

RATE = 24000
FRAME_MS = 32
FRAME = RATE * FRAME_MS // 1000          # 768 samples -> 512 at 16 kHz, what Silero needs


class SileroVAD:
    def __init__(self):
        import torch
        from silero_vad import load_silero_vad
        self._torch = torch
        self.model = load_silero_vad()

    def __call__(self, frame: np.ndarray) -> float:
        # 24 kHz -> 16 kHz by linear interpolation; only the detector hears this copy.
        low = np.interp(np.arange(512) * 1.5, np.arange(frame.size), frame).astype(np.float32)
        with self._torch.no_grad():
            return float(self.model(self._torch.from_numpy(low), 16000).item())

    def reset(self):
        self.model.reset_states()


class EnergyVAD:
    """Loudness only. For tests; it cannot tell noise from speech."""

    def __call__(self, frame: np.ndarray) -> float:
        return 1.0 if float(np.sqrt(np.mean(frame ** 2))) > 0.01 else 0.0

    def reset(self):
        pass


class Segmenter:
    """push(pcm) -> events: ("audio", samples) and ("end", reason).

    Nothing is emitted for a sound until it has `min_speech_ms` of speech. A
    sound that ends before that is silently discarded. Turned-down audio keeps a
    margin of `margin` frames on both sides of speech.
    """

    def __init__(self, vad, start=0.65, keep=0.35, min_speech_ms=400, end_silence_ms=700,
                 max_s=20.0, noise_gain=0.1, preroll_frames=10, margin=6):
        self.vad, self.start, self.keep = vad, start, keep
        self.min_speech = max(1, min_speech_ms // FRAME_MS)
        self.end_frames = max(1, end_silence_ms // FRAME_MS)
        self.max_frames = int(max_s * 1000 / FRAME_MS)
        self.noise_gain, self.margin = noise_gain, margin
        self.preroll = deque(maxlen=preroll_frames)
        self._pending = np.zeros(0, np.float32)
        self._reset()

    def _reset(self):
        self.active = self.confirmed = False
        self.held = []              # [frame, voiced] not yet emitted
        self.speech = self.silence = self.count = 0
        self.since_voiced = 10 ** 6

    def push(self, pcm: np.ndarray) -> list:
        events = []
        buf = np.concatenate([self._pending, np.asarray(pcm, np.float32)])
        n = buf.size // FRAME
        for i in range(n):
            self._frame(buf[i * FRAME:(i + 1) * FRAME].copy(), events)
        self._pending = buf[n * FRAME:]
        return events

    def _frame(self, frame, events):
        probability = self.vad(frame)
        voiced = probability >= (self.keep if self.active else self.start)
        if not self.active:
            if not voiced:
                self.preroll.append([frame, False])
                return
            self.active = True
            self.held = list(self.preroll)
            self.count = len(self.held)
            self.preroll.clear()
        self.held.append([frame, voiced])
        self.count += 1
        self.silence = 0 if voiced else self.silence + 1
        self.speech += voiced
        if self.speech >= self.min_speech:
            self.confirmed = True
        if self.confirmed:
            self._release(events, keep_back=self.margin)
        reason = ("silence" if self.silence >= self.end_frames
                  else "max_length" if self.count >= self.max_frames else None)
        if reason:
            if self.confirmed:
                self._release(events, keep_back=0)
                events.append(("end", reason))
            self.vad.reset()
            self._reset()

    def _release(self, events, keep_back):
        """Emit held frames, turning down those far from any speech. The last
        `keep_back` frames wait, because speech may be about to start again."""
        out = []
        while len(self.held) > keep_back:
            frame, voiced = self.held.pop(0)
            near = voiced or self.since_voiced < self.margin or any(
                v for _, v in self.held[:self.margin])
            self.since_voiced = 0 if voiced else self.since_voiced + 1
            out.append(frame if near else frame * self.noise_gain)
        if out:
            events.append(("audio", np.concatenate(out).astype(np.float32)))

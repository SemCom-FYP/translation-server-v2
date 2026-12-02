# coding: utf-8
"""
Cleaning the recogniser's output and cutting it into sentences.

The model is prompted for "speaker, content", but Microsoft's docs and code do
not say what that looks like as text, and their demo does not parse it. The
rules here cover the likely shapes. The server logs the real output ("2 ASR
output" lines); adjust clean() if labels or tags get through.
"""

import json
import re

_SPECIAL = re.compile(r"<\|[^|>]*\|>")
# [Silence], [Noise], [Music], [Environmental Sounds], ...
_BRACKET_TAG = re.compile(r"\[[^\[\]]{0,40}\]")
_SPEAKER_LABEL = re.compile(r"(?i)\b(?:speaker)\s*[_#]?\s*\d+\s*[:：,\-]?\s*")
_JSON_CONTENT = re.compile(r'"content"\s*:\s*("(?:[^"\\]|\\.)*")', re.IGNORECASE)
# A sentence ends at CJK punctuation, or at .!?… followed by a space or the end.
_SENTENCE_END = re.compile(r"[。！？]|[.!?…](?=\s|$)")


def clean(raw: str) -> str:
    """Raw transcript of an utterance so far -> only the spoken words."""
    found = _JSON_CONTENT.findall(raw)
    if found:
        raw = " ".join(json.loads(item, strict=False) for item in found)
    raw = _SPECIAL.sub(" ", raw)
    raw = _BRACKET_TAG.sub(" ", raw)
    raw = _SPEAKER_LABEL.sub(" ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def split_sentences(text: str, final: bool):
    """-> (complete sentences, unfinished rest). With `final`, nothing is left over.

    A period at the very end of a non-final transcript is not trusted: the next
    chunk may continue it ("3." + "5 percent").
    """
    sentences, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        if not final and match.end() == len(text) and match.group() == ".":
            break
        piece = text[start:match.end()].strip()
        if any(c.isalnum() for c in piece):
            sentences.append(piece)
        start = match.end()
    rest = text[start:].strip()
    if final and any(c.isalnum() for c in rest):
        sentences.append(rest)
    return sentences, "" if final else rest


def align(text: str, done: str) -> int:
    """Where in `text` the part already used (`done`) ends, comparing letters and
    digits only. Punctuation right after it counts as used too."""
    wanted = sum(c.isalnum() for c in done)
    at = 0
    while wanted and at < len(text):
        wanted -= text[at].isalnum()
        at += 1
    while at < len(text) and not text[at].isalnum() and not text[at].isspace():
        at += 1
    return at


def for_speech(text: str) -> str:
    """Prepare translated text for the TTS, which cannot read uncommon symbols."""
    text = text.replace("<unk>", "").replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[*#_~^|<>{}\[\]\\]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

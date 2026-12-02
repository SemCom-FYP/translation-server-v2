# Nemotron translation server

```
mic ─▶ noise filter (Silero) ─▶ Nemotron 3.5 ASR Streaming 0.6B ─▶ sentences
                                  (GPU, NeMo-Speech.cpp)               │
speaker's listeners ◀─ Supertonic 3 ◀─ NLLB-200 600M ◀────────────────┘
                          (CPU)         (GPU, int8)
```

Separate from `translation_server/` (SeamlessStreaming) and `vibevoice_server/`.
It offers the same `/health` and `/v1/conf` endpoints, so `voice_conference_web`
works with it unchanged. It does **not** offer `/v1/stream` or `/v1/call`.

Port **8772** (the others use 8770 and 8771).

## Languages

| | |
|---|---|
| Recognises (27) | Arabic, Bulgarian, Chinese, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Hindi, Hungarian, Italian, Japanese, Korean, Polish, Portuguese, Romanian, Russian, Slovak, Spanish, Swedish, Turkish, Ukrainian, Vietnamese |
| Speaks (31) | those, except Chinese, plus Greek, Indonesian, Latvian, Lithuanian and Slovenian |

- Each person **must** choose "I speak": it sets the recogniser's language and the
  translator's source language. `--auto-language` lets the recogniser detect it.
- The web app offers the recognised languages under "I speak" and the spoken ones
  under "I want to hear". Chinese can be recognised but not spoken.
- Nemotron's model card calls some of its languages "broad coverage": lower
  accuracy than the "transcription-ready" ones. Its published Chinese error rate
  is high. Test the languages you need.

## Setup (WSL2 / Ubuntu)

Needs the `seamless` conda environment (for PyTorch, used only by the noise
filter) and the system package `libopus0`.

```bash
cd ~/nemotron_server        # the folder must be named nemotron_server
./setup_wsl.sh
```

No `sudo`. It creates its own `.venv` (the `seamless` environment is not
changed), installs the packages, and gets:

* **the translator**: links the converted NLLB from `../vibevoice_server` if it is
  there; otherwise converts it (a 2.4 GB download);
* **NeMo-Speech.cpp** 0.3.0, prebuilt, into `~/.local/share/nemo-speech`, and the
  Nemotron model (742 MB, resumable, checksum-checked) into `~/models/nemotron`
  (`get_nemotron.sh`, safe to re-run);
* Supertonic's model (386 MB) downloads itself on the first start.

## Run

```bash
./run_server.sh
```

```powershell
python app.py --translator http://127.0.0.1:8772 --access-code "YOUR-CODE"
```

The server starts `nemo-speech serve` itself on a private local port and stops it
when it exits (its own log is `nemo-speech.log`).

Test without models: `python -m nemotron_server.server --mock --vad energy` and
`python -m nemotron_server.selftest` (from the parent folder).

## Options

`--port`, `--token` (or `$TRANSLATION_TOKEN`), `--auto-language`,
`--nemotron-right-context 0|1|3|6|13` (default 6: lower answers sooner, higher
gives the model more following audio), `--nemotron-device cpu`,
`--mt-device cpu`, `--supertonic-voice F1..F5|M1..M5`, `--supertonic-steps`,
`--vad-start`, `--vad-keep`, `--min-speech-ms`, `--end-silence-ms`,
`--max-utterance-s`, `--save-audio [DIR]`.

Out of GPU memory? `--mt-device cpu` moves the translator off the GPU.

## Log

Every step is logged with the speaker's name:

| Line | Shows |
|---|---|
| `1 speech detected` / `ended` | the noise filter |
| `2 ASR partial` / `final` | text as it arrives; then the finished transcript and the wait for it |
| `3 sentence #n` | a complete sentence, ready to translate |
| `4 translation #n` | the translated text |
| `5 voice #n` | how fast the voice was made |
| `6 sent #n` | who received it |

The log therefore contains what people said. These lines appear only while
someone else needs the speaker translated.

## Noise handling

- Speech must score 0.65 to start and 0.35 to continue (`--vad-start`, `--vad-keep`).
- Sounds with under 400 ms of speech are discarded (`--min-speech-ms`). This can
  also drop a short "yes" or "no".
- Non-speech inside an utterance is turned down to 10%.
- Recogniser tags such as `[Noise]` are removed.

This does not remove other people talking or echo. Use headphones.

## Delay

Text arrives while a person speaks, and a sentence is translated as soon as it is
complete. The final transcript arrives about 0.1 s after the noise filter decides
speech has ended (that takes the 0.7 s closing pause, `--end-silence-ms`). Each
sentence is then translated and its voice made; the voice is sent once the whole
sentence is ready, so it plays without gaps. If more than 4 sentences queue for a
speaker, the oldest are skipped.

## Recording (off by default)

`--save-audio` saves each utterance's audio, and the recogniser's live text, in
`recordings/` (with `manifest.tsv`). It stores people's voices: only record people
who agree, and delete the folder when done.

## Licences and use

- Nemotron 3.5 ASR Streaming: OpenMDW-1.1 (NVIDIA says it is ready for
  commercial use). NeMo-Speech.cpp: Apache-2.0.
- NLLB-200: **CC-BY-NC 4.0, non-commercial only.**
- Supertonic 3 model: OpenRAIL-M (use restrictions); its sample code is MIT.
- Voices are fixed presets; there is no voice cloning.

# Libra TTS add-on for Subtitld

Offline **text-to-speech** for [Subtitld](https://github.com/Subtitld/subtitld),
powered by [Libra TTS](https://github.com/ekambrar100/Libra-TTS) (Apache-2.0),
run on [ONNX Runtime](https://onnxruntime.ai).

- Serves the `tts.synthesize` task over Subtitld's add-on protocol.
- **16 languages, 8 voices.** Every voice speaks every language: Arabic,
  Bengali, Chinese, English, French, German, Hindi, Indonesian, Italian,
  Japanese, Korean, Portuguese, Punjabi, Russian, Spanish and Urdu. 24 kHz.
- **Styles and sounds.** An optional style for every line (whispering,
  cheerful, documentary...), at a slow or fast pace, and the model's own
  sounds written into a line: `<laugh>`, `<sigh>`, `<short pause>`...
- **CPU only.** About 0.6 times real time on a laptop CPU (a 5-second line
  takes about 8 seconds), with about 2.5 GB of memory. No GPU and no torch.
- **Offline after the first line.** The model downloads on the first line
  (1.75 GB), and a 24 MB dictionary on the first Japanese line; then nothing
  leaves the machine: no telemetry, no account.

No voice is cloned: Libra TTS has no reference input. For a dub in the
speaker's own voice, use a cloning add-on (Chatterbox, Audio8 TTS,
OmniVoice...).

## Voices

| Voice | | Voice | |
|---|---|---|---|
| Nina (default) | female, warm | Omar | male, deep |
| Sofia | female, gentle | Jon | male, clear |
| Aliya | female, rich | Bob | male, storyteller |
| Maya | female, cozy | Sam | male |

The language comes from the project: Subtitld sends it with each line, and
the whole line is read in it. A project in another language is refused with
a message that says so.

## Options

Set these in **Settings ▸ Add-ons ▸ Libra TTS ▸ Configure**.

| Option | Default | Env var | Notes |
|--------|---------|---------|-------|
| Style | none | `LIBRA_TTS_STYLE` | `warm`, `cheerful`, `excited`, `sad`, `frightened`, `calm`, `serious`, `wry`, `tender`, `whispering`, `dramatic`, `documentary`. |
| Pace | normal | `LIBRA_TTS_PACE` | `slow` or `fast`; only with a style, as the model was trained. |
| CPU threads | automatic | `LIBRA_TTS_THREADS` | 0 picks half the logical processors, at most 4. |

Sounds go in the subtitle text itself, where they should happen: `<laugh>`,
`<chuckle>`, `<giggle>`, `<snicker>`, `<sigh>`, `<gasp>`, `<breath>`,
`<heavy breath>`, `<exhales>`, `<phew>`, `<short pause>`, `<long pause>`,
`<cough>`, `<throat-clearing>`, `<sneeze>`, `<yawn>`, `<sob>`, `<cry>`,
`<whimper>`, `<groan>`, `<tsk>`, `<shout>`. Any other `<...>` is dropped, not
read out. Subtitld stretches a dub to fit its subtitle itself, so the add-on
ignores the rate.

## How it runs

Libra TTS is distilled from Qwen3-TTS 1.7B: a 14-layer talker and a 5-layer
residual-code predictor (307M parameters) over the Qwen3-TTS 12 Hz codec
decoder. Its official ONNX release has three fp32 graphs, and the add-on
runs upstream's own loop between them: `libra_addon/upstream/` is upstream's
`libra_tts` package (its ONNX path and text front end), vendored with small
changes listed at the top of each file. The front end reads English names and
abbreviations from upstream's lexicon, Japanese kanji as kana with OpenJTalk
(pyopenjtalk), and splits long lines into utterances.

- `libra_addon/bpe.py`: Qwen3's byte-level BPE, read from the model's
  tokenizer.json, in place of the `tokenizers` library.
  `tests/test_bpe.py` checks it against `tokenizers` in every script the
  model reads.
- `libra_addon/engine.py`: the line, its progress and its cancel, and the
  decoder on a second thread, 8 frames at a time, while the next frames are
  made. The audio is the same as upstream's, sample for sample:
  `tests/test_engine.py` checks the prompts and codes against
  `tests/data/upstream_codes.json`, made by upstream's library.

Speed, on an Intel i7-13700T under other load: 0.60 to 0.66 times real time
with 4 threads, against 0.55 for upstream's own loop (the overlapped
decoding); 8 or 12 threads were slower than 4. Per frame (80 ms of audio):
about 30 ms in the talker, 70 ms in the 16 predictor steps, 25 ms in the
decoder. Upstream reports 2.4 times real time on an M5 Max's CPU.

Whisper (medium) read back English, Portuguese, German, Chinese and Japanese
test lines word for word. Not every language was checked by ear.

## What is bundled, what is downloaded

| What | Size | Licence | Source |
|------|------|---------|--------|
| Add-on, ONNX Runtime, numpy, pyopenjtalk (bundled) | see the release | Apache-2.0; MIT; BSD-3-Clause; MIT + Modified BSD | this repository, PyPI |
| Libra TTS, ONNX (downloaded on the first line) | 1,754 MB | Apache-2.0 | [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) |
| OpenJTalk dictionary (downloaded on the first Japanese line) | 24 MB | Modified BSD | [r9y9/open_jtalk v1.11.1](https://github.com/r9y9/open_jtalk/releases/tag/v1.11.1) |

Both go to Subtitld's model folder (`$SUBTITLD_MODELS_DIR/libra-tts`), at
the revisions in `libra_addon/pins.json`, each file checked by its sha256. An
interrupted download resumes. `$HF_ENDPOINT` points the model's download at
a mirror.

Each release archive carries `THIRD_PARTY_LICENSES/README.md`, which names
the notice for every native file in it (the build fails if one has none),
upstream's LICENSE, and the notices of the C libraries compiled into
pyopenjtalk. The Linux archive carries libquadmath (LGPL-2.1), from numpy's
wheel; its source is attached to the same release.

## Limits

- **Slower than real time on a CPU.** Plan for about a second and a half of
  work per second of speech.
- **No cloning.** Eight voices, the same in every language.
- **Latin-script languages** are read in the project's language; a line
  mixing languages is read in that one language.
- **Platforms.** Releases ship Linux x86_64, macOS arm64 and Windows x86_64.
  Upstream's faster Apple-silicon (MLX) and NVIDIA (CUDA) paths are not in
  the add-on.
- **One line at a time.** A cancel stops the line between frames, or stops
  the download, which resumes on the next line.

## Build

```bash
pip install -c constraints.txt -e '.[build,dev]'
pytest
pyinstaller pyinstaller.spec --noconfirm
dist/libra-tts-addon/libra-tts-addon --self-test
LIBRA_TTS_TEST_BINARY=$PWD/dist/libra-tts-addon/libra-tts-addon pytest tests/test_installed.py
```

pyopenjtalk has no wheels: pip builds it from source, with cmake and the
platform's C++ compiler. `tools/build_linux.sh` builds the Linux archive in
AlmaLinux 8 (glibc 2.28), and `tools/test_archive.sh <image>` runs the
installed-binary tests in a clean container. To move to another revision of
the model, run `tools/pin_model.py`, make `tests/data/upstream_codes.json`
again with upstream's library, and check that the tests still pass.
`pytest -m model` runs the tests that need the model.

A tag `vYY.MM.N` builds, tests and publishes every platform
(`.github/workflows/release.yml`).

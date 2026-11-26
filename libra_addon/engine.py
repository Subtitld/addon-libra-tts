"""Libra TTS on ONNX Runtime: text in, 24 kHz speech out.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The model
---------
Libra TTS (Apache-2.0) is distilled from Qwen3-TTS 1.7B: a 14-layer talker
and a 5-layer residual-code predictor (307M parameters) over the Qwen3-TTS
12 Hz codec, with 8 voices that each speak all 16 languages, 12 styles and a
slow or fast pace. Its ONNX release has three fp32 graphs (1.74 GB):

- talker: the prompt, then one frame at a time with a KV cache → the frame's
  first code and a hidden state;
- predictor: the frame's 15 other codes, one by one, from the hidden state;
- decoder: 8 frames at a time, with its causal state carried over → 1,920
  samples a frame.

The loop is upstream's (libra_addon/upstream, vendored with small changes),
and so is the text front end: the English names lexicon, Japanese kanji read
as kana with OpenJTalk, the split of long text into utterances and the seeded
sampling, so a seed speaks the same line as upstream's library does.

What the add-on adds
--------------------
Progress and cancel between frames; and the decoder runs on a second thread
while the talker and predictor make the next frames, as each chunk of 8
frames is ready, so a line's decoding is mostly done when its last frame is.
The chunks carry the decoder's state, so the audio is the same as decoding
the whole line at once.
"""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from libra_addon.upstream import onnx_backend
from libra_addon.upstream.config import Config
from libra_addon.upstream.frontend import TAG, FrontEnd
from libra_addon.upstream.prompt import Tokenizer, build_prompt

log = logging.getLogger('libra_addon.engine')

SAMPLE_RATE = 24000
GAP_SECONDS = 0.3  # between the utterances of a long line, as upstream

# The files the add-on reads, as paths in the pinned repository.
FILES = ('config.json', 'tokenizer.json',
         'frontend/en_acronyms.txt', 'frontend/en_lexicon.tsv', 'frontend/zh_rare_tokens.json',
         'onnx/talker.onnx', 'onnx/predictor.onnx', 'onnx/decoder.onnx')


class Cancelled(Exception):
    """The host cancelled the line."""


def default_threads() -> int:
    """Half the logical processors, at most 4: with the decoder on its own
    thread, more made it slower (see README, Speed)."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


class _Decoder:
    """The decoder of one utterance, fed 8 frames at a time on a worker
    thread, its causal state carried from chunk to chunk."""

    def __init__(self, backend: onnx_backend.OnnxBackend, pool: ThreadPoolExecutor):
        self.backend, self.pool = backend, pool
        self.state = {n: np.zeros(shape, np.float32) for n, shape in backend.dec_state}
        self.names = ['wave'] + ['new_' + n for n, _ in backend.dec_state]
        self.frames: list = []
        self.start = 0
        self.jobs: list = []

    def _run(self, codes: np.ndarray, start: int) -> np.ndarray:
        r = self.backend.decoder.run(self.names, {'codes': codes[None], 'start': np.array([start], np.int64),
                                                  **self.state})
        self.state = dict(zip((n for n, _ in self.backend.dec_state), r[1:]))
        return r[0][0]

    def _submit(self) -> None:
        codes = np.clip(np.asarray(self.frames, np.int64), 0, None).reshape(-1, self.backend.cfg.num_groups)
        self.jobs.append(self.pool.submit(self._run, codes, self.start))
        self.start += len(self.frames)
        self.frames = []

    def add(self, codes) -> None:
        self.frames.append(codes)
        if len(self.frames) == onnx_backend.CHUNK:
            self._submit()

    def finish(self) -> np.ndarray:
        if self.frames:
            self._submit()
        out = [job.result() for job in self.jobs]
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def abandon(self) -> None:
        for job in self.jobs:
            job.cancel()
        for job in self.jobs:
            if not job.cancelled():
                job.exception()  # wait: the session must not be busy when the next line starts


class Libra:
    """The loaded model: the three graphs, the tokenizer and the front end."""

    def __init__(self, model_dir: Path, threads: int):
        import onnxruntime as ort
        ort.disable_telemetry_events()  # the add-on promises nothing leaves the machine
        self.cfg = Config(str(model_dir))
        self.tok = Tokenizer(self.cfg)
        self.front = FrontEnd(self.cfg, self.tok)
        self.backend = onnx_backend.OnnxBackend(self.cfg, threads=threads)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='libra-decoder')
        self.threads = threads
        self._lock = threading.Lock()

    @property
    def voices(self) -> list[str]:
        return list(self.cfg.voices)

    def utterances(self, text: str, language: str) -> list[str]:
        """The line split into utterances, each as the model reads it. Tags
        the model was not trained on are dropped rather than read out."""
        text = TAG.sub(lambda m: m.group(0) if m.group(0) in self.cfg.tags else ' ', text)
        return self.front.utterances(text, language)

    def synthesize(self, text: str, voice: str, language: str, style: str | None = None,
                   pace: str | None = None, seed: int = 0,
                   progress: Callable[[float], None] | None = None,
                   cancelled: Callable[[], bool] | None = None) -> np.ndarray:
        """Speech for `text` in `language`, float32 at SAMPLE_RATE: upstream's
        LibraTTS.synthesize with one language for the whole line."""
        with self._lock:
            return self._synthesize(text, voice, language, style, pace, seed, progress, cancelled)

    def _synthesize(self, text, voice, language, style, pace, seed, progress, cancelled) -> np.ndarray:
        cfg = self.cfg
        instruction = cfg.style_text(style, pace)
        style_ids = self.tok.encode_style(instruction) if instruction else None
        utts = self.utterances(text, language)
        if not utts:
            return np.zeros(0, np.float32)
        cps = cfg.language(language)['chars_per_second']
        prompts = [build_prompt(cfg, self.front.encode(u, language), voice, language, style_ids) for u in utts]
        caps = [min(cfg.max_frames, int(len(u) / cps * cfg.frame_rate * 2.5) + 75) for u in utts]
        seeds = [(seed * 1000003 + 7919 * i) & 0x7FFFFFFF for i in range(len(utts))]
        # The progress bar's measure: about how many frames the line takes.
        expected = max(1.0, sum(len(u) / cps * cfg.frame_rate for u in utts))
        done = [0]

        def step(_frame, codes):
            decoder.add(codes)
            done[0] += 1
            if cancelled is not None and cancelled():
                raise Cancelled()
            if progress is not None:
                progress(min(0.98, done[0] / expected))

        pause = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), np.float32)
        parts: list[np.ndarray] = []
        for prompt, cap, sd in zip(prompts, caps, seeds):
            decoder = _Decoder(self.backend, self.pool)
            try:
                self.backend.generate(prompt, sd, cap, cfg.sampling, step=step)
                parts += [decoder.finish(), pause]
            except BaseException:
                decoder.abandon()
                raise
        return np.concatenate(parts[:-1])

    def close(self) -> None:
        self.pool.shutdown(wait=True)

"""Real synthesis with the pinned model, from source.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The model (1.75 GB) and the OpenJTalk dictionary (24 MB) download into
$SUBTITLD_MODELS_DIR, or ~/.cache/subtitld/models, on the first run, checked
against pins.json.
"""

from __future__ import annotations

import json
import os
import sys
import tarfile
import threading
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from libra_addon import __main__ as addon, download, engine, voices  # noqa: E402
from libra_addon.upstream.prompt import build_prompt  # noqa: E402

pytestmark = pytest.mark.model

UPSTREAM = json.loads((REPO_ROOT / 'tests' / 'data' / 'upstream_codes.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def model():
    download.ensure(addon.pins('model') + addon.pins('jtalk'), lambda *_: None, lambda: False)
    # The dictionary as _ensure_japanese unpacks it, before pyopenjtalk is imported.
    target = addon.jtalk_dir()
    if not (target / '.ok').is_file():
        with tarfile.open(download.local_path(addon.pins('jtalk')[0])) as tar:
            tar.extractall(target.parent, filter='data')
        (target / '.ok').write_text('ok\n')
    os.environ['OPEN_JTALK_DICT_DIR'] = str(target)
    loaded = engine.Libra(addon.model_dir(), engine.default_threads())
    yield loaded
    loaded.close()


def _check_speech(wav, low=0.8, high=10):
    seconds = len(wav) / engine.SAMPLE_RATE
    assert low < seconds < high, seconds
    assert wav.dtype == np.float32 and np.isfinite(wav).all()
    assert 0.01 < float(np.sqrt(np.mean(wav ** 2))) < 0.5


def test_voices_and_languages_are_the_models(model):
    assert [v.name for v in voices.VOICES] == sorted(model.cfg.voices, key=[v.name for v in voices.VOICES].index)
    assert {v.name for v in voices.VOICES} == set(model.cfg.voices)
    assert set(voices.LANGUAGES) == set(model.cfg.languages)
    assert set(voices.STYLES) == set(model.cfg.styles) and set(voices.PACES) == set(model.cfg.paces)
    assert voices.DEFAULT.name == model.cfg.default_voice


@pytest.mark.parametrize('case', UPSTREAM['cases'], ids=lambda c: c['language'])
def test_frames_are_upstreams(model, case):
    """The prompt and the codes upstream's own library made for the same line and seed."""
    [utterance] = model.utterances(case['text'], case['language'])
    assert utterance == case['utterance']
    style = model.cfg.style_text(case['style'], case['pace']) if case['style'] else None
    prompt = build_prompt(model.cfg, model.front.encode(utterance, case['language']), case['voice'],
                          case['language'], model.tok.encode_style(style) if style else None)
    assert prompt.text_ids.tolist() == case['prompt_text_ids']
    seed = (case['seed'] * 1000003) & 0x7FFFFFFF
    codes = model.backend.generate(prompt, seed, 400, model.cfg.sampling)
    assert codes.tolist() == case['codes']


def test_streamed_decoding_is_decoding_at_once(model, monkeypatch):
    made = []
    real = model.backend.generate
    monkeypatch.setattr(model.backend, 'generate', lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    wav = model.synthesize('The decoder runs beside the talker, eight frames at a time.', 'jon', 'en', seed=4)
    [codes] = made
    assert np.array_equal(wav, model.backend.decode(codes))


@pytest.mark.parametrize('text, language, voice', [
    ('We have to leave before sunrise.', 'en', 'nina'),
    ('我们必须在日出之前出发。', 'zh', 'aliya'),
    ('日の出前に出発しなければなりません。', 'ja', 'maya'),
    ('Precisamos sair antes do nascer do sol.', 'pt', 'bob'),
    ('Нам нужно уйти до рассвета.', 'ru', 'omar'),
    ('हमें सूर्योदय से पहले निकलना होगा।', 'hi', 'sam'),
])
def test_speaks(model, text, language, voice):
    _check_speech(model.synthesize(text, voice, language, seed=3))


def test_styles_and_tags(model):
    _check_speech(model.synthesize('It can keep a secret. <laugh> Okay.', 'sofia', 'en',
                                   style='whispering', pace='slow', seed=3))
    # A tag the model was not trained on is dropped, not read out.
    assert model.utterances('Hello <i>there</i>.', 'en') == ['Hello there .']
    with pytest.raises(ValueError):
        model.synthesize('Hi.', 'nina', 'en', style='grumpy')


def test_a_long_line_is_read_in_utterances(model):
    text = ' '.join(['This sentence is one of many in a long paragraph that keeps going.'] * 8)
    assert len(model.utterances(text, 'en')) > 1
    _check_speech(model.synthesize(text, 'nina', 'en', seed=1), low=15, high=80)


def test_the_same_seed_gives_the_same_line(model):
    a = model.synthesize('Same line, same voice.', 'jon', 'en', seed=11)
    b = model.synthesize('Same line, same voice.', 'jon', 'en', seed=11)
    assert np.array_equal(a, b)


def test_progress_rises_and_stays_below_one(model):
    seen = []
    model.synthesize('We have to leave before sunrise.', 'nina', 'en', seed=2, progress=seen.append)
    assert seen == sorted(seen) and 0 < seen[-1] < 1 and len(seen) > 10


def test_cancel_stops_between_frames(model):
    flag = threading.Event()
    calls = []

    def progress(value):
        calls.append(value)
        flag.set()

    with pytest.raises(engine.Cancelled):
        model.synthesize('A line that is cancelled as soon as it starts to be spoken.', 'nina', 'en',
                         progress=progress, cancelled=flag.is_set)
    assert len(calls) == 1
    # The decoder thread is free again: the next line speaks.
    _check_speech(model.synthesize('And the next one is spoken.', 'nina', 'en'))

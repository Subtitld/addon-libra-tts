"""The add-on's BPE against `tokenizers`, on Libra's own tokenizer.json.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The tests read the pinned tokenizer.json (11 MB), downloaded on the first run.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from libra_addon import __main__ as addon, bpe, download  # noqa: E402

LINES = [
    'The bakery opened before sunrise, and the first trays of bread were cooling.',
    "It's 3 o'clock, I'LL go!!  And we'd   better hurry... HTTPServer iPhone McDonald's",
    'Le train de huit heures est parti sans nous, alors nous avons pris un café.',
    'Morgen früh fahren wir in die Berge, wenn das Wetter mitspielt. Straße, Größe.',
    'Ayer llovió toda la tarde, pero hoy el cielo está completamente despejado.',
    'Ontem choveu a tarde toda, mas hoje o céu está limpo. Ação, coração.',
    'Saya akan pergi ke pasar besok pagi bersama ibu.',
    'Вчера весь день шёл дождь, а сегодня небо совершенно ясное.',
    'أمطرت طوال فترة ما بعد الظهر أمس، لكن السماء صافية تمامًا اليوم.',
    'کل پوری دوپہر بارش ہوتی رہی، لیکن آج آسمان بالکل صاف ہے۔',
    'कल पूरी दोपहर बारिश होती रही, लेकिन आज आसमान बिल्कुल साफ है।',
    'ਕੱਲ੍ਹ ਸਾਰੀ ਦੁਪਹਿਰ ਮੀਂਹ ਪੈਂਦਾ ਰਿਹਾ, ਪਰ ਅੱਜ ਅਸਮਾਨ ਬਿਲਕੁਲ ਸਾਫ਼ ਹੈ।',
    'গতকাল সারা বিকেল বৃষ্টি হয়েছিল, কিন্তু আজ আকাশ একদম পরিষ্কার।',
    '月黑雁飞高，单于夜遁逃。欲将轻骑逐，大雪满弓刀。',
    'きょうはすこしさむいけれど、やくそくどおりえきまえであいましょう。今日は寒い。',
    '이번 시간에는 첫 번째 주제인 한국의 상징에 대해 배워볼 건데요.',
    '1234567 3.14 €100 50% 1/2 a//b #tag @user',
    'emoji 🎬🙂👍🏽 and tabs\tand\r\nnew lines\n\n',
    'Fullwidth：ＡＢＣ　ｔｅｓｔ ﬁ ligature, combining é and NFD café, Ǆemal ǅ',
    '<|im_start|>assistant\nIt can <laugh> keep /pˈɔɹʃə/ a secret.<|im_end|>\n<|im_start|>assistant\n',
    "Rock 'n' roll, ain't it? ''quoted''",
]


@pytest.fixture(scope='module')
def tokenizer_path():
    pins = [p for p in addon.pins('model') if p['path'] == 'tokenizer.json']
    download.ensure(pins, lambda *_: None, lambda: False)
    return download.local_path(pins[0])


@pytest.fixture(scope='module')
def pair(tokenizer_path):
    tokenizers = pytest.importorskip('tokenizers')
    return bpe.Tokenizer(tokenizer_path), tokenizers.Tokenizer.from_file(str(tokenizer_path))


@pytest.mark.parametrize('line', LINES)
def test_encode_matches_tokenizers(pair, line):
    ours, reference = pair
    assert ours.encode(line) == reference.encode(line, add_special_tokens=False).ids


def test_random_text_matches_tokenizers(pair):
    """Random mixes of every script the model reads, with digits, marks and spaces."""
    ours, reference = pair
    alphabet = ''.join(chr(c) for lo, hi in [(0x20, 0x7E), (0xC0, 0x17F), (0x300, 0x36F), (0x400, 0x44F),
                                             (0x600, 0x6FF), (0x900, 0x97F), (0xA00, 0xA7F), (0x980, 0x9FF),
                                             (0x3040, 0x30FF), (0x4E00, 0x4E80), (0xAC00, 0xAC80),
                                             (0xFF01, 0xFF5E)] for c in range(lo, hi + 1)) + '\n\t  '
    rng = random.Random(7)
    for _ in range(300):
        line = ''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 60)))
        assert ours.encode(line) == reference.encode(line, add_special_tokens=False).ids, repr(line)


@pytest.mark.parametrize('line', LINES)
def test_decode_matches_tokenizers(pair, line):
    ours, reference = pair
    ids = reference.encode(line, add_special_tokens=False).ids
    assert ours.decode(ids) == reference.decode(ids, skip_special_tokens=False)
    for token in ids[:12]:  # one token alone, as the Chinese split reads them
        assert ours.decode([token]) == reference.decode([token], skip_special_tokens=False)

"""The voices the add-on offers, and the languages they speak.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Libra TTS has eight built-in voices, and every voice speaks every language.
No voice is cloned: the model has no reference input. The list mirrors the
model's config.json (tests/test_engine.py checks it against the pinned file).
"""

from __future__ import annotations

from dataclasses import dataclass

SAMPLE_RATE = 24000
PREFIX = 'libra-'


@dataclass(frozen=True)
class Voice:
    id: str           # the add-on's voice id
    name: str         # the model's
    display_name: str


VOICES = (
    Voice('libra-nina', 'nina', 'Nina (female, warm)'),
    Voice('libra-sofia', 'sofia', 'Sofia (female, gentle)'),
    Voice('libra-aliya', 'aliya', 'Aliya (female, rich)'),
    Voice('libra-maya', 'maya', 'Maya (female, cozy)'),
    Voice('libra-omar', 'omar', 'Omar (male, deep)'),
    Voice('libra-jon', 'jon', 'Jon (male, clear)'),
    Voice('libra-bob', 'bob', 'Bob (male, storyteller)'),
    Voice('libra-sam', 'sam', 'Sam (male)'),
)
DEFAULT = VOICES[0]

LANGUAGE_NAMES = {
    'ar': 'Arabic', 'bn': 'Bengali', 'zh': 'Chinese', 'en': 'English', 'fr': 'French',
    'de': 'German', 'hi': 'Hindi', 'id': 'Indonesian', 'it': 'Italian', 'ja': 'Japanese',
    'ko': 'Korean', 'pt': 'Portuguese', 'pa': 'Punjabi', 'ru': 'Russian', 'es': 'Spanish',
    'ur': 'Urdu',
}
LANGUAGES = tuple(sorted(LANGUAGE_NAMES))
# Tags Subtitld or a user may send for a language under another code.
ALIASES = {
    'ara': 'ar', 'ben': 'bn', 'cmn': 'zh', 'zho': 'zh', 'chi': 'zh', 'eng': 'en', 'fra': 'fr',
    'fre': 'fr', 'deu': 'de', 'ger': 'de', 'hin': 'hi', 'ind': 'id', 'in': 'id', 'ita': 'it',
    'jpn': 'ja', 'kor': 'ko', 'por': 'pt', 'pan': 'pa', 'rus': 'ru', 'spa': 'es', 'urd': 'ur',
}

STYLES = ('warm', 'cheerful', 'excited', 'sad', 'frightened', 'calm', 'serious', 'wry',
          'tender', 'whispering', 'dramatic', 'documentary')
PACES = ('slow', 'fast')


def by_id(voice_id: str) -> Voice | None:
    """A voice by its add-on id, or by the model's own name ('nina')."""
    wanted = str(voice_id or '').strip().lower()
    for voice in VOICES:
        if wanted in (voice.id, voice.name):
            return voice
    return None


def manifest_voices() -> list[dict]:
    """The voice list as manifest.json and the hello frame carry it."""
    return [{'id': v.id, 'language': '*', 'display_name': v.display_name, 'sample_rate': SAMPLE_RATE}
            for v in VOICES]


def primary_language(tag) -> str:
    """`pt-BR` -> `pt`, `zh-Hans` -> `zh`, `eng` -> `en`; '' when there is none."""
    primary = str(tag or '').strip().lower().replace('_', '-').split('-')[0]
    return ALIASES.get(primary, primary)

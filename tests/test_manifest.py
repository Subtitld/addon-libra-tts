"""manifest.json, pins.json and the code agree with each other.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from libra_addon import ADDON_ID, __version__, voices  # noqa: E402
from libra_addon import __main__ as addon  # noqa: E402
from libra_addon.engine import FILES  # noqa: E402

MANIFEST = json.loads((REPO_ROOT / 'manifest.json').read_text(encoding='utf-8'))
PINS = json.loads((REPO_ROOT / 'libra_addon' / 'pins.json').read_text(encoding='utf-8'))
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


def test_versions_agree():
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert MANIFEST['version'] == __version__ == pyproject['project']['version']
    assert re.fullmatch(r'\d\d\.\d\d\.\d+', __version__), 'versions are YY.MM.N'
    assert MANIFEST['id'] == ADDON_ID


def test_manifest_lists_what_the_code_offers():
    assert MANIFEST['languages'] == list(voices.LANGUAGES)
    assert MANIFEST['voices'] == voices.manifest_voices()
    assert MANIFEST['tasks'] == ['tts.synthesize']
    assert MANIFEST['voice_clone'] is False
    assert MANIFEST['compute'] == 'cpu' and 'accelerators' not in MANIFEST
    fields = {f['key']: f for f in MANIFEST['config_schema']['fields']}
    assert set(fields) == {'style', 'pace', 'threads'}
    assert [o['value'] for o in fields['style']['options']] == ['none', *voices.STYLES]
    assert [o['value'] for o in fields['pace']['options']] == ['normal', *voices.PACES]
    assert fields['style']['default'] == 'none' and fields['pace']['default'] == 'normal'


def test_the_model_matches_the_pins():
    assert set(PINS) == {'model', 'jtalk'}
    [model] = MANIFEST['models']
    assert model['repo'] == PINS['model']['repo'] and model['revision'] == PINS['model']['revision']
    assert model['size_mb'] == round(sum(p['size'] for p in PINS['model']['files']) / 1e6)
    assert [p['path'] for p in addon.pins('model')] == list(FILES)
    total = sum(p['size'] for entry in PINS.values() for p in entry['files'])
    assert MANIFEST['disk_required_mb'] >= total / 1e6 + 100  # and the unpacked dictionary


def test_every_pin_is_a_checked_file():
    for key in PINS:
        for pin in addon.pins(key):
            assert _SHA256.match(pin['sha256']) and pin['size'] > 0, pin
    assert re.fullmatch(r'[0-9a-f]{40}', PINS['model']['revision'])
    [jtalk] = addon.pins('jtalk')
    assert jtalk['url'].startswith('https://github.com/r9y9/open_jtalk/releases/download/')
    assert jtalk['url'].endswith('/' + addon.JTALK_DIR_NAME + '.tar.gz')


def test_model_files_are_in_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    rev = PINS['model']['revision']
    assert addon.model_dir() == tmp_path / 'libra-tts' / 'Ekam--Libra-TTS' / rev
    assert addon.jtalk_dir() == tmp_path / 'libra-tts' / addon.JTALK_DIR_NAME


@pytest.mark.parametrize('tag, expected', [
    ('en-US', 'en'), ('EN_gb', 'en'), ('zh-CN', 'zh'), ('zh-Hans', 'zh'), ('cmn', 'zh'),
    ('pt-BR', 'pt'), ('in', 'id'), ('pan', 'pa'), ('ur-PK', 'ur'), ('', ''),
])
def test_language_tags(tag, expected):
    assert voices.primary_language(tag) == expected


def test_voices_by_id_and_by_name():
    assert voices.by_id('libra-omar').name == 'omar'
    assert voices.by_id('Omar').id == 'libra-omar'
    assert voices.by_id('alba') is None
    assert len({v.id for v in voices.VOICES}) == 8

"""The add-on spoken over its wire format, in a real process.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

These run `python -m libra_addon` and talk JSON lines to it, the way the host
does. They cover every answer the add-on owes the host without the model or
the network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from libra_addon import voices  # noqa: E402

def _start(tmp_path, **options):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT)
    env['SUBTITLD_MODELS_DIR'] = str(tmp_path / 'models')
    env['HF_ENDPOINT'] = 'http://127.0.0.1:9'  # nothing listens: no test reaches the network
    for key in ('LIBRA_TTS_STYLE', 'LIBRA_TTS_PACE', 'LIBRA_TTS_THREADS'):
        env.pop(key, None)
    env.update(options)
    return subprocess.Popen([sys.executable, '-m', 'libra_addon'], cwd=tmp_path, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


@pytest.fixture()
def proc(tmp_path):
    process = _start(tmp_path)
    yield process
    if process.poll() is None:
        process.kill()
    process.wait()
    for stream in (process.stdin, process.stdout, process.stderr):
        stream.close()


def _send(proc, frame: dict) -> None:
    proc.stdin.write((json.dumps(frame) + '\n').encode('utf-8'))
    proc.stdin.flush()


def _recv(proc) -> dict:
    line = proc.stdout.readline()
    assert line, proc.stderr.read().decode('utf-8', 'replace')
    return json.loads(line)


def _terminal(proc, req_id: str) -> dict:
    while True:
        frame = _recv(proc)
        if frame.get('id') == req_id and frame['type'] in ('result', 'error'):
            return frame


def _synth(proc, req_id: str, tmp_path: Path, **params) -> dict:
    params.setdefault('output_path', str(tmp_path / f'{req_id}.wav'))
    _send(proc, {'id': req_id, 'type': 'tts.synthesize', 'params': params})
    return _terminal(proc, req_id)


def test_hello_lists_languages_and_voices(proc):
    hello = _recv(proc)
    assert hello['type'] == 'hello' and hello['addon'] == 'libra-tts' and hello['protocol'] == 1
    [capability] = hello['capabilities']
    assert capability['task'] == 'tts.synthesize'
    assert capability['languages'] == list(voices.LANGUAGES)
    assert capability['voice_clone'] is False
    assert [v['id'] for v in capability['voices']] == [v.id for v in voices.VOICES]
    assert all(v['language'] == '*' and v['sample_rate'] == 24000 for v in capability['voices'])


def test_requests_it_cannot_serve_get_clear_errors(proc, tmp_path):
    _recv(proc)
    _send(proc, {'type': 'ready', 'host': 'subtitld', 'host_version': 'test'})
    assert _synth(proc, 'a', tmp_path, text='Ahoj.', language='cs')['code'] == 'unsupported_language'
    empty = _synth(proc, 'b', tmp_path, text='Hello.', language='')
    assert empty['code'] == 'unsupported_language' and "project's language" in empty['message']
    assert _synth(proc, 'c', tmp_path, text='Hello.', voice='alba', language='en')['code'] == 'unsupported_voice'
    assert _synth(proc, 'd', tmp_path, text='  ', language='en')['code'] == 'bad_params'
    _send(proc, {'id': 'e', 'type': 'tts.synthesize', 'params': {'text': 'Hi.', 'language': 'en'}})
    assert _terminal(proc, 'e')['code'] == 'bad_params'  # no output_path
    _send(proc, {'id': 'f', 'type': 'asr.transcribe', 'params': {}})
    assert _terminal(proc, 'f')['code'] == 'bad_params'


@pytest.mark.parametrize('language, voice', [('zh-CN', 'libra-aliya'), ('pt-BR', ''), ('ja', 'jon'), ('eng', 'libra-sam')])
def test_a_download_that_cannot_reach_the_server_is_retryable(proc, tmp_path, language, voice):
    _recv(proc)
    progress = []
    _send(proc, {'id': 'g', 'type': 'tts.synthesize', 'params': {
        'text': 'Words.', 'language': language, 'voice': voice, 'output_path': str(tmp_path / 'g.wav')}})
    while True:
        frame = _recv(proc)
        if frame['type'] == 'progress':
            progress.append(frame['message'])
        elif frame.get('id') == 'g':
            break
    assert frame['code'] == 'network_unavailable' and frame['retryable'] is True
    assert any('Downloading Libra TTS (1,754 MB)' in message for message in progress), progress


@pytest.mark.parametrize('style, pace', [('whispering', 'slow'), ('nonsense', ''), ('', 'fast'), ('NONE', 'normal')])
def test_any_style_option_still_reaches_the_model(tmp_path, style, pace):
    """Options the add-on does not know are logged and dropped, never an error."""
    process = _start(tmp_path, LIBRA_TTS_STYLE=style, LIBRA_TTS_PACE=pace, LIBRA_TTS_THREADS='x')
    try:
        _recv(process)
        assert _synth(process, 'h', tmp_path, text='Hello.', language='en')['code'] == 'network_unavailable'
    finally:
        process.kill()
        process.communicate()


def test_cancel_of_an_unknown_request_is_ignored(proc, tmp_path):
    _recv(proc)
    _send(proc, {'type': 'cancel', 'target': 'nobody'})
    assert _synth(proc, 'i', tmp_path, text='Hello.', language='en', voice='alba')['code'] == 'unsupported_voice'


def test_shutdown_exits_cleanly(proc):
    _recv(proc)
    _send(proc, {'type': 'shutdown'})
    assert proc.wait(timeout=10) == 0

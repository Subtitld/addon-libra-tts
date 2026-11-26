"""Libra TTS add-on for Subtitld — JSON-line protocol entry point.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy of
the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

What this add-on is
-------------------
Offline text-to-speech with Libra TTS (Apache-2.0), at 24 kHz: 8 built-in
voices, each speaking all 16 of its languages, in one of 12 styles if asked.
Serves `tts.synthesize`. ONNX Runtime runs the model's ONNX release on the
CPU (engine.py). The model downloads on the first line, and the OpenJTalk
dictionary on the first Japanese line (download.py); after that nothing
leaves the machine.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:libra-tts]` and surfaces.

Options (the host sets them from Configure as LIBRA_TTS_<KEY>)
--------------------------------------------------------------
style: one of voices.STYLES, or none; pace: slow or fast, with a style;
threads: CPU threads, 0 for automatic.

Limits
------
One line at a time. A cancel stops the line between frames, or stops the
download (which resumes on the next request).
"""

from __future__ import annotations

import errno
import gc
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

from libra_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from libra_addon import audio, download, tls, voices

ADDON_VERSION = __version__

ERR_MODEL_MISSING = 'model_missing'
ERR_UNSUPPORTED_LANGUAGE = 'unsupported_language'
ERR_UNSUPPORTED_VOICE = 'unsupported_voice'
ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'
ERR_OOM = 'out_of_memory'

# No space left on the device, or over the user's disk quota.
_DISK_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, 'EDQUOT', 122)}
# Beside a package module: frozen, this script itself runs from _internal/.
_PINS_FILE = Path(download.__file__).resolve().parent / 'pins.json'

log = logging.getLogger('libra_addon')


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`, so nothing else can write a
    stray line into the protocol. Falls back to the Python-level swap if the
    fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _env(*names: str) -> str:
    """First non-empty value among `names`, stripped. '' when none are set."""
    for name in names:
        value = (os.environ.get(name) or '').strip()
        if value:
            return value
    return ''


def _env_number(name: str, default: float, low: float, high: float) -> float:
    raw = _env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        log.warning('%s=%r is not a number; using %s', name, raw, default)
        value = default
    return max(low, min(high, value))


def _options() -> dict:
    style = _env('LIBRA_TTS_STYLE').lower()
    if style in ('', 'none', 'neutral'):
        style = ''
    elif style not in voices.STYLES:
        log.warning('LIBRA_TTS_STYLE=%r is not a style; reading without one', style)
        style = ''
    pace = _env('LIBRA_TTS_PACE').lower()
    if pace in ('', 'normal'):
        pace = ''
    elif pace not in voices.PACES:
        log.warning('LIBRA_TTS_PACE=%r is not a pace; using the normal one', pace)
        pace = ''
    if pace and not style:
        log.info('a pace needs a style; reading at the normal pace')
        pace = ''
    return {
        'style': style,
        'pace': pace,
        'threads': int(_env_number('LIBRA_TTS_THREADS', 0, 0, 256)),
    }


def _resolve_language(raw) -> str:
    primary = voices.primary_language(raw)
    if primary in voices.LANGUAGES:
        return primary
    spoken = ', '.join(sorted(voices.LANGUAGE_NAMES.values()))
    if not primary:
        raise _AddonError(ERR_UNSUPPORTED_LANGUAGE,
                          f"Set the project's language first: Libra TTS speaks {spoken}.")
    raise _AddonError(ERR_UNSUPPORTED_LANGUAGE,
                      f'Libra TTS does not speak {raw!r}. It speaks {spoken}; '
                      f'pick another voice engine for other languages.')


def _seed(params: dict) -> int:
    try:
        return int(params.get('seed', 0)) & 0x7FFFFFFF
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# The model: downloaded and loaded on first use, shared by every request
# ---------------------------------------------------------------------------
_pins: dict | None = None
_loaded = None              # engine.Libra
_loaded_threads = None      # the threads _loaded was made with
_model_lock = threading.Lock()

JTALK_DIR_NAME = 'open_jtalk_dic_utf_8-1.11'


def _pin_index() -> dict:
    global _pins
    if _pins is None:
        _pins = json.loads(_PINS_FILE.read_text(encoding='utf-8'))
    return _pins


def pins(key: str = 'model') -> list[dict]:
    """The pinned files of `key` ('model', or 'jtalk' for the Japanese
    dictionary), each with its repository and revision when it has one."""
    entry = _pin_index()[key]
    return [{**pin, 'key': key, 'repo': entry.get('repo'), 'revision': entry.get('revision')}
            for pin in entry['files']]


def model_dir() -> Path:
    """The folder the model's files are in, as upstream's Config reads it."""
    first = pins('model')[0]
    return download.local_path(first).parent


def jtalk_dir() -> Path:
    """Where the OpenJTalk dictionary is unpacked. pyopenjtalk reads it from
    $OPEN_JTALK_DICT_DIR, set at start so it never downloads one itself."""
    return download.cache_root() / JTALK_DIR_NAME


def _megabytes(count: int) -> str:
    return f'{count / 1e6:,.0f} MB'


def _download(state: '_Request', key: str, what: str, start: float, end: float) -> None:
    """Fetch what `key` misses, reporting it from `start` to `end` of the bar."""
    todo = download.missing(pins(key))
    if not todo:
        return
    total = sum(pin['size'] for pin in todo)
    message = f'Downloading {what} ({_megabytes(total)})...'
    _emit_progress(state.req_id, start, message)
    last = [0.0]

    def progress(done: int, total_bytes: int) -> None:
        now = time.monotonic()
        if now - last[0] >= 0.25 or done >= total_bytes:
            last[0] = now
            _emit_progress(state.req_id, start + (end - start) * done / max(1, total_bytes), message)

    started = time.monotonic()
    download.ensure(pins(key), progress, state.cancel.is_set)
    log.info('downloaded %s in %.1fs', _megabytes(total), time.monotonic() - started)


def _ensure_japanese(state: '_Request') -> None:
    """The OpenJTalk dictionary, downloaded and unpacked on the first
    Japanese line. The caller holds _model_lock."""
    target = jtalk_dir()
    stamp = target / '.ok'
    if stamp.is_file():
        return
    _download(state, 'jtalk', 'the Japanese dictionary', 0.3, 0.32)
    archive = download.local_path(pins('jtalk')[0])
    scratch = target.with_name(target.name + '.part')
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    with tarfile.open(archive, 'r:gz') as tar:
        tar.extractall(scratch, filter='data')
    unpacked = scratch / JTALK_DIR_NAME
    if not (unpacked / 'sys.dic').is_file():
        shutil.rmtree(scratch, ignore_errors=True)
        raise _AddonError(ERR_INTERNAL, f'{archive.name} holds no {JTALK_DIR_NAME}/sys.dic')
    shutil.rmtree(target, ignore_errors=True)
    os.replace(unpacked, target)
    shutil.rmtree(scratch, ignore_errors=True)
    stamp.write_text('ok\n', encoding='ascii')
    log.info('unpacked the OpenJTalk dictionary to %s', target)


def _load(state: '_Request', threads: int):
    """Download (once) and load the model. The caller holds _model_lock."""
    global _loaded, _loaded_threads
    from libra_addon import engine  # numpy and onnxruntime: only once a line comes

    threads = threads or engine.default_threads()
    if _loaded is not None and _loaded_threads == threads:
        return _loaded
    _download(state, 'model', 'Libra TTS', 0.0, 0.3)
    _emit_progress(state.req_id, 0.3, 'Loading Libra TTS...')
    started = time.monotonic()
    if _loaded is not None:
        _loaded.close()
    _loaded = _loaded_threads = None
    gc.collect()  # the old sessions, before the new ones come in
    _loaded = engine.Libra(model_dir(), threads)
    _loaded_threads = threads
    log.info('loaded Libra TTS with %d threads in %.1fs', threads, time.monotonic() - started)
    return _loaded


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()


def _handle_synthesize(state: _Request, params: dict) -> None:
    req_id = state.req_id
    text = ' '.join(str(params.get('text') or '').split())
    output_path = params.get('output_path')
    if not text:
        _emit_error(req_id, ERR_BAD_PARAMS, 'text is empty')
        return
    if not isinstance(output_path, str) or not output_path.strip():
        _emit_error(req_id, ERR_BAD_PARAMS, 'output_path is required')
        return
    options = _options()
    try:
        language = _resolve_language(params.get('language'))
    except _AddonError as exc:
        _emit_error(req_id, exc.code, exc.message)
        return
    voice_id = str(params.get('voice') or '')
    voice = voices.by_id(voice_id) if voice_id else voices.DEFAULT
    if voice is None:
        _emit_error(req_id, ERR_UNSUPPORTED_VOICE, f'unknown voice {voice_id!r}')
        return
    seed = _seed(params)

    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    try:
        from libra_addon import engine
        if state.cancel.is_set():
            raise engine.Cancelled()
        with _model_lock:
            model = _load(state, options['threads'])
            if language == 'ja':
                _ensure_japanese(state)
            if state.cancel.is_set():
                raise engine.Cancelled()
            _emit_progress(req_id, 0.32, 'Speaking...')

            def progress(fraction: float) -> None:
                _emit_progress(req_id, 0.32 + 0.68 * fraction, 'Speaking...')

            log.info('synthesize %s: voice=%s language=%s style=%s pace=%s seed=%d chars=%d', req_id,
                     voice.name, language, options['style'] or '-', options['pace'] or '-', seed, len(text))
            started = time.monotonic()
            wav = model.synthesize(text, voice.name, language, style=options['style'] or None,
                                   pace=options['pace'] or None, seed=seed, progress=progress,
                                   cancelled=state.cancel.is_set)
            took = time.monotonic() - started
        if state.cancel.is_set():
            raise engine.Cancelled()
        if not len(wav):
            raise _AddonError(ERR_BAD_PARAMS, 'The line has nothing to say: no words in it.')
        audio.write_wav(Path(output_path), wav, engine.SAMPLE_RATE)
        duration = len(wav) / engine.SAMPLE_RATE
        log.info('synthesize %s: %.2fs of audio in %.2fs', req_id, duration, took)
        outcome = ('result', {
            'path': output_path,
            'duration_sec': round(duration, 3),
            'sample_rate': engine.SAMPLE_RATE,
            'channels': 1,
            'voice': voice.id,
        })
    except (download.Cancelled, _cancelled_type()):
        log.info('synthesize %s: cancelled', req_id)
        outcome = ('error', ERR_CANCELLED, 'cancelled', False)
    except download.DownloadError as exc:
        log.warning('synthesize %s: download failed: %s', req_id, exc)
        outcome = ('error', ERR_NETWORK, f'Could not download the model: {exc}', True)
    except _AddonError as exc:
        log.warning('synthesize %s failed: [%s] %s', req_id, exc.code, exc.message)
        outcome = ('error', exc.code, exc.message, exc.retryable)
    except MemoryError:
        outcome = ('error', ERR_OOM, 'Out of memory. Libra TTS needs about 3 GB free.', False)
    except OSError as exc:
        log.exception('synthesize %s failed', req_id)
        if getattr(exc, 'errno', None) in _DISK_FULL_ERRNOS:
            outcome = ('error', ERR_DISK_FULL, f'Out of disk space: {exc}', False)
        else:
            outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)
    except Exception as exc:  # noqa: BLE001 — every path must end in one terminal frame
        log.exception('synthesize %s failed', req_id)
        outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)

    if outcome[0] == 'result':
        _emit_progress(req_id, 1.0, '')
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _cancelled_type():
    from libra_addon import engine
    return engine.Cancelled


def _spawn(req_id: str, target, *args) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, *args)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'libra-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{
            'task': 'tts.synthesize',
            'languages': list(voices.LANGUAGES),
            'voices': voices.manifest_voices(),
            'voice_clone': False,
        }],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == 'tts.synthesize':
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('tts.synthesize without id')
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_synthesize, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Check what the frozen bundle needs, without the network or the model.

    ONNX Runtime must load and run a graph, the pins must be there, the
    Unicode database the tokenizer's pattern is built from, pyopenjtalk's
    native module, and the TLS and hashing modules the downloads use.
    """
    import ssl

    import numpy as np
    import onnxruntime as ort
    import pyopenjtalk  # noqa: F401  the native module must load; the dictionary downloads later

    from libra_addon import bpe, engine
    from libra_addon.upstream import sampling

    from onnxruntime import InferenceSession
    ort.disable_telemetry_events()
    session = InferenceSession(_tiny_graph(), providers=['CPUExecutionProvider'])
    doubled = session.run(None, {'x': np.ones(3, dtype=np.float32)})[0]
    # The pattern is built from the Unicode database the bundle carries.
    words = bpe._pattern().findall("It's 3 o'clock, 你好 Żółć HTTPServer!")
    complete = [p['path'] for p in pins('model')] == list(engine.FILES) and len(pins('jtalk')) == 1
    draw = sampling.sample(np.zeros(8, np.float32), 1, 2, 3)
    ok = bool(np.allclose(doubled, 2)) and complete and len(words) == 11 and draw == 1
    report = {
        'ok': ok,
        'version': ADDON_VERSION,
        'onnxruntime': ort.__version__,
        'numpy': np.__version__,
        'pins': len(pins('model')),
        'words': len(words),
        'draw': draw,
        'openssl': ssl.OPENSSL_VERSION,
        'sha256': hashlib.sha256(b'').hexdigest()[:8],
        'ca_bundle': os.environ.get('SSL_CERT_FILE', ''),
        'jtalk_dir': os.environ.get('OPEN_JTALK_DICT_DIR', ''),
    }
    # ASCII: a Windows console encodes cp1252.
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0 if ok else 1


def _tiny_graph() -> bytes:
    """A serialized ONNX model computing x + x, written without the onnx package."""
    def varint(n: int) -> bytes:
        out = b''
        while True:
            byte, n = n & 0x7F, n >> 7
            out += bytes([byte | (0x80 if n else 0)])
            if not n:
                return out

    def field(number: int, payload: bytes) -> bytes:  # length-delimited
        return varint(number << 3 | 2) + varint(len(payload)) + payload

    def number(field_no: int, value: int) -> bytes:   # varint
        return varint(field_no << 3) + varint(value)

    node = field(1, b'x') + field(1, b'x') + field(2, b'y') + field(4, b'Add')
    dim = field(1, number(1, 3))                                  # TensorShapeProto.Dimension
    tensor = number(1, 1) + field(2, dim)                         # elem_type FLOAT, shape
    value_type = field(1, tensor)                                 # TypeProto.tensor_type

    def value_info(name: bytes) -> bytes:
        return field(1, name) + field(2, value_type)

    graph = field(1, node) + field(2, b'g') + field(11, value_info(b'x')) + field(12, value_info(b'y'))
    opset = field(1, b'') + number(2, 13)
    return number(1, 8) + field(7, graph) + field(8, opset)


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'libra-tts-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(_env('LIBRA_TTS_ADDON_LOG_LEVEL') or 'INFO').upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    # Before pyopenjtalk is imported: it reads this once, and downloads a dictionary
    # into its own folder when the folder it names is missing.
    os.environ['OPEN_JTALK_DICT_DIR'] = str(jtalk_dir())
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('libra-tts-addon %s on %s %s, python %s',
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        _stop_workers()
    return rc


if __name__ == '__main__':
    sys.exit(main())

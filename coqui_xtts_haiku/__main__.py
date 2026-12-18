"""Coqui XTTS add-on for Subtitld, Haiku build: the JSON-line protocol.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Serves `tts.synthesize` with XTTS v2 run by audio.cpp on the CPU (see
engine.py), where the other platforms' build (coqui_xtts_addon.py) runs it on
PyTorch, which Haiku does not have. The weights (568 MB) download on the first
line, into the host's model cache; nothing else leaves the machine.

Wire format: one JSON object per line on stdin/stdout, as coqui_xtts_addon.py
speaks it. Stderr is free-form logging.

    request   {type: tts.synthesize, id, params: {text, voice, output_path,
               language?, voice_ref_audio?, seed?}}
    progress  {value, message}
    result    {path, duration_sec, sample_rate, channels}: 16-bit mono WAV, 24 kHz

A line is in any of the other platforms' languages but Japanese
(voices.LANGUAGES); outside English its numbers and symbols are written out,
and Chinese and Korean romanized, by upstream XTTS's own code (textnorm.py)
before audio.cpp sees it. Voices are the other platforms' ids (voices.py): `xtts-female-1` and
`xtts-male-1` are reference clips shipped in the package, `xtts-clone` clones
the request's voice_ref_audio. As on the other platforms, a voice_ref_audio
(or the configured default) is cloned whatever the voice.

Settings (Configure, passed as COQUI_XTTS_<KEY>; XTTS_<KEY> is read too):
voice_ref_audio, the default reference for `xtts-clone`; device is ignored
(audio.cpp runs on the CPU). COQUI_XTTS_THREADS sets audio.cpp's threads
(0: the cores).

One line at a time; a second waits for the first. A line is spoken sentence
by sentence, so a cancel stops it between two sentences, or stops the
download, which resumes next time.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import platform
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from coqui_xtts_haiku import ADDON_ID, PROTOCOL_VERSION, __version__, engine, spec, textnorm, voices

TASK = 'tts.synthesize'

ERR_BAD_PARAMS = 'bad_params'
ERR_UNSUPPORTED_VOICE = 'unsupported_voice'
ERR_UNSUPPORTED_LANGUAGE = 'unsupported_language'
ERR_MODEL_MISSING = 'model_missing'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_OOM = 'oom'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'

# XTTS's own pause between two sentences (Coqui TTS's synthesizer adds 10000
# samples of silence after each one).
SENTENCE_PAUSE_SEC = 10000 / spec.SAMPLE_RATE

log = logging.getLogger(ADDON_ID)


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`: native code (audio.cpp,
    ggml) may write to fd 1 directly. Falls back to the Python-level swap if
    the fd dance fails.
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


def write_frame(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def emit_progress(rid: str, value: float, message: str = '') -> None:
    write_frame({'id': rid, 'type': 'progress',
                 'data': {'value': max(0.0, min(1.0, float(value))), 'message': message}})


def emit_error(rid: str, code: str, message: str, retryable: bool = False) -> None:
    write_frame({'id': rid, 'type': 'error',
                 'data': {'code': code, 'message': message, 'retryable': retryable}})


def emit_result(rid: str, data: dict) -> None:
    write_frame({'id': rid, 'type': 'result', 'data': data})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
# A sentence ends at . ! ? … (or their full-width forms, and the Arabic
# question mark), maybe with a closing quote or bracket, followed by a space.
_SENTENCE_END = re.compile(r'(?<=[.!?…。！？؟])\s+|(?<=[.!?…。！？؟]["”»’)\]])\s+')
_MIN_SENTENCE = 12   # characters; a shorter piece ("Oh.", "Mr.") joins the next one


def spoken(sentence: str, language: str) -> str:
    """The sentence as XTTS should read it: numbers and symbols written out
    outside English, as upstream XTTS does (textnorm.py); audio.cpp does the rest."""
    try:
        return textnorm.normalize(sentence, language)
    except Exception:  # noqa: BLE001 - num2words on an odd number: say it as it is
        log.warning('could not write out the numbers of %r in %s; speaking it as it is', sentence, language,
                    exc_info=True)
        return sentence


def sentences(text: str) -> list[str]:
    """`text` in sentences, as XTTS speaks them one at a time."""
    pieces = [p.strip() for p in _SENTENCE_END.split(' '.join(text.split())) if p.strip()]
    out: list[str] = []
    carry = ''
    for piece in pieces:
        piece = f'{carry} {piece}'.strip() if carry else piece
        if len(piece) < _MIN_SENTENCE:
            carry = piece
            continue
        out.append(piece)
        carry = ''
    if carry:
        if out:
            out[-1] = f'{out[-1]} {carry}'
        else:
            out.append(carry)
    return out


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _threads() -> int:
    raw = engine.env_option('threads') or '0'
    try:
        return max(0, min(256, int(float(raw))))
    except (TypeError, ValueError):
        log.warning('threads=%r is not a number; picking the cores', raw)
        return 0


def _seed(raw) -> int | None:
    if raw in (None, ''):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        log.warning('seed=%r is not a whole number; sampling without one', raw)
        return None


_told_device = False


def _say_device_once() -> None:
    global _told_device
    device = engine.env_option('device')
    if device and device != 'cpu' and not _told_device:
        _told_device = True
        log.info('this is the Haiku build: audio.cpp runs XTTS on the CPU (device=%s is ignored)', device)


# ---------------------------------------------------------------------------
# The model: loaded on first use, shared by every request
# ---------------------------------------------------------------------------
_loaded: engine.Loaded | None = None
_loaded_threads = -1
_model_lock = threading.Lock()   # held for the whole line: one session, one line at a time


def _size(count: int) -> str:
    return f'{count / 1e9:.2f} GB' if count >= 1e9 else f'{count / 1e6:.0f} MB'


def _load_model(rid: str, cancelled, threads: int) -> engine.Loaded:
    """Download (once) and load. The caller holds _model_lock."""
    global _loaded, _loaded_threads
    if _loaded is not None and _loaded_threads == threads:
        return _loaded
    if _loaded is not None:
        engine.close(_loaded)
        _loaded = None
    folder = engine.model_dir()
    if not engine.weights_present(folder):
        emit_progress(rid, 0.0, f'Downloading {spec.MODEL_NAME} ({_size(engine.missing_bytes(folder))}, once)...')
        last = [0.0]

        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if now - last[0] < 1.0 and done < total:
                return
            last[0] = now
            emit_progress(rid, 0.3 * (done / total if total else 1.0),
                          f'Downloading {spec.MODEL_NAME}: {_size(done)} of {_size(total)}')

        log.info('weights missing in %s; downloading', folder)
        try:
            engine.ensure_weights(folder, progress, cancelled)
        except engine.DownloadError as exc:
            raise _AddonError(ERR_NETWORK, f'Could not download {spec.MODEL_NAME}: {exc}', retryable=True) from exc
        except OSError as exc:
            if getattr(exc, 'errno', None) == errno.ENOSPC:
                raise _AddonError(ERR_DISK_FULL, f'Out of disk space downloading {spec.MODEL_NAME} to {folder} '
                                                 f'(it needs {_size(engine.MODEL_BYTES)}).') from exc
            raise
    emit_progress(rid, 0.3, f'Loading {spec.MODEL_NAME}...')
    started = time.monotonic()
    try:
        _loaded = engine.load(engine.model_path(folder), threads)
    except engine.EngineError as exc:
        raise _AddonError(ERR_MODEL_MISSING if 'missing' in str(exc) else ERR_INTERNAL,
                          f'{spec.MODEL_NAME} could not be loaded: {exc}') from exc
    _loaded_threads = threads
    log.info('%s loaded in %.1fs, %d threads%s', spec.MODEL_NAME, time.monotonic() - started, _loaded.threads,
             f' on CPUs {_loaded.cpus[0]}-{_loaded.cpus[-1]} (the performance cores)' if _loaded.cpus else '')
    return _loaded


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
class _Request:
    def __init__(self, rid: str):
        self.rid = rid
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_pending_cancel: set[str] = set()   # cancels that came before their request
_active_lock = threading.Lock()


def _reference(voice_id: str, params: dict) -> Path:
    """The clip the line is spoken in the voice of, or an _AddonError."""
    speaker_wav = params.get('voice_ref_audio') or engine.env_option('voice_ref_audio') or None
    if voice_id == voices.CLONE and not speaker_wav:
        raise _AddonError(ERR_BAD_PARAMS,
                          'xtts-clone voice requires `voice_ref_audio` (path to 6+s reference clip)')
    if speaker_wav:
        return Path(os.path.expanduser(str(speaker_wav)))
    clip = voices.clip_for(voice_id)
    if clip is None:
        raise _AddonError(ERR_UNSUPPORTED_VOICE,
                          f'unknown voice id: {voice_id!r} (supported: {sorted(voices.BUILTIN)} or xtts-clone)')
    if not clip.is_file():
        raise _AddonError(ERR_MODEL_MISSING, f'The {voice_id} voice is missing from the add-on ({clip}). '
                                             f'Reinstall it.')
    return clip


def handle_synthesize(state: _Request, params: dict) -> None:
    rid = state.rid
    text = params.get('text')
    voice_id = params.get('voice')
    output_path = params.get('output_path')
    language = voices.xtts_language(params.get('language') or 'en')
    if not text or not voice_id or not output_path or not isinstance(text, str):
        emit_error(rid, ERR_BAD_PARAMS, 'text, voice, and output_path are all required')
        return
    if language not in voices.LANGUAGES:
        emit_error(rid, ERR_UNSUPPORTED_LANGUAGE,
                   f'The Haiku build of XTTS does not speak {language!r}; it speaks '
                   f'{", ".join(voices.LANGUAGES)}.')
        return
    seed = _seed(params.get('seed'))
    _say_device_once()
    cancelled = state.cancel.is_set
    output = Path(output_path)
    part = output.with_name(output.name + '.part')
    try:
        reference_path = _reference(voice_id, params)
        if cancelled():
            raise engine.Cancelled()
        reference = engine.read_reference(reference_path)
        pieces = sentences(text)
        if not pieces:
            raise _AddonError(ERR_BAD_PARAMS, 'the text has nothing to say')
        emit_progress(rid, 0.02, f'Waiting for {spec.MODEL_NAME}...')
        with _model_lock:
            if cancelled():
                raise engine.Cancelled()
            loaded = _load_model(rid, cancelled, _threads())
            started = time.monotonic()
            emit_progress(rid, 0.4, 'Synthesizing...')
            pause = np.zeros(int(round(SENTENCE_PAUSE_SEC * spec.SAMPLE_RATE)), dtype=np.float32)
            audio: list[np.ndarray] = []
            for index, piece in enumerate(pieces):
                if cancelled():
                    raise engine.Cancelled()
                if audio:
                    audio.append(pause)
                # A seed makes a take repeatable; another seed is another take.
                audio.append(engine.speak(loaded, spoken(piece, language), reference, language,
                                          seed=None if seed is None else seed + index))
                emit_progress(rid, 0.4 + 0.55 * (index + 1) / len(pieces), 'Synthesizing...')
            took = time.monotonic() - started
        if cancelled():
            raise engine.Cancelled()
        samples = np.concatenate(audio)
        output.parent.mkdir(parents=True, exist_ok=True)
        duration = engine.write_wav(part, samples)
        os.replace(part, output)
        log.info('%s: %.1f s of speech in %.1f s (%d sentence(s), %s, voice %s)', rid, duration, took,
                 len(pieces), language, voice_id)
    except engine.Cancelled:
        log.info('%s: cancelled', rid)
        emit_error(rid, ERR_CANCELLED, 'cancelled')
        return
    except _AddonError as exc:
        log.warning('%s failed: [%s] %s', rid, exc.code, exc.message)
        emit_error(rid, exc.code, exc.message, exc.retryable)
        return
    except engine.UnreadableReference as exc:
        emit_error(rid, ERR_BAD_PARAMS, str(exc))
        return
    except MemoryError:
        emit_error(rid, ERR_OOM, f'Out of memory. {spec.MODEL_NAME} needs about {spec.RAM_GB:g} GB free.')
        return
    except OSError as exc:
        log.exception('%s failed', rid)
        code = ERR_DISK_FULL if exc.errno == errno.ENOSPC else ERR_INTERNAL
        emit_error(rid, code, f'synthesize failed: {exc}')
        return
    except Exception as exc:  # noqa: BLE001 - every path must end in one terminal frame
        log.exception('%s failed', rid)
        if 'out of memory' in str(exc).lower():
            emit_error(rid, ERR_OOM, f'Out of memory: {exc}')
        else:
            emit_error(rid, ERR_INTERNAL, f'synthesize failed: {exc}')
        return
    finally:
        try:
            part.unlink()
        except OSError:
            pass

    if duration <= 0.0:
        emit_error(rid, ERR_INTERNAL, 'the model gave no speech for this line; try again')
        return
    emit_progress(rid, 0.99, 'Finalizing...')
    emit_result(rid, {'path': str(output), 'duration_sec': duration,
                      'sample_rate': spec.SAMPLE_RATE, 'channels': 1})


def _spawn(rid: str, params: dict) -> None:
    state = _Request(rid)
    with _active_lock:
        if rid in _pending_cancel:
            _pending_cancel.discard(rid)
            state.cancel.set()
        _active[rid] = state

    def _run():
        try:
            handle_synthesize(state, params)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            emit_error(rid, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(rid, None)

    thread = threading.Thread(target=_run, name=f'{ADDON_ID}-{rid}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def hello() -> dict:
    return {
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': __version__,
        'capabilities': [{'task': TASK, 'languages': voices.languages(), 'voices': voices.voices(),
                          'voice_clone': True}],
    }


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('\ufeff')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError:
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
        rid = frame.get('id', '')
        if ftype == 'shutdown':
            log.info('shutdown received; exiting')
            return 0
        if ftype == 'cancel':
            target = (frame.get('data') or {}).get('target') or frame.get('target')
            if isinstance(target, str) and target:
                with _active_lock:
                    state = _active.get(target)
                    if state is None:
                        _pending_cancel.add(target)
                if state is not None:
                    log.info('cancel %s', target)
                    state.cancel.set()
            continue
        if ftype == TASK:
            params = frame.get('params')
            params = {} if params is None else params
            if not isinstance(rid, str) or not rid:
                log.warning('%s without id', TASK)
                continue
            if not isinstance(params, dict):
                emit_error(rid, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(rid, params)
            continue
        if not rid:
            continue    # host control frames (`ready`) need no answer
        emit_error(rid, ERR_BAD_PARAMS, f'unknown request type: {ftype!r}')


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
    """Load audio.cpp and find XTTS in it, read both built-in voices, run the
    text preprocessing with each of its packages, and, when the weights are
    there, speak a short line with one of them."""
    import ssl

    families = engine.families()
    if spec.FAMILY not in families:
        raise SystemExit(f'audio.cpp has no {spec.FAMILY} family, only {families}')
    report = {
        'ok': True,
        'version': __version__,
        'runtime': engine.runtime_version(),
        'families': families,
        'threads': engine.default_threads(),
        'voices': {voice: engine.read_reference(voices.clip_for(voice)).frames for voice in voices.BUILTIN},
        # textnorm's packages (bin/lib/), in the languages that use each of them
        'textnorm': {lang: spoken(text, lang) for lang, text in (('es', '25'), ('zh-cn', '你好'), ('ko', '안녕'))},
        'openssl': ssl.OPENSSL_VERSION,
    }
    report['model'] = engine.weights_present(engine.model_dir())
    if report['model']:
        loaded = engine.load(engine.model_path(engine.model_dir()), 0)
        try:
            clip = engine.read_reference(voices.clip_for('xtts-female-1'))
            report['frames'] = len(engine.speak(loaded, 'Hello.', clip, 'en', seed=1))
        finally:
            engine.close(loaded)
    engine._ssl_context()
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'{ADDON_ID}-addon {__version__}', flush=True)
        return 0
    logging.basicConfig(
        level=(engine.env_option('addon_log_level') or 'INFO').upper(),
        format=f'[{ADDON_ID}] %(levelname)s %(message)s',
        stream=sys.stderr,
    )
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('%s-addon %s (Haiku build) on %s %s, python %s', ADDON_ID, __version__, platform.system(),
             platform.machine(), platform.python_version())
    write_frame(hello())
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
    code = main()
    # Leave without interpreter shutdown: a line may still be inside audio.cpp,
    # and normal teardown could free what it is using. Every frame is flushed.
    sys.stderr.flush()
    os._exit(code)

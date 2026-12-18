"""tts.synthesize through the request handler and the frame loop, with a stand-in for the model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The requests, voice ids and error codes are coqui_xtts_addon.py's.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from conftest import write_clip
from coqui_xtts_haiku import __main__ as addon
from coqui_xtts_haiku import ADDON_ID, __version__, engine, spec, voices

REPO = Path(__file__).resolve().parents[1]


def _terminal(frames):
    final = [f for f in frames if f['type'] in ('result', 'error')]
    assert len(final) == 1, frames
    return final[0]


def _code(frames):
    return _terminal(frames)['data']['code']


def test_a_built_in_voice_speaks_from_its_clip(run, fake, tmp_path):
    out = tmp_path / 'line.wav'
    frames = run({'text': 'Hello there. How are you today?', 'voice': 'xtts-male-1', 'language': 'en',
                  'output_path': str(out)})
    final = _terminal(frames)
    assert final['type'] == 'result', final
    data = final['data']
    assert data['path'] == str(out) and data['sample_rate'] == 24000 and data['channels'] == 1
    with wave.open(str(out), 'rb') as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
        assert abs(wav.getnframes() / 24000 - data['duration_sec']) < 1e-6
    # Two sentences, a pause between them.
    assert [c['text'] for c in fake.calls] == ['Hello there.', 'How are you today?']
    expected = (0.25 * 2 + 0.25 * 4) + addon.SENTENCE_PAUSE_SEC
    assert abs(data['duration_sec'] - expected) < 0.01
    # The reference is the voice's own clip.
    clip = engine.read_reference(voices.clip_for('xtts-male-1'))
    assert fake.calls[0]['reference'] == (clip.rate, clip.channels, clip.frames)
    values = [f['data']['value'] for f in frames if f['type'] == 'progress']
    assert values == sorted(values)
    assert not out.with_name(out.name + '.part').exists()


def test_both_built_in_voices_have_their_clips():
    for voice in voices.BUILTIN:
        clip = engine.read_reference(voices.clip_for(voice))
        assert clip.rate == 24000 and clip.channels == 1
        assert 6.0 <= clip.frames / clip.rate <= 15.0


def test_a_clone_speaks_from_the_requests_reference(run, fake, tmp_path):
    ref = write_clip(tmp_path / 'ref.wav', seconds=3.0, rate=44100, channels=2)
    final = _terminal(run({'text': 'Bonjour à tous.', 'voice': 'xtts-clone', 'language': 'fr-FR',
                           'voice_ref_audio': str(ref), 'seed': 7, 'output_path': str(tmp_path / 'o.wav')}))
    assert final['type'] == 'result', final
    assert fake.calls == [{'text': 'bonjour à tous.', 'language': 'fr', 'seed': 7,
                           'reference': (44100, 2, 3 * 44100)}]


def test_numbers_are_written_out_outside_english(run, fake, tmp_path):
    """As upstream XTTS does; audio.cpp does it for English only, so English is left as it is."""
    run({'text': 'El tren sale a las 7 y cuesta 25 euros.', 'voice': 'xtts-male-1', 'language': 'es',
         'output_path': str(tmp_path / 'o.wav')})
    run({'text': 'The train leaves at 7.', 'voice': 'xtts-male-1', 'language': 'en',
         'output_path': str(tmp_path / 'o.wav')})
    assert [c['text'] for c in fake.calls] == ['el tren sale a las siete y cuesta veinticinco euros.',
                                               'The train leaves at 7.']


def test_a_clone_without_a_reference_is_refused(run, fake, tmp_path):
    frames = run({'text': 'Hi there, friend.', 'voice': 'xtts-clone', 'output_path': str(tmp_path / 'o.wav')})
    assert _code(frames) == 'bad_params'
    assert fake.loads == 0


def test_the_configured_default_reference_is_cloned_whatever_the_voice(run, fake, tmp_path, monkeypatch):
    """As coqui_xtts_addon.py does: a speaker_wav makes every voice a clone."""
    ref = write_clip(tmp_path / 'default.wav', seconds=2.5, rate=16000)
    for prefix in (spec.ENV_PREFIX, spec.LEGACY_ENV_PREFIX):
        monkeypatch.setenv(f'{prefix}_VOICE_REF_AUDIO', str(ref))
        fake.calls.clear()
        for voice in ('xtts-clone', 'xtts-female-1'):
            assert _terminal(run({'text': 'One more line for you.', 'voice': voice,
                                  'output_path': str(tmp_path / 'o.wav')}))['type'] == 'result'
        assert [c['reference'] for c in fake.calls] == [(16000, 1, 40000)] * 2
        monkeypatch.delenv(f'{prefix}_VOICE_REF_AUDIO')


def test_an_unknown_voice_is_refused_before_loading(run, fake, tmp_path):
    frames = run({'text': 'Hello there.', 'voice': 'xtts-robot', 'output_path': str(tmp_path / 'o.wav')})
    assert _code(frames) == 'unsupported_voice'
    assert fake.loads == 0


def test_missing_params_are_refused(run, tmp_path):
    for params in ({}, {'text': 'x', 'voice': 'xtts-male-1'}, {'voice': 'xtts-male-1', 'output_path': 'o.wav'}):
        assert _code(run(params)) == 'bad_params'


def test_a_language_the_haiku_build_does_not_speak_is_refused(run, fake, tmp_path):
    for language in ('ja', 'ja-JP', 'hi', 'xx'):
        frames = run({'text': 'Hello there.', 'voice': 'xtts-male-1', 'language': language,
                      'output_path': str(tmp_path / 'o.wav')})
        assert _code(frames) == 'unsupported_language', language
    assert fake.loads == 0


def test_seeds_differ_by_sentence_and_none_stays_none(run, fake, tmp_path):
    text = 'The first sentence is here. The second one follows it. And a third.'
    run({'text': text, 'voice': 'xtts-female-1', 'seed': 100, 'output_path': str(tmp_path / 'o.wav')})
    assert [c['seed'] for c in fake.calls] == [100, 101, 102]
    fake.calls.clear()
    run({'text': text, 'voice': 'xtts-female-1', 'output_path': str(tmp_path / 'o.wav')})
    assert [c['seed'] for c in fake.calls] == [None, None, None]


def test_the_model_is_loaded_once(run, fake, tmp_path):
    for _ in range(3):
        assert _terminal(run({'text': 'Hello there friend.', 'voice': 'xtts-male-1',
                              'output_path': str(tmp_path / 'o.wav')}))['type'] == 'result'
    assert fake.loads == 1


def test_a_cancel_between_sentences_leaves_no_file(run, fake, tmp_path):
    state = addon._Request('req-1')
    fake.on_call = lambda calls: state.cancel.set() if calls == 1 else None
    out = tmp_path / 'o.wav'
    frames = run({'text': 'The first sentence is here. The second one follows it.', 'voice': 'xtts-male-1',
                  'output_path': str(out)}, state)
    assert _code(frames) == 'cancelled'
    assert len(fake.calls) == 1
    assert list(tmp_path.glob('o.wav*')) == []


def test_a_failing_model_is_one_error(run, fake, monkeypatch, tmp_path):
    def broken(*args, **kwargs):
        raise engine.EngineError('boom')
    monkeypatch.setattr(engine, 'speak', broken)
    final = _terminal(run({'text': 'Hello there.', 'voice': 'xtts-male-1', 'output_path': str(tmp_path / 'o.wav')}))
    assert final['data']['code'] == 'internal' and 'boom' in final['data']['message']


def test_a_download_failure_is_retryable(run, fake, monkeypatch, tmp_path):
    monkeypatch.setattr(engine, 'weights_present', lambda folder: False)

    def offline(folder, progress, cancel):
        raise engine.DownloadError('no network')
    monkeypatch.setattr(engine, 'ensure_weights', offline)
    final = _terminal(run({'text': 'Hello there.', 'voice': 'xtts-male-1', 'output_path': str(tmp_path / 'o.wav')}))
    assert final['data']['code'] == 'network_unavailable' and final['data']['retryable'] is True


def test_an_unreadable_reference_is_bad_params(run, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(engine, '_find_ffmpeg', lambda: None)
    bad = tmp_path / 'ref.mp3'
    bad.write_bytes(b'not audio')
    frames = run({'text': 'Hello there.', 'voice': 'xtts-clone', 'voice_ref_audio': str(bad),
                  'output_path': str(tmp_path / 'o.wav')})
    assert _code(frames) == 'bad_params'


def test_the_device_setting_is_ignored_and_said_once(run, fake, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(addon, '_told_device', False)
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_DEVICE', 'cuda')
    with caplog.at_level(logging.INFO, logger=addon.log.name):
        for _ in range(2):
            run({'text': 'Hello there.', 'voice': 'xtts-male-1', 'output_path': str(tmp_path / 'o.wav')})
    said = [r.getMessage() for r in caplog.records if 'device=cuda is ignored' in r.getMessage()]
    assert len(said) == 1


def test_threads_come_from_the_environment(monkeypatch):
    for prefix in (spec.ENV_PREFIX, spec.LEGACY_ENV_PREFIX):
        monkeypatch.delenv(f'{prefix}_THREADS', raising=False)
    assert addon._threads() == 0
    monkeypatch.setenv(f'{spec.LEGACY_ENV_PREFIX}_THREADS', '3')
    assert addon._threads() == 3
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_THREADS', '5')
    assert addon._threads() == 5
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_THREADS', 'many')
    assert addon._threads() == 0


def test_the_frame_loop_answers_every_request(monkeypatch):
    frames: list[dict] = []
    monkeypatch.setattr(addon, 'write_frame', frames.append)
    started = []
    monkeypatch.setattr(addon, '_spawn', lambda rid, params: started.append((rid, params)))
    lines = [{'type': 'ready', 'host': 'test'},
             {'id': 'a', 'type': 'tts.synthesize', 'params': {'text': 'x'}},
             {'id': 'b', 'type': 'tts.synthesize', 'params': []},
             {'id': 'c', 'type': 'audio.separate', 'params': {}},
             {'type': 'cancel', 'data': {'target': 'zzz'}},
             {'type': 'shutdown'}]
    stream = io.BytesIO(b'not json\n' + b''.join(json.dumps(line).encode() + b'\n' for line in lines))
    monkeypatch.setattr(addon, '_PROTO_IN', stream)
    assert addon._main_loop() == 0
    assert started == [('a', {'text': 'x'})]
    assert [(f['id'], f['data']['code']) for f in frames] == [('b', 'bad_params'), ('c', 'bad_params')]
    assert 'zzz' in addon._pending_cancel
    addon._pending_cancel.discard('zzz')


def test_a_cancel_before_its_request_cancels_it(run, fake, tmp_path, monkeypatch):
    frames: list[dict] = []
    monkeypatch.setattr(addon, 'write_frame', frames.append)
    addon._pending_cancel.add('early')
    monkeypatch.setattr(addon.threading, 'Thread', _InlineThread)
    addon._spawn('early', {'text': 'Hello there.', 'voice': 'xtts-male-1', 'output_path': str(tmp_path / 'o.wav')})
    assert _code(frames) == 'cancelled'
    assert fake.loads == 0


class _InlineThread:
    def __init__(self, target, name=None, daemon=None):
        self._target = target

    def start(self):
        self._target()

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


def test_hello_names_the_task_voices_and_languages():
    hello = addon.hello()
    assert hello['addon'] == ADDON_ID and hello['version'] == __version__ and hello['protocol'] == 1
    [capability] = hello['capabilities']
    assert capability['task'] == 'tts.synthesize' and capability['voice_clone'] is True
    assert [v['id'] for v in capability['voices']] == ['xtts-female-1', 'xtts-male-1', 'xtts-clone']
    assert capability['languages'] == voices.LANGUAGES


def test_the_process_says_hello_and_leaves_on_shutdown(tmp_path):
    """The real entry point, as tools/build_haiku.py's boot.py runs it (python -I)."""
    env = dict(os.environ, PYTHONPATH='')
    proc = subprocess.run([sys.executable, '-I', '-c',
                           f'import sys; sys.path.insert(0, {str(REPO)!r}); '
                           'from coqui_xtts_haiku.__main__ import main; sys.exit(main())'],
                          input='{"type": "ready"}\n{"type": "shutdown"}\n', capture_output=True, text=True,
                          timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(lines) == 1 and lines[0]['type'] == 'hello'


@pytest.mark.parametrize('flag', ['--version'])
def test_version_flag(flag):
    proc = subprocess.run([sys.executable, '-m', 'coqui_xtts_haiku', flag], capture_output=True, text=True,
                          cwd=REPO, timeout=60)
    assert proc.stdout.strip() == f'{ADDON_ID}-addon {__version__}'

"""Shared fixtures: a stand-in for the model, and a request run through the handler.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coqui_xtts_haiku import __main__ as addon  # noqa: E402
from coqui_xtts_haiku import engine, spec  # noqa: E402


def write_clip(path: Path, seconds: float = 2.0, rate: int = 22050, channels: int = 1) -> Path:
    """A 16-bit WAV of a tone, as a voice reference."""
    t = np.arange(int(seconds * rate)) / rate
    tone = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.repeat(tone, channels).tobytes())
    return path


class FakeModel:
    """Speaks every sentence as a quarter second of tone per word; records what it was asked."""

    def __init__(self):
        self.loads = 0
        self.calls: list[dict] = []
        self.on_call = None

    def load(self, path, threads=0):
        self.loads += 1
        return engine.Loaded(lib=None, registry=None, model=None, session=None, threads=threads or 4)

    def speak(self, loaded, text, reference, language, seed=None, options=None):
        self.calls.append({'text': text, 'language': language, 'seed': seed,
                           'reference': (reference.rate, reference.channels, reference.frames)})
        if self.on_call is not None:
            self.on_call(len(self.calls))
        frames = int(0.25 * spec.SAMPLE_RATE * len(text.split()))
        return (0.2 * np.sin(np.arange(frames) * 0.05)).astype(np.float32)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    model = FakeModel()
    monkeypatch.setattr(engine, 'load', model.load)
    monkeypatch.setattr(engine, 'speak', model.speak)
    monkeypatch.setattr(engine, 'close', lambda loaded: None)
    monkeypatch.setattr(engine, 'weights_present', lambda folder: True)
    monkeypatch.setattr(addon, '_loaded', None)
    monkeypatch.setattr(addon, '_loaded_threads', -1)
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path / 'models'))
    for prefix in (spec.ENV_PREFIX, spec.LEGACY_ENV_PREFIX):
        for key in ('THREADS', 'VOICE_REF_AUDIO', 'DEVICE', 'MODEL_DIR'):
            monkeypatch.delenv(f'{prefix}_{key}', raising=False)
    return model


@pytest.fixture
def run(fake, monkeypatch):
    """run(params) -> frames: one tts.synthesize request through the handler."""
    frames: list[dict] = []
    monkeypatch.setattr(addon, 'write_frame', frames.append)

    def _run(params: dict, state=None):
        state = state or addon._Request('req-1')
        frames.clear()
        addon.handle_synthesize(state, params)
        return list(frames)
    return _run


def pytest_configure(config):
    config.addinivalue_line('markers', "weights: needs the model's weights and audio.cpp")

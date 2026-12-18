"""audio.cpp as built by tools/build_native.py: loaded, typed, and speaking.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Needs build/assets/audiocpp/ (run tools/build_native.py first; skipped
without it). The tests marked `weights` also need the weights, already in
$SUBTITLD_MODELS_DIR/coqui-xtts/XTTS-v2-Q8 (or the folder
$COQUI_XTTS_MODEL_DIR names).
"""

from __future__ import annotations

import numpy as np
import pytest

from coqui_xtts_haiku import engine, spec, voices

pytestmark = pytest.mark.skipif(not (engine.runtime_dir() / 'libaudiocpp.so.0').is_file(),
                                reason='audio.cpp is not built (tools/build_native.py)')
needs_weights = pytest.mark.skipif(not engine.weights_present(engine.model_dir()),
                                   reason=f'no {spec.MODEL_NAME} weights in {engine.model_dir()}')


def test_the_library_has_the_family():
    assert engine.runtime_version().startswith('audio.cpp 0.9.5 (C ABI 0.')
    assert spec.FAMILY in engine.families()


def test_a_missing_library_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, '_lib', None)
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_AUDIOCPP_DIR', str(tmp_path))
    with pytest.raises(engine.EngineError, match='missing'):
        engine.load_library()


def test_a_model_that_is_not_there_fails_cleanly(tmp_path):
    with pytest.raises(engine.EngineError):
        engine.load(tmp_path / 'nothing.gguf', threads=1)


def test_threads():
    assert engine.default_threads() >= 1
    cpus = engine.performance_cpus()
    assert cpus == sorted(cpus)


@pytest.fixture(scope='module')
def loaded():
    model = engine.load(engine.model_path(engine.model_dir()), threads=0)
    yield model
    engine.close(model)


@pytest.mark.weights
@needs_weights
def test_a_built_in_voice_speaks_and_a_seed_repeats_a_take(loaded):
    clip = engine.read_reference(voices.clip_for('xtts-female-1'))
    first = engine.speak(loaded, 'Good morning, everyone.', clip, 'en', seed=5)
    again = engine.speak(loaded, 'Good morning, everyone.', clip, 'en', seed=5)
    assert first.dtype == np.float32 and np.isfinite(first).all()
    assert 0.6 < len(first) / spec.SAMPLE_RATE < 5.0
    assert np.abs(first).max() > 0.05
    assert np.array_equal(first, again)


@pytest.mark.weights
@needs_weights
def test_a_bad_option_is_an_engine_error(loaded):
    clip = engine.read_reference(voices.clip_for('xtts-male-1'))
    with pytest.raises(engine.EngineError):
        engine.speak(loaded, 'Hello.', clip, 'en', options={'top_p': '7'})

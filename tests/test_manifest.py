"""manifest.json agrees with both builds: identity, version, platforms, voices, the Haiku overlay.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

One manifest serves every platform: Coqui TTS on PyTorch on Linux, macOS and
Windows (coqui_xtts_addon.py), and XTTS through audio.cpp on Haiku
(coqui_xtts_haiku/), whose archive carries it with HAIKU_OVERRIDES put in.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from coqui_xtts_haiku import ADDON_ID, __version__, engine, spec, voices

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / 'manifest.json').read_text(encoding='utf-8'))


def _tools():
    sys.path.insert(0, str(REPO / 'tools'))
    try:
        import assemble_licences
        import build_haiku
        import build_native
    finally:
        sys.path.remove(str(REPO / 'tools'))
    return build_native, build_haiku, assemble_licences




def test_identity_and_version():
    assert MANIFEST['id'] == ADDON_ID
    assert MANIFEST['executable'] == f'bin/{ADDON_ID}-addon'
    assert MANIFEST['tasks'] == ['tts.synthesize']
    pyproject = (REPO / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__
    wrapper = (REPO / 'coqui_xtts_addon.py').read_text(encoding='utf-8')
    assert re.search(r"^VERSION = '([^']+)'", wrapper, re.M).group(1) == __version__
    assert MANIFEST['version'] == __version__ == '26.12.1'


def test_haiku_is_a_platform_on_haikuports_python_and_numpy():
    assert MANIFEST['platforms'] == ['linux', 'macos', 'windows', 'haiku']
    assert MANIFEST['haiku_packages'] == ['python3.14', 'numpy_python3.14']


def test_the_voices_are_the_other_platforms_ids():
    assert voices.voices() == MANIFEST['voices']
    wrapper = (REPO / 'coqui_xtts_addon.py').read_text(encoding='utf-8')
    for voice, (_clip, speaker) in voices.BUILTIN.items():
        assert f"'{voice}':" in wrapper and f"'{speaker}'" in wrapper


def test_the_haiku_manifest():
    _native, build_haiku, _licences = _tools()
    haiku = build_haiku.haiku_manifest(MANIFEST)
    assert haiku['id'] == ADDON_ID and haiku['version'] == __version__
    assert haiku['executable'] == MANIFEST['executable']
    assert haiku['languages'] == voices.LANGUAGES
    assert set(haiku['languages']) <= set(MANIFEST['languages'])
    assert [v['id'] for v in haiku['voices']] == [v['id'] for v in MANIFEST['voices']]
    assert [f['key'] for f in haiku['config_schema']['fields']] == ['voice_ref_audio']
    assert haiku['compute'] == 'cpu' and haiku['gpu'] == 'none'
    assert all(m['repo'] == spec.MODEL_REPO and m['revision'] == spec.MODEL_REVISION for m in haiku['models'])
    assert round(sum(m['size_mb'] for m in haiku['models'])) == round(engine.MODEL_BYTES / 1e6)
    assert haiku['disk_required_mb'] > engine.MODEL_BYTES / 2**20
    assert haiku['ram_required_mb'] >= spec.RAM_GB * 1024
    assert f'{len(voices.LANGUAGES)} languages' in haiku['summary']
    assert 'CPML' in haiku['license']
    # The repository's manifest, the other platforms', is left as it was.
    assert MANIFEST['languages'][0] == 'en' and len(MANIFEST['languages']) == 16
    assert [f['key'] for f in MANIFEST['config_schema']['fields']] == ['device', 'voice_ref_audio']


def test_the_licence_files_are_committed():
    assert (REPO / 'THIRD_PARTY_LICENSES' / 'models' / spec.MODEL_LICENCE).is_file()
    assert (REPO / 'THIRD_PARTY_LICENSES' / 'models' / 'README.md').is_file()


def test_the_haiku_patches_are_all_there():
    build_native, _haiku, assemble_licences = _tools()
    assert [p.name for p in build_native.platform_patches('haiku')] == list(build_native.HAIKU_PATCHES)
    build_native.check_haiku_patches()  # passes with all four
    real = build_native.platform_patches
    try:
        build_native.platform_patches = lambda platform: real(platform)[:3]
        with pytest.raises(SystemExit, match='0004-ggml-allocations-not-committed'):
            build_native.check_haiku_patches()
    finally:
        build_native.platform_patches = real
    assert assemble_licences.HAIKU_PATCHES == build_native.HAIKU_PATCHES
    assert build_native.COMMIT == '61c7838baf1f7f34769b5b7bd369c0d78edf9535'


def test_the_spec_is_consistent():
    assert spec.TASK == 'tts' and spec.FAMILY == spec.CMAKE_MODEL == 'xtts_v2'
    assert spec.SAMPLE_RATE == 24000
    for _name, size, sha in spec.MODEL_FILES:
        assert size > 0 and re.fullmatch(r'[0-9a-f]{64}', sha)
    assert spec.SESSION_OPTIONS == {'xtts_v2.conditionals_cache_slots': str(spec.CONDITIONALS_CACHE_SLOTS)}


def test_cpu_lists_parse():
    assert engine._cpu_list('0-3,8,10-11\n') == [0, 1, 2, 3, 8, 10, 11]

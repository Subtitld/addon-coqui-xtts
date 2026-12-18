"""The Haiku build's voices and languages.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The voice ids are the other platforms' (manifest.json), so a project dubbed
on Linux keeps its voices on Haiku. There, `xtts-female-1` and `xtts-male-1`
are two of XTTS's studio speakers ('Claribel Dervla' and 'Damien Black',
coqui_xtts_addon.py's _XTTS_SPEAKER_MAP), which PyTorch loads as ready-made
speaker embeddings. audio.cpp has no way to take those: it conditions XTTS on
a reference clip, always. So each is a clip, in voices/: about ten seconds of
English that the PyTorch build spoke as that speaker (tools/make_voice_clips.py),
handed to audio.cpp as the reference, as a clone's would be.
"""

from __future__ import annotations

from pathlib import Path

_FOLDER = Path(__file__).resolve().parent / 'voices'

CLONE = 'xtts-clone'

# voice id -> (the reference clip in voices/, the XTTS studio speaker it was spoken by)
BUILTIN: dict[str, tuple[str, str]] = {
    'xtts-female-1': ('xtts-female-1.wav', 'Claribel Dervla'),
    'xtts-male-1': ('xtts-male-1.wav', 'Damien Black'),
}

VOICES = [
    {'id': 'xtts-female-1', 'language': 'en', 'display_name': 'XTTS female 1 (English)'},
    {'id': 'xtts-male-1', 'language': 'en', 'display_name': 'XTTS male 1 (English)'},
    {'id': CLONE, 'language': '*', 'display_name': 'Custom voice (clone from reference audio)',
     'requires': ['voice_ref_audio']},
]

# What the Haiku build speaks: every language of the other platforms but
# Japanese, which upstream romanizes with cutlet over MeCab (native code with
# no Haiku port). audio.cpp's tokenizer alone writes out numbers and
# romanizes nothing outside English; textnorm.py does that first, as upstream
# does. Each language was checked by reading lines back with Whisper
# (README.md, "On Haiku").
LANGUAGES = ['en', 'es', 'fr', 'de', 'it', 'pt', 'pl', 'tr', 'ru', 'nl', 'cs', 'ar', 'zh-cn', 'hu', 'ko']


def clip_for(voice_id: str) -> Path | None:
    """The reference clip of a built-in voice; None for any other id."""
    entry = BUILTIN.get(voice_id)
    return _FOLDER / entry[0] if entry else None


def xtts_language(language: str) -> str:
    """XTTS's code for a language tag, as coqui_xtts_addon.py maps it:
    two letters, but zh-cn for any Chinese; English when there is none."""
    language = (language or 'en').strip().lower().replace('_', '-')
    return 'zh-cn' if language.startswith('zh') else language[:2]


def voices() -> list[dict]:
    return [dict(voice) for voice in VOICES]


def languages() -> list[str]:
    return list(LANGUAGES)

"""What the Haiku build runs: XTTS v2, through audio.cpp.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The package follows Subtitld's other audio.cpp add-ons (audio-separator's
Haiku build, Qwen3-TTS); everything that is particular to XTTS is here.
"""

ENV_PREFIX = 'COQUI_XTTS'            # options arrive as COQUI_XTTS_<KEY> (the host's convention)
LEGACY_ENV_PREFIX = 'XTTS'           # ... and as XTTS_<KEY>, which coqui_xtts_addon.py reads
MODEL_NAME = 'XTTS v2'

# audio.cpp: the family, its target in audio.cpp's CMakeLists (AUDIOCPP_MODELS),
# the task its session runs, and the options.
FAMILY = 'xtts_v2'
CMAKE_MODEL = 'xtts_v2'
TASK = 'tts'
LOAD_OPTIONS: dict[str, str] = {}
# A dub goes back and forth between a few speakers; each slot keeps one
# reference clip's conditioning (encoded once, about a second on the CPU), so
# a speaker's next line skips it. A slot is a few hundred kilobytes.
CONDITIONALS_CACHE_SLOTS = 8
SESSION_OPTIONS: dict[str, str] = {'xtts_v2.conditionals_cache_slots': str(CONDITIONALS_CACHE_SLOTS)}

# What the model gives back: mono, 24 kHz.
SAMPLE_RATE = 24000

# Where the weights come from: downloaded into the host's model cache on the
# first line, from the GGUF conversion audio.cpp's own model spec
# (model_specs/xtts_v2.json, package xtts_v2_gguf_q8_0) downloads, at a pinned
# revision, checked by sha256. The GPT in 8 bits (Q8_0), the HiFi-GAN vocoder
# in 16. (path in the repository, bytes, sha256)
MODEL_REPO = 'onicubag/xTTSv2-GGUF'
MODEL_REVISION = 'e7e11a2d65a7a1b1284a7dd6433d278a6b86f703'
MODEL_DIRNAME = 'XTTS-v2-Q8'
MODEL_FILES = (
    ('q8_0/xtts-v2-gpt-q8_0.gguf', 491865632,
     '4ab27baa84418c974e3a8aadfba4f5af2cda5e912df8c7b4e40c9cfaf030328c'),
    ('q8_0/xtts-v2-vocoder-f16.gguf', 76195712,
     '974fa63a7331b17c76ac706b9eee66514da68ab2b3b4d0d53d53ebd9cf330a8f'),
    ('q8_0/mel_norms.bin', 320,
     'c8d1452681391f3a4ea084d606b8f560f555fcb4f3ac9274839b75d12bd1af7e'),
)
MODEL_FILE = 'xtts-v2-gpt-q8_0.gguf'    # what audio.cpp loads, in that folder (it finds the vocoder beside it)

# Memory, for the messages: at most 1.5 GB measured on Linux (the weights are
# mapped, not read in), with the Python side and the romanizers.
RAM_GB = 2.0

# The weights' licence, in THIRD_PARTY_LICENSES/models/.
MODEL_LICENCE = 'CPML.txt'

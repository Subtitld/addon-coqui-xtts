# Coqui XTTS-v2 add-on for Subtitld

Multilingual neural TTS with **6-second voice cloning** based on
[Coqui XTTS-v2](https://huggingface.co/coqui/XTTS-v2). Heavy: the model is
~1.8 GB, peak RAM around 4-6 GB, CPU inference is several seconds per line.

The Python wrapper is sourced from the actively-maintained
[`idiap/coqui-ai-TTS`](https://github.com/idiap/coqui-ai-TTS) fork — the
original `coqui-tts` package on PyPI was abandoned at 0.24.x when Coqui
the company shut down. The idiap fork continues the version sequence
(0.25+), supports modern Python (3.10+) and torch, and keeps the same
`from TTS.api import TTS` import path so the add-on glue is unchanged.

## On Haiku

Haiku has no PyTorch, so there the add-on is a different build
(`coqui_xtts_haiku/`): XTTS v2 run by [audio.cpp](https://github.com/0xShug0/audio.cpp)
0.9.5 on the CPU, on HaikuPorts' Python 3.14 and numpy. The voices, requests
and settings are the same as elsewhere, with these differences:

- **Weights**: 568 MB (the GPT in 8 bits, the vocoder in 16) downloaded on the
  first line from [onicubag/xTTSv2-GGUF](https://huggingface.co/onicubag/xTTSv2-GGUF),
  the conversion audio.cpp's own model spec uses, at a pinned revision checked
  by sha256, into Subtitld's model cache (`<models>/coqui-xtts/XTTS-v2-Q8/`).
  Same licence, the CPML (see `THIRD_PARTY_LICENSES/models/README.md`).
- **Built-in voices**: audio.cpp cannot load XTTS's studio speakers, only a
  reference clip. So `xtts-female-1` and `xtts-male-1` are ten-second clips
  the PyTorch build spoke as those speakers (Claribel Dervla, Damien Black),
  shipped in the package (`tools/make_voice_clips.py` makes them). They sound
  like the other platforms' voices without being the very same embeddings.
- **Languages**: all but Japanese. audio.cpp writes out numbers and symbols
  only in English and romanizes nothing, so before a line goes to it the
  add-on runs upstream XTTS's own preprocessing on it (`textnorm.py`, with
  num2words, pypinyin and ko_speech_tools, which ship in the zip): numbers
  and symbols in every language, Chinese to pinyin, Korean to Latin letters.
  Japanese needs MeCab, which Haiku does not have.
- **Inference device**: ignored; audio.cpp runs on the CPU.

Every language was checked by reading lines back with Whisper (small), in
the built-in voices and a clone: English, Spanish, French, German, Italian,
Portuguese, Polish, Turkish, Russian, Dutch, Czech, Arabic, Hungarian,
Chinese and Korean came back as written or within a sound or two, numbers
included. As on PyTorch, XTTS now and then adds a syllable or a word of
babble after the last word, more often outside English: the same lines
spoken by the PyTorch build did it about as often (Italian, Czech, Russian,
Polish). Another seed is another take.

On an Intel Core i7-13700T (8 threads, with other work running) a line
takes 1.2 to 2 seconds per second of speech (Chinese and Korean 2 to 3.5),
against 2 to 2.5 for the PyTorch build on the same computer; loading is
instant (the weights are mapped), the first line pays a few seconds more.
Memory peaked at 1.5 GB (PyTorch: 4.4 GB).

A line is spoken sentence by sentence, with XTTS's own pause between them, so
a cancel stops it between two sentences.

## Building

```bash
# CPU build (also works for AMD/Intel without CUDA)
pip install pyinstaller
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install "git+https://github.com/idiap/coqui-ai-TTS.git@v0.27.5"
pyinstaller coqui-xtts-addon.spec --distpath dist/
cd dist/coqui-xtts-addon
zip -r ../coqui-xtts-26.12.1-linux-x86_64.zip . ../../manifest.json ../../LICENSE ../../README.md
```

For CUDA builds, install the matching `torch` wheel (`+cu121`, `+cu118`, etc.)
and ship a separate zip per CUDA version.

The Haiku zip is built on Haiku (audio.cpp's library is native code, built
with `tools/patches/haiku/`) and attached to the release by hand:

```bash
# on another computer: the pure-Python wheels, as Haiku's Python has no pip
pip download --no-deps --only-binary :all: -r haiku/requirements.txt -d wheels/
# on Haiku
python3.14 tools/build_native.py
python3.14 tools/build_haiku.py --wheels wheels/   # coqui-xtts-26.12.1-haiku-x86_64.zip
```

Its tests run anywhere audio.cpp builds (`python tools/build_native.py`, then
`python -m pytest` with numpy, num2words, pypinyin and ko_speech_tools).

## License gotcha

XTTS-v2 model weights are distributed under the **Coqui Public Model License (CPML)**:
free for non-commercial use, paid commercial license required from Coqui. The
add-on glue itself (this folder's code) is MIT, but redistribution of the
weights in a hosted catalog requires confirming the license terms with users.

The model files are *not* bundled — they're downloaded on first run from
HuggingFace, with a UI confirmation prompt that links to the CPML.

## Voice cloning

The `xtts-clone` voice id treats the per-request `voice_ref_audio` parameter
as the reference: any 6+ second mono WAV of the speaker. Without an explicit
reference, the add-on falls back to the addon-config-level
`voice_ref_audio` (a default reference clip the user picks once).

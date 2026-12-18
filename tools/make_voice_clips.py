"""Make the Haiku build's two built-in voices: reference clips spoken by PyTorch XTTS.

    python tools/make_voice_clips.py ADDON [--seed N] [--out DIR] [--voice ID]

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

On Linux, macOS and Windows, `xtts-female-1` and `xtts-male-1` are two of
XTTS v2's studio speakers, whose ready-made embeddings PyTorch XTTS loads
(coqui_xtts_addon.py's _XTTS_SPEAKER_MAP). audio.cpp cannot load those; it
conditions XTTS on a reference clip, always. So the Haiku build ships a clip
of each speaker (coqui_xtts_haiku/voices/), and this script makes them: it
runs the other platforms' add-on (ADDON: its frozen executable, or
coqui_xtts_addon.py with a Python that has Coqui TTS) through the add-on
protocol, has each voice speak REFERENCE_TEXT, and keeps the speech with
0.1 s of silence on each side, as 16-bit mono WAV at 24 kHz.

XTTS samples, so a take depends on the seed; listen to the result (and read
it back with a speech recogniser) before committing it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coqui_xtts_haiku import voices  # noqa: E402

# About ten seconds of plain English, with most of its sounds.
REFERENCE_TEXT = ('On clear mornings I like to walk along the river before the city wakes up. '
                  'The air is cool, the water is calm, and for a little while everything feels quiet and simple.')
RATE = 24000


def speak(addon: list[str], voice: str, seed: int, output: Path) -> None:
    request = {'type': 'tts.synthesize', 'id': voice,
               'params': {'text': REFERENCE_TEXT, 'voice': voice, 'language': 'en', 'seed': seed,
                          'output_path': str(output)}}
    proc = subprocess.Popen(addon, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    proc.stdin.write(json.dumps(request) + '\n')
    proc.stdin.flush()
    try:
        for line in proc.stdout:
            frame = json.loads(line)
            if frame.get('type') == 'error':
                raise SystemExit(f'{voice}: {frame}')
            if frame.get('type') == 'result':
                break
    finally:
        proc.stdin.write(json.dumps({'type': 'shutdown'}) + '\n')
        proc.stdin.close()
        proc.wait(timeout=60)


def trim(samples: array, keep: int, below_peak_db: float = 40.0) -> array:
    """The samples without the silence before and after the speech, keeping `keep` of it."""
    frame = RATE // 50
    energies = [sum(x * x for x in samples[i:i + frame]) / frame for i in range(0, len(samples), frame)]
    floor = max(energies) * 10 ** (-below_peak_db / 10)
    loud = [i for i, energy in enumerate(energies) if energy > floor]
    return samples[max(0, loud[0] * frame - keep):min(len(samples), (loud[-1] + 1) * frame + keep)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('addon', nargs='+', help='the command that runs the PyTorch add-on')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', type=Path, default=ROOT / 'coqui_xtts_haiku' / 'voices')
    parser.add_argument('--voice', action='append', choices=sorted(voices.BUILTIN),
                        help='make only this voice (repeatable; default: both)')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        for voice, (name, speaker) in voices.BUILTIN.items():
            if args.voice and voice not in args.voice:
                continue
            raw = Path(scratch) / name
            speak(args.addon, voice, args.seed, raw)
            with wave.open(str(raw), 'rb') as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                    raise SystemExit(f'{voice}: expected 16-bit mono at {RATE} Hz')
                pcm = array('h', wav.readframes(wav.getnframes()))
            pcm = trim(pcm, keep=RATE // 10)
            with wave.open(str(args.out / name), 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(RATE)
                wav.writeframes(pcm.tobytes())
            print(f'{args.out / name}: {speaker}, {len(pcm) / RATE:.1f} s, seed {args.seed}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

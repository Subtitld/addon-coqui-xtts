"""Sentences, languages and voice references, without the model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import shutil

import pytest

from conftest import write_clip
from coqui_xtts_haiku import __main__ as addon
from coqui_xtts_haiku import engine, voices


@pytest.mark.parametrize('text, expected', [
    ('Hello there.', ['Hello there.']),
    ('Hello there. How are you?', ['Hello there.', 'How are you?']),
    ('Oh. I did not see you there!  Come in.', ['Oh. I did not see you there! Come in.']),
    ('Oh. I did not see you there!  Please, come in.', ['Oh. I did not see you there!', 'Please, come in.']),
    ('"Stop!" she said. Then nothing.', ['"Stop!" she said.', 'Then nothing.']),
    ('Wait… what is that thing over there?', ['Wait… what is that thing over there?']),
    ('Hi.', ['Hi.']),
    ('A line without an end', ['A line without an end']),
    ('   ', []),
    ('First line\nsecond line. Third sentence here.', ['First line second line.', 'Third sentence here.']),
    ('这是第一句话。这是第二句话。', ['这是第一句话。这是第二句话。']),
    ('هل أنت بخير؟ نعم، أنا بخير شكرا.', ['هل أنت بخير؟', 'نعم، أنا بخير شكرا.']),
])
def test_sentences(text, expected):
    assert addon.sentences(text) == expected


@pytest.mark.parametrize('tag, code', [
    ('en', 'en'), ('EN-us', 'en'), ('pt_BR', 'pt'), ('pt-PT', 'pt'), ('zh-Hans', 'zh-cn'), ('zh-CN', 'zh-cn'),
    ('', 'en'), (None, 'en'), ('ar', 'ar'),
])
def test_languages_map_as_coqui_xtts_addon_maps_them(tag, code):
    assert voices.xtts_language(tag) == code


@pytest.mark.parametrize('lang, text, expected', [
    ('en', 'The 7 trains & 25%.', 'The 7 trains & 25%.'),                  # left to audio.cpp
    ('es', 'El tren sale a las 7 y cuesta 25 euros.', 'el tren sale a las siete y cuesta veinticinco euros.'),
    ('de', 'Am 3. Mai, 50%.', 'am dritte mai, fünfzig prozent .'),
    ('fr', 'Le 1er train & le 2e.', 'le premier train et le deuxième.'),
    ('ru', 'В 9 часов.', 'в девять часов.'),
    ('tr', 'İstanbul 3. gün', 'istanbul üçüncü gün'),
    ('zh-cn', '我们8点见。', 'wo3men5ba1dian3jian4,'),               # upstream's TextNorm makes 。 a comma
    ('ko', '내일 만나요.', 'nae-il manna-yo.'),
])
def test_text_is_preprocessed_as_upstream_xtts_does(lang, text, expected):
    from coqui_xtts_haiku import textnorm
    assert textnorm.normalize(text, lang) == expected


def test_the_haiku_languages_are_xtts_languages():
    upstream = ['en', 'es', 'fr', 'de', 'it', 'pt', 'pl', 'tr', 'ru', 'nl', 'cs', 'ar', 'zh-cn', 'ja', 'hu', 'ko']
    assert set(voices.LANGUAGES) <= set(upstream)
    assert voices.LANGUAGES[0] == 'en'
    assert 'ja' not in voices.LANGUAGES   # upstream romanizes it with MeCab, which Haiku lacks


def test_a_16_bit_wav_is_read_as_it_is(tmp_path):
    clip = engine.read_reference(write_clip(tmp_path / 'r.wav', seconds=1.0, rate=48000, channels=2))
    assert (clip.rate, clip.channels, clip.frames) == (48000, 2, 48000)
    assert clip.samples.dtype.name == 'float32' and abs(clip.samples).max() <= 1.0


def test_a_too_short_reference_is_refused(tmp_path):
    with pytest.raises(engine.UnreadableReference, match='half a second'):
        engine.read_reference(write_clip(tmp_path / 'r.wav', seconds=0.2))


def test_a_missing_reference_is_refused(tmp_path):
    with pytest.raises(engine.UnreadableReference, match='does not exist'):
        engine.read_reference(tmp_path / 'nope.wav')


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='ffmpeg is not on PATH')
def test_other_formats_go_through_ffmpeg(tmp_path):
    import subprocess
    flac = tmp_path / 'r.flac'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=200:duration=1.5',
                    '-ar', '44100', str(flac)], check=True)
    clip = engine.read_reference(flac)
    assert (clip.rate, clip.channels) == (engine.REFERENCE_RATE, 1)
    assert abs(clip.frames - 1.5 * engine.REFERENCE_RATE) < 100


def test_the_wav_written_is_16_bit_mono(tmp_path):
    import numpy as np
    import wave
    path = tmp_path / 'o.wav'
    seconds = engine.write_wav(path, np.array([0.0, 0.5, -2.0, 2.0], dtype=np.float32))
    with wave.open(str(path), 'rb') as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
        frames = np.frombuffer(wav.readframes(4), dtype='<i2')
    assert list(frames) == [0, 16383, -32767, 32767]
    assert seconds == 4 / 24000

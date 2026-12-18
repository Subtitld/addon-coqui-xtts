# The model of the Haiku build

These notices are for the add-on's Haiku build (`coqui_xtts_haiku/`). On
Linux, macOS and Windows the add-on downloads Coqui's own XTTS-v2 checkpoint
from [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2), under the same
licence.

## The weights

The Haiku build downloads XTTS v2 the first time a line is spoken; none of it
is in this archive. It is Coqui's XTTS-v2 converted to GGUF for audio.cpp,
the GPT in 8 bits (Q8_0) and the HiFi-GAN vocoder in 16, published in
[onicubag/xTTSv2-GGUF](https://huggingface.co/onicubag/xTTSv2-GGUF), the
repository audio.cpp's own model spec (`model_specs/xtts_v2.json`) downloads
from. That repository's card says MPL-2.0, which is the licence of Coqui's
code; the weights are a conversion of XTTS-v2, which Coqui licenses under the
**Coqui Public Model License 1.0.0** ([CPML.txt](CPML.txt)): non-commercial
use only, of the model and of what it outputs. audio.cpp's documentation
(`docs/community_models/xtts_v2.md`) names the CPML too. They are fetched at
the revision `spec.MODEL_REVISION` names (in the add-on's source,
`coqui_xtts_haiku/spec.py`) and checked against their pinned sha256.

| File | What it is | When it downloads |
|------|------------|-------------------|
| `q8_0/xtts-v2-gpt-q8_0.gguf` (492 MB) | XTTS v2's GPT, conditioning encoder and speaker encoder, in 8 bits | The first line |
| `q8_0/xtts-v2-vocoder-f16.gguf` (76 MB) | XTTS v2's HiFi-GAN decoder, in 16 bits | The first line |
| `q8_0/mel_norms.bin` (320 bytes) | Mel normalisation statistics | The first line |

## The two built-in voices

`bin/app/coqui_xtts_haiku/voices/xtts-female-1.wav` and `xtts-male-1.wav`
are in the archive: about ten seconds of English each, spoken by XTTS-v2
itself (on PyTorch, by the add-on's other build) as its studio speakers
'Claribel Dervla' and 'Damien Black', which the other platforms use for those
two voices. They are output of the model, so the CPML covers them as it
covers anything the add-on speaks.

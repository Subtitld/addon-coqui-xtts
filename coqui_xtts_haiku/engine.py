"""XTTS v2 for the add-on: fetch its weights, load it in audio.cpp, speak a line.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Runtime
-------
Speech is made by audio.cpp (Apache-2.0), a ggml runtime that runs XTTS v2
natively (the GPT that writes mel codes, the perceiver and speaker encoder
that condition it on a reference clip, the HiFi-GAN decoder), through its C
API with ctypes: build/assets/audiocpp/ next to the package.
tools/build_native.py builds it with only XTTS v2 compiled in.

XTTS in audio.cpp always clones: every line needs a reference clip. The two
built-in voices are clips the PyTorch build spoke with XTTS's own studio
speakers (voices/, see voices.py).

Weights
-------
spec.py says where they come from: fetched on the first line from Hugging
Face at a pinned revision, checked against their sha256, into the host's
model cache ($SUBTITLD_MODELS_DIR/coqui-xtts/XTTS-v2-Q8). An interrupted
download resumes. $HF_ENDPOINT points it at a mirror;
$COQUI_XTTS_MODEL_DIR at a folder that already holds the files, which is then
used as it is.

Threads
-------
On a CPU with performance and efficiency cores, the slower cores hold every
step back: the model uses one thread per performance core, and on Linux the
process is kept on those cores. Elsewhere it uses one thread per core.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import ADDON_ID, __version__, spec

log = logging.getLogger(f'{ADDON_ID}_addon.engine')

_PACKAGE = Path(__file__).resolve().parent
HAIKU = sys.platform.startswith('haiku')

MODEL_BYTES = sum(size for _name, size, _sha in spec.MODEL_FILES)

_CHUNK = 1 << 20
_VERIFIED = '.verified'

# A reference read through ffmpeg comes out at this rate (audio.cpp resamples
# whatever it gets to what each of its encoders wants).
REFERENCE_RATE = 24000


class Cancelled(Exception):
    """The request was cancelled."""


class DownloadError(Exception):
    """The weights could not be fetched or did not check out."""


class EngineError(Exception):
    """audio.cpp failed, or could not be loaded."""


class UnreadableReference(Exception):
    """The voice reference clip could not be read."""


def env_option(key: str) -> str:
    """COQUI_XTTS_<KEY> as the host sets it from Configure, else XTTS_<KEY>, else ''."""
    for prefix in (spec.ENV_PREFIX, spec.LEGACY_ENV_PREFIX):
        value = (os.environ.get(f'{prefix}_{key.upper()}') or '').strip()
        if value:
            return value
    return ''


# ---------------------------------------------------------------------------
# Where the weights live
# ---------------------------------------------------------------------------
def cache_root() -> Path:
    """$SUBTITLD_MODELS_DIR/<add-on id>."""
    base = (os.environ.get('SUBTITLD_MODELS_DIR') or '').strip()
    root = Path(os.path.expanduser(base)) if base else Path.home() / '.cache' / 'subtitld' / 'models'
    return root / ADDON_ID


def _user_folder() -> str:
    return env_option('model_dir')


def model_dir() -> Path:
    if _user_folder():
        return Path(os.path.expanduser(_user_folder()))
    return cache_root() / spec.MODEL_DIRNAME


def model_path(folder: Path) -> Path:
    """What audio.cpp loads: the GPT's GGUF file (it finds the vocoder beside it)."""
    return folder / spec.MODEL_FILE


def _local(name: str) -> str:
    return name.rsplit('/', 1)[-1]


def weights_present(folder: Path) -> bool:
    """True when every file is there at its expected size, checked once by sha256."""
    if _user_folder():
        return all((folder / _local(name)).is_file() for name, _size, _sha in spec.MODEL_FILES)
    marker = folder / _VERIFIED
    try:
        if marker.read_text(encoding='utf-8').strip() != spec.MODEL_REVISION:
            return False
    except OSError:
        return False
    return all((folder / _local(name)).is_file() and (folder / _local(name)).stat().st_size == size
               for name, size, _sha in spec.MODEL_FILES)


def missing_bytes(folder: Path) -> int:
    """Bytes still to download, counting partial files as progress."""
    total = 0
    for name, size, _sha in spec.MODEL_FILES:
        path = folder / _local(name)
        if path.is_file() and path.stat().st_size == size:
            continue
        part = folder / (_local(name) + '.part')
        have = part.stat().st_size if part.is_file() else 0
        total += max(0, size - have)
    return total


def _ssl_context() -> ssl.SSLContext:
    # On Haiku and from source this is the platform's own trust store.
    return ssl.create_default_context()


def _sha256(path: Path, cancel: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(_CHUNK * 8):
            if cancel():
                raise Cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path, size: int, sha256: str,
           on_bytes: Callable[[int], None], cancel: Callable[[], bool]) -> None:
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {'User-Agent': f'subtitld-{ADDON_ID}-addon/{__version__}'}
        if have:
            headers['Range'] = f'bytes={have}-'
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
                if have and response.status != 206:
                    have = 0  # the server ignored the range: start over
                on_bytes(have)
                with part.open('ab' if have else 'wb') as out:
                    while chunk := response.read(_CHUNK):
                        if cancel():
                            raise Cancelled()
                        out.write(chunk)
                        on_bytes(len(chunk))
        except urllib.error.HTTPError as exc:
            raise DownloadError(f'{dest.name}: HTTP {exc.code} from {url}') from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise DownloadError(f'{dest.name}: {getattr(exc, "reason", exc)}') from exc
    got = part.stat().st_size
    if got != size:
        raise DownloadError(f'{dest.name}: got {got:,} bytes, expected {size:,}. Try again to resume.')
    if _sha256(part, cancel) != sha256:
        part.unlink()
        raise DownloadError(f'{dest.name} does not match its pinned sha256; the download was discarded.')
    os.replace(part, dest)


def ensure_weights(folder: Path, progress: Callable[[int, int], None],
                   cancel: Callable[[], bool]) -> None:
    """Download whatever is missing. `progress(done, total)` is in bytes."""
    if weights_present(folder):
        return
    if _user_folder():
        missing = [_local(name) for name, _s, _h in spec.MODEL_FILES if not (folder / _local(name)).is_file()]
        raise DownloadError(f'{spec.ENV_PREFIX}_MODEL_DIR={folder} lacks {", ".join(missing)}')
    folder.mkdir(parents=True, exist_ok=True)
    endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')
    total = missing_bytes(folder)
    done = 0

    def on_bytes(count: int) -> None:
        nonlocal done
        done += count
        progress(min(done, total), total)

    for name, size, sha256 in spec.MODEL_FILES:
        dest = folder / _local(name)
        if dest.is_file() and dest.stat().st_size == size and _sha256(dest, cancel) == sha256:
            continue
        part = folder / (_local(name) + '.part')
        before = part.stat().st_size if part.is_file() else 0
        done -= before  # _fetch reports the bytes already on disk again
        url = f'{endpoint}/{spec.MODEL_REPO}/resolve/{spec.MODEL_REVISION}/{name}'
        log.info('fetching %s (%s bytes)', url, f'{size:,}')
        _fetch(url, dest, size, sha256, on_bytes, cancel)
    (folder / _VERIFIED).write_text(spec.MODEL_REVISION + '\n', encoding='utf-8')


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------
def _cpu_list(text: str) -> list[int]:
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]"""
    cpus: list[int] = []
    for part in text.strip().split(','):
        if '-' in part:
            low, high = part.split('-', 1)
            cpus.extend(range(int(low), int(high) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def performance_cpus() -> list[int]:
    """The logical CPUs of a hybrid processor's performance cores, on Linux; [] otherwise."""
    if not sys.platform.startswith('linux'):
        return []
    try:
        return _cpu_list(Path('/sys/devices/cpu_core/cpus').read_text())
    except (OSError, ValueError):
        return []


def _physical(cpus: list[int]) -> int:
    """How many physical cores the logical CPUs `cpus` are, on Linux."""
    cores = set()
    for cpu in cpus:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:
            cores.add(((topology / 'physical_package_id').read_text().strip(),
                       (topology / 'core_id').read_text().strip()))
        except OSError:
            cores.add(('cpu', str(cpu)))
    return len(cores)


def _sysctl(*names: str) -> list[int]:
    out = subprocess.run(['sysctl', '-n', *names], capture_output=True, text=True, timeout=5)
    return [int(line) for line in out.stdout.split()]


def default_threads() -> int:
    """One thread per performance core of a hybrid CPU, else one per core."""
    try:
        if sys.platform.startswith('linux'):
            cpus = performance_cpus() or sorted(os.sched_getaffinity(0))
            return max(1, _physical(cpus))
        if sys.platform == 'darwin':
            counts = _sysctl('hw.perflevel0.physicalcpu')
            return max(1, counts[0]) if counts else max(1, _sysctl('hw.physicalcpu')[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    logical = os.cpu_count() or 4
    return max(1, logical // 2 if logical >= 4 else logical)


def keep_to_performance_cores() -> list[int]:
    """On Linux with a hybrid CPU, keep this process on its performance cores. Returns them, or []."""
    cpus = performance_cpus()
    if not cpus:
        return []
    try:
        allowed = os.sched_getaffinity(0)
        chosen = [cpu for cpu in cpus if cpu in allowed]
        if chosen and set(chosen) != allowed:
            os.sched_setaffinity(0, chosen)
        return chosen
    except OSError:
        return []


# ---------------------------------------------------------------------------
# The reference clip
# ---------------------------------------------------------------------------
@dataclass
class Clip:
    samples: np.ndarray     # float32, channels interleaved
    rate: int
    channels: int

    @property
    def frames(self) -> int:
        return len(self.samples) // self.channels


def _find_ffmpeg() -> str | None:
    for candidate in ((os.environ.get('SUBTITLD_FFMPEG_EXECUTABLE') or '').strip(),
                      (os.environ.get('FFMPEG_EXECUTABLE') or '').strip()):
        if candidate and (os.path.isfile(candidate) or shutil.which(candidate)):
            return candidate
    return shutil.which('ffmpeg')


# Haiku's fork() fails once a model has run (it reserves room to copy what it
# wrote), and its posix_spawn forks too as soon as it has file actions to
# carry out. So on Haiku a shell is spawned with none, sets up ffmpeg's
# files itself and becomes ffmpeg.
_HAIKU_SCRIPT = 'err=$1; shift; exec "$@" </dev/null >/dev/null 2>"$err"'


def _run_ffmpeg(cmd: list[str]) -> tuple[int, str]:
    """Run ffmpeg to the end: its exit code and what it wrote on stderr."""
    if HAIKU:
        with tempfile.TemporaryDirectory(prefix='ffmpeg-') as folder:
            err = os.path.join(folder, 'errors.txt')
            pid = os.posix_spawn('/bin/sh', ['sh', '-c', _HAIKU_SCRIPT, 'sh', err, *cmd], os.environ)
            _, status = os.waitpid(pid, 0)
            with open(err, encoding='utf-8', errors='replace') as f:
                return os.waitstatus_to_exitcode(status), f.read()
    done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    return done.returncode, done.stderr.decode('utf-8', 'replace')


def read_reference(path: Path) -> Clip:
    """The clip as float samples. audio.cpp mixes it down and resamples it
    itself, so a 16-bit PCM WAV (Subtitld's own clips are) is read as it is,
    with the standard library. Anything else goes through ffmpeg."""
    clip = None
    try:
        with wave.open(str(path), 'rb') as wav:
            if wav.getsampwidth() == 2 and wav.getnchannels() in (1, 2):
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')
                clip = (pcm, wav.getframerate(), wav.getnchannels())
    except (wave.Error, EOFError, OSError):
        pass
    if clip is None:
        if not path.is_file():
            raise UnreadableReference(f'The voice reference {path} does not exist.')
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise UnreadableReference(f'The voice reference {path.name} is not a 16-bit WAV file, and no '
                                      f'ffmpeg was found to convert it. Use a WAV file.')
        with tempfile.TemporaryDirectory(prefix=f'{ADDON_ID}-ref-') as folder:
            raw = Path(folder) / 'clip.raw'
            code, errors = _run_ffmpeg([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                                        '-i', str(path), '-vn', '-ac', '1', '-ar', str(REFERENCE_RATE),
                                        '-f', 's16le', '-c:a', 'pcm_s16le', str(raw)])
            data = raw.read_bytes() if raw.is_file() else b''
        if code != 0 or not data:
            tail = ' / '.join(errors.strip().splitlines()[-3:])
            raise UnreadableReference(f'Could not read the voice reference {path.name}: {tail or "no audio"}')
        clip = (np.frombuffer(data[:len(data) // 2 * 2], dtype='<i2'), REFERENCE_RATE, 1)
    pcm, rate, channels = clip
    if len(pcm) // channels < rate // 2:
        raise UnreadableReference(f'The voice reference {path.name} is shorter than half a second.')
    return Clip(np.ascontiguousarray(pcm, dtype=np.float32) / 32768.0, rate, channels)


# ---------------------------------------------------------------------------
# audio.cpp's C API (include/audiocpp.h)
# ---------------------------------------------------------------------------
LIBRARY = {'linux': 'libaudiocpp.so.0', 'darwin': 'libaudiocpp.0.dylib', 'win32': 'audiocpp.dll'}
ABI_MAJOR = 0

OK = 0
ERR_OUT_OF_MEMORY = 5
ERR_CANCELLED = 8

_LOG_LEVELS = {1: logging.DEBUG, 2: logging.DEBUG, 3: logging.WARNING, 4: logging.ERROR}


class _BackendConfig(ctypes.Structure):
    _fields_ = [('backend', ctypes.c_char_p), ('device', ctypes.c_int), ('threads', ctypes.c_int)]


class _ModelConfig(ctypes.Structure):
    _fields_ = [('family_hint', ctypes.c_char_p), ('config_id', ctypes.c_char_p),
                ('weight_id', ctypes.c_char_p), ('model_spec_override', ctypes.c_char_p)]


_LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def assets_dir() -> Path:
    """build/assets/ next to the package (from source, and in the Haiku archive's bin/app/)."""
    return _PACKAGE.parent / 'build' / 'assets'


def runtime_dir() -> Path:
    """Where audio.cpp is: $COQUI_XTTS_AUDIOCPP_DIR, or audiocpp/ in assets_dir()."""
    override = env_option('audiocpp_dir')
    if override:
        return Path(os.path.expanduser(override))
    return assets_dir() / 'audiocpp'


_lib = None
_log_callback = None  # kept alive for as long as the library may call it


def _on_log(level: int, text: bytes, _user) -> None:
    message = (text or b'').decode('utf-8', 'replace').rstrip()
    if message:
        log.log(_LOG_LEVELS.get(level, logging.DEBUG), 'audio.cpp: %s', message)


def load_library():
    """audio.cpp's C library, loaded once, with its functions typed."""
    global _lib, _log_callback
    if _lib is not None:
        return _lib
    folder = runtime_dir()
    path = folder / LIBRARY.get(sys.platform, LIBRARY['linux'])
    if not path.is_file():
        raise EngineError(f'audio.cpp is missing: no {path}')
    if sys.platform == 'win32':
        os.add_dll_directory(str(folder))
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise EngineError(f'could not load {path.name}: {exc}') from exc

    c = ctypes
    handle = c.POINTER(c.c_void_p)
    signatures = {
        'audiocpp_abi_version': (c.c_uint32, []),
        'audiocpp_build_version': (c.c_char_p, []),
        'audiocpp_last_error': (c.c_char_p, []),
        'audiocpp_log_set': (None, [_LOG_CALLBACK, c.c_void_p]),
        'audiocpp_registry_create': (c.c_int, [c.c_char_p, handle]),
        'audiocpp_registry_free': (None, [c.c_void_p]),
        'audiocpp_registry_family_count': (c.c_size_t, [c.c_void_p]),
        'audiocpp_registry_family': (c.c_int, [c.c_void_p, c.c_size_t, c.POINTER(c.c_char_p)]),
        'audiocpp_options_create': (c.c_void_p, []),
        'audiocpp_options_set': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p]),
        'audiocpp_options_free': (None, [c.c_void_p]),
        'audiocpp_model_load': (c.c_int, [c.c_void_p, c.c_char_p, c.POINTER(_ModelConfig), c.c_void_p, handle]),
        'audiocpp_model_free': (None, [c.c_void_p]),
        'audiocpp_session_create': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p, c.POINTER(_BackendConfig),
                                              c.c_void_p, handle]),
        'audiocpp_session_free': (None, [c.c_void_p]),
        'audiocpp_session_run': (c.c_int, [c.c_void_p, c.c_void_p, handle]),
        'audiocpp_request_create': (c.c_void_p, []),
        'audiocpp_request_free': (None, [c.c_void_p]),
        'audiocpp_request_set_text': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p]),
        'audiocpp_request_set_option': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p]),
        'audiocpp_request_set_voice_audio': (c.c_int, [c.c_void_p, c.POINTER(c.c_float), c.c_size_t,
                                                       c.c_int, c.c_int]),
        'audiocpp_result_free': (None, [c.c_void_p]),
        'audiocpp_result_audio': (c.c_int, [c.c_void_p, c.POINTER(c.POINTER(c.c_float)), c.POINTER(c.c_size_t),
                                            c.POINTER(c.c_int), c.POINTER(c.c_int)]),
    }
    for name, (restype, argtypes) in signatures.items():
        try:
            function = getattr(lib, name)
        except AttributeError as exc:
            raise EngineError(f'{path.name} has no {name}: not the build tools/build_native.py makes') from exc
        function.restype = restype
        function.argtypes = argtypes
    abi = lib.audiocpp_abi_version()
    if abi >> 16 != ABI_MAJOR:
        raise EngineError(f'{path.name} has C ABI {abi >> 16}.{(abi >> 8) & 0xFF}, the add-on needs {ABI_MAJOR}.x')
    _log_callback = _LOG_CALLBACK(_on_log)
    lib.audiocpp_log_set(_log_callback, None)
    _lib = lib
    return lib


def runtime_version() -> str:
    lib = load_library()
    abi = lib.audiocpp_abi_version()
    return f'audio.cpp {lib.audiocpp_build_version().decode()} (C ABI {abi >> 16}.{(abi >> 8) & 0xFF})'


def families() -> list[str]:
    """The model families this build of audio.cpp has: ['xtts_v2'], for ours."""
    lib = load_library()
    registry = ctypes.c_void_p()
    _check(lib, lib.audiocpp_registry_create(None, ctypes.byref(registry)), 'registry')
    try:
        names = []
        for index in range(lib.audiocpp_registry_family_count(registry)):
            name = ctypes.c_char_p()
            _check(lib, lib.audiocpp_registry_family(registry, index, ctypes.byref(name)), 'registry')
            names.append(name.value.decode())
        return names
    finally:
        lib.audiocpp_registry_free(registry)


def _check(lib, status: int, what: str) -> None:
    if status == OK:
        return
    detail = (lib.audiocpp_last_error() or b'').decode('utf-8', 'replace')
    if status == ERR_CANCELLED:
        raise Cancelled()
    if status == ERR_OUT_OF_MEMORY:
        raise MemoryError(f'{what}: {detail}')
    raise EngineError(f'{what}: {detail}')


# ---------------------------------------------------------------------------
# Loading and speaking
# ---------------------------------------------------------------------------
@dataclass
class Loaded:
    lib: object
    registry: ctypes.c_void_p
    model: ctypes.c_void_p
    session: ctypes.c_void_p
    threads: int
    cpus: list[int] = field(default_factory=list)


def _options(lib, values: dict[str, str]):
    options = lib.audiocpp_options_create()
    for key, value in values.items():
        _check(lib, lib.audiocpp_options_set(options, key.encode(), value.encode()), f'option {key}')
    return options


def load(path: Path, threads: int = 0) -> Loaded:
    """XTTS v2 from the GGUF file at `path`, in a TTS session on the CPU."""
    lib = load_library()
    cpus = keep_to_performance_cores()
    threads = threads if threads > 0 else default_threads()
    registry, model, session = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    load_options = _options(lib, spec.LOAD_OPTIONS)
    session_options = _options(lib, spec.SESSION_OPTIONS)
    try:
        _check(lib, lib.audiocpp_registry_create(None, ctypes.byref(registry)), 'registry')
        _check(lib, lib.audiocpp_model_load(registry, str(path).encode(),
                                            ctypes.byref(_ModelConfig(spec.FAMILY.encode(), None, None, None)),
                                            load_options, ctypes.byref(model)), f'loading {spec.MODEL_NAME}')
        _check(lib, lib.audiocpp_session_create(model, spec.TASK.encode(), b'offline',
                                                ctypes.byref(_BackendConfig(b'cpu', 0, threads)),
                                                session_options, ctypes.byref(session)), 'session')
    except BaseException:
        lib.audiocpp_session_free(session)
        lib.audiocpp_model_free(model)
        lib.audiocpp_registry_free(registry)
        raise
    finally:
        lib.audiocpp_options_free(load_options)
        lib.audiocpp_options_free(session_options)
    return Loaded(lib=lib, registry=registry, model=model, session=session, threads=threads, cpus=cpus)


def close(loaded: Loaded) -> None:
    loaded.lib.audiocpp_session_free(loaded.session)
    loaded.lib.audiocpp_model_free(loaded.model)
    loaded.lib.audiocpp_registry_free(loaded.registry)


def speak(loaded: Loaded, text: str, reference: Clip, language: str, seed: int | None = None,
          options: dict[str, str] | None = None) -> np.ndarray:
    """float32 mono samples at spec.SAMPLE_RATE: `text`, in `language`
    (XTTS's code: 'en', 'zh-cn', ...), in the voice of `reference`."""
    lib = loaded.lib
    request = lib.audiocpp_request_create()
    result = ctypes.c_void_p()
    try:
        _check(lib, lib.audiocpp_request_set_text(request, text.encode('utf-8'), language.encode()), 'text')
        samples = np.ascontiguousarray(reference.samples, dtype=np.float32)
        _check(lib, lib.audiocpp_request_set_voice_audio(
            request, samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), reference.frames, reference.rate,
            reference.channels), 'voice reference')
        values = dict(options or {})
        if seed is not None:
            values['seed'] = str(int(seed) & 0xFFFFFFFF)
        for key, value in values.items():
            _check(lib, lib.audiocpp_request_set_option(request, key.encode(), str(value).encode('utf-8')), key)
        _check(lib, lib.audiocpp_session_run(loaded.session, request, ctypes.byref(result)), spec.MODEL_NAME)
        data, frames = ctypes.POINTER(ctypes.c_float)(), ctypes.c_size_t()
        rate, channels = ctypes.c_int(), ctypes.c_int()
        _check(lib, lib.audiocpp_result_audio(result, ctypes.byref(data), ctypes.byref(frames),
                                              ctypes.byref(rate), ctypes.byref(channels)), spec.MODEL_NAME)
        if rate.value != spec.SAMPLE_RATE or channels.value != 1:
            raise EngineError(f'{spec.MODEL_NAME} made {channels.value} channel(s) at {rate.value} Hz')
        return np.frombuffer(ctypes.string_at(data, frames.value * 4), dtype=np.float32).copy()
    finally:
        lib.audiocpp_result_free(result)
        lib.audiocpp_request_free(request)


def write_wav(path: Path, samples: np.ndarray, rate: int = spec.SAMPLE_RATE) -> float:
    """16-bit mono WAV; returns its length in seconds."""
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())
    return len(pcm) / float(rate)

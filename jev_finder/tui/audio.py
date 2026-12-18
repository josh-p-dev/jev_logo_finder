"""Real-Track Non-Blocking Audio Engine for `RiveR - Solo` ([M] instant mute, zero chiptune).

NEVER plays fake random procedural chiptune!
Audio Tier Order (zero audio tracked in git):
  1. Local audio file (`--audio` or gitignored `.local/audio/river_solo.wav` / `.mp3` / `.m4a`)
     played via `ffplay` (or stdlib `winsound` on Windows for `.wav`), with real FFT EQ
     analysis computed directly from the WAV PCM samples.
  2. Non-blocking background `yt-dlp` -> `ffmpeg` fetch of
     `https://www.youtube.com/watch?v=72QAAOaYW2M` into `.local/audio/river_solo.wav`.
  3. Clean silence in terminal-only mode (ZERO fake chiptune!) with subtle ambient EQ
     animation and status `OPEN [B] FOR RiveR - Solo` (the browser HD Canvas embeds
     real `RiveR - Solo` via local `/audio` or YouTube IFrame Player!).
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import subprocess
import threading
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_YOUTUBE_ID = "72QAAOaYW2M"
DEFAULT_YOUTUBE_URL = f"https://www.youtube.com/watch?v={DEFAULT_YOUTUBE_ID}"
DEFAULT_TRACK_TITLE = "RiveR - Solo"
REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_AUDIO_DIR = REPO_ROOT / ".local" / "audio"
_AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus")
AUDIO_STREAM_CHUNK_BYTES = 65_536


def parse_http_byte_range(range_header: str | None, total_size: int) -> tuple[int, int] | None:
    """Parse an HTTP `Range: bytes=...` header into an inclusive `(start, end)` pair.

    Returns `None` when no byte range is requested; raises `ValueError` for invalid
    or unsatisfiable ranges (HTTP 416).
    """
    if not range_header:
        return None
    raw = range_header.strip()
    if not raw.lower().startswith("bytes="):
        return None
    if total_size <= 0:
        raise ValueError("Unsatisfiable byte range for empty resource.")
    spec = raw.split("=", 1)[1].split(",", 1)[0].strip()
    if "-" not in spec:
        raise ValueError("Malformed byte range specification.")
    s_part, e_part = (part.strip() for part in spec.split("-", 1))
    if not s_part and not e_part:
        raise ValueError("Empty byte range specification.")
    if not s_part:
        suffix_len = int(e_part)
        if suffix_len <= 0:
            raise ValueError("Suffix byte range must be positive.")
        start = max(0, total_size - suffix_len)
        end = total_size - 1
    else:
        start = int(s_part)
        end = int(e_part) if e_part else total_size - 1
        if start < 0 or start >= total_size or end < start:
            raise ValueError("Requested byte range is out of bounds.")
        end = min(end, total_size - 1)
    return start, end


def iter_file_range(
    path: Path,
    start: int,
    end: int,
    *,
    chunk_size: int = AUDIO_STREAM_CHUNK_BYTES,
) -> Iterator[bytes]:
    """Yield inclusive byte slice `[start, end]` from `path` in bounded chunks."""
    if start < 0 or end < start:
        return
    step = max(1024, int(chunk_size))
    remaining = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            chunk = fh.read(min(step, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _repo_common_audio_dir() -> Path | None:
    """Resolve the shared repo root `.local/audio` across git worktrees cleanly."""
    git_entry = REPO_ROOT / ".git"
    if git_entry.is_file():
        try:
            text = git_entry.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (REPO_ROOT / gitdir).resolve()
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    common = (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
                    return common.parent / ".local" / "audio"
        except (OSError, ValueError):
            return None
    return None


def discover_local_audio(
    explicit_path: Path | None = None,
    *,
    cache_dir: Path | None = None,
) -> Path | None:
    """Locate Tier 1 real local audio (`--audio` or gitignored `.local/audio/*`)."""
    if explicit_path is not None and explicit_path.is_file():
        return explicit_path

    search_dirs: list[Path] = []
    if cache_dir is not None:
        search_dirs.append(cache_dir)
    else:
        search_dirs.append(LOCAL_AUDIO_DIR)
        cwd_audio = Path.cwd() / ".local" / "audio"
        if cwd_audio not in search_dirs:
            search_dirs.append(cwd_audio)
        common_audio = _repo_common_audio_dir()
        if common_audio is not None and common_audio not in search_dirs:
            search_dirs.append(common_audio)
        user_cache_audio = Path.home() / ".cache" / "typesafe-logo-finder" / "audio"
        if user_cache_audio not in search_dirs:
            search_dirs.append(user_cache_audio)

    for folder in search_dirs:
        if not folder.is_dir():
            continue
        # Prefer river_solo.wav first for instant winsound + real WAV PCM FFT
        preferred = folder / "river_solo.wav"
        if preferred.is_file():
            return preferred
        for candidate in sorted(folder.iterdir()):
            if candidate.is_file() and candidate.suffix.lower() in _AUDIO_EXTS:
                return candidate
    return None


def load_wav_pcm(path: Path) -> tuple[np.ndarray, int, float] | None:
    """Decode a 16-bit PCM WAV file via stdlib `wave` into mono float32 [-1, 1] for real FFT."""
    if path.suffix.lower() != ".wav" or not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if sw != 2 or sr <= 0 or n_frames <= 0:
                return None
            # Cap decoded analysis buffer at 4 minutes to keep RAM compact
            max_frames = min(n_frames, sr * 240)
            raw = wf.readframes(max_frames)
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if n_ch > 1:
            samples = samples[: (samples.size // n_ch) * n_ch].reshape(-1, n_ch).mean(axis=1)
        duration_s = max(1.0, n_frames / float(sr))
        return samples, sr, duration_s
    except (OSError, wave.Error, ValueError):
        return None


@dataclass
class AudioStatus:
    """Read-only audio engine telemetry exposed to UI + ANSI console."""

    tier: str
    track_title: str
    muted: bool
    elapsed_s: float
    duration_s: float
    active_source: str
    local_audio_path: Path | None = None


class AudioEngine:
    """Non-blocking real-track audio engine (ZERO fake chiptune fallback)."""

    def __init__(
        self,
        *,
        audio_path: Path | None = None,
        youtube_url: str = DEFAULT_YOUTUBE_URL,
        muted: bool = False,
        allow_youtube: bool = True,
        cache_dir: Path | None = None,
        headless: bool = False,
        browser_owns_playback: bool = False,
    ) -> None:
        self.explicit_path = audio_path
        self.youtube_url = youtube_url
        self.muted = bool(muted)
        self.allow_youtube = bool(allow_youtube) and not headless
        self.cache_dir = cache_dir
        self.headless = bool(headless)
        self.browser_owns_playback = bool(browser_owns_playback)

        self._lock = threading.Lock()
        self._tier = "SILENT"
        self._track_title = DEFAULT_TRACK_TITLE
        self._active_source = "silent"
        self._local_path: Path | None = None
        self._started_at = time.monotonic()
        self._duration_s = 208.0

        self._pcm_mono: np.ndarray | None = None
        self._sample_rate = 44100
        self._proc: subprocess.Popen | None = None
        self._stop_event = threading.Event()
        self._yt_thread: threading.Thread | None = None

    @property
    def local_audio_path(self) -> Path | None:
        with self._lock:
            return self._local_path

    def _load_pcm_for_fft(self, path: Path) -> None:
        decoded = load_wav_pcm(path)
        if decoded is not None:
            pcm, sr, dur = decoded
            with self._lock:
                self._pcm_mono = pcm
                self._sample_rate = sr
                self._duration_s = dur

    def start(self) -> None:
        """Initialize audio immediately without ever blocking startup or playing fake chiptune."""
        self._started_at = time.monotonic()

        local_file = discover_local_audio(self.explicit_path, cache_dir=self.cache_dir)
        if local_file is not None:
            self._load_pcm_for_fft(local_file)
            with self._lock:
                self._local_path = local_file
                self._tier = "BROWSER AUDIO" if self.browser_owns_playback else "LOCAL WAV"
                self._track_title = DEFAULT_TRACK_TITLE
                self._active_source = str(local_file)
            if not self.muted and not self.headless and not self.browser_owns_playback:
                self._play_file_async(local_file)
            return

        # No local audio yet: stay 100% SILENT in terminal (NEVER fake chiptune!)
        with self._lock:
            if self.browser_owns_playback:
                self._tier = "YOUTUBE CANVAS"
                self._track_title = DEFAULT_TRACK_TITLE
                self._active_source = self.youtube_url
            else:
                self._tier = "SILENT"
                self._track_title = "OPEN [B] FOR RiveR - Solo"
                self._active_source = "silent"

        # Tier 2: Non-blocking background yt-dlp -> ffmpeg fetch into gitignored .local/audio/
        if self.allow_youtube and shutil.which("yt-dlp"):
            self._yt_thread = threading.Thread(
                target=self._background_fetch_youtube,
                name="jev-audio-ytdlp",
                daemon=True,
            )
            self._yt_thread.start()

    def _background_fetch_youtube(self) -> None:
        """Download & cache real `RiveR - Solo` to gitignored `.local/audio/river_solo.wav`."""
        try:
            target_dir = self.cache_dir or LOCAL_AUDIO_DIR
            target_dir.mkdir(parents=True, exist_ok=True)
            target_tmpl = str(target_dir / "river_solo.%(ext)s")
            cmd = [
                "yt-dlp",
                "--no-playlist",
                "--quiet",
                "--extract-audio",
                "--audio-format",
                "wav" if shutil.which("ffmpeg") else "best",
                "-o",
                target_tmpl,
                self.youtube_url,
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=90,
                check=False,
            )
            if self._stop_event.is_set() or proc.returncode != 0:
                return
            cached = discover_local_audio(cache_dir=target_dir)
            if cached is not None:
                self._load_pcm_for_fft(cached)
                with self._lock:
                    self._local_path = cached
                    self._tier = "BROWSER AUDIO" if self.browser_owns_playback else "YT-DLP WAV"
                    self._track_title = DEFAULT_TRACK_TITLE
                    self._active_source = str(cached)
                if not self.muted and not self.headless and not self.browser_owns_playback:
                    self._stop_playback_backend()
                    self._play_file_async(cached)
        except (OSError, subprocess.SubprocessError, ValueError):
            return

    def _play_file_async(self, path: Path) -> None:
        """Play a real local audio track non-blockingly via ffplay or stdlib winsound."""
        ffplay = shutil.which("ffplay")
        if ffplay:
            try:
                self._proc = subprocess.Popen(
                    [ffplay, "-nodisp", "-autoexit", "-loop", "0", "-loglevel", "quiet", str(path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except OSError:
                self._proc = None

        if os.name == "nt" and path.suffix.lower() == ".wav":
            with contextlib.suppress(ImportError, OSError, RuntimeError):
                import winsound

                winsound.PlaySound(
                    str(path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                )
                return

        for player, args in (
            ("afplay", [str(path)]),
            ("aplay", ["-q", str(path)]),
        ):
            exe = shutil.which(player)
            if exe:
                with contextlib.suppress(OSError):
                    self._proc = subprocess.Popen(
                        [exe, *args],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return

    def _stop_playback_backend(self) -> None:
        if os.name == "nt":
            with contextlib.suppress(ImportError, OSError, RuntimeError):
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                with contextlib.suppress(OSError):
                    self._proc.kill()
            finally:
                self._proc = None

    def toggle_mute(self) -> bool:
        """Instantly toggle mute ([M]) across terminal & synced browser canvas."""
        self.muted = not self.muted
        if self.muted:
            self._stop_playback_backend()
        elif not self.headless and not self.browser_owns_playback:
            local = self.local_audio_path or discover_local_audio(
                self.explicit_path, cache_dir=self.cache_dir
            )
            if local is not None:
                self._play_file_async(local)
        return self.muted

    def stop(self) -> None:
        """Cleanly stop playback and cancel background threads."""
        self._stop_event.set()
        self._stop_playback_backend()

    def get_status(self) -> AudioStatus:
        with self._lock:
            elapsed = (time.monotonic() - self._started_at) % max(1.0, self._duration_s)
            return AudioStatus(
                tier=self._tier,
                track_title=self._track_title,
                muted=self.muted,
                elapsed_s=elapsed,
                duration_s=self._duration_s,
                active_source=self._active_source,
                local_audio_path=self._local_path,
            )

    def get_spectrum(self, phase_s: float, bins: int = 36) -> list[float]:
        """Compute real log-frequency FFT EQ from WAV PCM (or subtle ambient motion when silent)."""
        if self.muted:
            return [0.06] * bins

        with self._lock:
            pcm = self._pcm_mono
            sr = self._sample_rate

        if pcm is not None and pcm.size >= 1024:
            idx = int((phase_s * sr) % max(1, pcm.size - 1024))
            window = pcm[idx : idx + 1024] * np.hanning(1024).astype(np.float32)
            mag = np.abs(np.fft.rfft(window))
            edges = np.round(np.geomspace(2, 220, bins + 1)).astype(int)
            out: list[float] = []
            for i in range(bins):
                b0 = int(edges[i])
                b1 = max(b0 + 1, int(edges[i + 1]))
                band = mag[b0:b1]
                tilt = 1.0 + (i / max(1, bins - 1)) * 4.5
                energy = float(np.mean(band)) * tilt if band.size else 0.0
                norm = math.log1p(energy * 3.2) / math.log1p(30.0)
                out.append(float(max(0.10, min(1.0, norm))))
            return out

        # Tasteful gentle ambient EQ contour when browser YouTube plays or audio is silent
        out_amb: list[float] = []
        for i in range(bins):
            u = i / max(1, bins - 1)
            val = (
                0.38
                + 0.30 * math.sin(phase_s * 3.4 + u * 6.2) * math.cos(phase_s * 1.9 - u * 3.1)
                + 0.16 * math.sin(phase_s * 7.2 - u * 9.0)
            ) * (1.0 - 0.35 * u)
            out_amb.append(float(max(0.10, min(0.92, val))))
        return out_amb

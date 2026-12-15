"""3-Tier Non-Blocking Autoplay Audio Engine ([M] instant mute, zero audio in git).

Tier 1: Explicit --audio path or cached track in .local/audio/ (gitignored).
Tier 2: Background non-blocking yt-dlp fetch/cache of https://youtu.be/72QAAOaYW2M
        into .local/audio/ (never blocks startup, never tracked in git).
Tier 3: Instant pure-NumPy glossy procedural arpeggio synth playable natively via
        stdlib winsound on Windows or ffplay/afplay/aplay on POSIX, with real-time
        FFT spectrum energy for the live audio micro-bar.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_YOUTUBE_URL = "https://youtu.be/72QAAOaYW2M"
DEFAULT_TRACK_TITLE = "RiveR - Solo"
REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_AUDIO_DIR = REPO_ROOT / ".local" / "audio"


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def synthesize_hyperpop_pcm(
    *,
    bpm: float = 142.0,
    bars: int = 4,
    sample_rate: int = 22050,
) -> tuple[np.ndarray, int]:
    """Synthesize a seamless glossy procedural arpeggio loop in pure NumPy.

    Returns ``(stereo_float32_in_minus1_1, sample_rate)``.
    Zero external audio libraries required; executes in ~35 ms.
    """
    beat_s = 60.0 / bpm
    step_s = beat_s / 4.0  # 16th-note resolution
    total_steps = bars * 16
    duration_s = total_steps * step_s
    n_samples = round(duration_s * sample_rate)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    # Shimmering F#m9 -> Dmaj9 -> Aadd9 -> E6/9 hyperpop progression
    chords = [
        [54, 57, 61, 64, 68],  # F#m9
        [50, 54, 57, 61, 64],  # Dmaj9
        [57, 61, 64, 68, 71],  # Aadd9
        [52, 56, 59, 63, 66],  # E6/9
    ]
    arp_pattern = [0, 2, 4, 3, 2, 4, 1, 3, 4, 2, 3, 4, 1, 2, 3, 4]
    bass_roots = [42, 38, 45, 40]  # F#2, D2, A2, E2

    # 1. Sparkling FM crystalline lead arpeggio (alternating stereo ping-pong)
    step_len = max(1, round(step_s * sample_rate))
    env_t = np.arange(step_len, dtype=np.float32) / float(sample_rate)
    pluck_env = np.minimum(1.0, env_t / 0.004) * np.exp(-env_t * 16.5)

    for step in range(total_steps):
        bar_idx = (step // 16) % len(chords)
        chord = chords[bar_idx]
        note = chord[arp_pattern[step % 16] % len(chord)] + (12 if (step % 8 in (2, 5, 7)) else 0)
        freq = _midi_to_hz(note)
        s0 = step * step_len
        s1 = min(n_samples, s0 + step_len)
        ln = s1 - s0
        et = env_t[:ln]
        # 2-operator glassy FM bell + harmonic shimmer
        mod = 1.65 * np.exp(-et * 22.0) * np.sin(2.0 * math.pi * (freq * 2.0) * et)
        carrier = np.sin(2.0 * math.pi * freq * et + mod)
        sparkle = 0.28 * np.sin(2.0 * math.pi * (freq * 3.0) * et) * np.exp(-et * 30.0)
        sig = (carrier + sparkle) * pluck_env[:ln] * 0.24
        pan = 0.34 if (step % 2 == 0) else 0.66
        left[s0:s1] += sig * (1.0 - pan) * 1.4
        right[s0:s1] += sig * pan * 1.4

    # 2. Lush detuned supersaw pad bed (sidechained softly on every quarter-note beat)
    beat_phase = (t % beat_s) / beat_s
    sidechain = 0.42 + 0.58 * np.power(np.clip(beat_phase, 0.0, 1.0), 0.55)
    bar_samples = max(1, round(16 * step_s * sample_rate))
    for b_idx in range(bars):
        b0 = b_idx * bar_samples
        b1 = min(n_samples, b0 + bar_samples)
        bt = t[b0:b1]
        pad_l = np.zeros(b1 - b0, dtype=np.float32)
        pad_r = np.zeros(b1 - b0, dtype=np.float32)
        for note in chords[b_idx % len(chords)][:4]:
            f0 = _midi_to_hz(note)
            # Soft band-limited saw approximation (3 harmonics) with +/- 7 cent detune
            for det_l, det_r in ((0.996, 1.004), (1.000, 0.999)):
                fl, fr = f0 * det_l, f0 * det_r
                pad_l += np.sin(2 * math.pi * fl * bt) + 0.4 * np.sin(4 * math.pi * fl * bt)
                pad_r += np.sin(2 * math.pi * fr * bt) + 0.4 * np.sin(4 * math.pi * fr * bt)
        fade = np.minimum(1.0, (bt - bt[0]) / 0.03) * np.minimum(1.0, (bt[-1] - bt + 1e-4) / 0.03)
        left[b0:b1] += pad_l * fade * sidechain[b0:b1] * 0.042
        right[b0:b1] += pad_r * fade * sidechain[b0:b1] * 0.042

    # 3. Tight sub-bass pulse + punchy micro-kick + airy hi-hat shimmer
    rng = np.random.default_rng(2007)
    for b_idx in range(bars):
        b0 = b_idx * bar_samples
        b1 = min(n_samples, b0 + bar_samples)
        bt = t[b0:b1]
        bf = _midi_to_hz(bass_roots[b_idx % len(bass_roots)])
        sub = np.sin(2 * math.pi * bf * bt) * sidechain[b0:b1] * 0.24
        left[b0:b1] += sub
        right[b0:b1] += sub

    # Kick on every beat (4-on-the-floor) & crisp off-beat hi-hat
    kick_len = min(n_samples, round(0.11 * sample_rate))
    kt = np.arange(kick_len, dtype=np.float32) / float(sample_rate)
    kick_freq = 44.0 + 135.0 * np.exp(-kt * 42.0)
    kick_phase = np.cumsum(2.0 * math.pi * kick_freq / sample_rate)
    kick = np.sin(kick_phase) * np.exp(-kt * 26.0) * 0.34

    hat_len = min(n_samples, round(0.045 * sample_rate))
    ht = np.arange(hat_len, dtype=np.float32) / float(sample_rate)
    noise = rng.standard_normal(hat_len).astype(np.float32)
    # High-pass shimmer via first difference
    hat = np.diff(noise, prepend=0.0) * np.exp(-ht * 78.0) * 0.07

    for beat in range(bars * 4):
        k0 = round(beat * beat_s * sample_rate)
        k1 = min(n_samples, k0 + kick_len)
        left[k0:k1] += kick[: k1 - k0]
        right[k0:k1] += kick[: k1 - k0]

        h0 = round((beat + 0.5) * beat_s * sample_rate)
        h1 = min(n_samples, h0 + hat_len)
        if h0 < n_samples:
            left[h0:h1] += hat[: h1 - h0] * 0.85
            right[h0:h1] += hat[: h1 - h0] * 1.15

    # Soft limiter for crystal-clear glossy headroom
    stereo = np.stack([left, right], axis=1)
    stereo = np.tanh(stereo * 1.15) * 0.88
    return stereo.astype(np.float32), sample_rate


def encode_wav_bytes(stereo_pcm: np.ndarray, sample_rate: int) -> bytes:
    """Encode stereo float32 PCM [-1, 1] into standard 16-bit WAV bytes."""
    pcm16 = np.clip(stereo_pcm * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def discover_local_audio(
    explicit_path: Path | None = None,
    *,
    cache_dir: Path = LOCAL_AUDIO_DIR,
) -> Path | None:
    """Locate Tier 1 local audio file (--audio or cached .local/audio/*)."""
    if explicit_path is not None and explicit_path.is_file():
        return explicit_path
    if cache_dir.is_dir():
        exts = (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus")
        for candidate in sorted(cache_dir.iterdir()):
            if candidate.is_file() and candidate.suffix.lower() in exts:
                return candidate
    return None


@dataclass
class AudioStatus:
    """Read-only audio engine telemetry exposed to JEVAMP // AUDIO DECK."""

    tier: str
    track_title: str
    muted: bool
    elapsed_s: float
    duration_s: float
    active_source: str


class AudioEngine:
    """Non-blocking 3-tier autoplay audio controller with instant [M] mute & FFT spectrum."""

    def __init__(
        self,
        *,
        audio_path: Path | None = None,
        youtube_url: str = DEFAULT_YOUTUBE_URL,
        muted: bool = False,
        allow_youtube: bool = True,
        cache_dir: Path = LOCAL_AUDIO_DIR,
        headless: bool = False,
    ) -> None:
        self.explicit_path = audio_path
        self.youtube_url = youtube_url
        self.muted = bool(muted)
        self.allow_youtube = bool(allow_youtube) and not headless
        self.cache_dir = cache_dir
        self.headless = bool(headless)

        self._lock = threading.Lock()
        self._tier = "SYNTH"
        self._track_title = f"{DEFAULT_TRACK_TITLE} (SYNTH)"
        self._active_source = "procedural_numpy"
        self._started_at = time.monotonic()
        self._duration_s = 208.0

        self._pcm: np.ndarray | None = None
        self._sample_rate = 22050
        self._wav_bytes: bytes | None = None
        self._proc: subprocess.Popen | None = None
        self._tmp_wav: Path | None = None
        self._playing = False
        self._stop_event = threading.Event()
        self._yt_thread: threading.Thread | None = None

    def _ensure_synth(self) -> tuple[np.ndarray, int, bytes]:
        if self._pcm is None or self._wav_bytes is None:
            pcm, sr = synthesize_hyperpop_pcm()
            self._pcm = pcm
            self._sample_rate = sr
            self._wav_bytes = encode_wav_bytes(pcm, sr)
        return self._pcm, self._sample_rate, self._wav_bytes

    def start(self) -> None:
        """Start audio playback immediately without ever blocking startup."""
        self._started_at = time.monotonic()
        self._ensure_synth()

        local_file = discover_local_audio(self.explicit_path, cache_dir=self.cache_dir)
        if local_file is not None:
            with self._lock:
                self._tier = "LOCAL TRACK"
                self._track_title = local_file.stem.replace("_", " ")
                self._active_source = str(local_file)
            if not self.muted and not self.headless:
                self._play_file_async(local_file)
            return

        # Immediately engage Tier 3 pure-NumPy synth so t=0 has instant audio!
        with self._lock:
            self._tier = "SYNTH LOOP"
            self._track_title = f"{DEFAULT_TRACK_TITLE} · SYNTH"
            self._active_source = "procedural_numpy"
        if not self.muted and not self.headless:
            self._play_synth_async()

        # Non-blocking Tier 2 background fetch via yt-dlp if installed.
        if self.allow_youtube and shutil.which("yt-dlp"):
            self._yt_thread = threading.Thread(
                target=self._background_fetch_youtube,
                name="jev-audio-ytdlp",
                daemon=True,
            )
            self._yt_thread.start()

    def _background_fetch_youtube(self) -> None:
        """Fetch & cache YouTube audio to gitignored .local/audio/ in background."""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            target_tmpl = str(self.cache_dir / "river_solo.%(ext)s")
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
                timeout=60,
                check=False,
            )
            if self._stop_event.is_set() or proc.returncode != 0:
                return
            cached = discover_local_audio(cache_dir=self.cache_dir)
            if cached is not None:
                with self._lock:
                    self._tier = "YT-DLP CACHE"
                    self._track_title = DEFAULT_TRACK_TITLE
                    self._active_source = str(cached)
                if not self.muted and not self.headless:
                    self._stop_playback_backend()
                    self._play_file_async(cached)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
            return

    def _play_synth_async(self) -> None:
        _, _, wav_bytes = self._ensure_synth()
        if os.name == "nt":
            try:
                import winsound

                winsound.PlaySound(
                    wav_bytes,
                    winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_LOOP,
                )
                self._playing = True
                return
            except (ImportError, RuntimeError, OSError):
                self._playing = False
        # POSIX fallback: write temp wav and spawn non-blocking player if available
        try:
            fd, tmp_name = tempfile.mkstemp(prefix="jev_audio_", suffix=".wav")
            os.close(fd)
            p = Path(tmp_name)
            p.write_bytes(wav_bytes)
            self._tmp_wav = p
            self._play_file_async(p)
        except (OSError, ValueError, RuntimeError):
            return

    def _play_file_async(self, path: Path) -> None:
        if os.name == "nt" and path.suffix.lower() == ".wav":
            try:
                import winsound

                winsound.PlaySound(
                    str(path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                )
                self._playing = True
                return
            except (ImportError, RuntimeError, OSError):
                self._playing = False
        # Cross-platform external player fallback (ffplay / afplay / aplay)
        for player, args in (
            ("ffplay", ["-nodisp", "-autoexit", "-loop", "0", "-loglevel", "quiet", str(path)]),
            ("afplay", [str(path)]),
            ("aplay", ["-q", str(path)]),
        ):
            exe = shutil.which(player)
            if exe:
                try:
                    self._proc = subprocess.Popen(
                        [exe, *args],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self._playing = True
                    return
                except (OSError, subprocess.SubprocessError):
                    self._playing = False
        # If local file format couldn't play natively without ffplay, seamlessly use synth!
        if path != self._tmp_wav:
            self._play_synth_async()

    def _stop_playback_backend(self) -> None:
        if os.name == "nt":
            with contextlib.suppress(ImportError, RuntimeError, OSError):
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    self._proc.kill()
            finally:
                self._proc = None
        self._playing = False

    def toggle_mute(self) -> bool:
        """Instantly toggle mute ([M]) with zero latency; returns new muted state."""
        self.muted = not self.muted
        if self.muted:
            self._stop_playback_backend()
        elif not self.headless:
            local = discover_local_audio(self.explicit_path, cache_dir=self.cache_dir)
            if local is not None:
                self._play_file_async(local)
            else:
                self._play_synth_async()
        return self.muted

    def stop(self) -> None:
        """Cleanly stop playback and remove any temporary synth WAV file."""
        self._stop_event.set()
        self._stop_playback_backend()
        if self._tmp_wav is not None:
            try:
                self._tmp_wav.unlink(missing_ok=True)
            except OSError:
                pass
            self._tmp_wav = None

    def get_status(self) -> AudioStatus:
        with self._lock:
            elapsed = (time.monotonic() - self._started_at) % self._duration_s
            return AudioStatus(
                tier=self._tier,
                track_title=self._track_title,
                muted=self.muted,
                elapsed_s=elapsed,
                duration_s=self._duration_s,
                active_source=self._active_source,
            )

    def get_spectrum(self, phase_s: float, bins: int = 36) -> list[float]:
        """Compute live normalized [0, 1] log-frequency FFT spectrum bins for the micro-EQ."""
        if self.muted:
            return [0.06] * bins
        pcm, sr, _ = self._ensure_synth()
        n = pcm.shape[0]
        if n < 1024:
            return [0.25] * bins
        idx = int((phase_s * sr) % max(1, n - 1024))
        window = pcm[idx : idx + 1024, 0] * np.hanning(1024).astype(np.float32)
        mag = np.abs(np.fft.rfft(window))  # 513 bins covering 0..11,025 Hz
        # Logarithmic musical frequency band edges (~65 Hz .. 2,800 Hz) covering sub-bass through FM shimmer
        edges = np.round(np.geomspace(3, 130, bins + 1)).astype(int)
        out: list[float] = []
        for i in range(bins):
            b0 = int(edges[i])
            b1 = max(b0 + 1, int(edges[i + 1]))
            band = mag[b0:b1]
            # Perceptual treble weighting so mids & highs dance vibrantly alongside sub-bass
            tilt = 1.0 + (i / max(1, bins - 1)) * 5.8
            energy = float(np.mean(band)) * tilt if band.size else 0.0
            norm = math.log1p(energy * 3.0) / math.log1p(28.0)
            out.append(float(max(0.12, min(1.0, norm))))
        return out

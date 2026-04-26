"""
voice_id.py — Real-time speaker identification
------------------------------------------------
Drop-in module for Sona. Receives raw 44100 Hz audio chunks,
resamples, maintains a ring buffer, and runs resemblyzer on a
background thread.

Usage:
    from voice_id import VoiceIdentifier
    voice = VoiceIdentifier()
    voice.enroll("alice.npy", "Alice", eq_preset="ADHD focus")
    voice.enroll("bob.npy",   "Bob",   eq_preset="Flat")

    # in audio callback:
    voice.push(chunk_float32_44k)

    # in UI poll:
    speaker, scores = voice.get_result()
"""

import threading
import time
import numpy as np
from scipy.signal import resample_poly

# ── resemblyzer ──────────────────────────────────────────────────────────────
try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    _RESEMBLYZER_OK = True
except ImportError:
    _RESEMBLYZER_OK = False
    print("[VoiceID] resemblyzer not installed — pip install resemblyzer")

# ── Constants ────────────────────────────────────────────────────────────────
INPUT_SR       = 44100
RESEMBLE_SR    = 16000

WINDOW_SEC     = 3.0          # seconds of audio fed to encoder per inference
INFER_EVERY    = 0.5          # seconds between inferences
VAD_RMS_FLOOR  = 0.003        # below this → silence, skip inference
DEFAULT_THRESH = 0.72         # cosine threshold for a positive match

# Resample ratio:  44100 → 16000  ≡  multiply by 160/441
_RS_UP, _RS_DOWN = 160, 441

WINDOW_16K = int(RESEMBLE_SR * WINDOW_SEC)


# ── Speaker record ───────────────────────────────────────────────────────────
class Speaker:
    """Holds a single enrolled speaker's data."""

    def __init__(self, name: str, embedding: np.ndarray,
                 eq_preset: str = "Flat", color: str = "#51CF66"):
        self.name      = name
        self.eq_preset = eq_preset
        self.color     = color

        # ── CRITICAL: always L2-normalise on load ────────────────────────────
        # resemblyzer already outputs unit vectors, but if the file was
        # generated from averaged/sliced embeddings it may have drifted.
        norm = float(np.linalg.norm(embedding))
        if norm < 1e-8:
            raise ValueError(f"Embedding for '{name}' is a zero vector.")
        self.embedding = (embedding / norm).astype(np.float32)

        # Diagnostics — printed on enroll so the user can spot bad fingerprints
        print(f"[VoiceID] Enrolled '{name}'")
        print(f"          shape={embedding.shape}  original_norm={norm:.6f}  "
              f"{'(already unit ✓)' if abs(norm - 1.0) < 0.01 else '(re-normalised)'}")

    def similarity(self, live_emb: np.ndarray) -> float:
        """
        Cosine similarity.
        Both vectors must be L2-normalised → reduces to a dot product.
        live_emb is normalised inside this call so the caller need not bother.
        """
        norm = float(np.linalg.norm(live_emb))
        if norm < 1e-8:
            return 0.0
        return float(np.dot(self.embedding, live_emb / norm))


# ── Main identifier ──────────────────────────────────────────────────────────
class VoiceIdentifier:
    def __init__(self, threshold: float = DEFAULT_THRESH):
        self.threshold   = threshold
        self._speakers   = []           # list[Speaker]
        self._lock       = threading.Lock()

        # Ring buffer at 16 kHz
        self._buf16k     = np.zeros(WINDOW_16K, dtype=np.float32)
        # Partial carry-over from previous block (fractional resampling)
        self._resamp_buf = np.zeros(0, dtype=np.float32)

        # Results written by background thread, read by UI
        self._embedding  = None          # latest live embedding
        self._result     = (None, {})    # (matched Speaker | None, scores dict)
        self._rms        = 0.0
        self._is_speech  = False
        self._last_infer = 0.0

        # Resemblyzer encoder (loaded once on a background thread)
        self._encoder    = None
        self._encoder_ready = False
        if _RESEMBLYZER_OK:
            threading.Thread(target=self._load_encoder, daemon=True).start()
        else:
            print("[VoiceID] Running without encoder — scores will always be 0.")

    # ── Encoder loading (slow, done once) ────────────────────────────────────
    def _load_encoder(self):
        try:
            self._encoder = VoiceEncoder("cpu")
            self._encoder_ready = True
            print("[VoiceID] VoiceEncoder ready.")
        except Exception as e:
            print(f"[VoiceID] Failed to load VoiceEncoder: {e}")

    # ── Enroll from .npy file ─────────────────────────────────────────────────
    def enroll(self, npy_path: str, name: str,
               eq_preset: str = "Flat", color: str = "#51CF66") -> str | None:
        """
        Load a fingerprint and register it.
        Returns None on success, or an error string on failure.
        """
        try:
            raw = np.load(npy_path).astype(np.float32)
        except Exception as e:
            return f"Could not load '{npy_path}': {e}"

        # Handle 2-D embeddings (N segments × D dims) by averaging
        if raw.ndim == 2:
            print(f"[VoiceID] '{name}': 2-D array {raw.shape} → averaging over axis 0")
            raw = raw.mean(axis=0)
        elif raw.ndim != 1:
            return f"Unexpected embedding shape {raw.shape} — expected 1-D or 2-D."

        try:
            spk = Speaker(name, raw, eq_preset, color)
        except ValueError as e:
            return str(e)

        with self._lock:
            # Replace if name already exists
            self._speakers = [s for s in self._speakers if s.name != name]
            self._speakers.append(spk)
        return None

    def remove(self, name: str):
        with self._lock:
            self._speakers = [s for s in self._speakers if s.name != name]

    def list_speakers(self) -> list[Speaker]:
        with self._lock:
            return list(self._speakers)

    # ── Audio ingestion (called from audio callback — must be fast) ───────────
    def push(self, chunk_44k: np.ndarray):
        """
        Receive one audio block at 44100 Hz.
        Resamples to 16 kHz and appends to ring buffer.
        Triggers background inference every INFER_EVERY seconds.
        """
        # RMS for VAD
        rms = float(np.sqrt(np.mean(chunk_44k ** 2)))
        self._rms      = rms
        self._is_speech = rms >= VAD_RMS_FLOOR

        # Resample 44100 → 16000 (rational: ×160/441)
        chunk_16k = resample_poly(chunk_44k, _RS_UP, _RS_DOWN).astype(np.float32)

        # Append to ring buffer
        n = len(chunk_16k)
        self._buf16k = np.roll(self._buf16k, -n)
        self._buf16k[-n:] = chunk_16k

        # Trigger inference on background thread if due
        now = time.monotonic()
        if (self._encoder_ready
                and self._is_speech
                and (now - self._last_infer) >= INFER_EVERY):
            self._last_infer = now
            audio_snap = self._buf16k.copy()
            threading.Thread(target=self._infer, args=(audio_snap,),
                             daemon=True).start()

    # ── Inference (background thread) ────────────────────────────────────────
    def _infer(self, audio_16k: np.ndarray):
        try:
            wav = preprocess_wav(audio_16k, source_sr=RESEMBLE_SR)
            if len(wav) < RESEMBLE_SR * 0.5:   # need at least 0.5 s after VAD trim
                return
            live_emb = self._encoder.embed_utterance(wav).astype(np.float32)
        except Exception as e:
            print(f"[VoiceID] Inference error: {e}")
            return

        self._embedding = live_emb

        with self._lock:
            speakers = list(self._speakers)

        if not speakers:
            self._result = (None, {})
            return

        scores = {s.name: s.similarity(live_emb) for s in speakers}
        best_name = max(scores, key=scores.get)
        best_spk  = next(s for s in speakers if s.name == best_name)
        matched   = best_spk if scores[best_name] >= self.threshold else None

        self._result = (matched, scores)

    # ── Read results (called from UI poll — thread-safe) ─────────────────────
    def get_result(self) -> tuple:
        """Returns (matched_speaker | None, scores_dict)."""
        return self._result

    @property
    def rms(self):        return self._rms
    @property
    def is_speech(self):  return self._is_speech
    @property
    def embedding(self):  return self._embedding
    @property
    def ready(self):      return self._encoder_ready


# ── Singleton used by audio_engine and UI ────────────────────────────────────
voice = VoiceIdentifier()
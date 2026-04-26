"""
audio_engine.py — Filter bank + audio callback
-----------------------------------------------
Changes from original:
  • latest_frame is now written in the callback (was missing)
  • voice.push() is called so the identifier gets live audio
  • Everything else is identical to the original
"""

import sounddevice as sd
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, iirnotch, tf2sos

SAMPLE_RATE = 44100
BLOCK_SIZE  = 1024 * 4
CHANNELS    = 1

BANDS = [
    ("Sub",        20,     100,  "#4C6EF5"),
    ("Low",        100,    300,  "#5C7CFA"),
    ("Low Mid",    300,    1000, "#37B24D"),
    ("Mid",        1000,   2500, "#74B816"),
    ("Upper Mid",  2500,   5000, "#F59F00"),
    ("High",       5000,   10000,"#F76707"),
    ("Air",        10000,  20000,"#E03131"),
]


class FilterBank:
    def __init__(self):
        nyq = SAMPLE_RATE / 2
        self.gains  = [1.0] * len(BANDS)
        self.filters, self.zi = [], []

        # 60 Hz notch
        b, a = iirnotch(60.0, 30.0, SAMPLE_RATE)
        self.notch_sos = tf2sos(b, a)
        self.notch_zi  = sosfilt_zi(self.notch_sos) * 0.0

        for _, lo, hi, _ in BANDS:
            sos = butter(4,
                         [max(lo / nyq, 0.001), min(hi / nyq, 0.99)],
                         btype="band", output="sos")
            self.filters.append(sos)
            self.zi.append(sosfilt_zi(sos) * 0.0)

        # Compressor
        self.threshold         = 0.05
        self.ratio             = 30.0
        self.attack            = 0.8
        self.release           = 0.05
        self.current_comp_gain = 1.0

        # Noise Subtraction Engine
        self.noise_profile = np.zeros(BLOCK_SIZE // 2 + 1)
        self.is_calibrating = False
        self.reduction_strength = 0.8  # How aggressively to subtract noise (0.0 to 1.0)

        # Visualiser feed — was never written in original callback; fixed below
        self.latest_frame = np.zeros(BLOCK_SIZE)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        # Phase 1: Surgical Notch (Removes 60Hz hum)
        chunk, self.notch_zi = sosfilt(self.notch_sos, chunk, zi=self.notch_zi)

        # Phase 2: EQ Band Processing
        # We process the chunk directly from Phase 1, skipping FFT noise removal
        mixed = np.zeros_like(chunk)
        for i, (sos, gain) in enumerate(zip(self.filters, self.gains)):
            band, self.zi[i] = sosfilt(sos, chunk, zi=self.zi[i])
            mixed += band * gain

        # Phase 3: Mastering Compressor
        peak = np.max(np.abs(mixed))
        # Keep current_comp_gain logic for smooth volume leveling
        target = (self.threshold + (peak - self.threshold) / self.ratio) / peak if peak > self.threshold else 1.0
        coeff = self.attack if target < self.current_comp_gain else self.release
        self.current_comp_gain += (target - self.current_comp_gain) * coeff
        
        out = np.clip(mixed * self.current_comp_gain, -1.0, 1.0)
        
        # Store for the visualiser
        self.latest_frame = out 
        return out

bank = FilterBank()


def audio_callback(indata, outdata, frames, time, status):
    chunk = indata[:, 0].astype(np.float32)

    # ── Feed raw (pre-EQ) audio to voice identifier ───────────────────────────
    # Import here to avoid circular import at module load time
    from voice_id import voice
    voice.push(chunk)

    # Process through filter bank
    processed = bank.process(chunk)

    outdata[:] = processed.reshape(-1, 1)


def start_stream():
    return sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=CHANNELS,
        dtype="float32",
        callback=audio_callback,
    )
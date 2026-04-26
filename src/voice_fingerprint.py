import os
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

# =========================
# Config
# =========================
VOICE_DIRECTORY = 'voices/jaden'  # Directory containing voice clips for fingerprinting

# Returns a list of strings (filenames)
CLIP_PATHS = [os.path.join(VOICE_DIRECTORY, f) for f in os.listdir(VOICE_DIRECTORY) if os.path.isfile(os.path.join(VOICE_DIRECTORY, f))]
print(f"[INFO] Found {len(CLIP_PATHS)} clips for fingerprinting.")

SEGMENT_SECONDS = 5
OVERLAP = 0.5              # 0.5 = 50% overlap
MIN_ENERGY = 0.01         # silence filter
OUTLIER_THRESHOLD = 0.7   # cosine similarity threshold
OUTPUT_FILE = "voices/vfp_j.npy"

# =========================
# Helpers
# =========================
def normalize(v):
    return v / np.linalg.norm(v)

def cosine_similarity(a, b):
    return np.dot(a, b)

# =========================
# Segment + Embed
# =========================
def process_clip(path, encoder):
    wav = preprocess_wav(path)
    sr = 16000

    seg_len = int(SEGMENT_SECONDS * sr)
    step = int(seg_len * (1 - OVERLAP))

    embeddings = []

    for start in range(0, len(wav), step):
        segment = wav[start:start + seg_len]

        # Skip very short segments
        if len(segment) < seg_len // 2:
            continue

        # Skip low-energy segments (silence)
        if np.mean(np.abs(segment)) < MIN_ENERGY:
            continue

        emb = encoder.embed_utterance(segment)
        embeddings.append(normalize(emb))

    return embeddings

# =========================
# Main Pipeline
# =========================
def generate_fingerprint():
    encoder = VoiceEncoder()

    all_embeddings = []

    for path in CLIP_PATHS:
        if not os.path.exists(path):
            print(f"[WARN] Missing file: {path}")
            continue

        print(f"[INFO] Processing: {path}")
        embs = process_clip(path, encoder)
        print(f"[INFO] Segments kept: {len(embs)}")

        all_embeddings.extend(embs)

    if len(all_embeddings) == 0:
        raise RuntimeError("No valid embeddings extracted.")

    # =========================
    # Remove outliers
    # =========================
    mean_emb = normalize(np.mean(all_embeddings, axis=0))

    filtered = [
        e for e in all_embeddings
        if cosine_similarity(e, mean_emb) > OUTLIER_THRESHOLD
    ]

    print(f"[INFO] Filtered: {len(filtered)} / {len(all_embeddings)} kept")

    if len(filtered) == 0:
        raise RuntimeError("All embeddings filtered out. Lower threshold.")

    # =========================
    # Final fingerprint
    # =========================
    fingerprint = normalize(np.mean(filtered, axis=0))

    # Save
    np.save(OUTPUT_FILE, fingerprint)
    print(f"[SUCCESS] Fingerprint saved to {OUTPUT_FILE}")

    return fingerprint

# =========================
# Verification (optional)
# =========================
def verify(test_path, fingerprint):
    encoder = VoiceEncoder()

    wav = preprocess_wav(test_path)
    emb = normalize(encoder.embed_utterance(wav))

    similarity = cosine_similarity(fingerprint, emb)
    print(f"[RESULT] Similarity: {similarity:.4f}")

    return similarity

# =========================
# Run
# =========================
if __name__ == "__main__":
    fp = generate_fingerprint()
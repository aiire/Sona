import json
import os

PRESET_DIR = "presets"
DEFAULT_PRESET = {
    "gains": [100] * 7,
    "comp": {"threshold": 0.2, "ratio": 4.0, "attack": 0.1, "release": 0.05},
    "noise": {"strength": 0.8},
}


def ensure_preset_dir():
    if not os.path.exists(PRESET_DIR):
        os.makedirs(PRESET_DIR, exist_ok=True)


def _preset_path(name: str) -> str:
    clean = name.strip().replace(" ", "_")
    return os.path.join(PRESET_DIR, f"{clean}.json")


def save_preset(name: str, gains, comp_settings, noise_settings):
    ensure_preset_dir()
    path = _preset_path(name)
    data = {
        "gains": gains,
        "comp": comp_settings,
        "noise": noise_settings,
    }
    with open(path, "w") as f:
        json.dump(data, f)


def load_preset(name: str):
    path = _preset_path(name)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def get_preset_names():
    ensure_preset_dir()
    files = sorted([f for f in os.listdir(PRESET_DIR) if f.endswith(".json")])
    return [os.path.splitext(f)[0] for f in files]


def ensure_default_presets():
    ensure_preset_dir()
    if not os.listdir(PRESET_DIR):
        with open(_preset_path("Natural"), "w") as f:
            json.dump(DEFAULT_PRESET, f)

from audio_engine import sd, SAMPLE_RATE, BLOCK_SIZE, CHANNELS, audio_callback
from ui import SonaControlPanelApp


if __name__ == "__main__":
    app = SonaControlPanelApp()
    with sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=CHANNELS, callback=audio_callback):
        app.run()

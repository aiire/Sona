"""
ui.py — Sona Control Panel with voice identification
-----------------------------------------------------
Extends the original SonaControlPanelApp with:
  • "Who is speaking" header card
  • Enroll speakers from .npy files with custom names
  • Live cosine score bars per speaker
  • Adjustable match threshold
  • Per-speaker EQ preset that auto-applies on recognition
"""

import tkinter as tk
from tkinter import simpledialog, Toplevel, filedialog, messagebox
import numpy as np

from audio_engine import BANDS, BLOCK_SIZE, bank
from presets import ensure_default_presets, get_preset_names, load_preset, save_preset, ensure_preset_dir
from voice_id import voice

NUM_BINS  = 60
SMOOTHING = 0.25

# ── EQ presets available per speaker ─────────────────────────────────────────
# keys must match what presets.py uses, or define your own here
SPEAKER_EQ_PRESETS = {
    "Flat":         [100, 100, 100, 100, 100, 100, 100],
    "ADHD focus":   [  0,   0,  70, 140,   0,   0,   0],
    "Sensory safe": [  0,   0,  50,  80,   0,   0,   0],
    "Boost voice":  [  0,  30,  90, 160,  50,  10,   0],
    "Commute":      [  0,   0,  80, 180,  60,   0,   0],
    "Study mode":   [  0,   0,  50, 110,   0,   0,   0],
}

SPEAKER_COLORS = [
    "#51CF66", "#5C7CFA", "#FF6B6B",
    "#FFD43B", "#22B8CF", "#F06595", "#FF922B",
]

BG   = "#050505"
CARD = "#0a0a0a"
DIM  = "#444"


class SonaControlPanelApp:
    def __init__(self):
        ensure_preset_dir()
        ensure_default_presets()

        self.root = tk.Tk()
        self.root.title("Sona Control Panel")
        self.root.configure(bg=BG)

        self.gain_vars    = []
        self.visual_peaks = np.zeros(NUM_BINS)

        # Track which speaker's EQ is currently applied so we don't
        # spam filter updates on every poll tick
        self._last_applied_speaker = None

        self._setup_ui()
        self.refresh_presets()
        self.update_visualizer()
        self._poll_voice()

    # ════════════════════════════════════════════════════════════════════════
    # UI BUILD
    # ════════════════════════════════════════════════════════════════════════

    def _setup_ui(self):
        # ── Visualiser ───────────────────────────────────────────────────────
        self.canvas = tk.Canvas(
            self.root, width=700, height=140,
            bg=BG, highlightthickness=0
        )
        self.canvas.pack(pady=20, padx=20)
        self.wave_poly = self.canvas.create_polygon(
            [0, 140, 700, 140], fill="#0a0a1a", outline="#4C6EF5", width=2
        )

        # ── Top toolbar ──────────────────────────────────────────────────────
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=40)

        tk.Button(
            header, text="💾 Save",
            command=self.save_preset_dialog,
            bg="#37B24D", fg="white", relief="flat", padx=10,
        ).pack(side="left", padx=5)

        tk.Button(
            header, text="⚙ Settings",
            command=self.open_master_settings,
            bg="#222", fg="#888", relief="flat",
        ).pack(side="right")

        # ── Voice identification panel ────────────────────────────────────────
        self._build_voice_panel()

        # ── EQ sliders ───────────────────────────────────────────────────────
        s_frame = tk.Frame(self.root, bg=BG)
        s_frame.pack(padx=20, pady=10)

        for i, (name, _, _, color) in enumerate(BANDS):
            f = tk.Frame(s_frame, bg=CARD, padx=10, pady=15)
            f.grid(row=0, column=i, padx=4)
            v = tk.IntVar(value=100)
            self.gain_vars.append(v)
            tk.Scale(
                f, from_=200, to=0, variable=v,
                orient="vertical", length=140, showvalue=False,
                bg=CARD, fg=color, troughcolor="#111",
                highlightthickness=0,
                command=lambda e, idx=i, var=v: self.update_gain(idx, var),
            ).pack()
            tk.Label(
                f, text=name[:3], font=("Arial", 7, "bold"),
                bg=CARD, fg=color,
            ).pack()

        # ── Preset buttons ───────────────────────────────────────────────────
        self.preset_buttons_frame = tk.Frame(self.root, bg=BG)
        self.preset_buttons_frame.pack(pady=10, fill="x", padx=40)

    def _build_voice_panel(self):
        outer = tk.Frame(self.root, bg="#0d0d1a", padx=16, pady=12)
        outer.pack(fill="x", padx=20, pady=(0, 6))

        # ── Row 1: who is speaking ────────────────────────────────────────────
        top_row = tk.Frame(outer, bg="#0d0d1a")
        top_row.pack(fill="x")

        left = tk.Frame(top_row, bg="#0d0d1a")
        left.pack(side="left", fill="x", expand=True)

        tk.Label(
            left, text="SPEAKING NOW",
            font=("Arial", 7), bg="#0d0d1a", fg=DIM,
        ).pack(anchor="w")

        self.who_name = tk.Label(
            left, text="—",
            font=("Arial", 20, "bold"), bg="#0d0d1a", fg="white",
        )
        self.who_name.pack(anchor="w")

        self.who_sub = tk.Label(
            left, text="no speakers enrolled",
            font=("Arial", 9), bg="#0d0d1a", fg=DIM,
        )
        self.who_sub.pack(anchor="w")

        self.vad_lbl = tk.Label(
            left, text="○  silence",
            font=("Arial", 8), bg="#0d0d1a", fg=DIM,
        )
        self.vad_lbl.pack(anchor="w", pady=(4, 0))

        # ── Row 1 right: enroll button + threshold ────────────────────────────
        right = tk.Frame(top_row, bg="#0d0d1a")
        right.pack(side="right", anchor="n", padx=(16, 0))

        tk.Button(
            right, text="+ Enroll speaker",
            command=self._open_enroll_dialog,
            bg="#1a3a2a", fg="#51CF66",
            relief="flat", font=("Arial", 9), padx=10, pady=4,
        ).pack(anchor="e")

        thr_row = tk.Frame(right, bg="#0d0d1a")
        thr_row.pack(anchor="e", pady=(8, 0))
        tk.Label(
            thr_row, text="threshold",
            font=("Arial", 8), bg="#0d0d1a", fg=DIM,
        ).pack(side="left", padx=(0, 6))

        self.thr_var = tk.DoubleVar(value=voice.threshold)
        self.thr_lbl = tk.Label(
            thr_row, text=f"{voice.threshold:.2f}",
            font=("Arial", 8, "bold"), bg="#0d0d1a", fg="white", width=4,
        )
        self.thr_lbl.pack(side="right")

        tk.Scale(
            right, from_=0.50, to=0.95, resolution=0.01,
            orient="horizontal", variable=self.thr_var,
            length=160, showvalue=False,
            bg="#0d0d1a", fg="white", troughcolor="#111",
            highlightthickness=0, bd=0,
            command=self._on_threshold,
        ).pack(anchor="e")

        # ── Row 2: score bars (drawn on a canvas, updated by poll) ────────────
        self.score_canvas = tk.Canvas(
            outer, bg="#0d0d1a", height=0, highlightthickness=0,
        )
        self.score_canvas.pack(fill="x", pady=(10, 0))

        # ── Row 3: enrolled speakers list ─────────────────────────────────────
        self.enrolled_frame = tk.Frame(outer, bg="#0d0d1a")
        self.enrolled_frame.pack(fill="x", pady=(8, 0))

    # ════════════════════════════════════════════════════════════════════════
    # ENROLL DIALOG
    # ════════════════════════════════════════════════════════════════════════

    def _open_enroll_dialog(self):
        dlg = Toplevel(self.root)
        dlg.title("Enroll Speaker")
        dlg.configure(bg="#1a1a2e", padx=20, pady=16)
        dlg.resizable(False, False)

        tk.Label(dlg, text="Speaker name",
                 font=("Arial", 9), bg="#1a1a2e", fg="#aaa").pack(anchor="w")
        name_var = tk.StringVar()
        tk.Entry(dlg, textvariable=name_var, font=("Arial", 12),
                 bg="#0d0d20", fg="white", insertbackground="white",
                 relief="flat", bd=6).pack(fill="x", pady=(2, 10))

        tk.Label(dlg, text=".npy fingerprint",
                 font=("Arial", 9), bg="#1a1a2e", fg="#aaa").pack(anchor="w")
        path_var = tk.StringVar()
        path_row = tk.Frame(dlg, bg="#1a1a2e")
        path_row.pack(fill="x", pady=(2, 10))
        tk.Entry(path_row, textvariable=path_var, font=("Arial", 10),
                 bg="#0d0d20", fg="white", insertbackground="white",
                 relief="flat", bd=4).pack(side="left", fill="x", expand=True)
        tk.Button(
            path_row, text="Browse", font=("Arial", 9),
            bg="#222", fg="white", relief="flat", padx=8,
            command=lambda: path_var.set(
                filedialog.askopenfilename(
                    filetypes=[("NumPy array", "*.npy"), ("All", "*.*")]
                )
            ),
        ).pack(side="left", padx=(6, 0))

        tk.Label(dlg, text="EQ preset for this speaker",
                 font=("Arial", 9), bg="#1a1a2e", fg="#aaa").pack(anchor="w")
        eq_var = tk.StringVar(value="Flat")
        eq_menu = tk.OptionMenu(dlg, eq_var, *SPEAKER_EQ_PRESETS.keys())
        eq_menu.configure(bg="#222", fg="white", relief="flat",
                          activebackground="#333", highlightthickness=0)
        eq_menu.pack(anchor="w", pady=(2, 12))

        err_lbl = tk.Label(dlg, text="", font=("Arial", 9),
                           bg="#1a1a2e", fg="#FF6B6B", wraplength=320)
        err_lbl.pack()

        def do_enroll():
            name = name_var.get().strip()
            path = path_var.get().strip()
            if not name:
                err_lbl.configure(text="Please enter a name."); return
            if not path:
                err_lbl.configure(text="Please choose a .npy file."); return

            # Pick a color
            speakers = voice.list_speakers()
            color = SPEAKER_COLORS[len(speakers) % len(SPEAKER_COLORS)]

            err = voice.enroll(path, name, eq_preset=eq_var.get(), color=color)
            if err:
                err_lbl.configure(text=err); return

            self._rebuild_enrolled_list()
            dlg.destroy()

        tk.Button(
            dlg, text="Enroll",
            font=("Arial", 11, "bold"),
            bg="#1a3a2a", fg="#51CF66",
            relief="flat", padx=16, pady=8,
            command=do_enroll,
        ).pack(pady=(4, 0))

    def _rebuild_enrolled_list(self):
        for w in self.enrolled_frame.winfo_children():
            w.destroy()

        for spk in voice.list_speakers():
            row = tk.Frame(self.enrolled_frame, bg="#111", padx=8, pady=4)
            row.pack(fill="x", pady=1)

            tk.Label(row, text="●", font=("Arial", 12),
                     bg="#111", fg=spk.color).pack(side="left", padx=(0, 6))
            tk.Label(row, text=spk.name, font=("Arial", 10, "bold"),
                     bg="#111", fg="white").pack(side="left")

            # EQ preset switcher inline
            eq_var = tk.StringVar(value=spk.eq_preset)

            def make_eq_change(s, v):
                def _change(*_):
                    s.eq_preset = v.get()
                return _change

            eq_menu = tk.OptionMenu(
                row, eq_var, *SPEAKER_EQ_PRESETS.keys(),
                command=make_eq_change(spk, eq_var),
            )
            eq_menu.configure(bg="#222", fg="#aaa", relief="flat",
                              font=("Arial", 8), highlightthickness=0,
                              activebackground="#333")
            eq_menu.pack(side="right")

            # Remove button
            tk.Button(
                row, text="✕",
                font=("Arial", 8), bg="#111", fg="#555",
                relief="flat", padx=4,
                command=lambda n=spk.name: self._remove_speaker(n),
            ).pack(side="right", padx=(0, 4))

    def _remove_speaker(self, name):
        voice.remove(name)
        self._rebuild_enrolled_list()

    # ════════════════════════════════════════════════════════════════════════
    # VOICE POLL  (~120 ms cadence)
    # ════════════════════════════════════════════════════════════════════════

    def _poll_voice(self):
        matched, scores = voice.get_result()

        # VAD indicator
        if voice.is_speech:
            rdy = "ready" if voice.ready else "loading encoder…"
            self.vad_lbl.configure(
                text=f"● speaking  rms={voice.rms:.4f}  [{rdy}]",
                fg="#37B24D",
            )
        else:
            self.vad_lbl.configure(
                text=f"○ silence  rms={voice.rms:.4f}",
                fg=DIM,
            )

        # Who is speaking
        if matched:
            self.who_name.configure(text=matched.name, fg=matched.color)
            conf = scores.get(matched.name, 0)
            self.who_sub.configure(
                text=f"cosine {conf:.3f}  •  EQ → {matched.eq_preset}",
                fg=matched.color,
            )
            # Apply EQ only when speaker changes
            if matched.name != self._last_applied_speaker:
                self._last_applied_speaker = matched.name
                self._apply_speaker_eq(matched.eq_preset)
        elif scores:
            best = max(scores, key=scores.get)
            self.who_name.configure(text="Unknown", fg=DIM)
            self.who_sub.configure(
                text=f"best: {best}  cosine {scores[best]:.3f}  (below {voice.threshold:.2f})",
                fg=DIM,
            )
            self._last_applied_speaker = None
        else:
            self.who_name.configure(text="—", fg="white")
            self.who_sub.configure(text="no speakers enrolled", fg=DIM)

        # Score bars
        self._draw_score_bars(scores, matched)

        self.root.after(120, self._poll_voice)

    def _draw_score_bars(self, scores, matched):
        if not scores:
            self.score_canvas.configure(height=0)
            return

        BAR_W = 380
        ROW_H = 22
        h = len(scores) * ROW_H + 4
        self.score_canvas.configure(height=h)
        self.score_canvas.delete("all")

        thr   = voice.threshold
        spk_map = {s.name: s for s in voice.list_speakers()}

        for idx, (name, sim) in enumerate(scores.items()):
            y     = idx * ROW_H + 2
            spk   = spk_map.get(name)
            color = spk.color if spk else "#888"
            fill  = max(0.0, min(1.0, sim))

            # Track
            self.score_canvas.create_rectangle(
                90, y + 4, 90 + BAR_W, y + 16,
                fill="#111", outline="",
            )
            # Fill
            self.score_canvas.create_rectangle(
                90, y + 4, 90 + int(fill * BAR_W), y + 16,
                fill=color, outline="",
            )
            # Threshold line
            tx = 90 + int(thr * BAR_W)
            self.score_canvas.create_line(
                tx, y + 1, tx, y + 19,
                fill="#E03131", width=1, dash=(3, 2),
            )
            # Name
            self.score_canvas.create_text(
                2, y + 10, text=name, anchor="w",
                font=("Arial", 8), fill=color,
            )
            # Score value
            label = f"{sim:.3f} ✓" if (matched and matched.name == name) else f"{sim:.3f}"
            self.score_canvas.create_text(
                94 + BAR_W, y + 10, text=label, anchor="w",
                font=("Courier", 8), fill=color,
            )

    def _apply_speaker_eq(self, preset_name: str):
        gains = SPEAKER_EQ_PRESETS.get(preset_name, SPEAKER_EQ_PRESETS["Flat"])
        for i, (g, var) in enumerate(zip(gains, self.gain_vars)):
            var.set(g)
            bank.gains[i] = g / 100.0

    # ════════════════════════════════════════════════════════════════════════
    # THRESHOLD
    # ════════════════════════════════════════════════════════════════════════

    def _on_threshold(self, val):
        v = round(float(val), 2)
        voice.threshold = v
        self.thr_lbl.configure(text=f"{v:.2f}")

    def open_master_settings(self):
        # Create a new top-level window exactly like the second snippet
        win = Toplevel(self.root)
        win.configure(bg="#1E1E1E", padx=20, pady=20)

        # Helper function to update the audio bank attributes in real-time
        def set_val(attr, val):
            setattr(bank, attr, float(val))

        # UI Control Definitions: (Label, Attribute Name, Min, Max, Step)
        controls = [
            ("Threshold", "threshold", 0.01, 1.0, 0.01),
            ("Ratio", "ratio", 1.0, 50.0, 1.0),
            ("Attack", "attack", 0.01, 1.0, 0.01),
            ("Release", "release", 0.01, 1.0, 0.01)
        ]

        for lab, attr, f, t, r in controls:
            tk.Label(win, text=lab, bg="#1E1E1E", fg="white").pack()
            
            # Create the horizontal scale exactly as requested
            s = tk.Scale(
                win, 
                from_=f, 
                to=t, 
                resolution=r, 
                orient="horizontal", 
                bg="#1E1E1E", 
                fg="white", 
                length=200, 
                command=lambda v, a=attr: set_val(a, v)
            )
            
            # Set the slider to the current live value in the audio engine
            if hasattr(bank, attr):
                s.set(getattr(bank, attr))
            s.pack(pady=5)

    def update_visualizer(self):
        # 1. Prepare Audio Data
        # Use the latest frame and apply a Hanning window to prevent spectral leakage
        data = bank.latest_frame * np.hanning(BLOCK_SIZE)
        
        # 2. Perform FFT and get Magnitude
        fft_data = np.abs(np.fft.rfft(data))[:BLOCK_SIZE // 2]
        
        # 3. Logarithmic Binning
        # Human hearing is logarithmic; this ensures the Sub/Low bands occupy 
        # more visual space instead of being squashed to the far left.
        targets = np.zeros(NUM_BINS)
        for i in range(NUM_BINS):
            # Using a power curve (1.5 to 2.5) to distribute frequencies
            idx_start = int((i / NUM_BINS)**2.2 * len(fft_data))
            idx_end = int(((i + 1) / NUM_BINS)**2.2 * len(fft_data))
            
            # Extract the chunk and average it
            chunk = fft_data[idx_start:max(idx_end, idx_start + 1)]
            targets[i] = np.mean(chunk) * 35  # Boost multiplier for visibility
            
        # 4. Temporal Smoothing (Attack vs Release)
        # We want the visualizer to jump up instantly but fall down smoothly
        for i in range(NUM_BINS):
            if targets[i] > self.visual_peaks[i]:
                # Quick attack
                self.visual_peaks[i] += (targets[i] - self.visual_peaks[i]) * 0.6
            else:
                # Slower release for a "liquid" look
                self.visual_peaks[i] += (targets[i] - self.visual_peaks[i]) * 0.15

        # 5. Drawing the Polygon
        points = [0, 140]  # Start at bottom-left
        for i, val in enumerate(self.visual_peaks):
            x = i * (700 / (NUM_BINS - 1))
            # Subtract from 140 because Y=0 is the top of the canvas
            y = 140 - min(138, val * 10) 
            points.extend([x, y])
        points.extend([700, 140])  # Close at bottom-right
        
        self.canvas.coords(self.wave_poly, *points)

        # 6. Dynamic Color Cycling
        # Change the outline color based on the overall volume (RMS)
        total_intensity = np.mean(self.visual_peaks)
        if total_intensity < 1.5:
            color = "#4C6EF5" # Calm Blue
        elif total_intensity < 4.0:
            color = "#51CF66" # Vibrant Green
        else:
            color = "#FF6B6B" # Peak Red
            
        self.canvas.itemconfig(self.wave_poly, outline=color)

        # Loop at ~50fps (20ms)
        self.root.after(20, self.update_visualizer)

    def update_gain(self, idx, var):
        bank.gains[idx] = var.get() / 100.0

    def save_preset_dialog(self):
        name = simpledialog.askstring("Save", "Preset Name:")
        if not name:
            return
        gains        = [v.get() for v in self.gain_vars]
        comp_settings = {
            "threshold": bank.threshold,
            "ratio":     bank.ratio,
            "attack":    bank.attack,
            "release":   bank.release,
        }
        save_preset(name, gains, comp_settings, bank.reduction_strength)
        self.refresh_presets()

    def load_preset(self, name):
        preset = load_preset(name)
        if not preset:
            return

        # presets.py may return a plain list of gains OR a dict with
        # {"gains": [...], "comp": {...}, "iso": float}
        if isinstance(preset, list):
            gains, comp, iso = preset, {}, None
        else:
            gains = preset.get("gains", [])
            comp  = preset.get("comp", {})
            iso   = preset.get("iso", None)

        for i, value in enumerate(gains):
            if i < len(self.gain_vars):
                self.gain_vars[i].set(value)
                bank.gains[i] = value / 100.0

        for attr in ("threshold", "ratio", "attack", "release"):
            if attr in comp:
                setattr(bank, attr, comp[attr])

        if iso is not None:
            bank.reduction_strength = iso

    def refresh_presets(self):
        for widget in self.preset_buttons_frame.winfo_children():
            widget.destroy()
        for i, preset_name in enumerate(get_preset_names()):
            tk.Button(
                self.preset_buttons_frame,
                text=preset_name.replace("_", " "),
                command=lambda n=preset_name: self.load_preset(n),
                bg="#222", fg="#777", font=("Arial", 7), relief="flat",
            ).grid(row=i // 5, column=i % 5, padx=2, pady=2, sticky="ew")

    def run(self):
        self.root.mainloop()
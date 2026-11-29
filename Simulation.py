"""
Forehead BCI Signal Separator Simulator
---------------------------------------
Simulates a 500 Hz forehead EEG channel (Fp1) and separates it in real time into:
  1. Blink Band (1-4 Hz)     -> flashes Blink icon
  2. Muscle Band (70-110 Hz) -> lights up Facial Muscle icon
  3. Thinking Band (15-30 Hz)-> drives Relaxed-to-Intense meter (paused during artifacts)

Controls:
  - Spacebar or button : Trigger an eye blink
  - M key or button    : Clench jaw / facial muscles (1 second)
  - T key or button    : Toggle Intense Thinking mode
"""

from collections import deque
import tkinter as tk
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


# --- Configuration ---
FS = 500.0            # Sample rate in Hz (matches >=500 SPS hardware requirement)
FPS = 25              # UI refresh rate (frames per second)
CHUNK_SIZE = int(FS / FPS)  # 20 samples per frame -> exact real-time playback
WINDOW_SEC = 5.0      # Seconds visible on the scrolling oscilloscope


class FakeEEGStream:
    """
    Generates realistic synthetic forehead EEG (Fp1) in microvolts (uV).
    To connect a real headset later (e.g., OpenBCI via BrainFlow or pylsl),
    replace read_chunk() with live samples from your amplifier.
    """

    def __init__(self, fs: float = FS):
        self.fs = fs
        self.rng = np.random.default_rng()
        self.sample_idx = 0

        # Toggle / event states
        self.intense_thinking = False
        self.thinking_level = 0.0  # Smoothly ramps 0.0 -> 1.0

        self.blink_total = int(0.35 * fs)
        self.blink_pos = self.blink_total  # Inactive when pos >= total

        self.clench_total = int(1.0 * fs)
        self.clench_pos = self.clench_total

    def trigger_blink(self):
        self.blink_pos = 0

    def trigger_clench(self):
        self.clench_pos = 0

    def set_thinking(self, enabled: bool):
        self.intense_thinking = enabled

    def read_chunk(self, n_samples: int = CHUNK_SIZE) -> np.ndarray:
        t = (self.sample_idx + np.arange(n_samples)) / self.fs
        self.sample_idx += n_samples

        # 1. Quiet background brainwaves (pink-ish noise + gentle 10 Hz alpha)
        signal = self.rng.normal(0.0, 10.0, n_samples)
        signal += 5.0 * np.sin(2.0 * np.pi * 10.0 * t)

        # 2. Thinking / Alertness (15-30 Hz beta waves)
        target = 1.0 if self.intense_thinking else 0.0
        self.thinking_level += (target - self.thinking_level) * 0.15
        if self.thinking_level > 0.01:
            beta = (
                14.0 * np.sin(2.0 * np.pi * 19.5 * t)
                + 10.0 * np.sin(2.0 * np.pi * 24.5 * t)
            )
            signal += self.thinking_level * beta

        # 3. Eye Blink pulse (smooth ~0.35 s, 320 uV slow wave in 1-4 Hz)
        if self.blink_pos < self.blink_total:
            end = min(self.blink_pos + n_samples, self.blink_total)
            k = end - self.blink_pos
            u = np.arange(self.blink_pos, end) / self.blink_total
            pulse = 320.0 * (np.sin(np.pi * u) ** 2)
            signal[:k] += pulse
            self.blink_pos = end

        # 4. Facial Muscle Clench (1.0 s broadband EMG static)
        # Note: Real EMG is broadband, so it naturally leaks into 15-30 Hz too!
        if self.clench_pos < self.clench_total:
            end = min(self.clench_pos + n_samples, self.clench_total)
            k = end - self.clench_pos
            u = np.arange(self.clench_pos, end) / self.clench_total
            # Smooth attack/release envelope
            env = np.minimum(1.0, np.minimum(u / 0.1, (1.0 - u) / 0.1))
            emg = self.rng.normal(0.0, 145.0, k) + 45.0 * np.sin(
                2.0 * np.pi * 85.0 * t[:k]
            )
            signal[:k] += env * emg
            self.clench_pos = end

        return signal


class SignalSeparator:
    """
    Runs 3 parallel real-time Butterworth bandpass filters and gates the
    thinking/mood meter whenever a blink or facial muscle artifact occurs.
    """

    def __init__(self, fs: float = FS):
        self.fs = fs

        # Design 3 stateful bandpass filters (Second-Order Sections for stability)
        self.sos_blink = butter(2, [1.0, 4.0], btype="bandpass", fs=fs, output="sos")
        self.sos_thinking = butter(4, [15.0, 30.0], btype="bandpass", fs=fs, output="sos")
        self.sos_muscle = butter(4, [70.0, 110.0], btype="bandpass", fs=fs, output="sos")

        # Persistent filter memory so chunks connect seamlessly with no edge clicks
        self.zi_blink = sosfilt_zi(self.sos_blink) * 0.0
        self.zi_thinking = sosfilt_zi(self.sos_thinking) * 0.0
        self.zi_muscle = sosfilt_zi(self.sos_muscle) * 0.0

        # Rolling windows for RMS power calculations
        self.muscle_win = deque(np.zeros(int(0.20 * fs)), maxlen=int(0.20 * fs))
        self.thinking_win = deque(np.zeros(int(0.50 * fs)), maxlen=int(0.50 * fs))

        # Timers (in seconds)
        self.blink_icon_timer = 0.0
        self.blink_cooldown = 0.0
        self.artifact_pause_timer = 0.0

        # Smoothed mood score (0.0 = Relaxed, 1.0 = Intense)
        self.mood_score = 0.15

    def process_chunk(self, raw_chunk: np.ndarray, blink_thresh: float, muscle_thresh: float) -> dict:
        dt = len(raw_chunk) / self.fs

        # Run all 3 parallel frequency lanes
        blink_chunk, self.zi_blink = sosfilt(self.sos_blink, raw_chunk, zi=self.zi_blink)
        thinking_chunk, self.zi_thinking = sosfilt(
            self.sos_thinking, raw_chunk, zi=self.zi_thinking
        )
        muscle_chunk, self.zi_muscle = sosfilt(self.sos_muscle, raw_chunk, zi=self.zi_muscle)

        # Update rolling RMS power
        self.muscle_win.extend(muscle_chunk)
        self.thinking_win.extend(thinking_chunk)

        muscle_rms = float(np.sqrt(np.mean(np.square(self.muscle_win))))
        thinking_rms = float(np.sqrt(np.mean(np.square(self.thinking_win))))
        blink_peak = float(np.max(np.abs(blink_chunk)))

        # Decrement timers
        self.blink_icon_timer = max(0.0, self.blink_icon_timer - dt)
        self.blink_cooldown = max(0.0, self.blink_cooldown - dt)
        self.artifact_pause_timer = max(0.0, self.artifact_pause_timer - dt)

        # Lane 1: Blink detection with 0.4 s cooldown
        if blink_peak > blink_thresh:
            if self.blink_cooldown <= 0.0:
                self.blink_icon_timer = 0.45
                self.blink_cooldown = 0.40
            # Pause thinking meter while bandpass filter ringing settles
            self.artifact_pause_timer = max(self.artifact_pause_timer, 0.75)

        # Lane 2: Facial muscle detection
        muscle_active = muscle_rms > muscle_thresh
        if muscle_active:
            self.artifact_pause_timer = max(self.artifact_pause_timer, 0.75)

        # Lane 3: Thinking / Mood score (ONLY updates when not paused by artifacts)
        is_paused = self.artifact_pause_timer > 0.0
        if not is_paused:
            # Map ~2.5 uV baseline -> 0.0 and ~14.5 uV active thinking -> 1.0
            raw_score = float(np.clip((thinking_rms - 2.5) / 12.0, 0.0, 1.0))
            self.mood_score = 0.85 * self.mood_score + 0.15 * raw_score

        return {
            "raw": raw_chunk,
            "blink": blink_chunk,
            "muscle_rms": muscle_rms,
            "thinking_rms": thinking_rms,
            "blink_active": self.blink_icon_timer > 0.0,
            "muscle_active": muscle_active,
            "is_paused": is_paused,
            "mood_score": self.mood_score,
        }


class BCIDashboardApp:
    """Dark-theme real-time Tkinter oscilloscope and icon dashboard."""

    BG = "#0f172a"
    PANEL = "#1e293b"
    BORDER = "#334155"
    TEXT = "#f8fafc"
    MUTED = "#94a3b8"
    CYAN = "#38bdf8"
    AMBER = "#f59e0b"
    GREEN = "#22c55e"
    RED = "#ef4444"
    PURPLE = "#a855f7"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Forehead BCI Signal Separator Simulator")
        self.root.geometry("1040x760")
        self.root.configure(bg=self.BG)

        self.stream = FakeEEGStream(FS)
        self.processor = SignalSeparator(FS)
        self.after_id = None

        # Scrolling display buffers (5 seconds of history)
        raw_len = int(WINDOW_SEC * FS)
        env_len = int(WINDOW_SEC * FPS)
        self.raw_hist = deque(np.zeros(raw_len), maxlen=raw_len)
        self.blink_hist = deque(np.zeros(raw_len), maxlen=raw_len)
        self.muscle_hist = deque(np.zeros(env_len), maxlen=env_len)
        self.thinking_hist = deque(np.zeros(env_len), maxlen=env_len)
        self.paused_hist = deque([False] * env_len, maxlen=env_len)

        # Control variables
        self.thinking_var = tk.BooleanVar(value=False)
        self.blink_thresh_var = tk.DoubleVar(value=110.0)
        self.muscle_thresh_var = tk.DoubleVar(value=30.0)

        self._build_ui()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_loop()

    def _build_ui(self):
        # --- 1. Top Screen Icons Bar ---
        top = tk.Frame(self.root, bg=self.BG, pady=10, padx=14)
        top.pack(fill="x")

        # Blink Icon Card
        self.blink_card = tk.Frame(
            top, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=2, width=220, height=92
        )
        self.blink_card.pack(side="left", padx=(0, 10))
        self.blink_card.pack_propagate(False)

        self.eye_canvas = tk.Canvas(self.blink_card, width=60, height=50, bg=self.PANEL, highlightthickness=0)
        self.eye_canvas.pack(side="left", padx=(12, 6))
        self._draw_eye_icon(active=False)

        blink_txt = tk.Frame(self.blink_card, bg=self.PANEL)
        blink_txt.pack(side="left", fill="both", expand=True, pady=14)
        tk.Label(blink_txt, text="EYE BLINK", fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 9, "bold")).pack(anchor="w")
        self.blink_status = tk.Label(blink_txt, text="IDLE", fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 14, "bold"))
        self.blink_status.pack(anchor="w")

        # Facial Muscle Icon Card
        self.muscle_card = tk.Frame(
            top, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=2, width=240, height=92
        )
        self.muscle_card.pack(side="left", padx=(0, 10))
        self.muscle_card.pack_propagate(False)

        self.bolt_canvas = tk.Canvas(self.muscle_card, width=54, height=50, bg=self.PANEL, highlightthickness=0)
        self.bolt_canvas.pack(side="left", padx=(12, 6))
        self._draw_muscle_icon(active=False)

        muscle_txt = tk.Frame(self.muscle_card, bg=self.PANEL)
        muscle_txt.pack(side="left", fill="both", expand=True, pady=14)
        tk.Label(muscle_txt, text="FACIAL MUSCLE", fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 9, "bold")).pack(anchor="w")
        self.muscle_status = tk.Label(muscle_txt, text="RELAXED", fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 14, "bold"))
        self.muscle_status.pack(anchor="w")

        # Thinking / Mood Meter Card
        self.mood_card = tk.Frame(
            top, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=2, height=92
        )
        self.mood_card.pack(side="left", fill="x", expand=True)
        self.mood_card.pack_propagate(False)

        mood_hdr = tk.Frame(self.mood_card, bg=self.PANEL)
        mood_hdr.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(mood_hdr, text="THINKING / MOOD METER (15-30 Hz)", fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 9, "bold")).pack(side="left")
        self.pause_badge = tk.Label(mood_hdr, text="LIVE", fg=self.GREEN, bg=self.PANEL, font=("Helvetica", 9, "bold"))
        self.pause_badge.pack(side="right")

        self.mood_canvas = tk.Canvas(self.mood_card, height=26, bg="#0b1220", highlightthickness=1, highlightbackground=self.BORDER)
        self.mood_canvas.pack(fill="x", padx=14, pady=2)

        mood_ftr = tk.Frame(self.mood_card, bg=self.PANEL)
        mood_ftr.pack(fill="x", padx=14)
        tk.Label(mood_ftr, text="Relaxed (0.0)", fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 8)).pack(side="left")
        self.mood_val_lbl = tk.Label(mood_ftr, text="0.15", fg=self.TEXT, bg=self.PANEL, font=("Helvetica", 9, "bold"))
        self.mood_val_lbl.pack(side="left", expand=True)
        tk.Label(mood_ftr, text="Intense (1.0)", fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 8)).pack(side="right")

        # --- 2. Interactive Control Bar ---
        ctrl = tk.Frame(self.root, bg=self.PANEL, padx=14, pady=10, highlightbackground=self.BORDER, highlightthickness=1)
        ctrl.pack(fill="x", padx=14, pady=(0, 10))

        btn_style = {"font": ("Helvetica", 10, "bold"), "bd": 0, "padx": 12, "pady": 7, "cursor": "hand2"}
        tk.Button(
            ctrl, text="Trigger Blink [Space]", bg=self.CYAN, fg="#0f172a",
            activebackground="#7dd3fc", command=self.stream.trigger_blink, **btn_style
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            ctrl, text="Clench Jaw / Face 1s [M]", bg=self.AMBER, fg="#0f172a",
            activebackground="#fcd34d", command=self.stream.trigger_clench, **btn_style
        ).pack(side="left", padx=(0, 12))

        self.think_btn = tk.Checkbutton(
            ctrl, text="Intense Thinking Mode [T]", variable=self.thinking_var,
            command=self._on_thinking_toggle, bg=self.PANEL, fg=self.TEXT,
            selectcolor="#0f172a", activebackground=self.PANEL, activeforeground=self.TEXT,
            font=("Helvetica", 10, "bold"), cursor="hand2"
        )
        self.think_btn.pack(side="left", padx=(0, 18))

        # Sliders
        slider_box = tk.Frame(ctrl, bg=self.PANEL)
        slider_box.pack(side="right")

        self._make_slider(slider_box, "Blink Thresh (uV)", self.blink_thresh_var, 40, 240, self.CYAN)
        self._make_slider(slider_box, "Muscle Thresh (uV)", self.muscle_thresh_var, 10, 90, self.AMBER)

        # --- 3. Four Stacked Oscilloscope Lanes ---
        plots = tk.Frame(self.root, bg=self.BG, padx=14)
        plots.pack(fill="both", expand=True, pady=(0, 12))

        self.raw_plot = self._make_plot_panel(plots, "Combined Raw Forehead Signal (Fp1)  [uV]")
        self.blink_plot = self._make_plot_panel(plots, "Lane 1: Blink Filter (1-4 Hz)  [uV]")
        self.muscle_plot = self._make_plot_panel(plots, "Lane 2: Facial Muscle Power (70-110 Hz RMS)  [uV]")
        self.think_plot = self._make_plot_panel(plots, "Lane 3: Thinking / Alertness Power (15-30 Hz RMS)  [uV]  — Shaded = Paused")

    def _make_slider(self, parent, label, var, lo, hi, color):
        frame = tk.Frame(parent, bg=self.PANEL)
        frame.pack(side="left", padx=8)
        tk.Label(frame, text=label, fg=color, bg=self.PANEL, font=("Helvetica", 8, "bold")).pack(anchor="w")
        tk.Scale(
            frame, from_=lo, to=hi, orient="horizontal", variable=var, length=135,
            bg=self.PANEL, fg=self.TEXT, troughcolor="#0b1220", highlightthickness=0,
            sliderrelief="flat", font=("Helvetica", 8)
        ).pack()

    def _make_plot_panel(self, parent, title: str) -> tk.Canvas:
        box = tk.Frame(parent, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1)
        box.pack(fill="both", expand=True, pady=4)
        tk.Label(box, text=title, fg=self.MUTED, bg=self.PANEL, font=("Helvetica", 9, "bold"), padx=8, pady=2).pack(anchor="w")
        canvas = tk.Canvas(box, bg="#0b1220", highlightthickness=0, height=110)
        canvas.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        return canvas

    def _draw_eye_icon(self, active: bool):
        c = self.eye_canvas
        c.delete("all")
        color = self.CYAN if active else "#475569"
        c.create_oval(6, 12, 54, 38, outline=color, width=3)
        if active:
            # Closed / winking flash line
            c.create_line(10, 25, 50, 25, fill=color, width=3)
        else:
            c.create_oval(22, 17, 38, 33, fill=color, outline=color)

    def _draw_muscle_icon(self, active: bool):
        c = self.bolt_canvas
        c.delete("all")
        color = self.AMBER if active else "#475569"
        # Jagged EMG burst icon
        pts = [4, 25, 13, 25, 18, 9, 24, 41, 30, 11, 36, 39, 41, 25, 50, 25]
        c.create_line(*pts, fill=color, width=3, joinstyle="round")

    def _bind_keys(self):
        self.root.bind("<space>", lambda _e: self.stream.trigger_blink())
        self.root.bind("m", lambda _e: self.stream.trigger_clench())
        self.root.bind("M", lambda _e: self.stream.trigger_clench())
        self.root.bind("t", lambda _e: self._toggle_thinking_key())
        self.root.bind("T", lambda _e: self._toggle_thinking_key())

    def _toggle_thinking_key(self):
        self.thinking_var.set(not self.thinking_var.get())
        self._on_thinking_toggle()

    def _on_thinking_toggle(self):
        self.stream.set_thinking(self.thinking_var.get())

    def _draw_bipolar_trace(self, canvas: tk.Canvas, data: deque, y_limit: float, color: str, thresh: float | None = None):
        canvas.delete("all")
        w = max(canvas.winfo_width(), 200)
        h = max(canvas.winfo_height(), 60)
        mid = h / 2.0

        # Zero baseline
        canvas.create_line(0, mid, w, mid, fill="#1e293b", width=1)

        # Optional symmetric threshold lines
        if thresh is not None:
            for sign in (-1.0, 1.0):
                y = mid - (sign * thresh / y_limit) * (h * 0.45)
                y = max(4, min(h - 4, y))
                canvas.create_line(0, y, w, y, fill=color, dash=(5, 4), width=1)

        # Downsample by 2 for crisp, fast rendering (1250 points across 5 s)
        arr = np.asarray(data)[::2]
        n = len(arr)
        xs = np.linspace(0, w, n)
        ys = mid - np.clip(arr / y_limit, -1.0, 1.0) * (h * 0.45)

        coords = np.empty(2 * n, dtype=float)
        coords[0::2] = xs
        coords[1::2] = ys
        canvas.create_line(*coords.tolist(), fill=color, width=1.4)

    def _draw_rms_trace(
        self,
        canvas: tk.Canvas,
        data: deque,
        y_max: float,
        color: str,
        thresh: float | None = None,
        paused_mask: deque | None = None,
    ):
        canvas.delete("all")
        w = max(canvas.winfo_width(), 200)
        h = max(canvas.winfo_height(), 60)
        pad_y = 6

        arr = np.asarray(data)
        n = len(arr)
        xs = np.linspace(0, w, n)

        # Shade regions where artifact gating paused the thinking lane
        if paused_mask is not None:
            mask = list(paused_mask)
            dx = w / max(n - 1, 1)
            i = 0
            while i < n:
                if mask[i]:
                    start = i
                    while i < n and mask[i]:
                        i += 1
                    x0 = start * dx
                    x1 = min(w, i * dx)
                    canvas.create_rectangle(x0, 0, x1, h, fill="#3b1d2a", outline="")
                else:
                    i += 1

        # Optional threshold line
        if thresh is not None:
            y = h - pad_y - min(thresh / y_max, 1.0) * (h - 2 * pad_y)
            canvas.create_line(0, y, w, y, fill=color, dash=(5, 4), width=1)
            canvas.create_text(w - 8, max(10, y - 8), text=f"Thresh: {thresh:.0f} uV", fill=color, anchor="e", font=("Helvetica", 8))

        ys = h - pad_y - np.clip(arr / y_max, 0.0, 1.0) * (h - 2 * pad_y)
        coords = np.empty(2 * n, dtype=float)
        coords[0::2] = xs
        coords[1::2] = ys
        canvas.create_line(*coords.tolist(), fill=color, width=2.0)

    def _draw_mood_bar(self, score: float, is_paused: bool):
        c = self.mood_canvas
        c.delete("all")
        w = max(c.winfo_width(), 100)
        h = max(c.winfo_height(), 20)

        bar_color = "#64748b" if is_paused else (self.GREEN if score < 0.5 else self.PURPLE)
        c.create_rectangle(0, 0, int(w * score), h, fill=bar_color, outline="")

        self.mood_val_lbl.config(text=f"{score:.2f}")
        if is_paused:
            self.pause_badge.config(text="PAUSED (Artifact)", fg=self.RED)
            self.mood_card.config(highlightbackground=self.RED)
        else:
            self.pause_badge.config(text="LIVE", fg=self.GREEN)
            self.mood_card.config(highlightbackground=self.BORDER)

    def _update_loop(self):
        # 1. Read next 40 ms chunk of EEG data and separate the 3 frequency lanes
        raw_chunk = self.stream.read_chunk(CHUNK_SIZE)
        result = self.processor.process_chunk(
            raw_chunk,
            blink_thresh=self.blink_thresh_var.get(),
            muscle_thresh=self.muscle_thresh_var.get(),
        )

        # 2. Append to rolling display buffers
        self.raw_hist.extend(result["raw"])
        self.blink_hist.extend(result["blink"])
        self.muscle_hist.append(result["muscle_rms"])
        self.thinking_hist.append(result["thinking_rms"])
        self.paused_hist.append(result["is_paused"])

        # 3. Update top Screen Icons
        if result["blink_active"]:
            self.blink_card.config(highlightbackground=self.CYAN)
            self.blink_status.config(text="BLINK!", fg=self.CYAN)
            self._draw_eye_icon(active=True)
        else:
            self.blink_card.config(highlightbackground=self.BORDER)
            self.blink_status.config(text="IDLE", fg=self.MUTED)
            self._draw_eye_icon(active=False)

        if result["muscle_active"]:
            self.muscle_card.config(highlightbackground=self.AMBER)
            self.muscle_status.config(text="TENSE!", fg=self.AMBER)
            self._draw_muscle_icon(active=True)
        else:
            self.muscle_card.config(highlightbackground=self.BORDER)
            self.muscle_status.config(text="RELAXED", fg=self.MUTED)
            self._draw_muscle_icon(active=False)

        self._draw_mood_bar(result["mood_score"], result["is_paused"])

        # 4. Redraw all 4 live waveforms
        self._draw_bipolar_trace(self.raw_plot, self.raw_hist, y_limit=350.0, color="#e2e8f0")
        self._draw_bipolar_trace(
            self.blink_plot,
            self.blink_hist,
            y_limit=260.0,
            color=self.CYAN,
            thresh=self.blink_thresh_var.get(),
        )
        self._draw_rms_trace(
            self.muscle_plot,
            self.muscle_hist,
            y_max=100.0,
            color=self.AMBER,
            thresh=self.muscle_thresh_var.get(),
        )
        self._draw_rms_trace(
            self.think_plot,
            self.thinking_hist,
            y_max=45.0,
            color=self.PURPLE,
            paused_mask=self.paused_hist,
        )

        # Schedule next frame (~40 ms)
        self.after_id = self.root.after(int(1000 / FPS), self._update_loop)

    def _on_close(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = BCIDashboardApp(root)
    root.mainloop()
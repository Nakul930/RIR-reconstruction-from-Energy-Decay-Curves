import os
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
import sounddevice as sd
import soundfile as sf
import pandas as pd
import numpy as np

# =========================
# CONFIGURATION
# =========================
AUDIO_FOLDERS = {
    "Room 1": "output_mushra_room1",
    "Room 2": "output_mushra_room2",
}
OUTPUT_CSV = "mushra_results.csv"
REFERENCE_MATCH = "ref"  # reference filename must contain "ref" (case-insensitive)

# =========================
# AUDIO PLAYER (non-blocking)
# =========================
class AudioPlayer:
    def __init__(self):
        self.stream = None
        self.data = None
        self.fs = None
        self.pos = 0
        self.playing = False

    def stop(self):
        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass
        self.stream = None
        self.data = None
        self.fs = None
        self.pos = 0
        self.playing = False

    def load_and_play(self, path):
        self.stop()

        data, fs = sf.read(path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = np.nan_to_num(data).astype(np.float32)

        self.data = data
        self.fs = fs
        self.pos = 0
        self.playing = True

        def callback(outdata, frames, time, status):
            if not self.playing or self.data is None:
                outdata[:] = np.zeros((frames, 1), dtype=np.float32)
                return

            end = self.pos + frames
            chunk = self.data[self.pos:end]

            if len(chunk) < frames:
                out = np.zeros(frames, dtype=np.float32)
                out[:len(chunk)] = chunk
                outdata[:] = out.reshape(-1, 1)
                self.pos = len(self.data)
                self.playing = False
                raise sd.CallbackStop()
            else:
                outdata[:] = chunk.reshape(-1, 1)
                self.pos = end

        self.stream = sd.OutputStream(
            samplerate=self.fs,
            channels=1,
            dtype="float32",
            callback=callback,
        )
        self.stream.start()

    def get_progress(self):
        if self.data is None or self.fs is None:
            return 0, 0, 0.0
        total = len(self.data)
        pos = min(self.pos, total)
        left = max(total - pos, 0) / float(self.fs)
        return pos, total, left

# =========================
# HELPERS
# =========================
def fmt_mmss(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"

# =========================
# GUI
# =========================
class MUSHRAApp:
    def __init__(self, root):
        self.root = root
        root.title("MUSHRA Listening Test (Offline)")
        root.geometry("980x650")

        self.player = AudioPlayer()
        self.sliders = {}   # key -> slider widget

        # --- Style ---
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Header.TLabel", font=("Arial", 14, "bold"))
        style.configure("Room.TLabelframe", padding=12)
        style.configure("Big.TButton", font=("Arial", 11, "bold"), padding=(10, 6))

        # --- Top bar ---
        top = ttk.Frame(root, padding=12)
        top.pack(fill="x")

        ttk.Label(top, text="Listener ID:", font=("Arial", 11)).pack(side="left")
        self.listener_entry = ttk.Entry(top, width=20)
        self.listener_entry.pack(side="left", padx=(8, 25))

        self.now_playing = tk.StringVar(value="Now playing: —")
        ttk.Label(top, textvariable=self.now_playing, font=("Arial", 11)).pack(side="left", padx=(0, 20))

        stop_btn = ttk.Button(top, text="Stop", style="Big.TButton", command=self.stop_audio)
        stop_btn.pack(side="right")

        # --- Progress bar area ---
        prog = ttk.Frame(root, padding=(12, 0, 12, 10))
        prog.pack(fill="x")

        self.time_left = tk.StringVar(value="Time left: 00:00")
        ttk.Label(prog, textvariable=self.time_left, font=("Arial", 10)).pack(side="right")

        self.progress = ttk.Progressbar(prog, orient="horizontal", mode="determinate")
        self.progress.pack(fill="x", expand=True, side="left", padx=(0, 12))

        # --- Scrollable main area (in case many files) ---
        container = ttk.Frame(root)
        container.pack(fill="both", expand=True, padx=12, pady=8)

        canvas = tk.Canvas(container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        self.content = ttk.Frame(canvas)

        self.content.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.content, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # --- Build room panels ---
        for room, folder in AUDIO_FOLDERS.items():
            self.add_room_panel(room, folder)

        # --- Submit button ---
        bottom = ttk.Frame(root, padding=12)
        bottom.pack(fill="x")

        submit_btn = ttk.Button(bottom, text="Submit Results", style="Big.TButton", command=self.save_results)
        submit_btn.pack(side="right")

        ttk.Label(bottom, text="Tip: Rate while listening. Reference is fixed at 100.", font=("Arial", 10)).pack(side="left")

        # Start progress updates
        self.update_progress_loop()

    def add_room_panel(self, room, folder):
        if not os.path.exists(folder):
            messagebox.showerror("Error", f"Folder not found:\n{folder}")
            self.root.destroy()
            return

        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".wav"))
        if not files:
            messagebox.showerror("Error", f"No WAV files in:\n{folder}")
            self.root.destroy()
            return

        ref_candidates = [f for f in files if REFERENCE_MATCH in f.lower()]
        if not ref_candidates:
            messagebox.showerror(
                "Error",
                f"No reference file found in {folder}\n"
                f"Reference filename must contain '{REFERENCE_MATCH}' (e.g., ref.wav / reference_speech.wav)"
            )
            self.root.destroy()
            return

        reference_file = ref_candidates[0]

        # Room card
        card = ttk.Labelframe(self.content, text=room, style="Room.TLabelframe")
        card.pack(fill="x", pady=10)

        # Header row
        header = ttk.Frame(card)
        header.pack(fill="x", pady=(0, 6))

        ttk.Label(header, text="Stimulus", style="Header.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header, text="Play", style="Header.TLabel").grid(row=0, column=1, padx=10)
        ttk.Label(header, text="Rating (0–100)", style="Header.TLabel").grid(row=0, column=2, sticky="w")

        # Reference row (visible)
        self.add_stimulus_row(
            parent=card,
            room=room,
            folder=folder,
            display_name="Reference",
            real_filename=reference_file,
            slider_default=100,
            slider_disabled=True
        )

        # Other files (hidden)
        anon_idx = 1
        for f in files:
            if f == reference_file:
                continue
            self.add_stimulus_row(
                parent=card,
                room=room,
                folder=folder,
                display_name=f"Audio {anon_idx}",
                real_filename=f,
                slider_default=50,
                slider_disabled=False
            )
            anon_idx += 1

    def add_stimulus_row(self, parent, room, folder, display_name, real_filename, slider_default, slider_disabled):
        row_frame = ttk.Frame(parent)
        row_frame.pack(fill="x", pady=4)

        ttk.Label(row_frame, text=display_name, font=("Arial", 11)).grid(row=0, column=0, sticky="w", padx=(2, 10))

        full_path = os.path.join(folder, real_filename)
        btn = ttk.Button(
            row_frame,
            text="▶ Play",
            style="Big.TButton",
            command=lambda p=full_path, r=room, d=display_name: self.play_and_label(r, d, p),
        )
        btn.grid(row=0, column=1, padx=10)

        slider = tk.Scale(
            row_frame,
            from_=0, to=100,
            orient="horizontal",
            length=420,
            resolution=1
        )
        slider.set(slider_default)
        slider.grid(row=0, column=2, sticky="w")

        # Small scale marks
        marks = ttk.Frame(row_frame)
        marks.grid(row=1, column=2, sticky="w")
        ttk.Label(marks, text="0").pack(side="left")
        ttk.Label(marks, text="25").pack(side="left", padx=90)
        ttk.Label(marks, text="50").pack(side="left", padx=90)
        ttk.Label(marks, text="75").pack(side="left", padx=90)
        ttk.Label(marks, text="100").pack(side="left", padx=90)

        if slider_disabled:
            slider.configure(state="disabled")

        # store slider with real filename (for CSV)
        self.sliders[f"{room}/{real_filename}"] = slider

    # -------------------------
    # Playback controls
    # -------------------------
    def play_and_label(self, room, display_name, path):
        if not os.path.exists(path):
            messagebox.showerror("Error", f"Audio not found:\n{path}")
            return
        try:
            self.now_playing.set(f"Now playing: {room} — {display_name}")
            self.player.load_and_play(path)
        except Exception as e:
            messagebox.showerror("Playback Error", str(e))

    def stop_audio(self):
        self.player.stop()
        self.now_playing.set("Now playing: —")
        self.progress["value"] = 0
        self.time_left.set("Time left: 00:00")

    def update_progress_loop(self):
        pos, total, left_s = self.player.get_progress()
        if total > 0:
            self.progress["maximum"] = total
            self.progress["value"] = pos
            self.time_left.set(f"Time left: {fmt_mmss(left_s)}")
        else:
            self.progress["value"] = 0
            self.time_left.set("Time left: 00:00")

        self.root.after(100, self.update_progress_loop)

    # -------------------------
    # Save results to SAME CSV (append row)
    # -------------------------
    def save_results(self):
        listener = self.listener_entry.get().strip() or "anonymous"

        result_row = {"ListenerID": listener}
        for key, slider in self.sliders.items():
            result_row[key] = slider.get()

        # Append row safely, keeping all columns
        if os.path.exists(OUTPUT_CSV):
            df_old = pd.read_csv(OUTPUT_CSV)
            df_newrow = pd.DataFrame([result_row])

            all_cols = list(dict.fromkeys(list(df_old.columns) + list(df_newrow.columns)))
            df_old = df_old.reindex(columns=all_cols)
            df_newrow = df_newrow.reindex(columns=all_cols)

            df_out = pd.concat([df_old, df_newrow], ignore_index=True)
        else:
            df_out = pd.DataFrame([result_row])

        df_out.to_csv(OUTPUT_CSV, index=False)
        messagebox.showinfo("Saved", f"Saved to {OUTPUT_CSV}\n(New row appended)")
        self.stop_audio()
        self.root.destroy()

# =========================
# RUN
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = MUSHRAApp(root)
    root.mainloop()

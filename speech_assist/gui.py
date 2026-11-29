"""Tkinter window: live transcript, highlighted stammer words, status, suggestions."""
import queue
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from .profile import Profile

STATUS = {
    "idle": ("Loading model...", "#6b7280"),
    "listening": ("Listening", "#16a34a"),
    "speaking": ("Hearing speech...", "#2563eb"),
    "stammer": ("Stammer detected", "#d97706"),
    "emergency": ("EMERGENCY KEYWORD", "#dc2626"),
}


def _speak(text, profile=None):
    """Read text aloud in this user's chosen voice, speed and volume."""
    try:
        import pyttsx3
        eng = pyttsx3.init()
        if profile is not None:
            eng.setProperty("rate", profile.voice_rate)
            eng.setProperty("volume", profile.voice_volume)
            if profile.voice_id:
                eng.setProperty("voice", profile.voice_id)
        eng.say(text)
        eng.runAndWait()
    except Exception:
        pass  # text-to-speech is optional


class GUI(tk.Tk):
    def __init__(self, worker, app, title="Speech Assist AI"):
        """worker(emit) runs in a thread; call emit(kind, payload) with
        kind in: status | partial | final."""
        super().__init__()
        self.title(title)
        self.geometry("820x600")
        self.app = app
        self.q: queue.Queue = queue.Queue()

        bar = tk.Frame(self)
        bar.pack(fill="x", padx=8, pady=(8, 0))
        tk.Label(bar, text="User:", font=("Segoe UI", 11)).pack(side="left")
        self.user_box = ttk.Combobox(bar, state="readonly", width=18,
                                     values=self._users())
        self.user_box.set(app.profile.name)
        self.user_box.pack(side="left", padx=6)
        self.user_box.bind("<<ComboboxSelected>>", lambda e: self._switch(self.user_box.get()))
        ttk.Button(bar, text="New user", command=self._new_user).pack(side="left")
        ttk.Button(bar, text="Voice & settings", command=self._settings).pack(side="left", padx=6)
        ttk.Button(bar, text="Therapy report", command=self._report).pack(side="left")
        self.stats = tk.Label(bar, text="", font=("Segoe UI", 11), anchor="e")
        self.stats.pack(side="right")

        self.banner = tk.Label(self, text="", font=("Segoe UI", 16, "bold"),
                               fg="white", pady=10)
        self.banner.pack(fill="x")

        self.text = tk.Text(self, wrap="word", font=("Segoe UI", 16), padx=12,
                            pady=8, state="disabled", relief="flat")
        self.text.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        self.text.tag_config("stammer", background="#fde68a", foreground="#78350f")
        self.text.tag_config("emergency", background="#fecaca", foreground="#7f1d1d",
                             font=("Segoe UI", 16, "bold"))
        self.text.tag_config("partial", foreground="#6b7280")
        self.text.tag_config("meta", foreground="#9ca3af", font=("Segoe UI", 10))

        self.tricky = tk.Label(self, text="", font=("Segoe UI", 10), fg="#6b7280", anchor="w")
        self.tricky.pack(fill="x", padx=12)
        ttk.Label(self, text="Suggestions (personalised)", font=("Segoe UI", 10)).pack(anchor="w", padx=12)
        self.sugg_frame = tk.Frame(self)
        self.sugg_frame.pack(fill="x", padx=12, pady=(2, 10))
        self.sugg_buttons = []
        for _ in range(5):
            self.sugg_buttons.append(tk.Button(
                self.sugg_frame, text="", font=("Segoe UI", 16, "bold"),
                fg="#1d4ed8", bg="#dbeafe", relief="flat", padx=14, pady=4))

        self._set_status("idle")
        self._refresh_stats()
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        threading.Thread(target=worker, args=(lambda k, p: self.q.put((k, p)),),
                         daemon=True).start()
        self.after(80, self._poll)

    def set_suggestions(self, words):
        for b in self.sugg_buttons:
            b.pack_forget()
        for b, w in zip(self.sugg_buttons, words):
            b.config(text=w, command=lambda w=w: self._pick(w))
            b.pack(side="left", padx=(0, 8))

    def _pick(self, word):
        """Clicking a suggestion shows it and reads it aloud."""
        self.text.config(state="normal")
        self.text.insert("end", "[chose: " + word + "]\n", "meta")
        self.text.see("end")
        self.text.config(state="disabled")
        threading.Thread(target=_speak, args=(word, self.app.profile), daemon=True).start()

    # ---- users / settings ---------------------------------------------
    @staticmethod
    def _users():
        return Profile.list_profiles() or ["default"]

    def _switch(self, name):
        self.app.set_profile(Profile.load(name))
        self.user_box.config(values=self._users())
        self.user_box.set(name)
        self.set_suggestions([])
        self._refresh_stats()

    def _new_user(self):
        name = simpledialog.askstring("New user", "Name:", parent=self)
        if name and name.strip():
            self._switch(name.strip())

    def _settings(self):
        p = self.app.profile
        win = tk.Toplevel(self)
        win.title("Voice & settings - " + p.name)
        win.geometry("400x520")
        rate = tk.IntVar(value=p.voice_rate)
        vol = tk.DoubleVar(value=p.voice_volume)
        gap = tk.DoubleVar(value=p.block_gap_s)
        kw = tk.StringVar(value=", ".join(p.extra_keywords))
        mine = tk.StringVar(value=", ".join(p.my_tricky_words))

        def scale(label, var, lo, hi, step):
            tk.Label(win, text=label, anchor="w").pack(fill="x", padx=12, pady=(8, 0))
            tk.Scale(win, variable=var, from_=lo, to=hi, resolution=step,
                     orient="horizontal").pack(fill="x", padx=12)

        scale("Voice speed (words/min)", rate, 90, 260, 5)
        scale("Voice volume", vol, 0.2, 1.0, 0.05)
        scale("Pause counted as a block (s); lower = more sensitive", gap, 0.4, 3.0, 0.1)
        tk.Label(win, text="My emergency words (comma separated)", anchor="w").pack(
            fill="x", padx=12, pady=(8, 0))
        tk.Entry(win, textvariable=kw).pack(fill="x", padx=12)

        tk.Label(win, text="My tricky words (comma separated, kept separately)",
                 anchor="w").pack(fill="x", padx=12, pady=(8, 0))
        tk.Entry(win, textvariable=mine).pack(fill="x", padx=12)

        voice_ids = {}
        try:
            import pyttsx3
            for v in pyttsx3.init().getProperty("voices"):
                voice_ids[v.name] = v.id
        except Exception:
            pass
        vbox = ttk.Combobox(win, state="readonly", values=list(voice_ids) or ["(default)"])
        vbox.set(next((n for n, i in voice_ids.items() if i == p.voice_id), "(default)"))
        tk.Label(win, text="Voice", anchor="w").pack(fill="x", padx=12, pady=(8, 0))
        vbox.pack(fill="x", padx=12)

        def save():
            p.voice_rate, p.voice_volume = int(rate.get()), float(vol.get())
            p.block_gap_s = float(gap.get())
            p.set_my_tricky_words(mine.get().split(","))
            p.extra_keywords = [k.strip().lower() for k in kw.get().split(",") if k.strip()]
            p.voice_id = voice_ids.get(vbox.get(), "")
            p.save()
            self.app.set_profile(p)
            win.destroy()

        def test():
            trial = Profile(voice_rate=int(rate.get()), voice_volume=float(vol.get()),
                            voice_id=voice_ids.get(vbox.get(), ""))
            threading.Thread(target=_speak, args=("Hello, this is my voice.", trial),
                             daemon=True).start()

        row = tk.Frame(win)
        row.pack(pady=12)
        ttk.Button(row, text="Test voice", command=test).pack(side="left", padx=6)
        ttk.Button(row, text="Save", command=save).pack(side="left", padx=6)

    def _report(self):
        p = self.app.profile
        csv_path = p.export_csv()
        win = tk.Toplevel(self)
        win.title("Therapy report - " + p.name)
        win.geometry("640x560")
        box = tk.Text(win, font=("Consolas", 10), wrap="none")
        box.insert("1.0", p.summary_text() + "\n\nCSV saved: " + str(csv_path))
        box.config(state="disabled")
        box.pack(fill="both", expand=True)

    def _refresh_stats(self):
        st = self.app.stats()

        def pct(v):
            return "-" if v is None else str(v) + "%"

        self.stats.config(text="Fluency  session " + pct(st["session"])
                          + "  |  overall " + pct(st["overall"])
                          + "  |  stammers logged: " + str(st["total"]))
        words = ", ".join(w + " (" + str(c) + ")" for w, c in st["words"]) or "none yet"
        sounds = ", ".join(s for s, _ in st["sounds"]) or "none yet"
        mine = ", ".join(
            w + " " + ("-" if sm is None else str(sm) + "%") + " smooth (" + str(n) + "x)"
            for w, n, sm in st["mine"]) or "none set - add some in Voice & settings"
        self.tricky.config(text="My tricky words: " + mine + "\n" + st["user"]
                           + " - learned tricky words: " + words
                           + "   |   tricky sounds: " + sounds, justify="left")

    # ---- helpers -------------------------------------------------------
    def _set_status(self, name):
        label, color = STATUS[name]
        self.banner.config(text=label, bg=color)

    def _clear_partial(self):
        ranges = self.text.tag_ranges("partial")
        if ranges:
            self.text.delete(ranges[0], ranges[-1])

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                self._handle(kind, payload)
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _handle(self, kind, payload):
        self.text.config(state="normal")
        if kind == "status":
            self._set_status(payload)
        elif kind == "suggest":
            self.set_suggestions(payload)
        elif kind == "partial":
            self._clear_partial()
            self.text.insert("end", payload, "partial")
            self.text.see("end")
            self._set_status("speaking")
        elif kind == "final":
            self._clear_partial()
            r = payload
            for i, (word, flag) in enumerate(r["flags"]):
                self.text.insert("end", word + " ", flag or ())
            detail = "; ".join(str(e) for e in r["events"])
            if r["keywords"]:
                detail += "  [keyword: " + ", ".join(r["keywords"]) + "]"
            self.text.insert("end", "\n" + (detail or "fluent") + "\n\n", "meta")
            self.text.see("end")
            self.set_suggestions(r["suggestions"])
            self._refresh_stats()
            self._set_status("emergency" if r["keywords"]
                             else "stammer" if r["events"] else "listening")
            if not r["keywords"]:
                self.after(2500, lambda: self._set_status("listening"))
        self.text.config(state="disabled")

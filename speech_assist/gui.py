"""Tkinter window: tap the mic to speak, live transcript, highlighted stammers,
personalised suggestions, per-user settings and therapy report."""
import queue
import threading
import tkinter as tk
import webbrowser
from tkinter import simpledialog, ttk

from .profile import Profile

STATUS = {
    "loading": ("Loading speech model...", "#6b7280"),
    "idle": ("Tap the microphone to speak", "#4b5563"),
    "listening": ("Listening... speak now (tap again to stop)", "#16a34a"),
    "speaking": ("Hearing speech...", "#2563eb"),
    "stammer": ("Stammer detected", "#d97706"),
    "emergency": ("EMERGENCY KEYWORD", "#dc2626"),
}
MIC_COLORS = {"loading": "#9ca3af", "idle": "#2563eb", "listening": "#dc2626"}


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
        """worker(emit, cmds, stop) runs in a thread. It waits for "listen" on `cmds`,
        listens until one sentence is finished (or `stop` is set), then emits "done".
        emit(kind, payload) kinds: ready | partial | suggest | final | done."""
        super().__init__()
        self.title(title)
        self.geometry("860x800")
        self.minsize(700, 640)
        self.app = app
        self.q: queue.Queue = queue.Queue()
        self.cmds: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.state = "loading"
        self._pulse = 0

        # ---- top bar ----
        bar = tk.Frame(self)
        bar.pack(fill="x", padx=10, pady=(8, 0))
        tk.Label(bar, text="User:", font=("Segoe UI", 11)).pack(side="left")
        self.user_box = ttk.Combobox(bar, state="readonly", width=16, values=self._users())
        self.user_box.set(app.profile.name)
        self.user_box.pack(side="left", padx=6)
        self.user_box.bind("<<ComboboxSelected>>", lambda e: self._switch(self.user_box.get()))
        ttk.Button(bar, text="New user", command=self._new_user).pack(side="left")
        ttk.Button(bar, text="Voice & settings", command=self._settings).pack(side="left", padx=6)
        ttk.Button(bar, text="Therapy report", command=self._report).pack(side="left")
        self.stats = tk.Label(bar, text="", font=("Segoe UI", 10), anchor="e", fg="#374151")
        self.stats.pack(side="right")

        self.banner = tk.Label(self, text="", font=("Segoe UI", 15, "bold"), fg="white", pady=9)
        self.banner.pack(fill="x", pady=(8, 0))

        # ---- centre: microphone + Speak button ----
        centre = tk.Frame(self)
        centre.pack(pady=(14, 6))
        self.mic = tk.Canvas(centre, width=190, height=190, highlightthickness=0,
                             cursor="hand2")
        self.mic.pack()
        self.mic.bind("<Button-1>", lambda e: self._toggle())
        self.speak_btn = tk.Button(centre, text="Speak", font=("Segoe UI", 15, "bold"),
                                   fg="white", bg="#2563eb", activebackground="#1d4ed8",
                                   activeforeground="white", relief="flat", padx=36, pady=6,
                                   cursor="hand2", command=self._toggle)
        self.speak_btn.pack(pady=(4, 0))

        # ---- transcript ----
        self.text = tk.Text(self, wrap="word", font=("Segoe UI", 15), padx=12, pady=8,
                            state="disabled", relief="solid", borderwidth=1, height=8)
        self.text.pack(fill="both", expand=True, padx=12, pady=(8, 0))
        self.text.tag_config("stammer", background="#fde68a", foreground="#78350f")
        self.text.tag_config("emergency", background="#fecaca", foreground="#7f1d1d",
                             font=("Segoe UI", 15, "bold"))
        self.text.tag_config("partial", foreground="#6b7280")
        self.text.tag_config("meta", foreground="#9ca3af", font=("Segoe UI", 10))

        self.tricky = tk.Label(self, text="", font=("Segoe UI", 9), fg="#6b7280",
                               anchor="w", justify="left")
        self.tricky.pack(fill="x", padx=14, pady=(4, 0))
        tk.Label(self, text="Suggestions (personalised) - click to speak", font=("Segoe UI", 9),
                 anchor="w").pack(fill="x", padx=14)
        self.sugg_frame = tk.Frame(self)
        self.sugg_frame.pack(fill="x", padx=14, pady=(2, 12))
        self.sugg_buttons = [tk.Button(self.sugg_frame, text="", font=("Segoe UI", 15, "bold"),
                                       fg="#1d4ed8", bg="#dbeafe", relief="flat", padx=14, pady=4)
                             for _ in range(5)]

        self._set_state("loading")
        self._set_status("loading")
        self._refresh_stats()
        self.protocol("WM_DELETE_WINDOW", self._close)
        threading.Thread(target=worker, args=(lambda k, p: self.q.put((k, p)),
                                              self.cmds, self.stop), daemon=True).start()
        self.after(80, self._poll)
        self.after(60, self._animate)

    # ---- microphone button -------------------------------------------------
    def _draw_mic(self):
        c, col = self.mic, MIC_COLORS[self.state]
        c.delete("all")
        cx = cy = 95
        if self.state == "listening":          # pulsing rings
            for i, r in enumerate((62, 76, 90)):
                grow = (self._pulse + i * 6) % 18
                rr = r + grow * 0.3
                c.create_oval(cx - rr, cy - rr, cx + rr, cy + rr,
                              outline="#fca5a5", width=2)
        c.create_oval(cx - 58, cy - 58, cx + 58, cy + 58, fill=col, outline="")
        # microphone glyph
        c.create_oval(cx - 14, cy - 36, cx + 14, cy - 8, fill="white", outline="")
        c.create_rectangle(cx - 14, cy - 22, cx + 14, cy + 4, fill="white", outline="")
        c.create_oval(cx - 14, cy - 10, cx + 14, cy + 18, fill="white", outline="")
        c.create_arc(cx - 26, cy - 14, cx + 26, cy + 30, start=200, extent=140,
                     style="arc", outline="white", width=4)
        c.create_line(cx, cy + 30, cx, cy + 40, fill="white", width=4)
        c.create_line(cx - 14, cy + 41, cx + 14, cy + 41, fill="white", width=4,
                      capstyle="round")

    def _animate(self):
        if self.state == "listening":
            self._pulse += 1
            self._draw_mic()
        self.after(70, self._animate)

    def _set_state(self, state):
        self.state = state
        self._draw_mic()
        if state == "listening":
            self.speak_btn.config(text="Stop", bg="#dc2626", activebackground="#b91c1c",
                                  state="normal")
        elif state == "loading":
            self.speak_btn.config(text="Loading...", bg="#9ca3af", state="disabled")
        else:
            self.speak_btn.config(text="Speak", bg="#2563eb", activebackground="#1d4ed8",
                                  state="normal")

    def _toggle(self):
        """Listening only ever starts from this tap."""
        if self.state == "idle":
            self.stop.clear()
            self._set_state("listening")
            self._set_status("listening")
            self.cmds.put("listen")
        elif self.state == "listening":
            self.stop.set()            # worker answers with "done"

    def _close(self):
        self.stop.set()
        self.cmds.put("quit")
        self.destroy()

    # ---- suggestions --------------------------------------------------------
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

    # ---- users / settings ---------------------------------------------------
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
        gap = tk.DoubleVar(value=p.block_gap_s if p.block_gap_s is not None
                           else self.app.base_cfg.block_gap_s)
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
            self._refresh_stats()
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
        """Write the styled HTML report (and CSV) and open it in the browser."""
        p = self.app.profile
        p.export_csv()
        webbrowser.open(p.export_html().as_uri())

    def _refresh_stats(self):
        st = self.app.stats()

        def pct(v):
            return "-" if v is None else str(v) + "%"

        self.stats.config(text="Fluency: session " + pct(st["session"])
                          + " | overall " + pct(st["overall"])
                          + " | stammers logged: " + str(st["total"]))
        words = ", ".join(w + " (" + str(c) + ")" for w, c in st["words"]) or "none yet"
        sounds = ", ".join(s for s, _ in st["sounds"]) or "none yet"
        mine = ", ".join(
            w + " " + ("-" if sm is None else str(sm) + "%") + " smooth (" + str(n) + "x)"
            for w, n, sm in st["mine"]) or "none set (add some in Voice & settings)"
        self.tricky.config(text="My tricky words: " + mine + "\n" + st["user"]
                           + " - learned tricky words: " + words
                           + "   |   tricky sounds: " + sounds)

    # ---- event loop ---------------------------------------------------------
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
        if kind == "ready":
            self._set_state("idle")
            self._set_status("idle")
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
            for word, flag in r["flags"]:
                self.text.insert("end", word + " ", flag or ())
            detail = "; ".join(str(e) for e in r["events"])
            if r["keywords"]:
                detail += "  [keyword: " + ", ".join(r["keywords"]) + "]"
            self.text.insert("end", "\n" + (detail or "fluent") + "\n\n", "meta")
            self.text.see("end")
            self.set_suggestions(r["suggestions"])
            self._refresh_stats()
            self._final_status = ("emergency" if r["keywords"]
                                  else "stammer" if r["events"] else "idle")
        elif kind == "done":
            self._clear_partial()
            self._set_state("idle")
            self._set_status(getattr(self, "_final_status", "idle"))
            self._final_status = "idle"
        self.text.config(state="disabled")

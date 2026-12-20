"""Tkinter UI for the always-on Shadow voice agent.

The UI is a thin view over ShadowController: it forwards clicks/typed text to
the controller and renders the events the controller emits (status, mode,
conversation log).
"""

from __future__ import annotations

import queue
import tkinter as tk
from tkinter import scrolledtext
from typing import Any

from .config import WAKE_WORD
from .controller import ShadowController

TIPS = (
    "Tips:\n"
    "- Click Start Always On, then say: 'Shadow, what time is it?'\n"
    "- 'Shadow, remember to buy milk'\n"
    "- 'Shadow, list my notes'\n"
    "- 'Shadow, set a timer for 10 seconds'\n"
    "- You can also say 'Shadow', pause, then give the command.\n"
    "- While Shadow is speaking you can interrupt it by speaking (or click Interrupt Speech).\n\n"
)


class ShadowUI:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Shadow - Always On Voice Agent")
        self.root.geometry("860x600")

        self.status_var = tk.StringVar(value="Loading speech recognition...")
        self.mode_var = tk.StringVar(value="Mode: stopped")
        self.wake_var = tk.StringVar(value=f"Wake word: '{WAKE_WORD}'")
        self.ui_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()

        self._build_ui()

        self.controller = ShadowController(on_event=self._on_event)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(50, self._drain_ui_queue)

    # ---------- UI construction ----------

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, padx=12, pady=10)
        top.pack(fill="x")

        tk.Label(top, text="Shadow", font=("Helvetica", 24, "bold")).pack(anchor="w")
        tk.Label(
            top,
            text="Always-on local voice agent (wake word: \"Shadow\")",
            font=("Helvetica", 12),
        ).pack(anchor="w", pady=(2, 8))

        btns = tk.Frame(top)
        btns.pack(fill="x", pady=(4, 4))
        self.start_btn = tk.Button(
            btns,
            text="Start Always On",
            width=16,
            command=self.start_listening,
            bg="#1f7a3a",
            fg="white",
            state="disabled",
        )
        self.start_btn.pack(side="left")
        self.stop_btn = tk.Button(btns, text="Stop", width=8, command=self.stop_listening, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.interrupt_btn = tk.Button(btns, text="Interrupt Speech", width=14, command=self.interrupt_speech)
        self.interrupt_btn.pack(side="left")
        self.test_tts_btn = tk.Button(btns, text="Test Voice", width=10, command=self.test_voice)
        self.test_tts_btn.pack(side="left", padx=8)
        self.sim_btn = tk.Button(
            btns,
            text="Simulate 'Shadow' Command",
            width=24,
            command=self.simulate_wake_command,
        )
        self.sim_btn.pack(side="left", padx=8)

        opts = tk.Frame(top)
        opts.pack(fill="x", pady=(4, 0))
        self.require_wake = tk.BooleanVar(value=True)
        tk.Checkbutton(
            opts,
            text="Require wake word 'Shadow' (turn off for open conversation mode)",
            variable=self.require_wake,
            command=self._toggle_require_wake,
        ).pack(anchor="w")

        tk.Label(top, textvariable=self.mode_var, font=("Helvetica", 11, "bold")).pack(
            anchor="w", pady=(8, 0)
        )
        tk.Label(top, textvariable=self.wake_var, font=("Helvetica", 11)).pack(anchor="w")
        tk.Label(
            top,
            textvariable=self.status_var,
            font=("Helvetica", 11),
            wraplength=800,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        body = tk.Frame(self.root, padx=12, pady=8)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Conversation / events", font=("Helvetica", 11, "bold")).pack(anchor="w")
        self.log = scrolledtext.ScrolledText(body, wrap="word", height=20, font=("Menlo", 11))
        self.log.pack(fill="both", expand=True, pady=(6, 0))
        self.log.insert("end", TIPS)
        self.log.configure(state="disabled")

        bottom = tk.Frame(self.root, padx=12, pady=8)
        bottom.pack(fill="x")
        tk.Label(bottom, text="Type a command:", font=("Helvetica", 10)).pack(side="left")
        self.entry = tk.Entry(bottom, width=52)
        self.entry.pack(side="left", padx=8)
        self.entry.bind("<Return>", lambda _e: self.send_text_command())
        tk.Button(bottom, text="Send", command=self.send_text_command).pack(side="left")

    # ---------- controller callbacks (any thread) ----------

    def _on_event(self, kind: str, payload: Any) -> None:
        self.ui_queue.put((kind, payload))

    def _drain_ui_queue(self) -> None:
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "status":
                    self.status_var.set(str(payload))
                elif kind == "mode":
                    self.mode_var.set(str(payload))
                elif kind == "log":
                    self._append_log(str(payload))
                elif kind == "ready":
                    self.start_btn.configure(state="normal")
                elif kind == "listening":
                    active = bool(payload)
                    self.start_btn.configure(state="disabled" if active else "normal")
                    self.stop_btn.configure(state="normal" if active else "disabled")
        except queue.Empty:
            pass
        self.root.after(50, self._drain_ui_queue)

    def _append_log(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    # ---------- button handlers (UI thread) ----------

    def start_listening(self) -> None:
        self.controller.start_listening()

    def stop_listening(self) -> None:
        self.controller.stop_listening()

    def interrupt_speech(self) -> None:
        self.controller.interrupt()

    def test_voice(self) -> None:
        self.controller.test_voice()

    def simulate_wake_command(self) -> None:
        self.controller.simulate_wake_command()

    def _toggle_require_wake(self) -> None:
        self.controller.require_wake = bool(self.require_wake.get())
        self._append_log(
            f"[system] wake word {'required' if self.controller.require_wake else 'not required'}"
        )

    def send_text_command(self) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self.controller.submit_text(text)

    def on_close(self) -> None:
        try:
            self.controller.shutdown()
        finally:
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ShadowUI().run()

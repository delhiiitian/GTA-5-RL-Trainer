"""Activity menu for human sessions on the Game PC.

Press the takeover key (F11): the menu opens (on-screen overlay + console), and for a few seconds the numpad picks the
activity:  Num1..Num9 = entries 1..9 of the list (Num+ / Num- turn the page when there are more than 9),
Num0 = "other" (type a NEW activity name in this console; it is saved and synced to the trainer).
If nothing is pressed the previous activity stays selected. Pressing the takeover key again hands control back to the agent,
and the chosen activity stays active, so the agent keeps doing that activity until you pick another one.

Everything here is best effort and never raises into the server loop.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from typing import Any, Callable, Optional

from shared.activities import Activity, ActivityRegistry
from shared.focus import FOCUS_ALIASES, FOCUS_LABELS, FOCUS_MENU
from shared.reward_templates import TEMPLATES, rules_from_templates, template_names

logger = logging.getLogger("rl_server.menu")

NUMPAD = {f"num{i}": 0x60 + i for i in range(10)}
NUM_ADD, NUM_SUB = 0x6B, 0x6D
VK_F10 = 0x79
PAGE = 9
WDA_EXCLUDEFROMCAPTURE = 0x11  # visible on the user's monitor, invisible to dxcam/mss screen capture


def _style_overlay_hwnd(widget: Any, user32: Any = None) -> int:
    """Make a Tk overlay click-through, non-focusing, and hidden from screen capture (WDA_EXCLUDEFROMCAPTURE)."""
    try:
        u32 = user32 if user32 is not None else ctypes.windll.user32
        hwnd = int(u32.GetParent(widget.winfo_id()) or widget.winfo_id())
        ex = int(u32.GetWindowLongW(hwnd, -20))
        u32.SetWindowLongW(hwnd, -20, ex | 0x80000 | 0x20 | 0x8000000 | 0x80)
        u32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        return hwnd
    except Exception:
        return 0


class ActivityOverlay:
    """Small always-on-top, click-through, never-focused text box (works with borderless/windowed GTA V)."""

    def __init__(self, stats_source: Any = None, version: str = "") -> None:
        self.version = version  # shown as the first line of the training panel: which server build is really running
        self.ok = False
        self.stats_source = stats_source  # StatsListener: its latest packet is drawn as the live training HUD
        self._text = ""
        self._lock = threading.Lock()
        self._stop = False
        try:
            import tkinter  # noqa: F401
        except Exception:
            return
        self.ok = True
        threading.Thread(target=self._run, daemon=True, name="activity-overlay").start()

    def set_text(self, text: str) -> None:
        with self._lock:
            self._text = text

    def _run(self) -> None:
        try:
            import tkinter as tk

            try:  # Windows display scaling (125 % on a 1920 px laptop) makes Tk think the screen is ~1536 px wide: the panel then sits left of the edge
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass
            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.attributes("-alpha", 0.82)
            root.configure(bg="black")
            label = tk.Label(root, text="", fg="#7CFC00", bg="black", font=("Consolas", 12), justify="left", anchor="nw")
            label.pack(padx=10, pady=6)
            root.geometry("+16+16")
            root.update_idletasks()
            _style_overlay_hwnd(root)
            last = None

            def tick() -> None:
                nonlocal last
                with self._lock:
                    text = self._text
                if text != last:
                    last = text
                    if text:
                        label.config(text=text)
                        root.deiconify()
                        _style_overlay_hwnd(root)
                    else:
                        root.withdraw()
                root.after(120, tick)

            hud = None
            if self.stats_source is not None:
                from game_connector.stats_hud import format_hud

                hud = tk.Toplevel(root)
                hud.overrideredirect(True)
                hud.attributes("-topmost", True)
                hud.attributes("-alpha", 0.80)
                hud.configure(bg="black")
                txt = tk.Text(hud, width=52, height=20, bg="black", fg="#d0d0d0", font=("Consolas", 11), bd=0, highlightthickness=0, cursor="none")
                txt.pack(padx=10, pady=8)
                for tag, colour in (("head", "#00e5ff"), ("good", "#7CFC00"), ("bad", "#ff5555"), ("dim", "#9a9a9a"), ("text", "#e8e8e8")):
                    txt.tag_configure(tag, foreground=colour)
                txt.tag_configure("head", font=("Consolas", 12, "bold"))
                hud.update_idletasks()
                hud.geometry(f"+{max(0, root.winfo_screenwidth() - hud.winfo_reqwidth() - 8)}+8")
                hud.update_idletasks()
                try:
                    screen_w = int(ctypes.windll.user32.GetSystemMetrics(0)) or root.winfo_screenwidth()  # real pixels (1920)
                except Exception:
                    screen_w = root.winfo_screenwidth()
                hud.geometry(f"+{max(0, screen_w - hud.winfo_width() - 8)}+8")
                _style_overlay_hwnd(hud)
                state = {"last": None}
                hud.after(300, lambda: state.update(last=None))

                def hud_tick() -> None:
                    try:
                        src = self.stats_source
                        shown = (src.updated_at, int(src.age() // 5)) if src is not None else None
                        if shown != state["last"]:
                            state["last"] = shown
                            lines = format_hud(src.latest, src.age())
                            if self.version:
                                lines = [(f"SERVER BUILD  {self.version}", "dim")] + lines
                            txt.configure(state="normal")
                            txt.delete("1.0", "end")
                            for text_line, style in lines:
                                txt.insert("end", text_line + "\n", style)
                            txt.configure(state="disabled")
                    except Exception:
                        pass
                    hud.after(250, hud_tick)

                hud_tick()
            root.withdraw()
            tick()
            root.mainloop()
        except Exception as exc:  # pragma: no cover - needs a display
            logger.warning("Overlay unavailable (%s); the menu is printed in this console only", exc)
            self.ok = False


class ActivityMenu:
    def __init__(self, registry: ActivityRegistry, overlay: Optional[ActivityOverlay] = None,
                 choose_window_sec: float = 7.0, prompt_fn: Optional[Callable[[str], str]] = None) -> None:
        self.registry = registry
        self.overlay = overlay
        self.choose_window_sec = float(choose_window_sec)
        self.current_id = 0
        self.open_until = 0.0
        self.page = 0
        self._prev_down: set[int] = set()
        self._prompting = False
        self._prompt_fn = prompt_fn or (lambda q: input(q))
        self.status = "agent"  # "human" while a person is playing, "agent" otherwise
        self.focus: Optional[str] = None  # None = never chosen; "" = normal training; "calm" ... = train only that (F10 menu)
        self.focus_open_until = 0.0
        self._f10_prev = False

    # ------------------------------------------------------------------ state
    @property
    def current(self) -> Activity:
        return self.registry.get(self.current_id) or self.registry.get(0) or Activity(0, "mix")

    @property
    def is_open(self) -> bool:
        return time.monotonic() < self.open_until or self._prompting

    @property
    def focus_open(self) -> bool:
        return time.monotonic() < self.focus_open_until

    def _page_items(self) -> list[Activity]:
        items = [a for a in self.registry.sorted()]
        return items[self.page * PAGE:(self.page + 1) * PAGE]

    def render(self) -> str:
        lines = [f"[{self.status.upper()}]  activity: {self.current.name}"]
        if self.focus:
            lines.append(f"FOCUS: training only {self.focus}  (F10 to change)")
        if self.focus_open:
            lines.append("F10 FOCUS - train only one thing:")
            for i, w in enumerate(FOCUS_MENU, start=1):
                lines.append(f" {'>' if self.focus == w else ' '}{i}  {FOCUS_LABELS[w]}")
            lines.append("  0  OFF: normal training")
        elif self.is_open:
            lines.append("Numpad: pick the activity   (Num0 = new, Num+/- = page)")
            for i, a in enumerate(self._page_items(), start=1):
                mark = ">" if a.id == self.current_id else " "
                lines.append(f" {mark}{i}  {a.name}")
            lines.append("  0  OTHER: a new activity (type it in the console)")
            pages = max(1, -(-len(self.registry.items) // PAGE))
            if pages > 1:
                lines.append(f"  +/-  page {self.page + 1} of {pages}")
        return "\n".join(lines)

    def refresh(self) -> None:
        text = self.render()
        if self.overlay is not None and self.overlay.ok:
            self.overlay.set_text(text if (self.is_open or self.focus_open or self.focus or self.status == "human") else "")

    # ------------------------------------------------------------------ events
    def open(self) -> None:
        self.open_until = time.monotonic() + self.choose_window_sec
        self.page = 0
        print("\n[ACTIVITY] pick with the numpad (Num0 = new activity):", flush=True)
        for i, a in enumerate(self._page_items(), start=1):
            print(f"   Num{i}  {a.name}{'   <- current' if a.id == self.current_id else ''}", flush=True)
        print("   Num0  OTHER: create a NEW activity (name, driving/foot, playstyle, reward)", flush=True)
        print("   Num+ / Num-  next / previous page", flush=True)
        self.refresh()

    def close(self) -> None:
        self.open_until = 0.0
        self.refresh()

    def select(self, activity_id: int) -> None:
        a = self.registry.get(activity_id)
        if a is None:
            return
        self.current_id = a.id
        self.open_until = 0.0
        print(f"[ACTIVITY] selected: {a.name} (slot {a.id}, task={a.task}, objective={a.objective}, requires={a.requires})", flush=True)
        self.refresh()

    def set_focus(self, word: str) -> None:
        """F10 choice: '' = back to normal training; a word from shared/focus.py = train only that, with its activity selected."""
        self.focus = word
        self.focus_open_until = 0.0
        if word:
            act = self.registry.by_name(FOCUS_ALIASES[word][0])
            if act is not None:
                self.current_id = act.id
            print(f"[FOCUS] training ONLY: {FOCUS_LABELS[word]}  (activity '{FOCUS_ALIASES[word][0]}' is locked; F10 again to change)", flush=True)
        else:
            print("[FOCUS] off: normal training (the activity you pick with F11 + numpad counts again)", flush=True)
        self.refresh()

    def _poll_focus(self, key_down: Callable[[int], bool]) -> bool:
        """F10 opens / closes the focus menu; while it is open Num1..Num7 pick, Num0 = off. True while the menu is open."""
        f10 = bool(key_down(VK_F10))
        if f10 and not self._f10_prev:
            self.focus_open_until = 0.0 if self.focus_open else time.monotonic() + self.choose_window_sec
            if self.focus_open:
                print("[FOCUS] F10 menu: Num1 calm driving | Num2 rogue driving | Num3 shoot | Num4 fight | Num5 explore | Num6 find a vehicle | Num7 rogue agent | Num0 OFF", flush=True)
            self.refresh()
        self._f10_prev = f10
        if not self.focus_open:
            return False
        for i, w in enumerate(FOCUS_MENU, start=1):
            if key_down(0x60 + i):
                self.set_focus(w)
                return False
        if key_down(NUMPAD["num0"]):
            self.set_focus("")
            return False
        return True

    def poll(self, key_down: Callable[[int], bool]) -> None:
        """Call ~50-100x per second from the recorder's polling thread."""
        try:
            if self._poll_focus(key_down):
                self._prev_down.clear()
                return
            if not self.is_open or self._prompting:
                self._prev_down.clear()
                return
            down = {vk for vk in list(NUMPAD.values()) + [NUM_ADD, NUM_SUB] if key_down(vk)}
            fresh = down - self._prev_down
            self._prev_down = down
            for vk in fresh:
                if vk == NUM_ADD:
                    self.page = min(self.page + 1, max(0, (len(self.registry.items) - 1) // PAGE))
                    self.open_until = time.monotonic() + self.choose_window_sec
                    self.refresh()
                elif vk == NUM_SUB:
                    self.page = max(0, self.page - 1)
                    self.open_until = time.monotonic() + self.choose_window_sec
                    self.refresh()
                elif vk == NUMPAD["num0"]:
                    self._start_new_activity()
                else:
                    idx = vk - 0x60 - 1
                    items = self._page_items()
                    if 0 <= idx < len(items):
                        self.select(items[idx].id)
        except Exception as exc:  # never break the polling thread
            logger.debug("menu poll failed: %s", exc)

    def _start_new_activity(self) -> None:
        if self._prompting:
            return
        self._prompting = True

        def ask() -> None:
            try:
                print("\n[ACTIVITY] NEW activity - type its name here (empty = cancel):", flush=True)
                name = self._prompt_fn("name> ").strip()
                if name:
                    kind = self._prompt_fn("is it mostly  [d]riving or on [f]oot? (d/f, default f)> ").strip().lower()
                    mood = self._prompt_fn("playstyle  [c]alm / [b]alanced / [r]ogue? (default b)> ").strip().lower()
                    print("[ACTIVITY] what should be REWARDED in it? Pick one or more (comma separated), 0 = nothing special (just copy me):", flush=True)
                    names = template_names()
                    for n, key in enumerate(names, start=1):
                        print(f"   {n:>2}  {TEMPLATES[key]['label']}", flush=True)
                    picks = self._prompt_fn("rewards> ").strip()
                    chosen = []
                    for tok in picks.replace(" ", "").split(","):
                        if tok.isdigit() and 1 <= int(tok) <= len(names):
                            chosen.append(names[int(tok) - 1])
                    known = sorted({a2.profile for a2 in self.registry.sorted() if a2.profile})
                    print("[ACTIVITY] its reward TABLE (reward_matrix.csv on the trainer) starts as a copy of one of these profiles: " + ", ".join(known), flush=True)
                    start = self._prompt_fn("start from profile (Enter = mix)> ").strip().lower().replace(" ", "_")
                    own = self._prompt_fn("train it as its OWN separate agent (a skill; recommended for very different skills)? (y/N)> ").strip().lower()
                    requires = "vehicle" if kind.startswith("d") else "foot"
                    objective = {"c": "calm", "r": "rogue"}.get(mood[:1], "balanced")
                    a = self.registry.add(name, task="drive" if (requires == "vehicle" and objective == "calm") else "free",
                                          objective=objective, requires=requires, imitation_only=not chosen, rewards=rules_from_templates(chosen), profile_from=start if start in known else "mix",
                                          agent=name if own.startswith("y") else "auto")
                    print(f"[ACTIVITY] created '{a.name}' in slot {a.id}: " + (f"{len(a.rewards)} reward rule(s) ({', '.join(chosen)}); edit activities.json to refine them." if chosen else "imitation-only (no reward rules yet: add them in activities.json when you know what to reward)."), flush=True)
                    self.select(a.id)
            except Exception as exc:
                print(f"[ACTIVITY] could not create the activity: {exc}", flush=True)
            finally:
                self._prompting = False
                self.refresh()

        threading.Thread(target=ask, daemon=True, name="activity-new").start()

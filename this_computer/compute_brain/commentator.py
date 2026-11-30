"""Live voice commentator for the stream: a podcast-style host that talks about what the agent is doing.

It is a SEPARATE, tiny process (no torch, no GPU, ~40 MB RAM, below-normal priority): it only follows the end of
<run>/telemetry_log.csv, so whatever happens to it can never disturb the training. If it crashes, training goes on.

Voice: Microsoft's neural voices through `edge-tts` (natural, needs internet, runs in the cloud so it costs no GPU/RAM here).
No internet / edge-tts missing -> it falls back to the offline Windows voice (SAPI). Playback goes to the default audio
device of THIS PC (the same one your stream software captures), through the Windows MCI player: no extra libraries.

    python -m compute_brain.commentator                 # follows the newest run, speaks
    python -m compute_brain.commentator --dry-run       # only prints what it would say
    python -m compute_brain.commentator --list-voices
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import ctypes
import os
import hashlib
import queue
import random
import re
import subprocess
import sys
import base64
import json
import tempfile
import threading
import urllib.request
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
RUNS = ("models/v2", "models/fp", "models/rl_checkpoints")

# ---------------------------------------------------------------------------------------------- what it says
LINES: dict[str, list[str]] = {
    # The narrator IS the streamer: first person, talking straight to the viewers about "my bot".
    "start": [
        "Hey everyone, welcome to the stream! Today I'm training an A I to play GTA five completely from scratch, with a keyboard and a mouse, just like you and me. Let's see how far it gets.",
        "What's up, everybody! Thanks for joining. No cheats, no shortcuts. This is a bot learning Los Santos the hard way, and I'm going to talk you through it.",
    ],
    "death": [
        "And down it goes. Ouch. My bot just died. Okay, lesson learned, hopefully.",
        "Ooooh, that's a knockout. Back to the hospital we go, guys.",
        "Well, that did not go to plan. Dead again. But hey, that's how it learns.",
        "And that's a wasted. Los Santos wins this round. Let's go again.",
    ],
    "kill": [
        "Boom! Got him! Did you see that? I swear the aim is getting better.",
        "And that's a kill! Okay, I'm actually impressed, chat.",
        "Direct hit! A few hours ago this thing couldn't hit a wall. Look at it now.",
        "Nice shot! I'm so proud right now, it's ridiculous.",
    ],
    "multikill": [
        "Whoa, whoa, whoa, that's a streak! Three in a row! Chat, are you seeing this?",
        "It's on a rampage! Somebody stop it. Or don't, honestly this is great.",
    ],
    "crash": [
        "Ouch. Straight into a wall. I did not see that coming. Well, neither did the bot.",
        "And that's the sound of a bumper meeting a building. Classic.",
        "Bonk! Right into it. We're still learning about the pointy things called walls.",
        "Oh no no no. Not the paint job!",
    ],
    "crash_many": [
        "That's crash number {n} this session. The wall and my bot are becoming best friends.",
    ],
    "stars_up": [
        "Uh oh, the cops are here. Wanted level {n}. Now it gets spicy.",
        "Sirens! We've got {n} stars. Let's see how my bot handles the heat.",
        "The police are on it. {n} stars. Time to run, or time to fight?",
    ],
    "stars_clear": [
        "And the stars are gone! It escaped! Clean getaway, guys.",
        "Wanted level cleared. The cops lost it. Smooth.",
    ],
    "boarded": [
        "And it got into a vehicle! That's the whole mission right there. Nice one.",
        "Car acquired. Now let's see if it can actually drive this thing.",
        "In the driver's seat now. Fingers crossed, chat.",
    ],
    "left_vehicle": [
        "It bailed out of the car. Interesting choice, bot.",
        "And out it hops. Back on foot.",
    ],
    "fast": [
        "Look at that speed! Over a hundred and ten and still on the road. Okay, that's progress.",
        "It's flying! Straight line, clean, no walls. I love to see it.",
    ],
    "clean_drive": [
        "Look at that! A long clean drive with no crashes. That's new!",
        "Smooth driving for a while now. My little bot is growing up.",
    ],
    "human_on": [
        "Alright, I'm jumping in for a bit. Let me show it how it's done, and the bot learns from every key I press.",
        "Okay, my turn. Watch this. Every move I make now is a lesson the bot will study later.",
    ],
    "human_off": [
        "And I'm handing it back to the bot. No pressure, little guy. Show us what you learned.",
        "Okay, controls back to the A I. Let's see if it picked up anything from me.",
    ],
    "idle_foot": [
        "The bot's just standing there. Thinking. Or buffering. Hard to say.",
        "Not a lot happening right now. It's studying the scenery. Very important research.",
        "It's looking for a ride. Cars are apparently hard to find when you're a neural network.",
        "Quiet moment. Chat, tell me, would you steal that car? Be honest.",
    ],
    "idle_drive": [
        "Cruising along. Let's see if it stays on the road this time.",
        "Driving mode. The goal: stay on the asphalt, don't hit anything. Simple, right?",
        "We're rolling. Eyes on the road, little bot.",
    ],
    "idle_fight": [
        "Shooting practice! Everything that moves is a target. Everything that doesn't, also a target.",
        "Pew pew pew. The accuracy is, let's say, a work in progress.",
        "It's trigger happy today. Let's see how many of those shots actually land.",
    ],
    "activity": [
        "New exercise for the bot. Now training: {name}.",
        "Switching it up, guys. Now we're working on: {name}.",
    ],
    "facts": [
        "Quick explanation for anyone who just joined: this A I only sees the screen and a few numbers. No map, no cheats, no secret info.",
        "Every decision the bot makes takes about half a second. That's it. Half a second to read the scene and press keys.",
        "It learns by trial and error. Good things earn points, crashes and deaths lose points, and slowly that shapes its behaviour.",
        "If you're enjoying this, hit that like button. It really helps the stream. Subscribing helps too.",
        "Drop a comment: what should I teach it next? Racing? Flying? Escaping the cops?",
        "Right now the bot learns from its own mistakes and from watching me play. Two teachers, one student, and I'm the loud one.",
        "Training an A I like this takes thousands and thousands of tiny decisions. Patience, chat. Patience.",
    ],
}


class Speaker:
    """Synthesises (edge-tts, with an offline Windows fallback) and plays one line at a time. Never raises."""

    def __init__(self, voice: str, rate: str, pitch: str, volume: str, dry_run: bool) -> None:
        self.voice, self.rate, self.pitch, self.volume, self.dry = voice, rate, pitch, volume, dry_run
        self.q: "queue.Queue[tuple[float, str]]" = queue.Queue(maxsize=3)
        self.busy = False
        self.last_end = 0.0
        self.story: deque[str] = deque(maxlen=5)  # the last things said: the vision model continues from them
        self.edge_ok = True
        self.allow_offline = False
        self.tmp = Path(tempfile.mkdtemp(prefix="commentary_"))
        threading.Thread(target=self._run, daemon=True, name="speaker").start()

    def say(self, text: str, max_age: float = 12.0) -> bool:
        try:
            self.q.put_nowait((time.monotonic() + max_age, text))
            return True
        except queue.Full:
            return False

    def idle_for(self) -> float:
        return 0.0 if (self.busy or not self.q.empty()) else time.monotonic() - self.last_end

    @staticmethod
    def _chunks(text: str, limit: int = 230) -> list[str]:
        """Sentences grouped into pieces of at most `limit` characters: short requests to the online voice never time out."""
        out: list[str] = []
        cur = ""
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            if cur and len(cur) + 1 + len(sent) > limit:
                out.append(cur)
                cur = sent
            else:
                cur = (cur + " " + sent).strip()
        if cur:
            out.append(cur)
        return out

    def _synth(self, text: str, path: Path) -> bool:
        """The natural online voice (edge-tts). Three tries; the robotic offline voice is NOT used unless --allow-offline is given."""
        if not self.edge_ok:
            return False
        for attempt in range(3):
            try:
                import edge_tts

                async def go() -> None:
                    comm = edge_tts.Communicate(text, self.voice, rate=self.rate, pitch=self.pitch, volume=self.volume)
                    await asyncio.wait_for(comm.save(str(path)), timeout=30)

                asyncio.run(go())
                if path.exists() and path.stat().st_size > 1000:
                    return True
            except ImportError:
                self.edge_ok = False
                print("[VOICE] edge-tts is not installed (pip install edge-tts).", flush=True)
                return False
            except Exception as exc:  # no internet, service busy ...
                print(f"[VOICE] online voice try {attempt + 1}/3 failed ({type(exc).__name__} {exc})", flush=True)
                time.sleep(1.5)
        return False

    def _run(self) -> None:
        n = 0
        while True:
            expires, text = self.q.get()
            if time.monotonic() > expires:
                continue  # it got stale while the previous line was being spoken: say nothing rather than something old
            self.busy = True
            try:
                print(f"[VOICE] {text}", flush=True)
                self.story.append(text)
                if not self.dry:
                    chunks = self._chunks(text)
                    paths = [self.tmp / f"c{(n + i) % 6}.mp3" for i in range(len(chunks))]
                    n += len(chunks)
                    ready: list[Optional[bool]] = [None] * len(chunks)

                    def synth_all() -> None:  # synthesise ahead while the previous piece is playing: no gaps between pieces
                        for i, ch in enumerate(chunks):
                            ready[i] = self._synth(ch, paths[i])

                    threading.Thread(target=synth_all, daemon=True, name="synth").start()
                    for i, ch in enumerate(chunks):
                        t0 = time.monotonic()
                        while ready[i] is None and time.monotonic() - t0 < 150:
                            time.sleep(0.05)
                        if ready[i]:
                            _play_mp3(paths[i])
                        elif self.allow_offline:
                            self._speak_sapi(ch)
                        else:
                            print("[VOICE] no natural voice available for this piece (internet?): skipped. Use --allow-offline for the robotic Windows voice.", flush=True)
                            break
            except Exception as exc:  # the commentator must never take anything down
                print(f"[VOICE] could not speak: {exc}", flush=True)
            finally:
                self.busy = False
                self.last_end = time.monotonic()

    @staticmethod
    def _speak_sapi(text: str) -> None:
        env = dict(os.environ, CMT_TEXT=text)
        ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$s.Rate = 1; $s.Speak($env:CMT_TEXT)")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], timeout=120, creationflags=0x08000000, env=env)


def _play_mp3(path: Path) -> None:
    """Play an mp3 to the default device with the Windows MCI player and wait until it has finished."""
    mci = ctypes.windll.winmm.mciSendStringW
    alias = "cmt"
    mci(f"close {alias}", None, 0, 0)
    if mci(f'open "{path}" type mpegvideo alias {alias}', None, 0, 0) != 0:
        raise RuntimeError("MCI could not open the audio")
    try:
        mci(f"play {alias}", None, 0, 0)
        buf = ctypes.create_unicode_buffer(64)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            mci(f"status {alias} mode", buf, 64, 0)
            if buf.value != "playing":
                break
            time.sleep(0.1)
    finally:
        mci(f"close {alias}", None, 0, 0)


# ---------------------------------------------------------------------------------------------- follow the log
class LogTail:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.fh = None
        self.header: list[str] = []
        self.buf = ""

    def _open(self) -> None:
        self.fh = open(self.path, "r", encoding="utf-8", errors="replace", newline="")
        first = self.fh.readline()
        self.header = next(csv.reader([first])) if first else []
        self.fh.seek(0, os.SEEK_END)  # only what happens from now on

    def rows(self) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        try:
            if self.fh is None:
                self._open()
            chunk = self.fh.read()
            if not chunk:
                if self.path.stat().st_size < self.fh.tell():  # the file was restarted
                    self.fh.close()
                    self.fh = None
                return out
            self.buf += chunk
            *lines, self.buf = self.buf.split("\n")
            for row in csv.reader(lines):
                if len(row) == len(self.header):
                    out.append(dict(zip(self.header, row)))
        except OSError:
            self.fh = None
        return out


def _f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key) or default)
    except ValueError:
        return default


def _b(row: dict[str, str], key: str) -> bool:
    return str(row.get(key, "")).strip().lower() in ("1", "true", "1.0")


TOPICS = [
    "describe what is visible and what the ai agent will probably try next",
    "tell a short story of what YOU would do in this exact situation in the game",
    "explain one idea of reinforcement learning in plain words (reward, penalty, exploration, replay memory, imitation of a human, a neural network) and connect it to this moment",
    "talk about how the ai agent learns from its mistakes and why crashing is actually useful for it",
    "ask the viewers a question about what they would teach the ai agent next",
    "invite viewers to like and subscribe so they can follow how the ai agent performs over the long training",
    "make a prediction: will the ai agent improve in the next hour, and what would count as progress",
    "joke about how hard it is for a neural network to do something a human child finds easy",
]


def _words(sentence: str) -> set[str]:
    return set(re.findall(r"[a-z']+", sentence.lower()))


def _similar(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


class Vision:
    """Looks at the latest game picture with a local Ollama vision model (qwen2.5vl) and writes ONE live-commentary sentence.
    One look every `every` seconds, in its own thread; slow answers make it back off, so it can never pile up work on the GPU."""

    PROMPT = ("You are a YouTube streamer narrating live, in the first person, to your viewers (relaxed, funny, podcast style). "
              "You are training a ai agent to play GTA five. The attached picture is a small, blurry, black-and-white view of the game.\n"
              "Answer in EXACTLY this format, two lines:\n"
              "SEE: <only what you can CLEARLY see in the picture, and then create a best sentence out of it.>\n"
              "SAY: <10 or 15 spoken sentences, 235 words max, that are based ONLY on the SEE line plus these game facts: {facts}>\n"
              "Rules: never mention anything that is not in your SEE line or the game facts (no police, buildings, checkpoints, crowds unless you listed them). "
              "If the picture is unclear, talk about the ai agent and the facts instead. Do not repeat these earlier lines, you can also say about the assumption of what the ai agent will try to do:\n{story}\n"
              "Say 'the ai agent'. No emojis, no hashtags, no quotation marks, sometimes you can create a story of what you would do in the game, and sometimes you can say people to like and subscribe to my youtube channel so that they can know how the ai agent performed over the long training., also you can add more details on the reinforcement learning and how these kind of models are trained so that people are engaged to the youtube channel.")

    def __init__(self, speaker: Speaker, director: "Director", frame: Path, model: str, url: str, every: float, cpu: bool, keep: str) -> None:
        self.sp, self.dir, self.frame, self.model, self.url = speaker, director, frame, model, url.rstrip("/")
        self.every, self.cpu, self.keep = every, cpu, keep
        self.ok = True
        self.said: deque[set[str]] = deque(maxlen=120)  # words of every sentence already spoken: a repeat is never spoken again
        self.topic = random.randrange(len(TOPICS))
        self.last_hash = ""
        self.last_hash_at = 0.0
        self.last_look = time.monotonic()
        threading.Thread(target=self._run, daemon=True, name="vision").start()

    def _facts(self) -> str:
        r = self.dir.prev or {}
        bits = [f"activity: {r.get('activity', 'unknown')}"]
        bits.append("the bot is driving a vehicle" if _b(r, "in_vehicle") else "the bot is on foot")
        if _b(r, "in_vehicle"):
            bits.append(f"speed {_f(r, 'speed') * 3.6:.0f} km/h")
        if int(_f(r, "wanted_level")) > 0:
            bits.append(f"police wanted level {int(_f(r, 'wanted_level'))}")
        if _b(r, "human"):
            bits.append("a human is controlling it right now")
        return ", ".join(bits)

    def _ask(self, use_image: bool = True) -> Optional[str]:
        img = base64.b64encode(self.frame.read_bytes()).decode() if use_image else ""
        body = {"model": self.model, "prompt": self.PROMPT.format(facts=self._facts(), story="\n".join("- " + t[:110] for t in list(self.sp.story)[-3:]) or "- (nothing yet)") + f"\nFor THIS look, focus on: {TOPICS[self.topic % len(TOPICS)]}. Use fresh wording and new sentences.", **({"images": [img]} if use_image else {}), "stream": False, "keep_alive": self.keep,
                "options": {"num_predict": 480, "temperature": 0.6, "repeat_penalty": 1.25, "num_ctx": 4096, **({"num_gpu": 0} if self.cpu else {})}}
        req = urllib.request.Request(self.url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            text = json.loads(resp.read().decode()).get("response", "")
        if "SAY:" in text:  # grounded two-step answer: only the spoken part is used, the SEE line was the model's own fact check
            see = text.split("SAY:")[0].replace("SEE:", "").strip()
            print(f"[VISION] sees: {see}", flush=True)
            text = text.split("SAY:", 1)[1]
        elif "SEE:" in text:
            return None
        for a, b in (("—", ", "), ("–", ", "), ("’", "'"), ("‘", "'"), ("“", ""), ("”", ""), ("…", "...")):
            text = text.replace(a, b)  # dashes and curly quotes would otherwise glue words together ("goodno")
        text = text.encode("ascii", "ignore").decode()  # no emojis (the voice would read them out)
        text = " ".join(text.replace('"', "").replace("*", "").replace("#", "").replace("km/h", "kilometres an hour").split())
        # never say a sentence (or a near copy of one) that was already said
        parts = re.split(r"(?<=[.!?])\s+", text)
        kept = []
        for sent in parts:
            w = _words(sent)
            if len(w) < 3:
                continue
            if any(_similar(w, old) >= 0.6 for old in self.said):
                continue
            self.said.append(w)
            kept.append(sent)
        if not kept or len(kept) < 0.4 * max(1, len(parts)):
            return None
        text = " ".join(kept)
        if len(text) < 12:
            return None
        if len(text) > 1600:  # cut at the end of a sentence
            cut = max(text.rfind(". ", 0, 1600), text.rfind("! ", 0, 1600), text.rfind("? ", 0, 1600))
            text = text[: cut + 1] if cut > 40 else text[:1600]
        return text

    def _run(self) -> None:
        """Keeps ONE line ready while the current one is still being spoken, so the voice never goes quiet in between."""
        while True:
            time.sleep(0.5)
            try:
                now = time.monotonic()
                if now - self.last_look < self.every or self.sp.q.qsize() >= 1:
                    continue  # the next speech is already waiting (or it is too early for another look)
                fresh = self.frame.exists() and time.time() - self.frame.stat().st_mtime < 30
                changed = False
                if fresh:
                    digest = hashlib.md5(self.frame.read_bytes()).hexdigest()
                    changed = digest != self.last_hash
                    self.last_hash = digest
                self.last_look = now
                self.topic += 1
                if not changed:  # frozen / missing picture: talk about something that does not need it (explanations, questions, jokes ...)
                    while TOPICS[self.topic % len(TOPICS)] in (TOPICS[0], TOPICS[1]):
                        self.topic += 1
                text = self._ask(use_image=fresh)
                if not text:  # everything was a repeat: fall back to a preset line instead of silence
                    key = "idle_drive" if (self.dir.prev and _b(self.dir.prev, "in_vehicle")) else "idle_foot"
                    text = self.dir._line(key)
                if self.sp.say(text, max_age=180.0):
                    self.dir.last_talk = time.monotonic()
                    self.dir.last_fact = time.monotonic()
            except Exception as exc:
                if self.ok:
                    print(f"[VISION] not available ({exc}); the preset lines continue. Is Ollama running and '{self.model}' pulled?", flush=True)
                self.ok = False
                time.sleep(10.0)
            else:
                self.ok = True


class Director:
    """Turns the stream of log rows into a few well-timed lines (cooldowns, no repeats, no dead air)."""

    def __init__(self, speaker: Speaker, agent_name: str, quiet: bool) -> None:
        self.sp = speaker
        self.agent_name = agent_name
        self.quiet = quiet
        self.cool: dict[str, float] = {}
        self.last_line: dict[str, str] = {}
        self.prev: Optional[dict[str, str]] = None
        self.crashes = 0
        self.kill_times: deque[float] = deque(maxlen=6)
        self.clean_since: Optional[float] = None
        self.window: deque[tuple[float, float, float, float]] = deque()  # (time, shots, hits, kills) for the summaries
        self.last_talk = time.monotonic()
        self.last_fact = time.monotonic()
        self.last_summary = time.monotonic()
        self.activity = ""
        self.counters_base: Optional[tuple[float, float]] = None
        self.sp.say(random.choice(LINES["start"]), max_age=60)

    # -- helpers
    def _line(self, key: str, **fmt: Any) -> str:
        pool = LINES[key]
        choices = [p for p in pool if p != self.last_line.get(key)] or pool
        line = random.choice(choices)
        self.last_line[key] = line
        return line.format(**fmt) if fmt else line

    def speak(self, key: str, cooldown: float, priority: bool = False, **fmt: Any) -> None:
        now = time.monotonic()
        if now < self.cool.get(key, 0.0):
            return
        if not priority and (self.sp.busy or not self.sp.q.empty()):
            return  # never pile up behind a line that is still being spoken
        if self.sp.say(self._line(key, **fmt), max_age=14.0 if priority else 8.0):
            self.cool[key] = now + cooldown
            self.last_talk = now

    # -- events
    def feed(self, row: dict[str, str]) -> None:
        now = time.monotonic()
        p = self.prev
        self.prev = row
        shots, hits, kills = _f(row, "shots_fired"), _f(row, "hit_events"), _f(row, "kills")
        self.window.append((now, shots, hits, kills))
        while self.window and now - self.window[0][0] > 180:
            self.window.popleft()
        if p is None:
            return
        human = _b(row, "human")
        if human != _b(p, "human"):
            self.speak("human_on" if human else "human_off", 20, priority=True)
        if _b(row, "is_dead") and not _b(p, "is_dead"):
            self.speak("death", 8, priority=True)
        if kills > _f(p, "kills") and not human:
            self.kill_times.append(now)
            if len([t for t in self.kill_times if now - t < 45]) >= 3:
                self.speak("multikill", 60, priority=True)
            else:
                self.speak("kill", 12, priority=True)
        if _b(row, "crashed") and not _b(p, "crashed") and _b(row, "in_vehicle") and not human:
            self.crashes += 1
            self.clean_since = None
            if self.crashes % 15 == 0:
                self.speak("crash_many", 30, n=self.crashes)
            else:
                self.speak("crash", 25)
        wl, pwl = int(_f(row, "wanted_level")), int(_f(p, "wanted_level"))
        if wl > pwl and wl > 0:
            self.speak("stars_up", 20, priority=True, n=wl)
        elif wl == 0 and pwl > 0:
            self.speak("stars_clear", 20, priority=True)
        if _b(row, "in_vehicle") != _b(p, "in_vehicle") and not human:
            self.speak("boarded" if _b(row, "in_vehicle") else "left_vehicle", 40)
        kmh = _f(row, "speed") * 3.6
        if kmh > 110 and _b(row, "on_road") and not human:
            self.speak("fast", 120)
        if _b(row, "in_vehicle") and not _b(row, "crashed") and _b(row, "on_road") and not human:
            self.clean_since = self.clean_since or now
            if now - self.clean_since > 40:
                self.speak("clean_drive", 180)
                self.clean_since = now
        else:
            self.clean_since = None
        act = row.get("activity", "")
        if act and act != self.activity:
            if self.activity:
                self.speak("activity", 60, name=act)
            self.activity = act

    def tick(self) -> None:
        """Called every second: fills silences so the stream never goes dead."""
        now = time.monotonic()
        if self.prev is None or self.sp.busy or not self.sp.q.empty():
            return
        if now - self.last_summary > 150 and len(self.window) > 10:
            self.last_summary = now
            span = max(1.0, self.window[-1][0] - self.window[0][0])
            shots = self.window[-1][1] - self.window[0][1]
            hits = self.window[-1][2] - self.window[0][2]
            kills = self.window[-1][3] - self.window[0][3]
            if shots >= 8 and shots >= hits >= 0:
                acc = 100.0 * hits / shots
                text = (f"Stats check, guys! In the last {span / 60:.0f} minutes my bot fired {shots:.0f} shots, landed about {hits:.0f}, "
                        f"that's {acc:.0f} percent accuracy, and got {max(kills, 0):.0f} kills. ")
                text += "Not bad at all." if acc >= 25 else "The aim is still loading, but it is improving."
                if self.sp.say(text, max_age=10):
                    self.last_talk = now
                return
        gap = 30.0 if not self.quiet else 60.0
        if now - self.last_talk < gap:
            return
        if now - self.last_fact > 240 and random.random() < 0.6:
            self.last_fact = now
            key = "facts"
        else:
            r = self.prev
            if _b(r, "human"):
                return
            if _b(r, "in_vehicle"):
                key = "idle_drive"
            elif _b(r, "is_shooting") or "shoot" in (r.get("activity") or "") or "fight" in (r.get("activity") or ""):
                key = "idle_fight"
            else:
                key = "idle_foot"
        if self.sp.say(self._line(key), max_age=8.0):
            self.last_talk = now


def _pick_run(arg: Optional[str]) -> Path:
    if arg:
        p = Path(arg)
        return (p if p.is_absolute() else ROOT / p) / "telemetry_log.csv"
    best, best_t = None, -1.0
    for r in RUNS:
        f = ROOT / r / "telemetry_log.csv"
        if f.exists() and f.stat().st_mtime > best_t:
            best, best_t = f, f.stat().st_mtime
    return best or (ROOT / RUNS[0] / "telemetry_log.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description="Podcast-style live commentary for the stream (follows the telemetry log)")
    ap.add_argument("--run", default=None, help="run folder to follow (default: the one written most recently)")
    ap.add_argument("--voice", default="en-US-AndrewNeural",
                    help="edge-tts voice, e.g. en-US-AndrewNeural (warm male), en-US-AriaNeural, en-US-GuyNeural, en-GB-RyanNeural, en-US-JennyNeural")
    ap.add_argument("--rate", default="+8%", help="speaking speed, e.g. +8%% (a little quicker = more energy)")
    ap.add_argument("--pitch", default="+0Hz")
    ap.add_argument("--volume", default="+0%")
    ap.add_argument("--quiet", action="store_true", help="talk less (a filler line every ~45 s instead of ~22 s)")
    ap.add_argument("--allow-offline", action="store_true", help="if the natural online voice is unreachable, use the robotic offline Windows voice instead of staying silent")
    ap.add_argument("--dry-run", action="store_true", help="print the lines instead of speaking them")
    ap.add_argument("--list-voices", action="store_true")
    ap.add_argument("--name", default="the agent")
    ap.add_argument("--vlm", default="qwen2.5vl:3b", help="Ollama vision model that looks at the game picture ('' = off, preset lines only)")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--vlm-every", type=float, default=5.0, help="the vision model looks at one frame every N seconds (10 or more) and continues the story")
    ap.add_argument("--vlm-cpu", action="store_true", help="run the vision model on the CPU (slow, but the GPU stays free for training)")
    ap.add_argument("--vlm-keep", default="10m", help="how long Ollama keeps the model in memory after a look (then it frees the VRAM)")
    args = ap.parse_args()

    if args.list_voices:
        import edge_tts

        voices = asyncio.run(edge_tts.list_voices())
        for v in voices:
            if v["Locale"].startswith("en-"):
                print(f"{v['ShortName']:<34} {v['Gender']}")
        return

    try:  # background process: never compete with the trainer / the game
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
    except Exception:
        pass

    path = _pick_run(args.run)
    print(f"[VOICE] following {path}", flush=True)
    speaker = Speaker(args.voice, args.rate, args.pitch, args.volume, args.dry_run)
    speaker.allow_offline = bool(args.allow_offline)
    director = Director(speaker, args.name, args.quiet)
    tail = LogTail(path)
    if args.vlm and not args.dry_run:
        Vision(speaker, director, path.with_name("latest_frame.jpg"), args.vlm, args.ollama, args.vlm_every, args.vlm_cpu, args.vlm_keep)
        print(f"[VISION] {args.vlm} looks at {path.with_name('latest_frame.jpg')} every {args.vlm_every:.0f}s (--vlm '' to switch off)", flush=True)
    last_tick = 0.0
    while True:
        try:
            if not path.exists():
                newer = _pick_run(args.run)
                if newer.exists():
                    path, tail = newer, LogTail(newer)
                    print(f"[VOICE] following {path}", flush=True)
            for row in tail.rows():
                director.feed(row)
            if time.monotonic() - last_tick >= 1.0:
                last_tick = time.monotonic()
                director.tick()
        except Exception as exc:
            print(f"[VOICE] hiccup: {exc}", flush=True)
        time.sleep(0.4)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)

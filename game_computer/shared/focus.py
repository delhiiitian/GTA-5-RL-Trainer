"""F10 focus: train ONE thing only. word -> (activity name that gets locked, the agents that keep learning). Same file on both PCs."""

FOCUS_ALIASES: dict[str, tuple[str, tuple]] = {
    "calm": ("drive calm", ("driving",)),
    "rogue": ("drive rogue", ("driving",)),
    "shoot": ("shoot practice", ("shoot",)),
    "fight": ("fight bare hands", ("fight",)),
    "explore": ("run and explore", ("on_foot",)),
    "vehicle": ("find a vehicle", ("on_foot",)),
    "rogue_agent": ("rogue agent", ("shoot", "driving")),
    "rogue agent": ("rogue agent", ("shoot", "driving")),
}
FOCUS_MENU = ("calm", "rogue", "shoot", "fight", "explore", "vehicle", "rogue_agent")  # Num1 .. Num7 ; Num0 = off
FOCUS_LABELS = {"calm": "calm driving (road, speed, no crashes)", "rogue": "rogue driving", "shoot": "shoot practice (stand and scan)",
                "fight": "fight with bare hands", "explore": "run and explore", "vehicle": "find a vehicle and get in",
                "rogue_agent": "rogue agent (fight cops with guns & earn stars -> trains shoot)"}


def resolve(word: str) -> tuple[str, tuple]:
    """'calm' -> ('drive calm', ('driving',)); an unknown word is taken as an activity name (no agent restriction)."""
    w = (word or "").strip()
    return FOCUS_ALIASES.get(w.lower(), (w, ()))

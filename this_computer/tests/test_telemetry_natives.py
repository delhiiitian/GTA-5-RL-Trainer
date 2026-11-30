"""RLTelemetry.cs must only call natives that exist in the ScriptHookV SDK header, with the right hash."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVES = ROOT / "scripthook" / "inc" / "natives.h"
CS = ROOT / "game_computer" / "RLTelemetry.cs"

pytestmark = pytest.mark.skipif(not NATIVES.exists() or not CS.exists(), reason="SDK header or script not present")


def _declared() -> dict[str, tuple[str, str]]:
    text = NATIVES.read_text(encoding="utf-8", errors="ignore")
    out = {}
    for m in re.finditer(r"static\s+\w+\*?\s+(\w+)\(([^)]*)\)\s*\{\s*(?:return\s+)?invoke<[^>]*>\((0x[0-9A-Fa-f]+)", text):
        out[m.group(1)] = (m.group(3).upper().replace("0X", "0x"), m.group(2))
    return out


def _call_args(src: str, name: str) -> list[list[str]]:
    """Argument lists (without the native itself) of every Function.Call(..., N_<name>, ...) in the script."""
    calls = []
    # direct Function.Call(N_X, ...) or through the NB / NF / NI / NU helpers: NI(N_X, ...)
    for m in re.finditer(r"(?:Function\.Call(?:<[\w\[\]]+>)?|\bN[BFIU])\(N_" + name + r"(?![A-Z_0-9])", src):
        i = m.end()
        depth, cur, args = 1, "", []
        while i < len(src) and depth > 0:
            ch = src[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    break
            if ch == "," and depth == 1:
                args.append(cur.strip())
                cur = ""
            else:
                cur += ch
            i += 1
        args.append(cur.strip())
        calls.append([a for a in args if a])
    assert calls, f"{name} is never called"
    return calls


def test_named_natives_exist_in_the_sdk_header() -> None:
    declared = _declared()
    src = CS.read_text(encoding="utf-8")
    used = sorted(set(re.findall(r"Hash\.([A-Za-z_0-9]+)", src)))
    missing = [n for n in used if n not in declared and ("_" + n) not in declared]
    assert not missing, f"natives used by name but not in natives.h: {missing}"


def test_numeric_native_constants_match_the_header() -> None:
    declared = _declared()
    by_hash = {h: n for n, (h, _a) in declared.items()}
    src = CS.read_text(encoding="utf-8")
    consts = re.findall(r"private const Hash N_(\w+) = \(Hash\)(0x[0-9A-Fa-f]+);", src)
    assert len(consts) >= 15
    for short, h in consts:
        h = h.upper().replace("0X", "0x")
        name = by_hash.get(h)
        assert name is not None, f"N_{short} = {h} is not a native in natives.h"
        assert name.lstrip("_") == short, f"N_{short} has hash {h} which natives.h calls {name}"


def test_native_argument_counts_match_how_the_script_calls_them() -> None:
    declared = _declared()
    src = CS.read_text(encoding="utf-8")
    # EVERY native the script calls through an N_* constant must be passed exactly the number of arguments
    # the SDK header declares for it.
    shorts = sorted(set(re.findall(r"private const Hash N_(\w+) =", src)))
    assert len(shorts) >= 40
    for short in shorts:
        name = short if short in declared else "_" + short
        n_args = len([a for a in declared[name][1].split(",") if a.strip()])
        for passed in _call_args(src, short):
            assert len(passed) == n_args, f"{short} called with {len(passed)} args, SDK wants {n_args}: {passed}"

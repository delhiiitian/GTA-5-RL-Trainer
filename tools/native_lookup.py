"""Find a GTA V native in the ScriptHookV SDK header and print a ready-to-paste telemetry_extra.txt line.

Usage:  python tools/native_lookup.py PED_MONEY
        python tools/native_lookup.py IS_PED_ --max 40
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HEADER = Path(__file__).resolve().parents[1] / "scripthook" / "inc" / "natives.h"
RET = {"BOOL": "bool", "int": "int", "float": "float", "Hash": "uint", "Vector3": "vec3", "char*": "string",
       "Entity": "int", "Ped": "int", "Vehicle": "int", "Player": "int", "Any": "int"}
ARG = {"Ped": "ped", "Player": "player", "Vehicle": "veh", "Entity": "ped"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", help="part of the native name, case-insensitive")
    ap.add_argument("--max", type=int, default=25)
    a = ap.parse_args()
    text = HEADER.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(r"static\s+(\w+\*?)\s+(\w+)\(([^)]*)\)\s*\{\s*(?:return\s+)?invoke<[^>]*>\((0x[0-9A-Fa-f]+)")
    shown = 0
    for m in pat.finditer(text):
        ret, name, args, h = m.groups()
        if a.query.lower() not in name.lower():
            continue
        arg_list = [x.strip() for x in args.split(",") if x.strip()]
        kinds = [ARG.get(x.split()[0], "?") for x in arg_list]
        usable = ret in RET and all(k != "?" for k in kinds)
        line = f"{name.lower().lstrip('_')}|{h}|{RET.get(ret, '?')}|{','.join(kinds)}"
        print(f"{name}({args}) -> {ret}   {h}")
        print(("    " if usable else "    # needs manual args: ") + line)
        shown += 1
        if shown >= a.max:
            break
    if not shown:
        print("no native matches")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Full telemetry log: ONE row per decision with every value of the telemetry array, the activity, who played, the reward and what paid.

This is the data the reward matrix is calibrated from (`python -m compute_brain.matrix_report`). The normal metrics CSV keeps only ~80 columns;
this one keeps all 104 values. A rolling file (the old one is kept as .old when it passes max_mb), about 1 KB per decision.
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any, Optional

from shared.telemetry_schema import FIELDS

META = ("t", "dt", "activity", "column", "agent", "human", "valid", "hold_sec", "interrupt", "reward", "top", "zone")
COLUMNS = META + FIELDS


class TelemetryLog:
    def __init__(self, path: Path | str, max_mb: float = 300.0, flush_every: int = 40) -> None:
        self.path = Path(path)
        self.max_bytes = int(max_mb * 1024 * 1024)
        self.flush_every = max(1, int(flush_every))
        self._fp: Optional[Any] = None
        self._w: Optional[Any] = None
        self._n = 0
        self._open()

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = (not self.path.exists()) or self.path.stat().st_size == 0
        if not new:
            try:
                with self.path.open("r", encoding="utf-8", newline="") as fp:
                    if tuple(next(csv.reader(fp), [])) != COLUMNS:
                        os.replace(self.path, self.path.with_name(self.path.stem + f".old_{time.strftime('%Y%m%d_%H%M%S')}.csv"))
                        new = True
            except Exception:
                new = True
        self._fp = self.path.open("a", encoding="utf-8", newline="")
        self._w = csv.writer(self._fp)
        if new:
            self._w.writerow(COLUMNS)

    def write(self, raw: dict[str, Any], **meta: Any) -> None:
        if self._w is None:
            return
        try:
            row = [meta.get(k, "") for k in META] + [("" if raw.get(f) is None else raw.get(f)) for f in FIELDS]
            self._w.writerow(row)
            self._n += 1
            if self._n % self.flush_every == 0:
                self._fp.flush()
                if self.path.stat().st_size > self.max_bytes:
                    self.close()
                    os.replace(self.path, self.path.with_name(self.path.stem + ".old.csv"))
                    self._open()
        except Exception:
            pass  # logging must never stop training

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            except Exception:
                pass
            self._fp = None
            self._w = None

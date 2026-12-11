"""Execution traces in JSON Lines format.

Levels:

* ``retire``   one record per retired instruction (and per trap), with the
  cycle the instruction was fetched, renamed, issued, completed and retired.
* ``pipeline`` adds squash/recovery events.
* ``full``     adds every bus transaction with the resulting MESI states.

Records are plain dicts; the trace is deterministic for a given program,
configuration and seed, and :meth:`Tracer.digest` hashes it for replay checks.
"""
from __future__ import annotations

import hashlib
import json

from . import isa

LEVELS = ("none", "retire", "pipeline", "full")


class Tracer:
    def __init__(self, level: str = "retire", path: str | None = None, keep: bool = True):
        if level not in LEVELS:
            raise ValueError(f"trace level must be one of {LEVELS}")
        idx = LEVELS.index(level)
        self.retire = idx >= 1
        self.pipeline = idx >= 2
        self.bus = idx >= 3
        self.keep = keep
        self.records: list[dict] = []
        self._hash = hashlib.sha256()
        self._fh = open(path, "w") if path else None

    def emit(self, rec: dict) -> None:
        line = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        self._hash.update(line.encode())
        self._hash.update(b"\n")
        if self.keep:
            self.records.append(rec)
        if self._fh:
            self._fh.write(line + "\n")

    def retire_event(self, info, uop) -> None:
        rec = {"c": info.cycle, "core": info.core, "ev": "trap" if info.trap else "retire",
               "seq": uop.seq, "pc": info.pc, "asm": isa.disassemble(uop.inst, info.pc),
               "f": uop.fetch_c, "r": uop.rename_c, "i": uop.issue_c, "x": uop.complete_c}
        if info.dest:
            rec["rd"] = info.dest
            rec["val"] = info.value
        if info.mem_addr is not None:
            rec["addr"] = info.mem_addr
            if info.store_value is not None:
                rec["st"] = info.store_value
            else:
                rec["ld"] = info.load_value
        if info.trap:
            rec["trap"] = info.trap.as_dict()
        self.emit(rec)

    def digest(self) -> str:
        return self._hash.hexdigest()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

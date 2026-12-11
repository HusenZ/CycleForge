"""Program images and the simulated address map.

Address map (shared, by specification, by the simulator and the reference
interpreter)::

    0x0000_0000 .. 0x0000_0FFF   unmapped "null page": every access faults
    0x0000_1000 .. DATA_BASE-1   text segment: executable, readable, NOT writable
    DATA_BASE   .. mem_size-1    data, heap and per-hart stacks: readable/writable

Hart ``h`` starts at the entry point with ``a0 = h`` and
``sp = mem_size - h * STACK_SIZE``.  Every other register starts at zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

NULL_LIMIT = 0x1000
TEXT_BASE = 0x1000
DATA_BASE = 0x10000
DEFAULT_MEM_SIZE = 0x100000  # 1 MiB
STACK_SIZE = 0x4000          # 16 KiB per hart


def stack_top(hart: int, mem_size: int) -> int:
    return mem_size - hart * STACK_SIZE


@dataclass
class Program:
    """A loaded program: text and data images plus symbols."""

    text: bytes
    data: bytes = b""
    entry: int = TEXT_BASE
    symbols: dict[str, int] = field(default_factory=dict)
    source: str = "<memory>"
    text_base: int = TEXT_BASE
    data_base: int = DATA_BASE

    @property
    def text_end(self) -> int:
        return self.text_base + len(self.text)

    def fetch_word(self, pc: int) -> int | None:
        """Instruction word at ``pc``, or None when ``pc`` is not fetchable."""
        if pc & 3 or pc < self.text_base or pc + 4 > self.text_end:
            return None
        off = pc - self.text_base
        return int.from_bytes(self.text[off:off + 4], "little")

    def initial_memory(self, mem_size: int, num_harts: int = 1) -> bytearray:
        if self.text_end > self.data_base:
            raise ValueError("text segment overlaps the data segment")
        data_end = self.data_base + len(self.data)
        if data_end > mem_size - num_harts * STACK_SIZE:
            raise ValueError(
                f"data segment (ends 0x{data_end:x}) overlaps the stacks of {num_harts} harts "
                f"(memory size 0x{mem_size:x})")
        mem = bytearray(mem_size)
        mem[self.text_base:self.text_end] = self.text
        mem[self.data_base:data_end] = self.data
        return mem

    def symbol(self, name: str) -> int:
        try:
            return self.symbols[name]
        except KeyError:
            raise KeyError(f"symbol {name!r} not defined in {self.source}") from None


def load_program(path: str | Path) -> Program:
    """Load a ``.s`` assembly file or a flat ``.bin`` text image."""
    path = Path(path)
    if path.suffix in (".s", ".S", ".asm"):
        from .assembler import assemble
        return assemble(path.read_text(), source=str(path))
    if path.suffix == ".bin":
        text = path.read_bytes()
        if len(text) % 4:
            raise ValueError(f"{path}: binary size {len(text)} is not a multiple of 4")
        return Program(text=text, source=str(path))
    raise ValueError(f"{path}: unsupported program format (use .s or .bin)")

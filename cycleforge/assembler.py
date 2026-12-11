"""A small two-pass RV64I assembler.

Written for this project because no RISC-V toolchain is assumed to be
installed.  It supports the RV64I subset in :mod:`cycleforge.isa`, the
common pseudo-instructions and a handful of directives:

Directives: ``.text .data .rodata .bss .section .globl .global .align .p2align
.balign .byte .half .short .word .dword .quad .zero .space .string .asciz
.equ .set``.

Pseudo-instructions: ``nop li la mv not neg negw sext.w seqz snez sltz sgtz
beqz bnez blez bgez bltz bgtz bgt ble bgtu bleu j jr ret call tail``.

Expressions: integers (decimal, hex, binary, char literals), symbols,
``+ - * << >> & | ~``, parentheses, ``%hi(x)`` and ``%lo(x)``.
"""
from __future__ import annotations

import re

from . import isa
from .isa import MASK64, REGISTER_NAMES, sext
from .program import DATA_BASE, TEXT_BASE, Program


class AsmError(Exception):
    def __init__(self, msg: str, line: int | None = None, source: str = "<asm>"):
        loc = f"{source}:{line}: " if line is not None else ""
        super().__init__(loc + msg)


# ---------------------------------------------------------------- expressions

_TOKEN = re.compile(r"\s*(?:(0x[0-9a-fA-F_]+|0b[01_]+|\d+)|('(?:\\.|[^'])')|(%hi|%lo)|"
                    r"([A-Za-z_.$][\w.$]*)|(<<|>>|[-+*()&|~^]))")


class _Unresolved(Exception):
    pass


def _char_value(lit: str) -> int:
    body = lit[1:-1]
    escapes = {"\\n": 10, "\\t": 9, "\\0": 0, "\\\\": 92, "\\'": 39, '\\"': 34, "\\r": 13}
    if body in escapes:
        return escapes[body]
    if len(body) != 1:
        raise ValueError(f"bad character literal {lit}")
    return ord(body)


def evaluate(expr: str, symbols: dict[str, int]) -> int:
    """Evaluate an assembler expression; raises _Unresolved for unknown symbols."""
    tokens = []
    pos = 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot parse expression {expr!r}")
        pos = m.end()
        tokens.append(m.groups())
    idx = 0

    def peek():
        return tokens[idx] if idx < len(tokens) else None

    def take():
        nonlocal idx
        t = tokens[idx]
        idx += 1
        return t

    def op_of(t):
        return t[4] if t else None

    def primary():
        t = peek()
        if t is None:
            raise ValueError(f"unexpected end of expression {expr!r}")
        take()
        num, ch, reloc, name, op = t
        if num:
            return int(num.replace("_", ""), 0)
        if ch:
            return _char_value(ch)
        if reloc:
            if op_of(peek()) != "(":
                raise ValueError(f"{reloc} needs parentheses")
            take()
            v = binor()
            if op_of(peek()) != ")":
                raise ValueError("missing ')'")
            take()
            v &= MASK64
            if reloc == "%lo":
                return sext(v, 12)
            return ((v + 0x800) >> 12) & 0xFFFFF
        if name:
            if name not in symbols:
                raise _Unresolved(name)
            return symbols[name]
        if op == "(":
            v = binor()
            if op_of(peek()) != ")":
                raise ValueError("missing ')'")
            take()
            return v
        if op == "-":
            return -primary()
        if op == "+":
            return primary()
        if op == "~":
            return ~primary()
        raise ValueError(f"unexpected token in {expr!r}")

    def mul():
        v = primary()
        while op_of(peek()) == "*":
            take()
            v *= primary()
        return v

    def add():
        v = mul()
        while op_of(peek()) in ("+", "-"):
            o = take()[4]
            r = mul()
            v = v + r if o == "+" else v - r
        return v

    def shift():
        v = add()
        while op_of(peek()) in ("<<", ">>"):
            o = take()[4]
            r = add()
            v = v << r if o == "<<" else v >> r
        return v

    def binand():
        v = shift()
        while op_of(peek()) == "&":
            take()
            v &= shift()
        return v

    def binxor():
        v = binand()
        while op_of(peek()) == "^":
            take()
            v ^= binand()
        return v

    def binor():
        v = binxor()
        while op_of(peek()) == "|":
            take()
            v |= binxor()
        return v

    value = binor()
    if idx != len(tokens):
        raise ValueError(f"trailing tokens in expression {expr!r}")
    return value


# ---------------------------------------------------------------- li expansion

def li_sequence(rd: int, value: int) -> list[tuple]:
    """Instruction tuples (name, rd, rs1, rs2, imm) loading a 64-bit constant."""
    value = isa.to_signed64(value & MASK64)
    if -2048 <= value < 2048:
        return [("addi", rd, 0, 0, value)]
    if -(1 << 31) <= value < (1 << 31):
        lo = sext(value, 12)
        hi = ((value - lo) >> 12) & 0xFFFFF
        seq = [("lui", rd, 0, 0, hi)]
        if lo:
            seq.append(("addiw", rd, rd, 0, lo))
        return seq
    lo = sext(value, 12)
    rest = isa.to_signed64((value - lo) & MASK64)
    shift = (rest & -rest).bit_length() - 1
    upper = rest >> shift
    seq = li_sequence(rd, upper)
    seq.append(("slli", rd, rd, 0, shift))
    if lo:
        seq.append(("addi", rd, rd, 0, lo))
    return seq


# ---------------------------------------------------------------- assembler

_BRANCH_ZERO = {"beqz": ("beq", False), "bnez": ("bne", False), "bltz": ("blt", False),
                "bgez": ("bge", False), "blez": ("bge", True), "bgtz": ("blt", True)}
_BRANCH_SWAP = {"bgt": "blt", "ble": "bge", "bgtu": "bltu", "bleu": "bgeu"}


class _Section:
    def __init__(self, base: int):
        self.base = base
        self.data = bytearray()

    @property
    def pc(self) -> int:
        return self.base + len(self.data)


def _split_operands(s: str) -> list[str]:
    out, depth, cur, quote = [], 0, [], False
    for ch in s:
        if ch == '"':
            quote = not quote
        if not quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _strip_comment(line: str) -> str:
    out, quote = [], None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < len(line):
                out.append(line[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
        else:
            if ch in "\"'":
                quote = ch
            elif ch == "#" or line.startswith("//", i):
                break
            out.append(ch)
        i += 1
    return "".join(out).strip()


def _parse_string(lit: str) -> bytes:
    lit = lit.strip()
    if len(lit) < 2 or lit[0] != '"' or lit[-1] != '"':
        raise ValueError(f"expected string literal, got {lit}")
    return bytes(lit[1:-1], "utf-8").decode("unicode_escape").encode("latin-1")


class Assembler:
    def __init__(self, source_name: str = "<asm>", text_base: int = TEXT_BASE, data_base: int = DATA_BASE):
        self.source_name = source_name
        self.text_base = text_base
        self.data_base = data_base

    # Parse every line once into (lineno, labels, mnemonic, operands).
    def _parse(self, src: str):
        stmts = []
        for lineno, raw in enumerate(src.splitlines(), 1):
            line = _strip_comment(raw)
            labels = []
            while True:
                m = re.match(r"^([A-Za-z_.$][\w.$]*)\s*:(.*)$", line)
                if not m:
                    break
                labels.append(m.group(1))
                line = m.group(2).strip()
            if not line:
                stmts.append((lineno, labels, None, []))
                continue
            parts = line.split(None, 1)
            mnem = parts[0].lower()
            ops = _split_operands(parts[1]) if len(parts) > 1 else []
            stmts.append((lineno, labels, mnem, ops))
        return stmts

    def assemble(self, src: str) -> Program:
        stmts = self._parse(src)
        # The sizing run assigns addresses to labels; the emitting run encodes
        # instructions using the complete symbol table.
        symbols = self._pass(stmts, {}, final=False)
        self._pass(stmts, symbols, final=True)
        text, data = self._sections["text"].data, self._sections["data"].data
        entry = symbols.get("_start", self.text_base)
        return Program(text=bytes(text), data=bytes(data), entry=entry, symbols=dict(symbols),
                       source=self.source_name, text_base=self.text_base, data_base=self.data_base)

    def _err(self, msg: str, lineno: int):
        return AsmError(msg, lineno, self.source_name)

    def _pass(self, stmts, known: dict[str, int], final: bool) -> dict[str, int]:
        self._sections = {"text": _Section(self.text_base), "data": _Section(self.data_base)}
        sec = self._sections["text"]
        symbols: dict[str, int] = {}
        self._final = final

        def lookup() -> dict[str, int]:
            # Emitting run: the full symbol table.  Sizing run: only the labels
            # defined above the current line.
            if final:
                merged = dict(known)
                merged.update(symbols)
                return merged
            return symbols

        for lineno, labels, mnem, ops in stmts:
            for lab in labels:
                if lab in symbols:
                    raise self._err(f"duplicate label {lab!r}", lineno)
                symbols[lab] = sec.pc
            if mnem is None:
                continue
            try:
                if mnem.startswith("."):
                    sec = self._directive(mnem, ops, sec, symbols, lookup, lineno)
                else:
                    if sec is not self._sections["text"]:
                        raise self._err("instructions must be in the .text section", lineno)
                    for word in self._instruction(mnem, ops, sec.pc, lookup()):
                        sec.data += word.to_bytes(4, "little")
            except AsmError:
                raise
            except _Unresolved as e:
                if final:
                    raise self._err(f"undefined symbol {e.args[0]!r}", lineno) from None
                raise self._err(f"symbol {e.args[0]!r} must be defined before this use", lineno) from None
            except (ValueError, isa.EncodingError, KeyError) as e:
                raise self._err(str(e), lineno) from None
        if self._sections["text"].pc > self.data_base:
            raise AsmError("text segment too large: overlaps the data segment", None, self.source_name)
        return symbols

    def _value(self, expr: str, syms: dict[str, int]) -> int:
        """Evaluate; during the sizing run, forward references evaluate to 0."""
        try:
            return evaluate(expr, syms)
        except _Unresolved:
            if self._final:
                raise
            return 0

    def _directive(self, d, ops, sec, symbols, lookup, lineno):
        secs = self._sections
        if d == ".text":
            return secs["text"]
        if d in (".data", ".rodata", ".bss"):
            return secs["data"]
        if d == ".section":
            name = ops[0] if ops else ""
            return secs["text"] if name.startswith(".text") else secs["data"]
        if d in (".globl", ".global", ".type", ".size", ".file", ".option", ".attribute"):
            return sec
        if d in (".align", ".p2align", ".balign"):
            n = evaluate(ops[0], lookup())
            align = n if d == ".balign" else (1 << n)
            if align <= 0 or align & (align - 1):
                raise self._err(f"alignment {align} is not a power of two", lineno)
            is_text = sec is secs["text"]
            while sec.pc % align:
                if is_text and sec.pc % 4 == 0:
                    sec.data += (0x00000013).to_bytes(4, "little")  # nop
                else:
                    sec.data.append(0)
            return sec
        sizes = {".byte": 1, ".half": 2, ".short": 2, ".word": 4, ".dword": 8, ".quad": 8}
        if d in sizes:
            n = sizes[d]
            for op in ops:
                v = self._value(op, lookup())
                if not -(1 << (8 * n - 1)) <= v < (1 << (8 * n)):
                    raise self._err(f"value {v} does not fit in {d}", lineno)
                sec.data += (v & ((1 << (8 * n)) - 1)).to_bytes(n, "little")
            return sec
        if d in (".zero", ".space", ".skip"):
            n = evaluate(ops[0], lookup())
            fill = evaluate(ops[1], lookup()) & 0xFF if len(ops) > 1 else 0
            sec.data += bytes([fill]) * n
            return sec
        if d in (".string", ".asciz", ".ascii"):
            for op in ops:
                sec.data += _parse_string(op)
                if d != ".ascii":
                    sec.data.append(0)
            return sec
        if d in (".equ", ".set"):
            if len(ops) != 2:
                raise self._err(f"{d} expects name, value", lineno)
            symbols[ops[0]] = evaluate(ops[1], lookup())
            return sec
        raise self._err(f"unknown directive {d}", lineno)

    # ---------------------------------------------------------------- instructions

    @staticmethod
    def _reg(tok: str) -> int:
        r = REGISTER_NAMES.get(tok.strip().lower())
        if r is None:
            raise ValueError(f"unknown register {tok!r}")
        return r

    def _mem_operand(self, tok: str, syms) -> tuple[int, int]:
        m = re.match(r"^(.*)\(\s*([\w]+)\s*\)$", tok.strip())
        if not m:
            raise ValueError(f"expected offset(register), got {tok!r}")
        off = m.group(1).strip()
        return (self._value(off, syms) if off else 0), self._reg(m.group(2))

    def _nops(self, mnem, ops, n):
        if len(ops) != n:
            raise ValueError(f"{mnem} expects {n} operand(s), got {len(ops)}")

    def _instruction(self, m, ops, pc, syms) -> list[int]:
        # The sizing run only needs instruction counts, so it skips encoding (and its
        # range checks, which forward references would trip).
        E = isa.encode if self._final else (lambda *a, **k: 0)
        R = self._reg
        V = lambda e: self._value(e, syms)  # noqa: E731
        spec = isa.SPECS.get(m)
        if spec is not None:
            fmt = spec.fmt
            if fmt == "R":
                self._nops(m, ops, 3)
                return [E(m, R(ops[0]), R(ops[1]), R(ops[2]))]
            if spec.kind == isa.LOAD:
                self._nops(m, ops, 2)
                off, base = self._mem_operand(ops[1], syms)
                return [E(m, R(ops[0]), base, 0, off)]
            if spec.kind == isa.STORE:
                self._nops(m, ops, 2)
                off, base = self._mem_operand(ops[1], syms)
                return [E(m, 0, base, R(ops[0]), off)]
            if m == "jalr":
                if len(ops) == 1:
                    return [E("jalr", 1, R(ops[0]), 0, 0)]
                if len(ops) == 2:
                    off, base = self._mem_operand(ops[1], syms)
                    return [E("jalr", R(ops[0]), base, 0, off)]
                self._nops(m, ops, 3)
                return [E("jalr", R(ops[0]), R(ops[1]), 0, V(ops[2]))]
            if m == "jal":
                if len(ops) == 1:
                    return [E("jal", 1, 0, 0, V(ops[0]) - pc)]
                self._nops(m, ops, 2)
                return [E("jal", R(ops[0]), 0, 0, V(ops[1]) - pc)]
            if fmt in ("I", "SHIFT64", "SHIFT32"):
                self._nops(m, ops, 3)
                return [E(m, R(ops[0]), R(ops[1]), 0, V(ops[2]))]
            if fmt == "B":
                self._nops(m, ops, 3)
                return [E(m, 0, R(ops[0]), R(ops[1]), V(ops[2]) - pc)]
            if fmt == "U":
                self._nops(m, ops, 2)
                v = V(ops[1])
                if self._final and not 0 <= v <= 0xFFFFF:
                    raise ValueError(f"{m} immediate {v} out of range [0, 0xfffff]")
                return [E(m, R(ops[0]), 0, 0, v)]
            if m in ("fence", "ecall", "ebreak"):
                return [E(m)]
        # pseudo-instructions
        if m == "nop":
            return [E("addi", 0, 0, 0, 0)]
        if m == "li":
            self._nops(m, ops, 2)
            try:
                value = evaluate(ops[1], syms)
            except _Unresolved as e:
                raise ValueError(f"li needs a constant defined before use ({e.args[0]!r}); use la for addresses")
            return [E(*t) for t in li_sequence(R(ops[0]), value)]
        if m == "la":
            self._nops(m, ops, 2)
            rd = R(ops[0])
            delta = (V(ops[1]) - pc) & MASK64
            hi = ((delta + 0x800) >> 12) & 0xFFFFF
            lo = sext(delta, 12)
            if self._final:
                d = isa.to_signed64(delta)
                if not -(1 << 31) <= d - lo < (1 << 31):
                    raise ValueError("la target out of PC-relative range")
            return [E("auipc", rd, 0, 0, hi), E("addi", rd, rd, 0, lo)]
        if m == "mv":
            self._nops(m, ops, 2)
            return [E("addi", R(ops[0]), R(ops[1]), 0, 0)]
        if m == "not":
            self._nops(m, ops, 2)
            return [E("xori", R(ops[0]), R(ops[1]), 0, -1)]
        if m == "neg":
            self._nops(m, ops, 2)
            return [E("sub", R(ops[0]), 0, R(ops[1]))]
        if m == "negw":
            self._nops(m, ops, 2)
            return [E("subw", R(ops[0]), 0, R(ops[1]))]
        if m == "sext.w":
            self._nops(m, ops, 2)
            return [E("addiw", R(ops[0]), R(ops[1]), 0, 0)]
        if m == "seqz":
            self._nops(m, ops, 2)
            return [E("sltiu", R(ops[0]), R(ops[1]), 0, 1)]
        if m == "snez":
            self._nops(m, ops, 2)
            return [E("sltu", R(ops[0]), 0, R(ops[1]))]
        if m == "sltz":
            self._nops(m, ops, 2)
            return [E("slt", R(ops[0]), R(ops[1]), 0)]
        if m == "sgtz":
            self._nops(m, ops, 2)
            return [E("slt", R(ops[0]), 0, R(ops[1]))]
        if m in _BRANCH_ZERO:
            self._nops(m, ops, 2)
            real, swap = _BRANCH_ZERO[m]
            rs = R(ops[0])
            a, b = (0, rs) if swap else (rs, 0)
            return [E(real, 0, a, b, V(ops[1]) - pc)]
        if m in _BRANCH_SWAP:
            self._nops(m, ops, 3)
            return [E(_BRANCH_SWAP[m], 0, R(ops[1]), R(ops[0]), V(ops[2]) - pc)]
        if m == "j":
            self._nops(m, ops, 1)
            return [E("jal", 0, 0, 0, V(ops[0]) - pc)]
        if m == "jr":
            self._nops(m, ops, 1)
            return [E("jalr", 0, R(ops[0]), 0, 0)]
        if m == "ret":
            return [E("jalr", 0, 1, 0, 0)]
        if m == "call":
            self._nops(m, ops, 1)
            return [E("jal", 1, 0, 0, V(ops[0]) - pc)]
        if m == "tail":
            self._nops(m, ops, 1)
            return [E("jal", 0, 0, 0, V(ops[0]) - pc)]
        raise ValueError(f"unknown instruction {m!r}")


def assemble(src: str, source: str = "<asm>") -> Program:
    """Assemble RISC-V source text into a :class:`Program`."""
    return Assembler(source).assemble(src)

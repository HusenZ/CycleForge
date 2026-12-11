"""Register renaming: RAT, retirement RAT, free list and physical register file.

* ``rat``         speculative map arch -> phys, updated at rename.
* ``retire_rat``  architectural (committed) map, updated at retirement.
* ``free_list``   FIFO of free physical registers.
* ``value``/``ready``: the physical register file and its ready bits.

Physical register 0 is hard-wired to architectural x0 (value 0, always
ready) and is never allocated.  At reset, arch register ``i`` maps to
physical register ``i``.

Recovery mechanisms:

* **Checkpoint restore** (branch mispredictions): a copy of the RAT is taken
  right after a branch/JALR is renamed and is restored if it mispredicts.
* **ROB walk** (memory-order squashes, exceptions, and as the free-list
  recovery for every squash): squashed instructions are undone youngest
  first, restoring ``rat[dest] = old_preg`` and freeing their new pregs.
"""
from __future__ import annotations


class RenameError(AssertionError):
    pass


class RenameUnit:
    def __init__(self, num_pregs: int):
        self.num_pregs = num_pregs
        self.rat = list(range(32))
        self.retire_rat = list(range(32))
        self.free_list = list(range(32, num_pregs))
        self.free_head = 0  # free_list[free_head:] are free (amortised FIFO)
        self.value = [0] * num_pregs
        self.ready = [True] * num_pregs

    # ---------------------------------------------------------------- free list
    def free_count(self) -> int:
        return len(self.free_list) - self.free_head

    def allocate(self) -> int:
        if self.free_head >= len(self.free_list):
            raise RenameError("free list empty")
        p = self.free_list[self.free_head]
        self.free_head += 1
        if self.free_head > 256 and self.free_head * 2 > len(self.free_list):
            del self.free_list[:self.free_head]
            self.free_head = 0
        self.ready[p] = False
        return p

    def release(self, preg: int) -> None:
        if preg == 0:
            return
        self.free_list.append(preg)

    def free_set(self) -> list[int]:
        return self.free_list[self.free_head:]

    # ---------------------------------------------------------------- rename
    def rename(self, srcs: tuple[int, ...], dest: int) -> tuple[list[int], int, int]:
        """Map sources, then allocate a new preg for ``dest`` (0 = none).

        Returns (source pregs, new dest preg, previous dest preg).
        """
        rat = self.rat
        psrcs = [rat[r] for r in srcs]
        if dest == 0:
            return psrcs, 0, 0
        old = rat[dest]
        new = self.allocate()
        rat[dest] = new
        return psrcs, new, old

    def checkpoint(self) -> list[int]:
        return list(self.rat)

    def restore_checkpoint(self, cp: list[int]) -> None:
        self.rat = list(cp)

    def undo(self, dest: int, new: int, old: int) -> None:
        """Undo one rename (ROB walk, youngest first)."""
        if dest:
            self.rat[dest] = old
            self.release(new)

    def commit(self, dest: int, new: int, old: int) -> None:
        if dest:
            if self.retire_rat[dest] != old:
                raise RenameError(
                    f"retire map mismatch for x{dest}: expected p{old}, have p{self.retire_rat[dest]}")
            self.retire_rat[dest] = new
            self.release(old)

    # ---------------------------------------------------------------- views
    def arch_value(self, r: int) -> int:
        return 0 if r == 0 else self.value[self.retire_rat[r]]

    def arch_regs(self) -> list[int]:
        return [self.arch_value(r) for r in range(32)]

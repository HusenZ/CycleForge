"""CycleForge: a cycle-level, out-of-order, multicore RV64I simulator."""
from .assembler import assemble
from .config import CacheConfig, CoreConfig, MemoryConfig, SimConfig
from .program import Program, load_program
from .reference import ReferenceMachine, run_reference
from .simulator import CosimMismatch, DeadlockError, SimResult, Simulator, simulate

__version__ = "1.0.0"

__all__ = [
    "assemble", "load_program", "Program", "SimConfig", "CoreConfig", "CacheConfig", "MemoryConfig",
    "Simulator", "SimResult", "simulate", "ReferenceMachine", "run_reference", "CosimMismatch",
    "DeadlockError",
]

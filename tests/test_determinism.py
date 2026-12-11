"""Identical inputs and seeds must give identical simulations."""
import json
import os
import subprocess
import sys

from cycleforge import SimConfig, Simulator
from cycleforge.trace import Tracer
from helpers import ROOT, example


def _run(name, cores, seed):
    tracer = Tracer("full")
    cfg = SimConfig(num_cores=cores, seed=seed, max_start_delay=200).with_memory(latency_jitter=10)
    sim = Simulator(example(name), cfg, tracer)
    res = sim.run()
    return tracer.digest(), res.stats, sim.memory_image()


def test_same_seed_same_everything():
    a = _run("mc_bakery", 4, 7)
    b = _run("mc_bakery", 4, 7)
    assert a[0] == b[0]
    assert a[1] == b[1]
    assert a[2] == b[2]


def test_different_seeds_change_timing_but_not_results():
    a = _run("mc_token_ring", 4, 1)
    b = _run("mc_token_ring", 4, 2)
    assert a[0] != b[0]                    # different interleaving / timing
    assert a[2] == b[2]                    # same data-race-free result


def test_replay_across_processes_with_different_hash_seeds(tmp_path):
    digests = []
    for hashseed in ("1", "12345"):
        out = tmp_path / f"stats_{hashseed}.json"
        env = dict(os.environ, PYTHONHASHSEED=hashseed)
        cmd = [sys.executable, "-m", "cycleforge", "run", str(ROOT / "examples" / "mc_bakery.s"),
               "--cores", "4", "--seed", "3", "--start-delay", "100", "--jitter", "5",
               "--trace", str(tmp_path / f"t_{hashseed}.jsonl"), "--trace-level", "full",
               "--json-stats", str(out)]
        subprocess.run(cmd, check=True, cwd=ROOT, env=env, capture_output=True)
        data = json.loads(out.read_text())
        digests.append((data["trace_sha256"], json.dumps(data["stats"], sort_keys=True)))
    assert digests[0] == digests[1]
    assert (tmp_path / "t_1.jsonl").read_bytes() == (tmp_path / "t_12345.jsonl").read_bytes()

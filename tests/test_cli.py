"""Command-line interface."""
import json

from cycleforge.cli import main
from helpers import EXAMPLES


def test_run_with_everything(tmp_path, capsys):
    trace = tmp_path / "t.jsonl"
    stats = tmp_path / "s.json"
    rc = main(["run", str(EXAMPLES / "mc_spsc_queue.s"), "--cores", "2", "--max-cycles", "100000",
               "--regs", "--mem", "result", "--mem", "0x10000:16", "--stats", "--cosim",
               "--trace", str(trace), "--trace-level", "pipeline", "--json-stats", str(stats)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "all cores halted" in out and "core 1 architectural registers" in out
    assert "memory result" in out and "co-simulation:" in out and "BusRd=" in out
    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    assert any(r["ev"] == "retire" for r in recs)
    data = json.loads(stats.read_text())
    assert data["stats"]["retired"] > 0 and data["config"]["num_cores"] == 2


def test_run_cycle_limit_exit_code(capsys):
    rc = main(["run", str(EXAMPLES / "sieve.s"), "--max-cycles", "100"])
    assert rc == 2 and "cycle limit" in capsys.readouterr().out


def test_run_reports_trap(capsys):
    rc = main(["run", str(EXAMPLES / "exception_load_fault.s"), "--stats"])
    assert rc == 0 and "load access fault" in capsys.readouterr().out


def test_ref_asm_and_litmus(tmp_path, capsys):
    assert main(["ref", str(EXAMPLES / "fibonacci.s"), "--regs"]) == 0
    assert "exit code" in capsys.readouterr().out
    out_bin = tmp_path / "f.bin"
    assert main(["asm", str(EXAMPLES / "fib_recursive.s"), "-o", str(out_bin), "--listing"]) == 0
    listing = capsys.readouterr().out
    assert "fib:" in listing and "jalr" in listing
    assert main(["run", str(out_bin)]) == 0          # flat binaries run too
    assert "exit code 610" in capsys.readouterr().out
    assert main(["litmus", "SB", "--seeds", "10"]) == 0
    assert "SB" in capsys.readouterr().out


def test_litmus_with_fault_fails(capsys):
    assert main(["litmus", "SB", "--seeds", "20", "--fault", "no_snoop_squash"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_bad_input(capsys, tmp_path):
    p = tmp_path / "bad.s"
    p.write_text("_start: frobnicate a0\n")
    assert main(["run", str(p)]) == 1
    assert "unknown instruction" in capsys.readouterr().err

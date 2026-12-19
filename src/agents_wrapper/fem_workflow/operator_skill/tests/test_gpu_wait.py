"""The GPU guard's wait, seen and ended from outside: no GPU, no API, no graph run.

A user's run spent 14 of 16.5 minutes waiting for an idle GPU while another program used 10-33 %
of it; nothing said it was waiting, and the attempt stopped during that wait was counted.  So
``select_gpu`` writes ``operator/waiting_for_gpu.json`` while it waits, takes an
``operator/allow_busy_gpu`` written then as the user's "run anyway", and a SIGTERM/SIGINT during
the wait refunds the attempt.  The GPU table and ``time.sleep`` are mocked throughout.

Run with the agents environment:
    python -m pytest src/agents_wrapper/fem_workflow/operator_skill/tests/test_gpu_wait.py
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import drive  # noqa: E402
import inspect_session  # noqa: E402
import sessionlib as lib  # noqa: E402

REAL_QUERY_APPS, REAL_WARM_GPUS = lib.query_apps, drive.warm_gpus


def _verdicts(idle: bool):
    return [lib.GPUVerdict(0, "A6000", 49140, 4474, 0, 4474, 22.0, [35086], [], idle,
                           "idle" if idle else "utilization 22% >= 10%")]


@pytest.fixture
def guard(monkeypatch, tmp_path):
    """A session folder, one busy GPU until ``state["idle"]``, and sleep calling ``state["on_sleep"]``."""
    session = tmp_path / "sid"
    (session / "operator").mkdir(parents=True)
    state = {"idle": False, "sleeps": 0, "on_sleep": None}
    monkeypatch.setattr(lib, "nvidia_smi_available", lambda: True)
    monkeypatch.setattr(lib, "recent_idle", lambda *a, **k: False)
    monkeypatch.setattr(lib, "gpu_table", lambda *a, **k: _verdicts(state["idle"]))
    monkeypatch.setattr(lib, "worker_files", lambda root: [])
    monkeypatch.setattr(lib, "query_apps", lambda: [])
    monkeypatch.setattr(lib, "query_gpus", lambda: [])
    monkeypatch.setattr(lib, "note_verdicts", lambda *a, **k: None)
    monkeypatch.setattr(drive, "warm_gpus", lambda *a, **k: set())
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def sleep(seconds):
        state["sleeps"] += 1
        if state["sleeps"] > 5:
            pytest.fail("the wait did not end")
        if state["on_sleep"]:
            state["on_sleep"]()
    monkeypatch.setattr(drive.time, "sleep", sleep)
    monkeypatch.setattr(drive, "_STOPPED_WAITING", [])
    state["session"] = session
    state["root"] = tmp_path
    return state


def _args(**extra):
    base = dict(session_id="sid", gpu="auto", allow_busy_gpu=False, gpu_wait=600.0,
                max_foreign_mib=1024.0, max_util=10.0)
    base.update(extra)
    return argparse.Namespace(**base)


def test_the_wait_is_written_while_it_lasts_and_removed_when_it_ends(guard):
    waiting = guard["session"] / "operator" / "waiting_for_gpu.json"
    seen = []

    def on_sleep():
        seen.append(lib.read_json(waiting))
        guard["idle"] = guard["sleeps"] >= 2       # busy for two polls, then idle
    guard["on_sleep"] = on_sleep
    chosen = drive.select_gpu(_args(), guard["root"], True, ["solver"], "env")
    assert chosen["index"] == 0 and chosen["override"] is None
    assert len(seen) == 2 and all(seen)
    first = seen[0]
    assert first["max_util"] == 10.0 and first["max_foreign_mib"] == 1024
    assert first["since"] <= first["updated"] <= seen[1]["updated"]
    assert first["gpus"][0]["reason"].startswith("utilization") and first["gpus"][0]["idle"] is False
    assert not waiting.exists()


def test_the_wait_file_is_removed_when_the_wait_times_out(guard):
    waiting = guard["session"] / "operator" / "waiting_for_gpu.json"
    with pytest.raises(drive.NoIdleGPU):
        drive.select_gpu(_args(gpu_wait=0.0), guard["root"], True, ["solver"], "env")
    assert not waiting.exists()
    # one that timed out after waiting a while: written, then removed
    args = _args(gpu_wait=600.0)

    def on_sleep():
        assert waiting.exists()
        args.gpu_wait = 0.0
    guard["on_sleep"] = on_sleep
    with pytest.raises(drive.NoIdleGPU):
        drive.select_gpu(args, guard["root"], True, ["solver"], "env")
    assert not waiting.exists()


def test_the_run_anyway_marker_ends_the_wait_on_the_least_loaded_busy_gpu(guard):
    operator = guard["session"] / "operator"
    marker = operator / "allow_busy_gpu"
    guard["on_sleep"] = lambda: marker.write_text("", encoding="utf-8")
    chosen = drive.select_gpu(_args(), guard["root"], True, ["solver"], "env")
    assert guard["sleeps"] == 1
    assert chosen["index"] == 0 and "run anyway" in chosen["override"]
    assert not marker.exists() and not (operator / "waiting_for_gpu.json").exists()
    logged = [json.loads(line) for line in (operator / "driver_log.jsonl").read_text().splitlines()]
    assert logged[-1]["command"] == "allow_busy_gpu" and logged[-1]["gpus"][0]["index"] == 0


def test_a_marker_older_than_the_wait_is_not_permission(guard):
    marker = guard["session"] / "operator" / "allow_busy_gpu"
    marker.write_text("", encoding="utf-8")
    os.utime(marker, (1.0, 1.0))                   # left behind by a wait killed long ago

    def on_sleep():
        assert not marker.exists()                 # removed, and the wait goes on
        guard["idle"] = True
    guard["on_sleep"] = on_sleep
    chosen = drive.select_gpu(_args(), guard["root"], True, ["solver"], "env")
    assert guard["sleeps"] == 1 and chosen["override"] is None


def test_sigterm_during_the_wait_raises_stopped_and_restores_the_handlers(guard):
    before = signal.getsignal(signal.SIGTERM)
    guard["on_sleep"] = lambda: os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(drive.StoppedWhileWaiting, match="stopped while waiting for a GPU; nothing was run"):
        drive.select_gpu(_args(), guard["root"], True, ["solver"], "env")
    assert signal.getsignal(signal.SIGTERM) is before
    assert drive._STOPPED_WAITING == [signal.SIGTERM]
    assert not (guard["session"] / "operator" / "waiting_for_gpu.json").exists()


def _answer_stopped(guard, monkeypatch, where):
    """Send a generation answer through the real cmd_answer (charge, _run_step, refund) with a
    SIGTERM arriving ``where``: in the paint join, in nvidia-smi or in the wait's sleep."""
    import contextlib
    session = guard["session"]
    (session / "checkpoints.sqlite").write_text("")
    counts_path = session / "operator" / "run_counts.json"
    lib.write_json(counts_path, {"generation": 0})
    card = {"kind": "geometry_input", "description": ""}
    printed, sent = [], []
    monkeypatch.setattr(drive, "_load", lambda args: (guard["root"], session, "env"))
    monkeypatch.setattr(drive, "open_graph", lambda s: contextlib.nullcontext(None))
    monkeypatch.setattr(drive, "pending", lambda g, sid: {"card": card, "workflow": {},
                                                         "checkpoint_id": "c", "next": []})
    monkeypatch.setattr(drive, "prepare_answer", lambda c, w, a, merge, force: drive.Prepared(
        answer=a, gpu=True, workers=["triposg"]))
    monkeypatch.setattr(drive, "emit", lambda value, session=None: printed.append(value))
    monkeypatch.setattr(drive, "event_from", lambda *a: sent.append(a) or pytest.fail("the step ran"))
    stop = lambda *a, **k: os.kill(os.getpid(), signal.SIGTERM)     # noqa: E731
    monkeypatch.setattr(drive, "paint_ahead_conflicts", lambda *a: where == "paint")
    monkeypatch.setattr(drive, "join_paint_ahead", lambda s: stop() if where == "paint" else 0.0)
    if where == "nvidia-smi":
        table = lib.gpu_table
        monkeypatch.setattr(lib, "gpu_table", lambda *a, **k: (stop(), table(*a, **k))[1])
    if where == "sleep":
        guard["on_sleep"] = stop
    drive.cmd_answer(argparse.Namespace(
        output_root=str(guard["root"]), session_id="sid", json=json.dumps({"description": "a chair"}),
        file=None, no_merge=False, no_lint=False, dry_run=False, force=False, gpu="auto",
        allow_busy_gpu=False, gpu_wait=600.0, max_foreign_mib=1024.0, max_util=10.0))
    return printed[-1], lib.read_json(counts_path)


@pytest.mark.parametrize("where", ["paint", "nvidia-smi", "sleep"])
def test_an_answer_stopped_before_its_step_ran_is_not_an_attempt(guard, monkeypatch, where):
    result, counts = _answer_stopped(guard, monkeypatch, where)
    assert result["ok"] is False and "nothing was run" in result["error"]
    assert "not counted" in result["hint"]
    assert counts == {"generation": 0}
    assert drive._STOPPED_WAITING == [signal.SIGTERM]
    assert not (guard["session"] / "operator" / "current_step.json").exists()
    assert not (guard["session"] / "operator" / "waiting_for_gpu.json").exists()


def test_a_stop_inside_nvidia_smi_is_not_swallowed(guard, monkeypatch):
    """sessionlib.query_apps catches RuntimeError around nvidia-smi and warm_gpus catches
    Exception: a stop that lands there still ends the selection, and nothing is chosen."""
    monkeypatch.setattr(lib, "query_apps", REAL_QUERY_APPS)
    monkeypatch.setattr(drive, "warm_gpus", REAL_WARM_GPUS)
    monkeypatch.setattr(lib, "worker_files", lambda root: [(111, "solver", Path("/x/solver.pid"))])
    guard["idle"] = True

    def smi(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        return []
    monkeypatch.setattr(lib, "_smi", smi)
    with pytest.raises(drive.StoppedWhileWaiting):
        drive.select_gpu(_args(), guard["root"], True, ["solver"], "env")
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_a_stop_swallowed_on_the_way_is_still_seen(guard, monkeypatch):
    def table(*a, **k):
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except BaseException:        # something on the way that eats everything
            pass
        return _verdicts(True)
    monkeypatch.setattr(lib, "gpu_table", table)
    with pytest.raises(drive.StoppedWhileWaiting):
        drive.select_gpu(_args(), guard["root"], True, ["solver"], "env")


def test_a_process_that_was_stopped_runs_nothing_more(guard, monkeypatch):
    """The solver fallback may try a second backend after the first was stopped: it is refused at
    once, before nvidia-smi."""
    guard["idle"] = True
    drive._STOPPED_WAITING.append(signal.SIGTERM)
    monkeypatch.setattr(lib, "gpu_table", lambda *a, **k: pytest.fail("sampled after a stop"))
    with pytest.raises(drive.StoppedWhileWaiting):
        drive.select_gpu(_args(), guard["root"], True, ["solver"], "env")


def test_the_solver_fallback_keeps_the_command_s_gpu_limits(monkeypatch, tmp_path):
    seen = []

    def fake(args):
        seen.append(args)
        print(json.dumps({"ok": True, "backend": args.backend, "newton": {}}))
    monkeypatch.setattr(drive, "cmd_solve_backend", fake)
    args = argparse.Namespace(output_root=str(tmp_path), session_id="abc", gpu="auto", allow_busy_gpu=False,
                              gpu_wait=0.0, max_foreign_mib=2048.0, max_util=40.0)
    drive.solve_fallback(args, tmp_path, "Linear solver failed: ran out of iterations")
    assert seen[0].backend == "jaxamg"
    assert (seen[0].gpu_wait, seen[0].max_foreign_mib, seen[0].max_util) == (0.0, 2048.0, 40.0)


def test_a_stop_while_a_step_runs_stops_the_session_s_solve(monkeypatch, tmp_path):
    """The solve may run in the resident solver worker, outside this process's group: it is
    reached through runtime_files.stop_solve (the UI's Stop FEA), for the session whose lock this
    process holds, and the signal is then delivered again under the previous handler."""
    stopped, raised = [], []
    monkeypatch.setattr(lib.runtime_files, "stop_solve", lambda root, *a, **k: stopped.append(root))
    monkeypatch.setattr(lib.runtime_files, "_descendants", lambda pid: [])
    monkeypatch.setattr(drive.signal, "raise_signal", lambda signum: raised.append(signum))
    monkeypatch.setattr(drive, "_HELD_LOCKS", {str(tmp_path / "sid")})
    monkeypatch.setattr(drive, "_STOPPED_WAITING", [])
    monkeypatch.setattr(drive, "_STOP_PREVIOUS", {signal.SIGTERM: signal.getsignal(signal.SIGTERM),
                                                   signal.SIGINT: signal.getsignal(signal.SIGINT)})
    before = dict(drive._STOP_PREVIOUS)
    drive._forward_stop(signal.SIGTERM, None)
    assert stopped == [tmp_path / "sid"] and raised == [signal.SIGTERM]
    assert {s: signal.getsignal(s) for s in before} == before


FORWARD_CHILD = r"""
import os, signal, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
import drive
ours = subprocess.Popen(["sleep", "60"])
theirs = subprocess.Popen(["sleep", "60"], start_new_session=True)     # a resident worker's way
open(sys.argv[2], "w").write(f"{ours.pid} {theirs.pid}")
drive._STOP_PREVIOUS[signal.SIGTERM] = signal.SIG_DFL
signal.signal(signal.SIGTERM, drive._forward_stop)
time.sleep(60)
"""


def test_a_stop_while_a_step_runs_ends_the_child_it_waits_on_not_the_workers(tmp_path):
    import subprocess
    import time
    pids_file = tmp_path / "pids"
    child = subprocess.Popen([sys.executable, "-c", FORWARD_CHILD, str(SCRIPTS), str(pids_file)],
                             cwd=str(SCRIPTS.parents[4]))
    try:
        deadline = time.time() + 60
        while not (pids_file.exists() and pids_file.read_text().strip()) and time.time() < deadline:
            time.sleep(0.1)
        ours, theirs = (int(p) for p in pids_file.read_text().split())
        time.sleep(0.5)                      # the handler is installed after the pids are written
        child.send_signal(signal.SIGTERM)
        assert child.wait(timeout=30) == -signal.SIGTERM      # it still ends of the signal

        def gone(pid):
            try:
                os.kill(pid, 0)
            except OSError:
                return True
            return lib.runtime_files.process_state(pid) in (None, "Z", "X")
        deadline = time.time() + 10
        while not gone(ours) and time.time() < deadline:
            time.sleep(0.1)
        assert gone(ours)                    # the child in its group was ended
        assert not gone(theirs)              # the one in a session of its own was left alone
    finally:
        child.kill()
        for line in (pids_file.read_text().split() if pids_file.exists() else []):
            try:
                os.kill(int(line), signal.SIGKILL)
            except OSError:
                pass


def test_solve_backend_stopped_while_waiting_refunds_its_solve(guard, monkeypatch, capsys):
    session = guard["session"]
    (session / "case").mkdir()
    lib.write_json(session / "case" / "case.json", {"output": str(session / "solve")})
    counts_path = session / "operator" / "run_counts.json"
    lib.write_json(counts_path, {"solve": 1})
    monkeypatch.setattr(drive, "_load", lambda args: (guard["root"], session, "env"))
    monkeypatch.setattr(inspect_session, "compute_interpreter", lambda env: "python")
    monkeypatch.setattr(drive, "release_for_solve", lambda *a: pytest.fail("nothing may be stopped"))
    guard["on_sleep"] = lambda: os.kill(os.getpid(), signal.SIGTERM)
    args = _args(backend="native", max_iters=None, two_depths=False)
    drive.cmd_solve_backend(args)
    out = capsys.readouterr().out
    assert "stopped while waiting for a GPU" in out and '"ok": false' in out
    assert lib.read_json(counts_path) == {"solve": 1}


STEP_CHILD = r"""
import contextlib, json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import drive
import inspect_session
root, mode = Path(sys.argv[2]), sys.argv[3]
session = root / "sid"
card = {"kind": "geometry_input", "description": ""}


class Graph:
    def invoke(self, *a, **k):
        # the step's one-shot tool, in the driver's process group, as the monitor runs one
        child = subprocess.Popen(["sleep", "60"])
        (root / "tool.pid").write_text(str(child.pid))
        code = child.wait()
        if code:
            raise RuntimeError(f"the tool exited with {code}")
        return {}


import src.agents_wrapper.fem_workflow.graph as graph_module
graph_module.resume_command = lambda graph, thread, answer: answer
drive._load = lambda args: (root, session, "env")
drive.open_graph = lambda s: contextlib.nullcontext(Graph())
drive.pending = lambda g, sid: {"card": card, "workflow": {}, "checkpoint_id": "head", "next": []}
drive.prepare_answer = lambda c, w, a, merge, force: drive.Prepared(answer=a, gpu=True, workers=[])
drive.select_gpu = lambda *a, **k: {"index": None}
drive.join_paint_ahead = lambda s: 0.0
drive.paint_ahead_conflicts = lambda *a: False
drive.fork = lambda graph, sid, head: (root / "forked").write_text(head)
drive.event_from = lambda graph, sid, result, session: {"card": card}
drive.summarize = lambda sid, event, **extra: {"ok": True, "session_id": sid, "card": event.get("card"), **extra}
drive.preload = lambda *a, **k: (root / "preloaded").write_text("")
drive.emit = lambda value, session=None: print(json.dumps(value, default=str), flush=True)
drive.release_for_solve = lambda *a: None
drive.load_env_keys = lambda: []
inspect_session.compute_interpreter = lambda env: str(root / "fake_python")
if mode == "answer":
    drive.main(["--output-root", str(root), "answer", "sid", "--json", json.dumps({"description": "a chair"})])
else:
    drive.main(["--output-root", str(root), "solve-backend", "sid", "--backend", "native"])
"""


@pytest.mark.parametrize("mode", ["answer", "solve-backend"])
def test_a_step_stopped_while_it_runs_cleans_up_and_is_not_counted(tmp_path, mode):
    """A real driver process, its step's tool (a sleep) in its group: SIGTERM ends the tool, the
    step cleans up as after a failure (current_step.json gone, a driver_log line marked stopped, the
    card restored), the attempt is refunded and the driver exits 143 (live check, 2026-12-18)."""
    import subprocess
    import time
    session = tmp_path / "sid"
    (session / "operator").mkdir(parents=True)
    (session / "case").mkdir()
    lib.write_json(session / "case" / "case.json", {"output": str(session / "solve")})
    counts = {"generation": 0} if mode == "answer" else {"solve": 1}
    lib.write_json(session / "operator" / "run_counts.json", counts)
    fake = tmp_path / "fake_python"
    fake.write_text(f'#!/bin/sh\necho $$ > "{tmp_path}/tool.pid"\nexec sleep 60\n')
    fake.chmod(0o755)
    child = subprocess.Popen([sys.executable, "-c", STEP_CHILD, str(SCRIPTS), str(tmp_path), mode],
                             cwd=str(SCRIPTS.parents[4]), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True)
    pid_file = tmp_path / "tool.pid"
    try:
        deadline = time.time() + 90
        while not (pid_file.exists() and pid_file.read_text().strip()) and time.time() < deadline:
            time.sleep(0.1)
        tool = int(pid_file.read_text())
        assert (session / "operator" / "current_step.json").exists() or mode == "answer"
        child.send_signal(signal.SIGTERM)
        out, err = child.communicate(timeout=60)
    finally:
        child.kill()
    assert child.returncode == 128 + signal.SIGTERM, err[-2000:]
    assert lib.runtime_files.process_state(tool) in (None, "Z", "X")
    operator = session / "operator"
    assert not (operator / "current_step.json").exists()
    logged = json.loads((operator / "driver_log.jsonl").read_text().splitlines()[-1])
    assert logged["stopped"] is True and logged["ok"] is False
    result = json.loads(out.strip().splitlines()[-1] if mode == "answer" else out[out.index("{"):])
    assert result["ok"] is False and result["stopped"] is True
    assert result["error"] == "stopped by the user while running"
    assert lib.read_json(operator / "run_counts.json") == counts           # refunded
    if mode == "answer":
        assert logged["error"] == "stopped by the user while running"
        assert "exited with -15" in logged["cause"]
        assert (tmp_path / "forked").read_text() == "head"                   # the card restored
        assert not (tmp_path / "preloaded").exists()                         # no workers warmed


def test_a_second_stop_during_a_running_step_ends_the_process(monkeypatch):
    raised = []
    monkeypatch.setattr(lib.runtime_files, "_descendants", lambda pid: [])
    monkeypatch.setattr(drive.signal, "raise_signal", lambda signum: raised.append(signum))
    monkeypatch.setattr(drive, "_HELD_LOCKS", set())
    monkeypatch.setattr(drive, "_STOPPED_WAITING", [])
    monkeypatch.setattr(drive, "_STOP_PREVIOUS", {signal.SIGTERM: signal.getsignal(signal.SIGTERM),
                                                   signal.SIGINT: signal.getsignal(signal.SIGINT)})
    before = dict(drive._STOP_PREVIOUS)
    try:
        with drive._running_step():
            drive._forward_stop(signal.SIGTERM, None)
            assert raised == [] and signal.getsignal(signal.SIGTERM) is drive._forward_stop
            drive._forward_stop(signal.SIGTERM, None)
            assert raised == [signal.SIGTERM]
    finally:
        for signum, handler in before.items():
            signal.signal(signum, handler)
    assert drive._STOPPED_WAITING == [signal.SIGTERM, signal.SIGTERM]


def test_main_exits_non_zero_after_a_stopped_wait(monkeypatch):
    def command(args):
        drive._STOPPED_WAITING.append(signal.SIGTERM)
    monkeypatch.setattr(drive, "_STOPPED_WAITING", [])
    monkeypatch.setattr(drive, "load_env_keys", lambda: [])
    monkeypatch.setattr(drive, "parser", lambda: argparse.Namespace(
        parse_args=lambda argv: argparse.Namespace(func=command)))
    with pytest.raises(SystemExit) as stopped:
        drive.main([])
    assert stopped.value.code == 128 + signal.SIGTERM


def test_a_command_without_a_session_neither_writes_nor_reads_files(guard):
    guard["on_sleep"] = lambda: guard.update(idle=True)
    chosen = drive.select_gpu(_args(session_id=None), guard["root"], True, ["solver"], "env")
    assert chosen["index"] == 0
    assert not list((guard["session"] / "operator").iterdir())

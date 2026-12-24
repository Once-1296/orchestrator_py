"""Spawn, monitor, restart, and stop the pipeline's child processes.

Each child's stderr is tailed on its own thread. JSON log lines (Go's slog and
pyencoder's ``log``) are parsed, and those with ``"metrics": true`` become the
process's latest metrics. Status is written to ``<run>/status.json`` so the
Streamlit app, which reruns its script on every interaction, never has to own
a process.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from .config import PipelineConfig, Process

HEALTHY_AFTER_S = 60  # a child up this long gets its restart backoff reset
STOP_TIMEOUT_S = 10
DISK_EVERY_S = 10  # walking the data dir isn't free; do it at most this often


@dataclass
class Child:
    spec: Process
    log_path: Path
    restart: bool = True  # False for one-shot children (e.g. fetcher -once)
    proc: subprocess.Popen | None = None
    state: str = "pending"  # pending | running | backoff | exited | failed | stopped
    restarts: int = 0
    started_at: float = 0.0
    exit_code: int | None = None
    next_start: float = 0.0
    backoff_s: float = 1.0
    metrics: dict = field(default_factory=dict)
    tail: deque = field(default_factory=lambda: deque(maxlen=50))
    lock: threading.Lock = field(default_factory=threading.Lock)
    _cpu_prev: tuple[float, float] | None = None  # (wall time, cpu seconds) at last snapshot

    def resources(self) -> dict:
        """RSS and CPU% from /proc (Linux). Empty if the process isn't running."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            self._cpu_prev = None
            return {}
        try:
            with open(f"/proc/{proc.pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            cpu_s = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")  # utime + stime
            with open(f"/proc/{proc.pid}/status") as f:
                rss_kb = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))
        except (OSError, StopIteration, IndexError, ValueError):
            return {}
        now = time.time()
        out = {"rss_mb": round(rss_kb / 1024, 1), "cpu_s": round(cpu_s, 2)}
        if self._cpu_prev is not None and now > self._cpu_prev[0]:
            out["cpu_pct"] = round(100 * (cpu_s - self._cpu_prev[1]) / (now - self._cpu_prev[0]), 1)
        self._cpu_prev = (now, cpu_s)
        return out

    def snapshot(self) -> dict:
        res = self.resources()
        with self.lock:
            return {
                **res,
                "state": self.state,
                "pid": self.proc.pid if self.proc and self.proc.poll() is None else None,
                "restarts": self.restarts,
                "exit_code": self.exit_code,
                "started_at": self.started_at or None,
                "uptime_s": round(time.time() - self.started_at, 1) if self.state == "running" else None,
                "cmd": [str(self.spec.binary), *self.spec.args],
                "metrics": dict(self.metrics),
                "tail": list(self.tail)[-20:],
            }


class Supervisor:
    def __init__(self, cfg: PipelineConfig, children: list[Child]):
        self.cfg = cfg
        self.children = children
        self._stopping = threading.Event()
        self._disk: dict = {}
        self._disk_at = 0.0

    # -- lifecycle ----------------------------------------------------------

    def run(self) -> int:
        """Block until every child exits for good, or until SIGINT/SIGTERM."""
        signal.signal(signal.SIGINT, lambda *_: self._stopping.set())
        signal.signal(signal.SIGTERM, lambda *_: self._stopping.set())
        for c in self.children:
            self._start(c)
        last_status = 0.0
        try:
            while not self._stopping.is_set():
                now = time.time()
                for c in self.children:
                    self._check(c, now)
                if now - last_status >= self.cfg.status_interval_s:
                    self.write_status()
                    last_status = now
                if all(c.state in ("exited", "failed") for c in self.children):
                    break  # nothing left alive or due to restart
                self._stopping.wait(0.25)
        finally:
            self.stop()
        return max((c.exit_code or 0 for c in self.children), default=0)

    def stop(self) -> None:
        # Stop the UI, then the producer (fetcher), then the consumer (encoder).
        # Chunks that weren't encoded stay in staging for the next run.
        for c in reversed(self._stop_order()):
            self._terminate(c)
        self.write_status()

    def _stop_order(self) -> list[Child]:
        order = {"encoder": 0, "fetcher": 1, "ui": 2}
        return sorted(self.children, key=lambda c: order.get(c.spec.name, 99))

    # -- per child ------------------------------------------------------------

    def _start(self, c: Child) -> None:
        if not c.spec.binary.exists():
            with c.lock:
                c.state = "failed"
                c.tail.append(f"[supervisor] binary not found: {c.spec.binary}")
            return
        c.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            [str(c.spec.binary), *c.spec.args],
            cwd=self.cfg.paths.root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # Ctrl-C reaches us only; we decide the shutdown order
            text=True,
            bufsize=1,
        )
        with c.lock:
            c.proc, c.state, c.started_at, c.exit_code = proc, "running", time.time(), None
        threading.Thread(target=self._pump, args=(c, proc), daemon=True, name=f"pump-{c.spec.name}").start()

    def _pump(self, c: Child, proc: subprocess.Popen) -> None:
        with open(c.log_path, "a", buffering=1) as log:
            for line in proc.stdout:  # type: ignore[union-attr]
                log.write(line)
                line = line.rstrip("\n")
                with c.lock:
                    c.tail.append(line)
                    if line.startswith("{"):
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if rec.get("metrics"):
                            c.metrics = {k: v for k, v in rec.items() if k not in ("metrics", "level")}

    def _check(self, c: Child, now: float) -> None:
        with c.lock:
            state, proc = c.state, c.proc
        if state == "backoff" and now >= c.next_start:
            with c.lock:
                c.restarts += 1
            self._start(c)
            return
        if state != "running" or proc is None:
            return
        code = proc.poll()
        if code is None:
            if now - c.started_at > HEALTHY_AFTER_S:
                c.backoff_s = 1.0
            return
        with c.lock:
            c.exit_code = code
            if code == 0 and not c.restart:
                c.state = "exited"
            elif c.restart:
                c.state = "backoff"
                c.next_start = now + c.backoff_s
                c.tail.append(f"[supervisor] exited {code}; restarting in {c.backoff_s:.0f}s")
                c.backoff_s = min(c.backoff_s * 2, self.cfg.restart_backoff_max_s)
            else:
                c.state = "failed"

    def _terminate(self, c: Child) -> None:
        proc = c.proc
        if proc is None or proc.poll() is not None:
            if c.state in ("running", "backoff", "pending"):
                c.state = "stopped"
            return
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        with c.lock:
            c.exit_code, c.state = proc.returncode, "stopped"

    # -- status -----------------------------------------------------------------

    def write_status(self) -> None:
        if time.time() - self._disk_at >= DISK_EVERY_S:
            self._disk, self._disk_at = disk_report(self.cfg), time.time()
        status = {
            "updated_at": time.time(),
            "supervisor_pid": os.getpid(),
            "processes": {c.spec.name: c.snapshot() for c in self.children},
            "staging_backlog": staging_backlog(self.cfg.paths.staging),
            "disk": self._disk,
        }
        out = self.cfg.paths.status_file
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, indent=2, default=str))
        tmp.replace(out)


def staging_backlog(staging: Path) -> dict[str, dict]:
    """Chunks waiting for the encoder. A growing backlog means the encoder can't keep up."""
    out: dict[str, dict] = {}
    if not staging.exists():
        return out
    for d in sorted(p for p in staging.iterdir() if p.is_dir() and not p.name.startswith(".")):
        files = list(d.glob("*.jsonl"))
        out[d.name] = {"chunks": len(files), "bytes": sum(f.stat().st_size for f in files if f.exists())}
    return out


def dir_usage(root: Path) -> int:
    """Allocated bytes under root, by st_blocks, matching the Go guard and `du`."""
    total = 0
    stack = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        else:
                            total += e.stat(follow_symlinks=False).st_blocks * 512
                    except FileNotFoundError:
                        pass
        except FileNotFoundError:
            pass
    return total


def disk_report(cfg: PipelineConfig) -> dict:
    data = cfg.data_dir
    data.mkdir(parents=True, exist_ok=True)
    du = shutil.disk_usage(data)
    gib = 1 << 30
    by_area = {
        name: round(dir_usage(p) / gib, 3)
        for name, p in (("staging", cfg.paths.staging), ("segments", cfg.paths.segments),
                        ("bench", data / "bench"))
    }
    return {
        "free_gb": round(du.free / gib, 2),
        "total_gb": round(du.total / gib, 2),
        "data_gb": round(dir_usage(data) / gib, 3),
        "budget_gb": cfg.max_data_gb,
        "min_free_gb": cfg.min_free_gb,
        "by_area_gb": by_area,
    }


def read_status(cfg: PipelineConfig) -> dict | None:
    try:
        return json.loads(cfg.paths.status_file.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None

"""GPUScheduler: run many training jobs as subprocesses that share one GPU, launching more while it has room.

Written by Claude at Cory's request (Nov 7, 2026) for BasicAltArch. One small model leaves an L4 mostly idle, so
running several at once raises throughput. The scheduler decides *when* to start the next job:

  every `poll_s` seconds it reads   nvidia-smi: GPU utilization (%), memory used / total (GB);   psutil: free host RAM
  and starts the first READY job (all its `after` jobs done; queue order = list order; a job that does not fit in
  memory lets a later, smaller one go first) only if ALL of these hold:
    1. fewer than `max_workers` jobs are running, and no running job is marked `exclusive`;
    2. the GPU has room for it:   total - max(used, sum of running jobs' estimates) >= estimate + `mem_headroom_gb`;
       a job's estimate starts at its `mem_gb` and is replaced by what that kind of job really peaked at
       (the worker's status file; x1.15 + 0.5 GB for the CUDA context);
    3. the GPU is not already busy:   mean utilization over the last `util_window_s` < `util_target`,
       unless fewer than `min_workers` are running (a lone small job never reaches 90%);
    4. at least `stagger_s` since the last launch (so the new job's load shows up before the next decision);
    5. at least `min_ram_gb` of host RAM free.
  When nothing is running, the next ready job always starts (otherwise a big job could wait forever).

Failures: exit code 3 (CUDA out of memory) -> requeued as `exclusive` (it runs alone next time);
any other nonzero exit, or exit 0 without `is_done()`, -> requeued until `max_retries` retries are used, then failed.
Jobs that depend on a failed job are skipped. Jobs whose `is_done()` is already true are never launched (resume).
KeyboardInterrupt (stopping the notebook cell) terminates the running jobs; their work is resumable.

The GPU/RAM readers and the clock are injectable, so tests/test_gpu_scheduler.py runs it on CPU with fake stats.
"""

import collections
import csv
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


def nvidia_smi_stats(index=0):
    """{'util': %, 'used_gb', 'total_gb'} of GPU `index`, or None when there is no nvidia-smi / GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        util, used, total = [float(v) for v in out.stdout.strip().splitlines()[index].split(",")]
        return dict(util=util, used_gb=used / 1024, total_gb=total / 1024)
    except Exception:
        return None


def ram_free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except ImportError:
        return float("inf")


@dataclass
class Job:
    name: str
    cmd: list
    after: tuple = ()
    mem_key: str = ""                      # jobs with the same key share a learned memory estimate
    mem_gb: float = 4.0                    # starting estimate of peak GPU memory
    is_done: Optional[Callable[[], bool]] = None
    status_path: Optional[str] = None      # the worker's status JSON (peak_mem_gb)
    exclusive: bool = False
    state: str = "pending"                 # pending | running | done | failed | skipped
    tries: int = 0
    rc: Optional[int] = None
    t_start: float = 0.0
    minutes: float = 0.0
    proc: object = field(default=None, repr=False)
    log_path: str = ""


class GPUScheduler:
    def __init__(self, jobs, log_dir, max_workers=4, min_workers=2, util_target=90.0, util_window_s=60.0,
                 mem_headroom_gb=3.0, min_ram_gb=4.0, stagger_s=60.0, poll_s=15.0, max_retries=2,
                 gpu_stats=nvidia_smi_stats, ram_free=ram_free_gb, on_tick=None, timeline_path=None, env=None,
                 clock=time.monotonic, sleep=time.sleep):
        names = [j.name for j in jobs]
        assert len(set(names)) == len(names), "job names must be unique"
        unknown = {d for j in jobs for d in j.after} - set(names)
        assert not unknown, f"unknown dependencies: {unknown}"
        self.jobs = {j.name: j for j in jobs}
        self.order = names
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.max_workers, self.min_workers = max_workers, min_workers
        self.util_target, self.util_window_s = util_target, util_window_s
        self.mem_headroom_gb, self.min_ram_gb = mem_headroom_gb, min_ram_gb
        self.stagger_s, self.poll_s, self.max_retries = stagger_s, poll_s, max_retries
        self.gpu_stats, self.ram_free, self.on_tick = gpu_stats, ram_free, on_tick
        self.timeline_path, self.env = timeline_path, env
        self.clock, self.sleep = clock, sleep
        self.learned = {}                                   # mem_key -> GB
        self.util_hist = collections.deque()
        self.last_launch = -1e18
        self.events = []                                    # (time, event, job name)
        self.max_running_seen = 0

    # ------------------------------------------------------------------------------------------- helpers
    def running(self):
        return [j for j in self.jobs.values() if j.state == "running"]

    def estimate(self, j):
        return self.learned.get(j.mem_key or j.name, j.mem_gb)

    def ready(self):
        out = []
        for n in self.order:
            j = self.jobs[n]
            if j.state != "pending":
                continue
            deps = [self.jobs[d].state for d in j.after]
            if any(s in ("failed", "skipped") for s in deps):
                j.state = "skipped"
                self.events.append((self.clock(), "skipped", n))
                continue
            if all(s == "done" for s in deps):
                out.append(j)
        return out

    def util_avg(self):
        return sum(u for _, u in self.util_hist) / len(self.util_hist) if self.util_hist else 0.0

    def can_launch(self, j, stats):
        run = self.running()
        if not run:
            return True, "idle"
        if j.exclusive or any(r.exclusive for r in run):
            return False, "exclusive"
        if len(run) >= self.max_workers:
            return False, "max_workers"
        if self.clock() - self.last_launch < self.stagger_s:
            return False, "stagger"
        if self.ram_free() < self.min_ram_gb:
            return False, "host RAM"
        if stats is not None:
            committed = max(stats["used_gb"], sum(self.estimate(r) for r in run))
            if stats["total_gb"] - committed < self.estimate(j) + self.mem_headroom_gb:
                return False, "GPU memory"
            if len(run) >= self.min_workers and self.util_avg() >= self.util_target:
                return False, "GPU busy"
        return True, "room"

    def _launch(self, j):
        j.log_path = os.path.join(self.log_dir, j.name.replace(":", "__") + ".log")
        fh = open(j.log_path, "a")
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} try {j.tries + 1}: {' '.join(map(str, j.cmd))}\n")
        fh.flush()
        j.proc = subprocess.Popen(j.cmd, stdout=fh, stderr=subprocess.STDOUT, env=self.env)
        fh.close()
        j.state, j.tries, j.t_start = "running", j.tries + 1, self.clock()
        self.last_launch = j.t_start
        self.events.append((j.t_start, "start", j.name))

    def _learn(self, j):
        if not j.status_path or not os.path.exists(j.status_path):
            return
        try:
            peak = float(json.load(open(j.status_path)).get("peak_mem_gb", 0) or 0)
        except (ValueError, OSError):
            return
        if peak > 0:
            key = j.mem_key or j.name
            self.learned[key] = max(self.learned.get(key, 0.0), peak * 1.15 + 0.5)

    def _reap(self):
        for j in self.running():
            rc = j.proc.poll()
            if rc is None:
                continue
            j.rc, j.minutes = rc, (self.clock() - j.t_start) / 60
            self._learn(j)
            ok = rc == 0 and (j.is_done is None or j.is_done())
            if ok:
                j.state = "done"
            elif rc == 3:
                j.exclusive = True
                j.state = "pending" if j.tries <= self.max_retries else "failed"
            else:
                j.state = "pending" if j.tries <= self.max_retries else "failed"
            self.events.append((self.clock(), j.state if j.state != "pending" else f"retry(rc={rc})", j.name))

    def _tick_record(self, stats, why):
        snap = dict(t=self.clock(), stats=stats, util_avg=self.util_avg(), why=why,
                    running=[(j.name, (self.clock() - j.t_start) / 60, j.tries, tail(j.log_path)) for j in self.running()],
                    counts=collections.Counter(j.state for j in self.jobs.values()), learned=dict(self.learned))
        self.max_running_seen = max(self.max_running_seen, len(snap["running"]))
        if self.timeline_path:
            new = not os.path.exists(self.timeline_path)
            with open(self.timeline_path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["wall", "util", "used_gb", "total_gb", "n_running", "running", "blocked_by"])
                s = stats or {}
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), s.get("util"), s.get("used_gb"), s.get("total_gb"),
                            len(snap["running"]), " ".join(r[0] for r in snap["running"]), why])
        if self.on_tick:
            self.on_tick(snap)
        return snap

    # ----------------------------------------------------------------------------------------------- run
    def run(self):
        for n in self.order:
            j = self.jobs[n]
            if j.is_done is not None and j.is_done():
                j.state = "done"
                self.events.append((self.clock(), "already done", n))
        try:
            while True:
                self._reap()
                stats = self.gpu_stats() if self.gpu_stats else None
                if stats is not None:
                    now = self.clock()
                    self.util_hist.append((now, stats["util"]))
                    while self.util_hist and self.util_hist[0][0] < now - self.util_window_s:
                        self.util_hist.popleft()
                why = ""
                for j in self.ready():              # at most one launch per poll: let its load show up first.
                    ok, reason = self.can_launch(j, stats)
                    why = why or reason
                    if ok:
                        self._launch(j)
                        why = "launched " + j.name
                        break
                    if reason != "GPU memory":
                        break                       # the limit applies to every job; only memory lets a smaller one by
                                                    # (an exclusive retry blocks the queue so the GPU can drain for it)
                self._tick_record(stats, why)
                if not self.running() and not self.ready():
                    break
                self.sleep(self.poll_s)
        except KeyboardInterrupt:
            self.stop_all()
            raise
        return self.summary()

    def stop_all(self):
        for j in self.running():
            j.proc.terminate()
        for j in self.running():
            try:
                j.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                j.proc.kill()
            j.state = "pending"

    def summary(self):
        return {n: dict(state=j.state, tries=j.tries, rc=j.rc, minutes=round(j.minutes, 2), log=j.log_path)
                for n, j in self.jobs.items()}


def tail(path, n_bytes=600):
    """The last non-empty line of a log file ('' if none)."""
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - n_bytes))
        lines = [ln for ln in f.read().decode(errors="replace").splitlines() if ln.strip()]
    return lines[-1][-140:] if lines else ""

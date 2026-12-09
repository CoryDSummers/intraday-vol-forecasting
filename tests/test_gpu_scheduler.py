"""Tests for ivol/exploration/BasicAltArch/gpu_scheduler.py (copied from the project root tests, import prefix only): launch rules, dependencies, retries, resume (CPU, fake GPU stats).

Jobs are tiny `python -c` processes that write marker files. From the repo root:
    python -m pytest tests/test_gpu_scheduler.py -q
"""

from __future__ import annotations

import json
import os
import sys

import pytest

from ivol.exploration.BasicAltArch.gpu_scheduler import GPUScheduler, Job, tail

PY = sys.executable


def job(tmp, name, sleep=0.3, rc=0, fail_first=0, after=(), mem_gb=4.0, mem_key="", peak=None, code=None):
    """A job that sleeps, records its start/end times, and exits with `rc` (or fails its first `fail_first` tries)."""
    d = str(tmp)
    status = os.path.join(d, f"{name}.status.json")
    src = code or f"""
import json, os, sys, time
d, name = {d!r}, {name!r}
cnt_p = os.path.join(d, name + '.count')
n = int(open(cnt_p).read()) + 1 if os.path.exists(cnt_p) else 1
open(cnt_p, 'w').write(str(n))
open(os.path.join(d, name + '.start' + str(n)), 'w').write(repr(time.time()))
time.sleep({sleep})
open(os.path.join(d, name + '.end' + str(n)), 'w').write(repr(time.time()))
if {peak!r} is not None:
    json.dump(dict(peak_mem_gb={peak!r}), open({status!r}, 'w'))
if n <= {fail_first}:
    sys.exit({rc} or 1)
if {rc} and {fail_first} == 0:
    sys.exit({rc})
open(os.path.join(d, name + '.done'), 'w').write('1')
"""
    return Job(name=name, cmd=[PY, "-c", src], after=tuple(after), mem_gb=mem_gb, mem_key=mem_key,
               is_done=lambda: os.path.exists(os.path.join(d, name + ".done")), status_path=status)


def times(tmp, name, k=1):
    r = lambda s: float(open(os.path.join(str(tmp), f"{name}.{s}{k}")).read())
    return r("start"), r("end")


def sched(tmp, jobs, **kw):
    kw = dict(dict(max_workers=4, min_workers=1, stagger_s=0, poll_s=0.02, gpu_stats=None, ram_free=lambda: 100.0,
                   util_window_s=1e9), **kw)
    return GPUScheduler(jobs, log_dir=str(tmp / "logs"), timeline_path=str(tmp / "timeline.csv"), **kw)


def overlaps(tmp, a, b):
    sa, ea = times(tmp, a); sb, eb = times(tmp, b)
    return sa < eb and sb < ea


def test_dependencies_are_respected(tmp_path):
    jobs = [job(tmp_path, "A"), job(tmp_path, "B", after=["A"]), job(tmp_path, "C")]
    out = sched(tmp_path, jobs).run()
    assert all(v["state"] == "done" for v in out.values())
    assert times(tmp_path, "B")[0] >= times(tmp_path, "A")[1]
    assert overlaps(tmp_path, "A", "C"), "independent jobs should run side by side"


def test_max_workers(tmp_path):
    jobs = [job(tmp_path, f"J{i}", sleep=0.4) for i in range(5)]
    s = sched(tmp_path, jobs, max_workers=2)
    s.run()
    assert s.max_running_seen == 2


def test_memory_gate_serializes_big_jobs(tmp_path):
    stats = lambda: dict(util=10.0, used_gb=2.0, total_gb=10.0)
    jobs = [job(tmp_path, f"J{i}", sleep=0.2, mem_gb=4.0) for i in range(3)]
    s = sched(tmp_path, jobs, gpu_stats=stats, mem_headroom_gb=3.0)     # 10 - 4 = 6 < 4 + 3: one at a time
    s.run()
    assert s.max_running_seen == 1
    assert not overlaps(tmp_path, "J0", "J1")


def test_memory_gate_lets_a_small_job_by(tmp_path):
    stats = lambda: dict(util=10.0, used_gb=1.0, total_gb=12.0)
    jobs = [job(tmp_path, "big0", sleep=0.6, mem_gb=6.0), job(tmp_path, "big1", sleep=0.2, mem_gb=6.0),
            job(tmp_path, "small", sleep=0.2, mem_gb=1.0)]
    s = sched(tmp_path, jobs, gpu_stats=stats, mem_headroom_gb=2.0)
    s.run()
    assert overlaps(tmp_path, "big0", "small") and not overlaps(tmp_path, "big0", "big1")


@pytest.mark.parametrize("util,expect", [(95.0, 1), (10.0, 3)])
def test_util_gate(tmp_path, util, expect):
    stats = lambda: dict(util=util, used_gb=0.5, total_gb=24.0)
    jobs = [job(tmp_path, f"J{i}", sleep=0.5, mem_gb=1.0) for i in range(3)]
    s = sched(tmp_path, jobs, gpu_stats=stats, min_workers=1, util_target=90.0, mem_headroom_gb=1.0)
    s.run()
    assert s.max_running_seen == expect


def test_retry_then_success(tmp_path):
    out = sched(tmp_path, [job(tmp_path, "flaky", fail_first=1)], max_retries=2).run()
    assert out["flaky"]["state"] == "done" and out["flaky"]["tries"] == 2


def test_failure_skips_dependents(tmp_path):
    jobs = [job(tmp_path, "bad", rc=1, sleep=0.05), job(tmp_path, "child", after=["bad"])]
    out = sched(tmp_path, jobs, max_retries=1).run()
    assert out["bad"]["state"] == "failed" and out["bad"]["tries"] == 2
    assert out["child"]["state"] == "skipped" and out["child"]["tries"] == 0


def test_exit_0_without_done_counts_as_failure(tmp_path):
    j = Job(name="liar", cmd=[PY, "-c", "pass"], is_done=lambda: False)
    out = sched(tmp_path, [j], max_retries=0).run()
    assert out["liar"]["state"] == "failed"


def test_oom_reruns_alone(tmp_path):
    jobs = [job(tmp_path, "oom", rc=3, fail_first=1, sleep=0.2), job(tmp_path, "other1", sleep=0.6),
            job(tmp_path, "other2", sleep=0.6)]
    s = sched(tmp_path, jobs, max_workers=3)
    out = s.run()
    assert out["oom"]["state"] == "done" and out["oom"]["tries"] == 2
    s2, e2 = times(tmp_path, "oom", 2)
    for o in ("other1", "other2"):
        so, eo = times(tmp_path, o)
        assert not (s2 < eo and so < e2), "the OOM retry must run with nothing else on the GPU"


def test_resume_skips_finished_jobs(tmp_path):
    (tmp_path / "old.done").write_text("1")
    out = sched(tmp_path, [job(tmp_path, "old"), job(tmp_path, "new", after=["old"])]).run()
    assert out["old"]["tries"] == 0 and out["new"]["state"] == "done"


def test_learns_memory_from_status(tmp_path):
    s = sched(tmp_path, [job(tmp_path, "a", peak=2.0, mem_key="k", sleep=0.05)])
    s.run()
    assert s.learned["k"] == pytest.approx(2.0 * 1.15 + 0.5)


def test_timeline_and_tail(tmp_path):
    s = sched(tmp_path, [job(tmp_path, "a", sleep=0.05)])
    s.run()
    rows = (tmp_path / "timeline.csv").read_text().splitlines()
    assert rows[0].startswith("wall,util") and len(rows) >= 2
    log = tmp_path / "x.log"
    log.write_text("one\ntwo\n\n")
    assert tail(str(log)) == "two"


def test_rejects_bad_job_lists(tmp_path):
    with pytest.raises(AssertionError, match="unique"):
        sched(tmp_path, [job(tmp_path, "a"), job(tmp_path, "a")])
    with pytest.raises(AssertionError, match="unknown dependencies"):
        sched(tmp_path, [job(tmp_path, "a", after=["zzz"])])

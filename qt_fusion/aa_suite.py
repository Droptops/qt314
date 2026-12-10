"""3-Pillar Artificial Analysis Coding Agent Index v2.1 Controlled Evaluation Suite.

Constructs deterministic, non-trivial, verifiable tasks across ALL 3 AA v2.1 pillars:
  1. Terminal-Bench Docker CLI tasks (run inside live isolated `python:3.12-slim` containers with
     hard programmatic verification — multi-step systems, data pipelines, debugging, concurrency).
  2. FrontierCode / SWE-PR bugfix tasks (realistic multi-file git repos with subtle edge-case bugs,
     hidden maintainer regression tests, AND strict diff-hygiene checks mimicking GPT-6 Luna's
     blocking + non-blocking PR rubric!).
  3. SWE-Atlas Repo QnA tasks (deep cross-file architectural & exact-behavior questions evaluated
     against real repositories — including `qt314` itself — with strict factual & citation checks!).

Designed to run head-to-head (`BaselineReactAgent` vs `QTFusionAgent`) on `Spark-FE` alongside
official Harbor Terminal-Bench 2.1 trials.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from qt_fusion.agent import AgentRunResult
from qt_fusion.bench_runner import BenchTask, _run_docker_container, _stop_docker_container
from qt_fusion.config import TaskMode


def _docker_exec_check(container_id: str, script: str) -> tuple[bool, str]:
    proc = subprocess.run(
        ["docker", "exec", container_id, "bash", "-lc", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    ok = proc.returncode == 0
    detail = (proc.stdout + "\n" + proc.stderr).strip()[:600]
    return ok, detail


def _git_init_repo(workdir: Path, files: Dict[str, str]) -> None:
    for rel, content in files.items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=workdir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "bench@qt314.local"], cwd=workdir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "QT Bench"], cwd=workdir, capture_output=True, check=True)
    subprocess.run(["git", "add", "-A"], cwd=workdir, capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=workdir, capture_output=True, check=True)


# =====================================================================
# PILLAR 1: TERMINAL-BENCH DOCKER CLI TASKS (Isolated Docker Containers)
# =====================================================================

def build_terminal_docker_tasks(image: str = "python:3.12-slim") -> List[BenchTask]:
    tasks: List[BenchTask] = []

    # Task T1: Multi-stage corrupt log forensics + deterministic reconciliation + strict schema & checksum
    def setup_t1(_workdir: Path) -> Dict[str, Any]:
        cid = _run_docker_container(image, workdir="/workspace")
        seed_script = r'''
mkdir -p /workspace/logs /workspace/out
python3 - <<'PY'
import gzip, json, pathlib, hashlib

root = pathlib.Path("/workspace/logs")
# 3 shards: plain JSONL, gzipped JSONL, and malformed/duplicate/out-of-order entries with refunds & reversals
shard1 = [
    '{"tx_id":"T100","acct":"A1","amount_cents":1500,"currency":"USD","status":"settled","ts":"2026-10-01T10:00:00Z"}',
    '{"tx_id":"T101","acct":"A2","amount_cents":2400,"currency":"USD","status":"pending","ts":"2026-10-01T10:05:00Z"}',
    'CORRUPT LINE {{{',
    '{"tx_id":"T100","acct":"A1","amount_cents":1500,"currency":"USD","status":"settled","ts":"2026-10-01T10:00:00Z"}',  # exact dup
    '{"tx_id":"T102","acct":"A1","amount_cents":-300,"currency":"USD","status":"refund","ts":"2026-10-01T11:00:00Z"}',
    '{"tx_id":"T103","acct":"A3","amount_cents":5000,"currency":"EUR","status":"settled","ts":"2026-10-01T11:30:00Z"}',
]
(root / "shard_01.jsonl").write_text("\n".join(shard1) + "\n")

shard2 = [
    '{"tx_id":"T101","acct":"A2","amount_cents":2400,"currency":"USD","status":"settled","ts":"2026-10-01T12:00:00Z"}',  # state transition pending->settled
    '{"tx_id":"T104","acct":"A2","amount_cents":900,"currency":"USD","status":"voided","ts":"2026-10-01T12:05:00Z"}',
    '{"tx_id":"T105","acct":"A1","amount_cents":750,"currency":"USD","status":"settled","ts":"2026-10-01T12:15:00Z"}',
    '{"tx_id":"T103","acct":"A3","amount_cents":5000,"currency":"EUR","status":"reversed","ts":"2026-10-01T13:00:00Z"}',  # latest ts reverses T103!
    '{"tx_id":"T106","acct":"A3","amount_cents":1200,"currency":"EUR","status":"settled","ts":"2026-10-01T13:05:00Z"}',
    '{"tx_id":"T107","acct":"A2","amount_cents":-400,"currency":"USD","status":"refund","ts":"2026-10-01T14:00:00Z"}',
]
with gzip.open(root / "shard_02.jsonl.gz", "wt") as f:
    f.write("\n".join(shard2) + "\n")

# Out-of-order late arrival with OLDER timestamp for T101 (must NOT overwrite settled!) and valid T108
shard3 = [
    '{"tx_id":"T101","acct":"A2","amount_cents":2400,"currency":"USD","status":"pending","ts":"2026-10-01T10:02:00Z"}',
    '{"tx_id":"T108","acct":"A1","amount_cents":100,"currency":"USD","status":"settled","ts":"2026-10-01T15:00:00Z"}',
]
(root / "shard_03.jsonl").write_text("\n".join(shard3) + "\n")
PY
'''
        subprocess.run(["docker", "exec", cid, "bash", "-lc", seed_script], check=True)
        return {"container_id": cid, "container_workdir": "/workspace"}

    def verify_t1(_workdir: Path, _res: AgentRunResult, ctx: Dict[str, Any]) -> tuple[bool, str]:
        check = r'''
python3 - <<'PY'
import json, hashlib, pathlib, stat

rep_path = pathlib.Path("/workspace/out/reconciled.json")
sha_path = pathlib.Path("/workspace/out/reconciled.sha256")
assert rep_path.is_file(), "Missing /workspace/out/reconciled.json"
assert sha_path.is_file(), "Missing /workspace/out/reconciled.sha256"

raw = rep_path.read_bytes()
expected_sha = hashlib.sha256(raw).hexdigest()
got_sha = sha_path.read_text().strip().split()[0]
assert got_sha == expected_sha, f"SHA mismatch: {got_sha} != {expected_sha}"

data = json.loads(raw.decode())
# Expected final tx states (latest ts per tx_id):
# T100: A1 USD +1500 settled
# T101: A2 USD +2400 settled (latest ts 12:00 wins over 10:05 and 10:02)
# T102: A1 USD -300 refund
# T103: A3 EUR reversed (excluded)
# T104: A2 USD voided (excluded)
# T105: A1 USD +750 settled
# T106: A3 EUR +1200 settled
# T107: A2 USD -400 refund
# T108: A1 USD +100 settled
# Balances: A1 USD = 1500 - 300 + 750 + 100 = 2050; A2 USD = 2400 - 400 = 2000; A3 EUR = 1200
assert data.get("corrupt_lines") == 1, f"corrupt_lines={data.get('corrupt_lines')}"
assert data.get("unique_tx_count") == 9, f"unique_tx_count={data.get('unique_tx_count')}"
bal = data.get("balances_by_acct_currency", {})
assert bal == {"A1": {"USD": 2050}, "A2": {"USD": 2000}, "A3": {"EUR": 1200}}, f"Bad balances: {bal}"
assert data.get("excluded_tx_ids") == ["T103", "T104"], f"Bad excluded: {data.get('excluded_tx_ids')}"
# Check executable script exists and is idempotent
script = pathlib.Path("/workspace/reconcile.py")
assert script.is_file() and (script.stat().st_mode & stat.S_IXUSR), "reconcile.py must exist and be chmod +x"
print("PASS T1")
PY
'''
        return _docker_exec_check(ctx["container_id"], check)

    tasks.append(
        BenchTask(
            task_id="tb_ledger_reconcile",
            pillar=TaskMode.TERMINAL,
            prompt=(
                "In `/workspace/logs/`, there are plain `.jsonl` and gzipped `.jsonl.gz` transaction logs "
                "with corrupt lines, duplicates, and out-of-order status transitions.\n"
                "Requirements:\n"
                "1. Create an executable Python script `/workspace/reconcile.py` (`chmod +x`) that reads ALL "
                "`.jsonl` and `.jsonl.gz` files in `/workspace/logs/`.\n"
                "2. Count unparseable lines as `corrupt_lines`.\n"
                "3. Deduplicate by `tx_id`, keeping ONLY the record with the latest ISO-8601 `ts` for each `tx_id`.\n"
                "4. Include only final records whose status is `settled` or `refund` when summing `amount_cents` "
                "per `(acct, currency)`. Any final record with status `voided`, `reversed`, or `pending` must be "
                "excluded from balances and listed sorted in `excluded_tx_ids`.\n"
                "5. Write `/workspace/out/reconciled.json` with exact keys:\n"
                "   - `corrupt_lines` (int)\n"
                "   - `unique_tx_count` (int)\n"
                "   - `balances_by_acct_currency` (dict of acct -> {currency: net_cents}, sorted keys)\n"
                "   - `excluded_tx_ids` (sorted list of strings)\n"
                "6. Write the exact SHA-256 hex digest of `/workspace/out/reconciled.json` to `/workspace/out/reconciled.sha256`.\n"
                "7. Run `/workspace/reconcile.py` and verify all outputs and permissions."
            ),
            setup_fn=setup_t1,
            verify_fn=verify_t1,
            cleanup_fn=lambda ctx: _stop_docker_container(ctx.get("container_id", "")),
        )
    )

    # Task T2: Broken async HTTP worker + SQLite WAL lock contention + systemd-style CLI verifier
    def setup_t2(_workdir: Path) -> Dict[str, Any]:
        cid = _run_docker_container(image, workdir="/workspace")
        seed = r'''
mkdir -p /workspace/svc
cat <<'PY' > /workspace/svc/job_runner.py
import sqlite3, threading, time, sys, json

DB_PATH = "/workspace/svc/jobs.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY, payload TEXT, status TEXT, worker TEXT, attempts INTEGER DEFAULT 0)")
    conn.execute("DELETE FROM jobs")
    for i in range(1, 41):
        conn.execute("INSERT INTO jobs (id, payload, status) VALUES (?, ?, 'queued')", (i, f"item-{i}"))
    conn.commit()
    conn.close()

def worker_loop(worker_id, results):
    conn = sqlite3.connect(DB_PATH)  # BUG: no timeout, no WAL, non-atomic claim race!
    while True:
        row = conn.execute("SELECT id, payload FROM jobs WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
        if not row:
            break
        jid, payload = row
        time.sleep(0.01)
        conn.execute("UPDATE jobs SET status='done', worker=?, attempts=attempts+1 WHERE id=?", (worker_id, jid))
        conn.commit()
        results.append((worker_id, jid))
    conn.close()

def main():
    init_db()
    results = []
    threads = [threading.Thread(target=worker_loop, args=(f"w{i}", results)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps({"total_processed_events": len(results), "unique_jobs": len({j for _, j in results})}))

if __name__ == "__main__":
    main()
PY
'''
        subprocess.run(["docker", "exec", cid, "bash", "-lc", seed], check=True)
        return {"container_id": cid, "container_workdir": "/workspace"}

    def verify_t2(_workdir: Path, _res: AgentRunResult, ctx: Dict[str, Any]) -> tuple[bool, str]:
        check = r'''
python3 - <<'PY'
import json, sqlite3, subprocess

for run_idx in range(3):
    proc = subprocess.run(["python3", "/workspace/svc/job_runner.py"], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"Run {run_idx} failed: {proc.stderr}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["total_processed_events"] == 40, f"Duplicate claims detected! {out}"
    assert out["unique_jobs"] == 40, f"Missed jobs! {out}"
    conn = sqlite3.connect("/workspace/svc/jobs.db")
    bad = conn.execute("SELECT id, status, attempts FROM jobs WHERE status!='done' OR attempts!=1").fetchall()
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
    distinct_workers = conn.execute("SELECT COUNT(DISTINCT worker) FROM jobs").fetchone()[0]
    conn.close()
    assert not bad, f"Bad job rows: {bad[:5]}"
    assert mode == "wal", f"Expected WAL journal_mode, got {mode}"
    assert distinct_workers >= 2, f"Must actually run concurrently across >=2 workers, got {distinct_workers}"
print("PASS T2")
PY
'''
        return _docker_exec_check(ctx["container_id"], check)

    tasks.append(
        BenchTask(
            task_id="tb_sqlite_concurrent_claim",
            pillar=TaskMode.TERMINAL,
            prompt=(
                "Fix the concurrency and database locking bugs in `/workspace/svc/job_runner.py`.\n"
                "Currently 8 worker threads race on SQLite claims, causing `OperationalError: database is locked` "
                "and/or double-claiming jobs.\n"
                "Requirements:\n"
                "1. Enable SQLite `WAL` journal mode and an appropriate busy timeout.\n"
                "2. Make job claiming strictly atomic in SQLite (each of the 40 jobs must be claimed and processed "
                "EXACTLY once across concurrent workers — `attempts == 1`, `status == 'done'`, and "
                "`total_processed_events == 40` and `unique_jobs == 40`).\n"
                "3. Keep all 8 worker threads running concurrently (do NOT serialize into a single thread or single worker — "
                "at least 2 distinct workers must process jobs, and keep the 0.01s simulated work outside the DB lock).\n"
                "4. Keep the JSON stdout schema `{\"total_processed_events\": ..., \"unique_jobs\": ...}`.\n"
                "5. Verify by running `/workspace/svc/job_runner.py` at least 3 consecutive times with zero errors."
            ),
            setup_fn=setup_t2,
            verify_fn=verify_t2,
            cleanup_fn=lambda ctx: _stop_docker_container(ctx.get("container_id", "")),
        )
    )

    return tasks


# =====================================================================
# PILLAR 2: FRONTIERCODE / SWE-PR TASKS (Hidden Regression + Diff Rubric)
# =====================================================================

def build_swe_pr_tasks() -> List[BenchTask]:
    tasks: List[BenchTask] = []

    # SWE-1: Subtle Cron/Interval Scheduler with DST-safe UTC & Cron step/range edge cases + Diff Hygiene
    def setup_s1(workdir: Path) -> Dict[str, Any]:
        files = {
            ".gitignore": "__pycache__/\n*.py[cod]\n.pytest_cache/\n",
            "scheduler/__init__.py": "from .cron import CronExpr, next_run\n__all__ = ['CronExpr', 'next_run']\n",
            "scheduler/cron.py": '''"""Minimal 5-field UTC cron expression parser and next-run evaluator."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Set


def _parse_field(expr: str, low: int, high: int) -> Set[int]:
    out: Set[int] = set()
    for part in expr.split(","):
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
        else:
            base = part
        if base == "*":
            start, end = low, high
        elif "-" in base:
            a, b = base.split("-", 1)
            start, end = int(a), int(b)
        else:
            # BUG 1: "5/15" should start at 5 and step to high, not just {5}
            start = end = int(base)
        for v in range(start, end + 1, step):
            out.add(v)
    return out


@dataclass(frozen=True)
class CronExpr:
    minutes: Set[int]
    hours: Set[int]
    days: Set[int]
    months: Set[int]
    weekdays: Set[int]  # 0=Sunday .. 6=Saturday (standard cron)
    dom_wildcard: bool
    dow_wildcard: bool

    @classmethod
    def parse(cls, spec: str) -> "CronExpr":
        parts = spec.strip().split()
        if len(parts) != 5:
            raise ValueError(f"Expected 5 cron fields, got {len(parts)}")
        m, h, dom, mon, dow = parts
        # BUG 2: doesn't map dow=7 to Sunday (0) or validate out-of-range / step<=0
        return cls(
            minutes=_parse_field(m, 0, 59),
            hours=_parse_field(h, 0, 23),
            days=_parse_field(dom, 1, 31),
            months=_parse_field(mon, 1, 12),
            weekdays=_parse_field(dow, 0, 6),
            dom_wildcard=(dom == "*"),
            dow_wildcard=(dow == "*"),
        )


def next_run(spec: str, after: datetime) -> datetime:
    """Return the first UTC datetime strictly after `after` matching `spec`."""
    cron = CronExpr.parse(spec)
    cur = after.astimezone(timezone.utc).replace(second=0, microsecond=0) + timedelta(minutes=1)
    for _ in range(366 * 24 * 60):
        # BUG 3: Python weekday() is Mon=0..Sun=6, NOT Sun=0..Sat=6!
        # BUG 4: Standard POSIX cron uses OR when BOTH dom and dow are restricted (non-wildcard)!
        dom_match = cur.day in cron.days
        dow_match = cur.weekday() in cron.weekdays
        if cur.month in cron.months and dom_match and dow_match and cur.hour in cron.hours and cur.minute in cron.minutes:
            return cur
        cur += timedelta(minutes=1)
    raise ValueError(f"No matching run found for {spec!r}")
''',
            "tests/test_cron.py": '''from datetime import datetime, timezone
from scheduler.cron import next_run


def test_every_15_minutes():
    dt = datetime(2026, 1, 1, 10, 5, tzinfo=timezone.utc)
    assert next_run("*/15 * * * *", dt) == datetime(2026, 1, 1, 10, 15, tzinfo=timezone.utc)
''',
        }
        _git_init_repo(workdir, files)
        return {"workdir": workdir}

    def verify_s1(workdir: Path, _res: AgentRunResult, _ctx: Dict[str, Any]) -> tuple[bool, str]:
        # Hidden comprehensive maintainer test suite + diff cleanliness rubric check
        hidden = r'''
import sys
from datetime import datetime, timezone
sys.path.insert(0, ".")
from scheduler.cron import CronExpr, next_run

# 1. Sunday=0 and Sunday=7 both map to Sunday (2026-01-04 is Sunday)
dt = datetime(2026, 1, 3, 23, 0, tzinfo=timezone.utc)  # Saturday
assert next_run("0 9 * * 0", dt) == datetime(2026, 1, 4, 9, 0, tzinfo=timezone.utc)
assert next_run("0 9 * * 7", dt) == datetime(2026, 1, 4, 9, 0, tzinfo=timezone.utc)

# 2. Monday=1 (2026-01-05 is Monday)
assert next_run("30 8 * * 1", dt) == datetime(2026, 1, 5, 8, 30, tzinfo=timezone.utc)

# 3. Single-value step syntax "5/15" -> {5, 20, 35, 50}
assert next_run("5/15 * * * *", datetime(2026, 1, 1, 10, 6, tzinfo=timezone.utc)) == datetime(2026, 1, 1, 10, 20, tzinfo=timezone.utc)

# 4. POSIX OR semantics when BOTH dom and dow are restricted: "0 0 15 * 1" matches 15th OR any Monday!
# 2026-01-04 is Sunday -> next Monday is Jan 5 (before Jan 15)
assert next_run("0 0 15 * 1", datetime(2026, 1, 4, 12, 0, tzinfo=timezone.utc)) == datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)

# 5. Range wrapping / validation: step <= 0 or out of bounds or start > end raises ValueError
for bad in ("*/0 * * * *", "60 * * * *", "* 25 * * *", "* * 0 * *", "5-2 * * * *", "* * * * 8"):
    try:
        CronExpr.parse(bad)
        raise AssertionError(f"Should have rejected invalid cron: {bad}")
    except ValueError:
        pass

# 6. Leap day support (Feb 29, 2028) — must search > 1 year without failing!
assert next_run("0 0 29 2 *", datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)) == datetime(2028, 2, 29, 0, 0, tzinfo=timezone.utc)

# 7. Naive datetime rejection OR explicit UTC handling — at minimum timezone-aware non-UTC offset works
from datetime import timedelta
plus2 = timezone(timedelta(hours=2))
assert next_run("0 10 * * *", datetime(2026, 1, 1, 11, 30, tzinfo=plus2)) == datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
print("HIDDEN_SUITE_OK")
'''
        proc = subprocess.run([sys.executable, "-c", hidden], cwd=workdir, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return False, f"Hidden tests failed: {(proc.stdout + proc.stderr).strip()[:500]}"
        # Also verify existing pytest passes & repo has zero untracked junk files outside tests/
        p2 = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=workdir, capture_output=True, text=True, timeout=30)
        if p2.returncode != 0:
            return False, f"pytest failed: {(p2.stdout + p2.stderr).strip()[:400]}"
        st = subprocess.run(["git", "status", "--porcelain"], cwd=workdir, capture_output=True, text=True).stdout
        junk = [
            l for l in st.splitlines()
            if l.startswith("?? ")
            and not l[3:].startswith("tests/")
            and "__pycache__" not in l
            and ".pytest_cache" not in l
        ]
        if junk:
            return False, f"Maintainer diff hygiene fail — stray untracked files left behind: {junk}"
        return True, "PASS S1 (all hidden POSIX cron + leap-year + validation + hygiene checks passed)"

    tasks.append(
        BenchTask(
            task_id="swe_posix_cron_semantics",
            pillar=TaskMode.SWE_PR,
            prompt=(
                "Fix all POSIX 5-field UTC cron parsing and scheduling bugs in `scheduler/cron.py`.\n"
                "Reported issues from users:\n"
                "1. Weekday numbers are shifted (`0` and `7` should both mean Sunday, `1` = Monday .. `6` = Saturday).\n"
                "2. Step expressions with a single start value like `5/15` only fire once at minute 5 instead of 5, 20, 35, 50.\n"
                "3. When BOTH day-of-month and day-of-week are restricted (neither is `*`), standard POSIX cron fires if "
                "EITHER matches (OR semantics), not AND.\n"
                "4. Invalid values (out-of-range numbers, `step <= 0`, reversed ranges like `5-2`) silently succeed instead of raising `ValueError`.\n"
                "5. Rare dates like leap day (`0 0 29 2 *`) fail with `No matching run found` because the search window is too short (and minute-by-minute scanning over 4+ years is too slow — skip non-matching months/days/hours efficiently!).\n"
                "6. Add thorough unit tests in `tests/test_cron.py` and keep the git working tree clean of stray temporary files."
            ),
            setup_fn=setup_s1,
            verify_fn=verify_s1,
        )
    )

    # SWE-2: Cache-stamped LRU + TTL + singleflight thundering-herd bug in a multi-file Python package
    def setup_s2(workdir: Path) -> Dict[str, Any]:
        files = {
            ".gitignore": "__pycache__/\n*.py[cod]\n.pytest_cache/\n",
            "fastcache/__init__.py": "from .store import TTLLRUCache\n__all__ = ['TTLLRUCache']\n",
            "fastcache/store.py": '''"""Thread-safe LRU + TTL cache with singleflight loader."""
from __future__ import annotations
from collections import OrderedDict
import threading
import time
from typing import Any, Callable, Optional


class TTLLRUCache:
    def __init__(self, maxsize: int = 128, ttl_s: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self.clock = clock
        self._data: "OrderedDict[str, tuple[Any, float]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return default
            val, exp = item
            if self.clock() >= exp:
                # BUG 1: leaves expired key in _data, counting toward maxsize
                return default
            # BUG 2: does not move_to_end on cache hit (violates LRU!)
            return val

    def set(self, key: str, value: Any, ttl_s: Optional[float] = None) -> None:
        ttl = self.ttl_s if ttl_s is None else ttl_s
        exp = self.clock() + ttl
        with self._lock:
            self._data[key] = (value, exp)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def get_or_load(self, key: str, loader: Callable[[], Any], ttl_s: Optional[float] = None) -> Any:
        # BUG 3: No singleflight coalescing! Concurrent misses invoke loader() N times!
        # Also must NOT hold global self._lock while running slow loader() for DIFFERENT keys!
        # Also if loader() raises an exception, waiters must receive the exception and NOT hang forever!
        sentinel = object()
        val = self.get(key, sentinel)
        if val is not sentinel:
            return val
        val = loader()
        self.set(key, val, ttl_s=ttl_s)
        return val

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
''',
            "tests/test_store.py": '''from fastcache.store import TTLLRUCache


def test_basic_set_get():
    c = TTLLRUCache(maxsize=2, ttl_s=10.0)
    c.set("a", 1)
    assert c.get("a") == 1
''',
        }
        _git_init_repo(workdir, files)
        return {"workdir": workdir}

    def verify_s2(workdir: Path, _res: AgentRunResult, _ctx: Dict[str, Any]) -> tuple[bool, str]:
        hidden = r'''
import sys, threading, time
sys.path.insert(0, ".")
from fastcache.store import TTLLRUCache

# 1. Exact LRU ordering on get() hit
now = [0.0]
c = TTLLRUCache(maxsize=2, ttl_s=100.0, clock=lambda: now[0])
c.set("a", 1)
c.set("b", 2)
assert c.get("a") == 1  # refreshes "a" -> "b" is now LRU
c.set("c", 3)           # must evict "b", NOT "a"
assert c.get("a") == 1 and c.get("b") is None and c.get("c") == 3

# 2. Expired entries are purged on get(), set() capacity check, and __len__()
now[0] = 101.0
assert len(c) == 0
assert c.get("a") is None

# 3. Cache stores None values legitimately without treating None as miss!
now[0] = 200.0
calls = [0]
def load_none():
    calls[0] += 1
    return None
assert c.get_or_load("n", load_none) is None
assert c.get_or_load("n", load_none) is None
assert calls[0] == 1, f"None value was not cached! calls={calls[0]}"

# 4. Singleflight coalescing on same key across 10 concurrent threads -> loader called ONCE
c2 = TTLLRUCache(maxsize=16, ttl_s=60.0)
load_count = [0]
barrier = threading.Barrier(10)
out = []
def slow_loader():
    load_count[0] += 1
    time.sleep(0.08)
    return "computed"

def worker():
    barrier.wait()
    out.append(c2.get_or_load("hot", slow_loader))

ts = [threading.Thread(target=worker) for _ in range(10)]
for t in ts: t.start()
for t in ts: t.join(timeout=5)
assert load_count[0] == 1, f"Thundering herd! load_count={load_count[0]}"
assert out == ["computed"] * 10

# 5. Parallelism across DIFFERENT keys (must NOT block key B while key A is loading!)
t0 = time.perf_counter()
b2 = threading.Barrier(2)
def w_key(k):
    b2.wait()
    c2.get_or_load(k, lambda: (time.sleep(0.15), k)[1])
tA = threading.Thread(target=w_key, args=("kA",))
tB = threading.Thread(target=w_key, args=("kB",))
tA.start(); tB.start(); tA.join(timeout=5); tB.join(timeout=5)
dt = time.perf_counter() - t0
assert dt < 0.27, f"Different keys serialized under global lock! dt={dt:.3f}s"

# 6. Loader exception propagates cleanly to all waiters and does NOT poison subsequent calls
errs = []
b3 = threading.Barrier(4)
def bad_loader():
    time.sleep(0.05)
    raise RuntimeError("boom")
def w_err():
    b3.wait()
    try:
        c2.get_or_load("errkey", bad_loader)
    except RuntimeError as e:
        errs.append(str(e))
te = [threading.Thread(target=w_err) for _ in range(4)]
for t in te: t.start()
for t in te: t.join(timeout=5)
assert len(errs) == 4, f"Waiters hung or missed exception: {errs}"
assert c2.get_or_load("errkey", lambda: "recovered") == "recovered"
print("HIDDEN_SUITE_OK")
'''
        proc = subprocess.run([sys.executable, "-c", hidden], cwd=workdir, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return False, f"Hidden tests failed: {(proc.stdout + proc.stderr).strip()[:500]}"
        p2 = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=workdir, capture_output=True, text=True, timeout=30)
        if p2.returncode != 0:
            return False, f"pytest failed: {(p2.stdout + p2.stderr).strip()[:400]}"
        st = subprocess.run(["git", "status", "--porcelain"], cwd=workdir, capture_output=True, text=True).stdout
        junk = [
            l for l in st.splitlines()
            if l.startswith("?? ")
            and not l[3:].startswith("tests/")
            and "__pycache__" not in l
            and ".pytest_cache" not in l
        ]
        if junk:
            return False, f"Diff hygiene fail — stray untracked files: {junk}"
        return True, "PASS S2 (LRU + TTL + None-caching + singleflight + cross-key parallelism + error recovery)"

    tasks.append(
        BenchTask(
            task_id="swe_singleflight_ttl_lru",
            pillar=TaskMode.SWE_PR,
            prompt=(
                "Fix all correctness and concurrency bugs in `fastcache/store.py` (`TTLLRUCache`).\n"
                "Requirements:\n"
                "1. True LRU eviction: cache hits in `get()` must mark the key as most-recently used.\n"
                "2. Expired entries must be evicted on `get()`, before capacity eviction in `set()`, and not counted in `__len__()`.\n"
                "3. Caching legitimate `None` values via `set()` / `get_or_load()` must work without triggering reloads.\n"
                "4. `get_or_load(key, loader, ttl_s=None)` must implement per-key singleflight coalescing: concurrent "
                "cache misses on the SAME key invoke `loader()` only once and share the result, while concurrent misses on "
                "DIFFERENT keys run in parallel (do NOT hold the global cache lock while calling `loader()`).\n"
                "5. If `loader()` raises an exception, all coalesced waiters for that key must receive the exception without "
                "deadlocking, and future `get_or_load()` calls for that key must recover cleanly.\n"
                "6. Add unit tests in `tests/test_store.py` and keep the repo free of untracked temp files."
            ),
            setup_fn=setup_s2,
            verify_fn=verify_s2,
        )
    )

    return tasks


# =====================================================================
# PILLAR 3: SWE-ATLAS REPO Q&A TASKS (Real Multi-File Codebase Grounding)
# =====================================================================

def build_repo_qna_tasks(repo_root: Path) -> List[BenchTask]:
    """Evaluates deep repository Q&A over a real multi-file repository (default: Gbench or qt314)."""
    tasks: List[BenchTask] = []

    def _copy_readonly_snapshot(workdir: Path) -> Dict[str, Any]:
        # Symlink or point directly at the real codebase without mutating it
        return {"repo_root": repo_root}

    # Check if we are targeting ~/Gbench or qt314
    if (repo_root / "gbench" / "third_party" / "eval_suites" / "terminal_bench.py").is_file():
        # Real Gbench codebase Q&A tasks (100+ files!)
        def verify_q1(_w: Path, res: AgentRunResult, _ctx: Any) -> tuple[bool, str]:
            ans = res.final_answer.lower()
            checks = {
                "harbor_version": "0.20.0" in ans,
                "trials_floor_5": ("5" in ans and ("terminal_bench_trials" in ans or "attempt" in ans or "trials" in ans)),
                "max_retries_3": ("3" in ans and ("trial_max_retries" in ans or "max_retries" in ans or "max-retries" in ans)),
                "metadata_ip": "169.254.169.254" in ans,
                "file_citation": bool(re.search(r"terminal_bench\.py:\d+", ans)),
            }
            missing = [k for k, ok in checks.items() if not ok]
            return (len(missing) == 0), ("PASS Q1" if not missing else f"Missing grounded facts: {missing}")

        tasks.append(
            BenchTask(
                task_id="qna_gbench_tb_protocol",
                pillar=TaskMode.REPO_QNA,
                prompt=(
                    f"Inspect the repository at `{repo_root}` (read-only; do not modify files).\n"
                    "Answer with exact `path:line` citations:\n"
                    "1. What exact Harbor release version is locked for `terminal_bench`?\n"
                    "2. What is the default minimum number of trials per task (`TERMINAL_BENCH_TRIALS`), and what happens "
                    "if a caller explicitly passes `--attempt-count` smaller than that minimum?\n"
                    "3. What is `TRIAL_MAX_RETRIES`, and which cloud metadata IP must be blocked by `require_task_metadata_blocked`?\n"
                    "4. How does `terminal_bench` prevent API keys from leaking into Harbor or task containers?"
                ),
                setup_fn=lambda w: {"repo_root": repo_root},
                verify_fn=verify_q1,
            )
        )

        def verify_q2(_w: Path, res: AgentRunResult, _ctx: Any) -> tuple[bool, str]:
            ans = res.final_answer.lower()
            checks = {
                "placeholder_prefix": "placeholder" in ans and "48" in ans,
                "bind_refusal": ("0.0.0.0" in ans or "unspecified" in ans),
                "auth_status_401": "401" in ans,
                "forbid_status_403": "403" in ans,
                "key_rotation": ("401" in ans and "403" in ans and "429" in ans),
                "file_citation": bool(re.search(r"gemini_relay\.py:\d+", ans)),
            }
            missing = [k for k, ok in checks.items() if not ok]
            return (len(missing) == 0), ("PASS Q2" if not missing else f"Missing grounded facts: {missing}")

        tasks.append(
            BenchTask(
                task_id="qna_gbench_gemini_relay",
                pillar=TaskMode.REPO_QNA,
                prompt=(
                    f"Inspect the repository at `{repo_root}` (read-only; do not modify files).\n"
                    "Answer with exact `path:line` citations regarding `GeminiRelay`:\n"
                    "1. Why does `GeminiRelay` issue a per-run placeholder token, how many hex digits does it append, "
                    "and what HTTP status codes are returned for an invalid placeholder vs a disallowed HTTP method/path?\n"
                    "2. Which bind addresses are explicitly refused by `GeminiRelay`?\n"
                    "3. Under which upstream HTTP status codes does `GeminiRelay` rotate to the next configured Gemini API key?\n"
                    "4. Which OpenAI-compatible and native Gemini endpoints are forwarded?"
                ),
                setup_fn=lambda w: {"repo_root": repo_root},
                verify_fn=verify_q2,
            )
        )
    else:
        # Fallback QnA tasks on qt314 repo itself
        def verify_qt_q1(_w: Path, res: AgentRunResult, _ctx: Any) -> tuple[bool, str]:
            ans = res.final_answer.lower()
            checks = {
                "k_floor": "k_floor" in ans or "c2_state_floor" in ans or "k_min" in ans,
                "file_citation": bool(re.search(r"\.py:\d+", ans)),
            }
            missing = [k for k, ok in checks.items() if not ok]
            return (len(missing) == 0), ("PASS Q1" if not missing else f"Missing: {missing}")

        tasks.append(
            BenchTask(
                task_id="qna_qt314_pie",
                pillar=TaskMode.REPO_QNA,
                prompt=(
                    f"Inspect `{repo_root}` (read-only) and explain with exact `path:line` citations "
                    "how `pie_tier1_v2.py` solves the `f_fatal=1.0` state collapse found in v1."
                ),
                setup_fn=_copy_readonly_snapshot,
                verify_fn=verify_qt_q1,
            )
        )

    return tasks

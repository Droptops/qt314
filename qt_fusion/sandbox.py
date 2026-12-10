"""Unified execution sandbox & git checkpoint/rollback manager for QT-Fusion.

Supports:
  - LocalSandbox: runs bash/python commands in a local directory (for unit tests, repo QnA, local repos).
  - DockerExecSandbox: executes commands inside an already-running Docker container (`docker exec`),
    compatible with Terminal-Bench 2.1 / SWE-bench Pro V2 task sandboxes.
  - Built-in git snapshot & clean rollback for QT 3.14 state-level branching (`k_floor=2`).
"""

from __future__ import annotations

import base64
import os
import shlex
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


MAX_OUTPUT_CHARS = 16000


@dataclass
class ExecResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def combined(self) -> str:
        parts = []
        if self.stdout.strip():
            parts.append(self.stdout.rstrip())
        if self.stderr.strip():
            parts.append(f"[stderr]\n{self.stderr.rstrip()}")
        body = "\n".join(parts) if parts else "(no output)"
        if len(body) > MAX_OUTPUT_CHARS:
            head = body[: MAX_OUTPUT_CHARS // 2]
            tail = body[-(MAX_OUTPUT_CHARS // 2) :]
            body = f"{head}\n\n... [TRUNCATED {len(body) - MAX_OUTPUT_CHARS} chars] ...\n\n{tail}"
        status = f"TIMEOUT (exit={self.exit_code})" if self.timed_out else f"exit={self.exit_code}"
        return f"[{status}, {self.duration_s:.2f}s]\n{body}"


class BaseSandbox:
    """Abstract sandbox interface shared across Local, Docker, and Harbor backends."""

    workdir: str = "."

    def run(self, command: str, timeout_s: int = 120) -> ExecResult:
        raise NotImplementedError

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        cmd = (
            f"python3 -c \"import pathlib, sys; p=pathlib.Path(sys.argv[1]); "
            f"lines=p.read_text(errors='replace').splitlines(); "
            f"s=max(1,int(sys.argv[2])); e=min(len(lines), max(s, int(sys.argv[3]))); "
            f"print(f'FILE {{p}} ({{s}}-{{e}} of {{len(lines)}}):'); "
            f"[print(f'{{i:5d}} | {{lines[i-1]}}') for i in range(s, e+1)]\" "
            f"{shlex.quote(path)} {int(start_line)} {int(end_line)}"
        )
        res = self.run(cmd, timeout_s=30)
        return res.stdout if res.exit_code == 0 else res.combined

    def write_file(self, path: str, content: str) -> ExecResult:
        """Write exact UTF-8 bytes without adding stray trailing newlines or shell escaping issues."""
        marker = f"__QT_B64_{uuid.uuid4().hex[:10]}__"
        raw = content.encode("utf-8")
        qpath = shlex.quote(path)
        if not raw:
            cmd = f"mkdir -p $(dirname {qpath}) && : > {qpath}"
            return self.run(cmd, timeout_s=30)
        b64 = base64.b64encode(raw).decode("ascii")
        # Wrap base64 into 76-char lines for portable POSIX base64 -d decoding
        wrapped = "\n".join(b64[i : i + 76] for i in range(0, len(b64), 76))
        cmd = (
            f"mkdir -p $(dirname {qpath}) && "
            f"base64 -d <<'{marker}' > {qpath}\n{wrapped}\n{marker}"
        )
        res = self.run(cmd, timeout_s=30)
        if res.exit_code == 0 and not res.stdout.strip():
            res.stdout = f"Wrote {len(raw)} bytes to {path}"
        return res

    def git_is_repo(self) -> bool:
        res = self.run("git rev-parse --is-inside-work-tree", timeout_s=10)
        return res.exit_code == 0 and "true" in res.stdout.lower()

    def git_diff(self) -> str:
        res = self.run("git diff --no-color", timeout_s=30)
        return res.stdout

    def git_status(self) -> str:
        res = self.run("git status --short -uall", timeout_s=15)
        return res.stdout.strip()

    def git_diff_with_untracked(self, max_untracked_chars: int = 8000) -> str:
        """Return git diff plus bounded previews of untracked text files so PIE sees newly added files/tests."""
        diff = self.git_diff()
        status = self.git_status()
        untracked = [
            line[3:].strip()
            for line in status.splitlines()
            if line.startswith("?? ") and not line[3:].strip().endswith("/")
        ]
        if not untracked:
            return diff
        extras: list[str] = []
        used = 0
        for rel in untracked[:8]:
            if used >= max_untracked_chars:
                break
            preview = self.read_file(rel, 1, 160)
            chunk = f"\n=== UNTRACKED FILE: {rel} ===\n{preview[: max_untracked_chars - used]}"
            extras.append(chunk)
            used += len(chunk)
        return (diff + "\n" + "\n".join(extras)).strip()

    def create_git_snapshot(self, label: str = "checkpoint") -> Optional[str]:
        """Create a lightweight detached commit/tree ref (or patch file) for clean rollback."""
        if not self.git_is_repo():
            return None
        tag = f"qt_snap_{label}_{uuid.uuid4().hex[:8]}"
        # Record current HEAD commit and stash-style tree without mutating working directory
        res = self.run("git rev-parse HEAD", timeout_s=10)
        if res.exit_code != 0:
            return None
        head_sha = res.stdout.strip()
        snap_patch = f"/tmp/{tag}.patch"
        self.run(f"git diff --binary > {shlex.quote(snap_patch)}", timeout_s=20)
        return f"{head_sha}|{snap_patch}"

    def rollback_git_snapshot(self, snapshot_token: Optional[str]) -> bool:
        """Restore working tree cleanly to a previously captured git snapshot."""
        if not snapshot_token or "|" not in snapshot_token:
            return False
        head_sha, snap_patch = snapshot_token.split("|", 1)
        cmd = (
            f"git reset --hard {shlex.quote(head_sha)} && "
            f"git clean -fd && "
            f"if [ -s {shlex.quote(snap_patch)} ]; then git apply {shlex.quote(snap_patch)}; fi"
        )
        res = self.run(cmd, timeout_s=30)
        return res.exit_code == 0

    def apply_patch_text(self, patch_diff: str) -> bool:
        """Apply a unified diff patch cleanly on top of current HEAD."""
        if not patch_diff.strip():
            return True
        tmp = f"/tmp/qt_apply_{uuid.uuid4().hex[:8]}.patch"
        self.write_file(tmp, patch_diff)
        res = self.run(f"git apply {shlex.quote(tmp)} && rm -f {shlex.quote(tmp)}", timeout_s=20)
        return res.exit_code == 0


class LocalSandbox(BaseSandbox):
    """Local filesystem sandbox (supports Linux/macOS bash and Windows Python/shell)."""

    def __init__(self, workdir: str | Path) -> None:
        self.root = Path(workdir).resolve()
        self.workdir = str(self.root)

    def run(self, command: str, timeout_s: int = 120) -> ExecResult:
        t0 = time.perf_counter()
        use_bash = os.name != "nt"
        env = os.environ.copy()
        py_bin = str(Path(sys.executable).resolve().parent)
        cur_path = env.get("PATH", "")
        if py_bin and py_bin not in cur_path.split(os.pathsep):
            env["PATH"] = f"{py_bin}{os.pathsep}{cur_path}" if cur_path else py_bin
        try:
            proc = subprocess.run(
                ["bash", "-c", command] if use_bash else command,
                cwd=self.workdir,
                shell=not use_bash,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
            return ExecResult(
                command=command,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_s=time.perf_counter() - t0,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                command=command,
                exit_code=124,
                stdout=str(exc.stdout or ""),
                stderr=str(exc.stderr or "") + f"\nCommand timed out after {timeout_s}s.",
                duration_s=time.perf_counter() - t0,
                timed_out=True,
            )

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        target = Path(path)
        if not target.is_absolute():
            target = (self.root / target).resolve()
        if not target.is_file():
            return f"ERROR: file not found: {path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        numbered = [f"{i:5d} | {lines[i - 1]}" for i in range(s, e + 1)]
        return f"FILE {path} (lines {s}-{e} of {len(lines)}):\n" + "\n".join(numbered)

    def write_file(self, path: str, content: str) -> ExecResult:
        t0 = time.perf_counter()
        target = Path(path)
        if not target.is_absolute():
            target = (self.root / target).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ExecResult(
            command=f"write_file({path})",
            exit_code=0,
            stdout=f"Wrote {len(content)} bytes to {path}",
            stderr="",
            duration_s=time.perf_counter() - t0,
        )

    def create_git_snapshot(self, label: str = "checkpoint") -> Optional[str]:
        if not self.git_is_repo():
            return None
        res = self.run("git rev-parse HEAD", timeout_s=10)
        if res.exit_code != 0:
            return None
        head_sha = res.stdout.strip()
        diff_res = self.run("git diff --binary", timeout_s=20)
        snap_file = self.root / ".git" / f"qt_snap_{label}_{uuid.uuid4().hex[:8]}.patch"
        snap_file.write_text(diff_res.stdout, encoding="utf-8")
        return f"{head_sha}|{snap_file}"

    def rollback_git_snapshot(self, snapshot_token: Optional[str]) -> bool:
        if not snapshot_token or "|" not in snapshot_token:
            return False
        head_sha, snap_patch_str = snapshot_token.split("|", 1)
        r1 = self.run(f"git reset --hard {head_sha}", timeout_s=20)
        r2 = self.run("git clean -fd", timeout_s=20)
        snap_patch = Path(snap_patch_str)
        if snap_patch.is_file() and snap_patch.stat().st_size > 0:
            r3 = self.run(f'git apply "{snap_patch}"', timeout_s=20)
            return r1.exit_code == 0 and r2.exit_code == 0 and r3.exit_code == 0
        return r1.exit_code == 0 and r2.exit_code == 0


class DockerExecSandbox(BaseSandbox):
    """Executes commands inside a live Docker container via `docker exec`."""

    def __init__(self, container_id: str, workdir: str = "/app") -> None:
        self.container_id = container_id
        self.workdir = workdir

    def run(self, command: str, timeout_s: int = 120) -> ExecResult:
        t0 = time.perf_counter()
        docker_cmd = [
            "docker",
            "exec",
            "-w",
            self.workdir,
            self.container_id,
            "bash",
            "-lc",
            command,
        ]
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return ExecResult(
                command=command,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_s=time.perf_counter() - t0,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                command=command,
                exit_code=124,
                stdout=str(exc.stdout or ""),
                stderr=str(exc.stderr or "") + f"\nDocker exec timed out after {timeout_s}s.",
                duration_s=time.perf_counter() - t0,
                timed_out=True,
            )

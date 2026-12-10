"""Fast AST + regex symbol, import, and call-graph repository indexer for QT-Fusion.

Accelerates two AA Coding Agent Index v2.1 pillars:
  - FrontierCode / SWE-bench Pro: instant localization of target symbols, callers, and tests
    in 1 tool call instead of 8-12 blind grep turns.
  - SWE-Atlas-QnA: verbatim `file:start-end` span indexing and call-graph lookup so claims
    are grounded directly in inspected code.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


IGNORE_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "venv",
    ".venv",
    "dist",
    "build",
    "target",
    ".tox",
    ".eggs",
}

CODE_EXTENSIONS: Set[str] = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".rb",
    ".sh",
}

# Lightweight regex symbol patterns for non-Python languages so indexing works with zero native deps.
_NON_PY_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:(?:def|class|function|func|fn|struct|enum|trait|interface|type|impl)\s+)"
    r"([A-Za-z_][A-Za-z0-9_]*)",
)


@dataclass
class SymbolEntry:
    name: str
    qualified_name: str
    kind: str  # "class", "function", "method", "type"
    rel_path: str
    start_line: int
    end_line: int
    signature: str = ""
    calls: List[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"{self.rel_path}:{self.start_line}-{self.end_line}"


class RepoIndex:
    """In-memory structural index over a repository directory."""

    def __init__(self, root: Path, max_files: int = 2000) -> None:
        self.root = Path(root).resolve()
        self.max_files = max_files
        self.files: List[str] = []
        self.symbols: List[SymbolEntry] = []
        self.by_name: Dict[str, List[SymbolEntry]] = {}
        self.callers: Dict[str, Set[str]] = {}  # callee_name -> set of caller qualified_names
        self._build()

    def _iter_source_files(self) -> List[Path]:
        found: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith("."))
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                if p.suffix.lower() in CODE_EXTENSIONS:
                    found.append(p)
                    if len(found) >= self.max_files:
                        return found
        return found

    def _build(self) -> None:
        for path in self._iter_source_files():
            rel = path.relative_to(self.root).as_posix()
            self.files.append(rel)
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if path.suffix.lower() == ".py":
                self._index_python(rel, text)
            else:
                self._index_regex(rel, text)

        for sym in self.symbols:
            self.by_name.setdefault(sym.name, []).append(sym)
            for callee in sym.calls:
                self.callers.setdefault(callee, set()).add(f"{sym.qualified_name} ({sym.citation})")

    def _index_python(self, rel_path: str, source: str) -> None:
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError:
            self._index_regex(rel_path, source)
            return

        lines = source.splitlines()

        def extract_calls(node: ast.AST) -> List[str]:
            seen: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        seen.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        seen.add(sub.func.attr)
            return sorted(seen)

        def visit_body(nodes: Sequence[ast.stmt], prefix: str = "") -> None:
            for node in nodes:
                if isinstance(node, ast.ClassDef):
                    qname = f"{prefix}.{node.name}" if prefix else node.name
                    start = getattr(node, "lineno", 1)
                    end = getattr(node, "end_lineno", start)
                    sig = lines[start - 1].strip() if 0 <= start - 1 < len(lines) else f"class {node.name}"
                    self.symbols.append(
                        SymbolEntry(
                            name=node.name,
                            qualified_name=qname,
                            kind="class",
                            rel_path=rel_path,
                            start_line=start,
                            end_line=end,
                            signature=sig[:160],
                            calls=[],
                        )
                    )
                    visit_body(node.body, prefix=qname)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{prefix}.{node.name}" if prefix else node.name
                    kind = "method" if prefix else "function"
                    start = getattr(node, "lineno", 1)
                    end = getattr(node, "end_lineno", start)
                    sig = lines[start - 1].strip() if 0 <= start - 1 < len(lines) else f"def {node.name}"
                    self.symbols.append(
                        SymbolEntry(
                            name=node.name,
                            qualified_name=qname,
                            kind=kind,
                            rel_path=rel_path,
                            start_line=start,
                            end_line=end,
                            signature=sig[:160],
                            calls=extract_calls(node),
                        )
                    )
                elif not prefix and isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name) and len(tgt.id) >= 3 and (tgt.id.isupper() or "_" in tgt.id):
                            start = getattr(node, "lineno", 1)
                            end = getattr(node, "end_lineno", start)
                            sig = lines[start - 1].strip() if 0 <= start - 1 < len(lines) else tgt.id
                            self.symbols.append(
                                SymbolEntry(
                                    name=tgt.id,
                                    qualified_name=tgt.id,
                                    kind="constant",
                                    rel_path=rel_path,
                                    start_line=start,
                                    end_line=end,
                                    signature=sig[:160],
                                    calls=[],
                                )
                            )

        visit_body(tree.body)

    def _index_regex(self, rel_path: str, source: str) -> None:
        for idx, line in enumerate(source.splitlines(), start=1):
            m = _NON_PY_DEF_RE.match(line)
            if m:
                name = m.group(1)
                self.symbols.append(
                    SymbolEntry(
                        name=name,
                        qualified_name=name,
                        kind="symbol",
                        rel_path=rel_path,
                        start_line=idx,
                        end_line=idx,
                        signature=line.strip()[:160],
                    )
                )

    def search_symbols(self, query: str, limit: int = 20) -> List[SymbolEntry]:
        q = query.strip().lower()
        if not q:
            return self.symbols[:limit]
        tokens = [t for t in re.split(r"[^a-z0-9_]+", q) if len(t) >= 2]
        scored: List[Tuple[int, SymbolEntry]] = []
        for sym in self.symbols:
            name_l = sym.name.lower()
            qname_l = sym.qualified_name.lower()
            path_l = sym.rel_path.lower()
            score = 0
            if name_l == q or qname_l == q:
                score += 100
            elif q in name_l:
                score += 50
            elif q in qname_l:
                score += 35
            elif q in path_l:
                score += 20
            for tok in tokens:
                if tok == name_l:
                    score += 30
                elif tok in qname_l:
                    score += 12
                elif tok in path_l:
                    score += 6
            if score > 0:
                scored.append((score, sym))
        scored.sort(key=lambda x: (-x[0], x[1].rel_path, x[1].start_line))
        return [s for _, s in scored[:limit]]

    def find_callers(self, symbol_name: str, limit: int = 20) -> List[str]:
        return sorted(self.callers.get(symbol_name, set()))[:limit]

    def read_span(self, rel_path: str, start_line: int = 1, end_line: int = 120) -> str:
        target = (self.root / rel_path).resolve()
        if not str(target).startswith(str(self.root)):
            return f"ERROR: path escapes repository root: {rel_path}"
        if not target.is_file():
            return f"ERROR: file not found: {rel_path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        numbered = [f"{i:5d} | {lines[i - 1]}" for i in range(s, e + 1)]
        return f"FILE {rel_path} (lines {s}-{e} of {len(lines)}):\n" + "\n".join(numbered)

    def repo_map(self, max_files: int = 40, max_symbols_per_file: int = 8) -> str:
        by_file: Dict[str, List[SymbolEntry]] = {}
        for s in self.symbols:
            by_file.setdefault(s.rel_path, []).append(s)
        out: List[str] = [f"Repository map ({len(self.files)} code files, {len(self.symbols)} symbols):"]
        for rel in self.files[:max_files]:
            syms = by_file.get(rel, [])
            if syms:
                brief = ", ".join(f"{s.qualified_name}:{s.start_line}" for s in syms[:max_symbols_per_file])
                suffix = f" (+{len(syms) - max_symbols_per_file} more)" if len(syms) > max_symbols_per_file else ""
                out.append(f"  - {rel}: {brief}{suffix}")
            else:
                out.append(f"  - {rel}")
        if len(self.files) > max_files:
            out.append(f"  ... (+{len(self.files) - max_files} more files)")
        return "\n".join(out)

    def relevant_context_for_prompt(
        self,
        prompt: str,
        *,
        max_symbols: int = 20,
        max_files: int = 14,
    ) -> str:
        """Build a prompt-guided repo map prioritizing exact files & symbols referenced in the task."""
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "what", "which", "when", "does",
            "into", "must", "only", "exact", "file", "files", "line", "lines", "code", "repo",
            "repository", "read", "inspect", "answer", "citations", "return", "returns", "should",
            "false", "true", "none", "test", "tests", "using", "based", "every", "both", "have",
        }
        # Extract high-signal code identifiers: backticked tokens, snake_case, UPPER_CASE, CamelCase, filenames
        raw_terms: List[str] = []
        for m in re.findall(r"`([^`\n]{2,80})`", prompt):
            raw_terms.append(m.strip())
        for m in re.findall(r"\b[A-Za-z_][A-Za-z0-9_./-]{2,}\b", prompt):
            if ("_" in m or "/" in m or "." in m or any(c.isupper() for c in m[1:]) or m.isupper()):
                raw_terms.append(m)

        seen_terms: Set[str] = set()
        terms: List[str] = []
        for t in raw_terms:
            tl = t.strip("`'\".,:;()[]{}").lower()
            if len(tl) < 3 or tl in stop or tl in seen_terms:
                continue
            seen_terms.add(tl)
            terms.append(t.strip("`'\".,:;()[]{}"))

        matched_files: List[Tuple[int, str]] = []
        for rel in self.files:
            rel_l = rel.lower()
            score = 0
            for t in terms:
                tl = t.lower()
                if rel_l.endswith(tl) or tl in rel_l:
                    score += 20 if ("." in tl or "/" in tl or "_" in tl) else 8
            if score > 0:
                matched_files.append((score, rel))
        matched_files.sort(key=lambda x: (-x[0], x[1]))

        sym_scores: Dict[Tuple[str, int, str], Tuple[int, SymbolEntry]] = {}
        for t in terms[:24]:
            for sym in self.search_symbols(t, limit=8):
                key = (sym.rel_path, sym.start_line, sym.qualified_name)
                prev = sym_scores.get(key, (0, sym))[0]
                bonus = 30 if sym.name.lower() == t.lower() else 12
                sym_scores[key] = (prev + bonus, sym)

        ranked_syms = sorted(
            sym_scores.values(),
            key=lambda x: (-x[0], x[1].rel_path, x[1].start_line),
        )[:max_symbols]

        lines: List[str] = [f"Repository overview ({len(self.files)} code files, {len(self.symbols)} indexed symbols):"]
        if matched_files:
            lines.append("Top prompt-matched files:")
            for _, rel in matched_files[:max_files]:
                lines.append(f"  - {rel}")
        if ranked_syms:
            lines.append("Top prompt-matched symbols (exact file:line):")
            for _, s in ranked_syms:
                lines.append(f"  - [{s.kind}] {s.qualified_name} @ {s.citation} :: {s.signature}")
        if not matched_files and not ranked_syms:
            return self.repo_map(max_files=min(35, max_files * 2))
        return "\n".join(lines)

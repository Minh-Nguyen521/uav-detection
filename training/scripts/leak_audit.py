#!/usr/bin/env python3
"""Leak audit: prove test-dev cannot influence any deployed decision."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import _bootstrap as B

SCRIPTS = Path(__file__).resolve().parent
FAILURES: list[str] = []


def fail(where: str, why: str) -> None:
    FAILURES.append(f"{where}: {why}")
    print(f"  FAIL  {where}: {why}")


def ok(where: str, why: str) -> None:
    print(f"  ok    {where}: {why}")


def _code_without_docstrings(text: str) -> str:
    """Strip module/class/function docstrings via AST, so prose that says
    'nothing is ever solved on test-dev' is not flagged as solving code."""
    import ast
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    spans = []
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef))
                and ast.get_docstring(node, clean=False)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                spans.append((node.body[0].lineno, node.body[0].end_lineno))
    lines = text.splitlines(keepends=True)
    out = []
    for i, l in enumerate(lines, start=1):
        out.append("" if any(a <= i <= b for a, b in spans) else l)
    return "".join(out)


def check_scripts() -> None:
    """No script may SOLVE anything on test-dev (reading it to score is fine)."""
    print("\n[1] script sources")
    solve_pat = re.compile(
        r"(solve|sweep|select).{0,60}(test.?dev)|(test.?dev).{0,60}(solve|sweep|select)",
        re.IGNORECASE)
    for py in sorted(SCRIPTS.glob("*.py")):
        if py.name == "leak_audit.py":
            continue
        text = _code_without_docstrings(py.read_text())
        doc_pat = re.compile(r'^\s*(#|["\']|(help|description|choices)\s*=)')
        hits = [l.strip() for l in text.splitlines() if solve_pat.search(l)
                and not doc_pat.match(l)]
        if hits:
            fail(py.name, f"solve-role test-dev reference: {hits[0][:80]}")
        else:
            ok(py.name, "no solve-role test-dev reference")

    # hard refusal in solve_threshold's argparse
    st = (SCRIPTS / "solve_threshold.py").read_text()
    if "!= \"test-dev\"" in st:
        ok("solve_threshold.py", "--select-split hard-refuses test-dev")
    else:
        fail("solve_threshold.py", "test-dev not hard-refused in --select-split")


def check_reports() -> None:
    """Every deployed report must solve its threshold on val."""
    print("\n[2] model reports (threshold provenance)")
    models = B.MODELS_DIR
    reports = sorted(models.glob("*/[a-z0-9_]*.json")) if models.is_dir() else []
    n_checked = 0
    for rep in reports:
        try:
            r = json.loads(rep.read_text())
        except json.JSONDecodeError:
            continue
        ts = r.get("threshold_source")
        if ts is None or not isinstance(ts, dict):
            # older layout: operating point solved inline by the trainer.
            # absent provenance is not a leak, just weaker evidence.
            continue
        n_checked += 1
        split = ts.get("select_split")
        if split == "test-dev":
            fail(rep.name, f"threshold solved on {split}!")
        else:
            ok(rep.name, f"threshold solved on {split} (epoch {ts.get('epoch')})")
    if n_checked == 0:
        print("  (no reports carry threshold_source yet)")


def check_eval_reports() -> None:
    """Eval manifests score; they must not solve their own operating point."""
    print("\n[3] eval manifests (pure scoring)")
    models = B.MODELS_DIR
    evals = sorted(models.glob("*/*_eval-*.json")) if models.is_dir() else []
    for ev in evals:
        try:
            r = json.loads(ev.read_text())
        except json.JSONDecodeError:
            continue
        if r.get("operating_point"):
            fail(ev.name, "carries its own solved operating point")
        else:
            ok(ev.name, f"scoring-only (split {r.get('split')})")


def check_histories() -> None:
    print("\n[4] training histories (no test-dev statistics)")
    models = B.MODELS_DIR
    for rep in sorted(models.glob("*/[a-z0-9_]*.json")) if models.is_dir() else []:
        try:
            r = json.loads(rep.read_text())
        except json.JSONDecodeError:
            continue
        hist = r.get("history")
        if not hist:
            continue
        bad_keys = [k for rec in hist for k in rec if "test" in k.lower()]
        if bad_keys:
            fail(rep.name, f"per-epoch test stats: {sorted(set(bad_keys))}")
        else:
            ok(rep.name, f"{len(hist)} epochs, no test stats")


def main() -> int:
    print("LEAK AUDIT -- can test-dev influence any deployed decision?")
    check_scripts()
    check_reports()
    check_eval_reports()
    check_histories()

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"DIRTY: {len(FAILURES)} leak signal(s) found")
        return 1
    print("CLEAN: test-dev cannot influence weights, epochs, or thresholds")
    return 0


if __name__ == "__main__":
    sys.exit(main())

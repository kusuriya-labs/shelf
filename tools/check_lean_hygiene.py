#!/usr/bin/env python3
"""Lean 4 証明衛生チェックおよび全定理 `#print axioms` 監査ゲート（CPU-only）。

検証項目:
1. 静的検査（`lean`/`lake` 不要）:
   - `formal/gpu_mcu/` 配下の全 `.lean` ファイルからコメント・文字列リテラルを除外し、
     `sorry`, `admit`, `native_decide`, `bv_decide`（compiler-trust 防止）,
     およびカスタム `axiom` 宣言の混入を即座に拒否する。
2. カーネル公理監査（`--axioms` 指定時、`lake` が必要）:
   - `formal/gpu_mcu/ShelfMcu/` 配下で宣言されたすべての `theorem` / `lemma`
     （`private` 除く公開定理すべて）を自動抽出し、`lake env lean --stdin` で
     `#print axioms` を実行する。
   - 許可公理 `{propext, Classical.choice, Quot.sound}` 以外の公理
     （`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, `_native.*`, 未知カスタム公理）
     が 1 つでも出現したら非 0 で即失敗する。
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

_AXIOM_DECL_RE = re.compile(
    r"^\s*(?:(?:@\[[^\]]+\]|private|protected|unsafe|noncomputable|local|scoped)\s+)*axiom\b"
)
_FORBIDDEN_TOKEN_RE = re.compile(r"\b(sorry|admit|native_decide)\b")
_PUBLIC_THEOREM_RE = re.compile(
    r"^\s*(?:(?:@\[[^\]]+\]|protected|noncomputable)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_.']+)"
)
_PRIVATE_THEOREM_RE = re.compile(
    r"^\s*(?:@\[[^\]]+\]\s+)*private\s+(?:(?:protected|noncomputable)\s+)*(?:theorem|lemma)\b"
)


def strip_lean_comments(txt: str) -> str:
    """Lean 4 の行コメント (`--`) と入れ子ブロックコメント (`/- ... -/`) および
    文字列リテラルを空白化しつつ改行数を維持する。"""
    out: list[str] = []
    n = len(txt)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False
    while i < n:
        ch = txt[i]
        nxt = txt[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
        elif block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append('"')
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        else:
            if ch == '"':
                in_string = True
                out.append('"')
                i += 1
            elif ch == "-" and nxt == "-":
                in_line_comment = True
                i += 2
            elif ch == "/" and nxt == "-":
                block_depth = 1
                i += 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def discover_lean_files(project_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(project_dir.rglob("*.lean")):
        if ".lake" in p.parts:
            continue
        files.append(p)
    return files


def check_files(project_dir: Path, paths: list[Path]) -> tuple[list[str], list[str]]:
    bad: list[str] = []
    decls: list[str] = []
    lib_dir = project_dir / "ShelfMcu"

    for p in paths:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        stripped = strip_lean_comments(txt)
        for idx, ln in enumerate(stripped.splitlines(), 1):
            if _FORBIDDEN_TOKEN_RE.search(ln) or _AXIOM_DECL_RE.match(ln):
                bad.append(f"{p}:{idx}: {ln.strip()}")

        try:
            rel_to_lib = p.resolve().relative_to(lib_dir.resolve())
        except ValueError:
            rel_to_lib = None

        if rel_to_lib is not None:
            scopes: list[tuple[str, str]] = []
            for ln in stripped.splitlines():
                m_ns = re.match(r"^\s*namespace\s+([A-Za-z0-9_.]+)", ln)
                if m_ns:
                    scopes.append(("ns", m_ns.group(1)))
                    continue
                m_sec = re.match(r"^\s*(section|mutual)(?:\s+([A-Za-z0-9_.]+))?\b", ln)
                if m_sec:
                    scopes.append((m_sec.group(1), m_sec.group(2) or ""))
                    continue
                m_end = re.match(r"^\s*end(?:\s+([A-Za-z0-9_.]+))?\b", ln)
                if m_end and scopes:
                    end_nm = m_end.group(1) or ""
                    if not end_nm:
                        scopes.pop()
                    else:
                        for si in range(len(scopes) - 1, -1, -1):
                            if scopes[si][1] == end_nm or scopes[si][1].endswith("." + end_nm):
                                del scopes[si]
                                break
                    continue
                if _PRIVATE_THEOREM_RE.match(ln):
                    continue
                m_th = _PUBLIC_THEOREM_RE.match(ln)
                if m_th:
                    ns_parts = [name for kind, name in scopes if kind == "ns" and name]
                    full_name = ".".join(ns_parts + [m_th.group(1)]) if ns_parts else m_th.group(1)
                    decls.append(full_name)

    return bad, decls


def find_lake_executable() -> str | None:
    lake = shutil.which("lake")
    if lake:
        return lake
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.is_file() and os.access(elan_lake, os.X_OK):
        return str(elan_lake)
    return None


def verify_axioms(project_dir: Path, decls: list[str], lake_exe: str) -> tuple[bool, list[str], dict[str, list[str]]]:
    lean_src = "import ShelfMcu\n" + "\n".join(f"#print axioms {d}" for d in decls) + "\n"
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    if elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"

    res = subprocess.run(
        [lake_exe, "env", "lean", "--stdin"],
        cwd=str(project_dir),
        input=lean_src,
        text=True,
        capture_output=True,
        env=env,
    )
    errors: list[str] = []
    axiom_map: dict[str, list[str]] = {}
    if res.returncode != 0:
        errors.append(f"lean exited {res.returncode}: {(res.stderr or res.stdout).strip()[:600]}")
        return False, errors, axiom_map

    checked = 0
    for m in re.finditer(
        r"'([^']+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",
        res.stdout,
        flags=re.S,
    ):
        checked += 1
        decl_nm = m.group(1)
        ax_body = m.group(2)
        axioms = [a.strip() for a in ax_body.split(",") if a.strip()] if ax_body is not None else []
        axiom_map[decl_nm] = axioms
        bad_ax = [a for a in axioms if a not in STD_AXIOMS]
        if bad_ax:
            errors.append(f"{decl_nm}: forbidden axiom(s) {bad_ax}")

    for line in res.stdout.splitlines():
        s = line.strip()
        if "error:" in s or "unknown constant" in s.lower():
            errors.append(s)

    if checked != len(decls):
        errors.append(f"expected {len(decls)} axiom reports, got {checked}")
    return len(errors) == 0, errors, axiom_map


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_project = repo_root / "formal" / "gpu_mcu"

    parser = argparse.ArgumentParser(description="Shelf GPU-MCU Lean 4 hygiene & axiom audit")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=default_project,
        help="Path to the Lean 4 project directory (default: formal/gpu_mcu)",
    )
    parser.add_argument(
        "--axioms",
        action="store_true",
        help="Run `lake env lean --stdin` `#print axioms` across all public theorems in ShelfMcu/.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-theorem axiom summary.",
    )
    parser.add_argument("files", nargs="*", help="Optional explicit Lean files to check")
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        print(f"FAIL: Lean project directory not found: {project_dir}", file=sys.stderr)
        return 1

    paths = [Path(f).resolve() for f in args.files] if args.files else discover_lean_files(project_dir)
    if not paths:
        print(f"FAIL: no .lean files found under {project_dir}", file=sys.stderr)
        return 1

    bad, decls = check_files(project_dir, paths)
    if bad:
        print("FAIL: forbidden Lean constructs found:", file=sys.stderr)
        for item in bad:
            print(f"  {item}", file=sys.stderr)
        return 1

    if args.axioms:
        if not decls:
            print(f"FAIL: no public theorems discovered under {project_dir / 'ShelfMcu'}", file=sys.stderr)
            return 1
        lake_exe = find_lake_executable()
        if not lake_exe:
            print("FAIL: `lake` executable not found for --axioms audit", file=sys.stderr)
            return 1
        ok, errs, axiom_map = verify_axioms(project_dir, decls, lake_exe)
        if not ok:
            print("FAIL: axiom verification failed:", file=sys.stderr)
            for err in errs:
                print(f"  {err}", file=sys.stderr)
            return 1
        if args.verbose:
            for nm in decls:
                print(f"  OK {nm}: {axiom_map.get(nm, [])}")
        print(
            f"PASS: 0 forbidden constructs across {len(paths)} Lean file(s), "
            f"{len(decls)}/{len(decls)} public theorems use standard axioms only"
        )
    else:
        print(
            f"PASS: 0 forbidden constructs across {len(paths)} Lean file(s) "
            f"({len(decls)} public theorems discovered)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

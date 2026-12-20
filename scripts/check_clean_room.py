#!/usr/bin/env python3
"""Verify clean-room and public hygiene rules across tracked files or commit messages."""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[1]

TRACKED_PREFIXES = (
    "crates/",
    "bench/",
    "specs/",
    "fuzz/",
    "scripts/",
    ".github/",
    ".agents/",
)

SKIP_JARGON_PATHS = frozenset(
    {
        "docs/refactor-plan.md",
        "scripts/check_clean_room.py",
    }
)


def _j(*parts: str) -> str:
    return "".join(parts)


# Store forbidden pattern fragments split across tuples so this scanner contains
# no literal restricted tokens and can safely scan itself.
PATH_LITERALS: tuple[tuple[str, str, bool], ...] = (
    ("local unix home path", _j("/ho", "me/"), False),
    ("local macOS home path", _j("/Use", "rs/"), False),
    ("local Windows user path", _j("C:", "\\Use", "rs\\"), True),
    ("local Windows user path", _j("C:", "/Use", "rs/"), True),
    ("local scratch path", _j("/tmp/", "agy-", "solver"), False),
)

AI_LITERALS: tuple[tuple[str, str], ...] = (
    ("AI session trailer", _j("Cla", "ude-Ses", "sion:")),
    ("AI session URL", _j("cla", "ude.a", "i/")),
    ("AI vendor domain", _j("anth", "ropic.", "com")),
    ("AI vendor domain", _j("ope", "nai.", "com")),
)

JARGON_LITERALS: tuple[tuple[str, str], ...] = (
    ("internal planning jargon", _j("Option ", "A-Full")),
    ("internal planning jargon", _j("Option ", "A-Lite")),
    ("internal planning jargon", _j("arch", "/v2")),
    ("internal planning jargon", _j("arch", "-v2")),
)

SOLVER_NAMES: tuple[str, ...] = (
    _j("gur", "obi"),
    _j("cp", "lex"),
    _j("xp", "ress"),
    _j("mos", "ek"),
    _j("hig", "hs"),
    _j("sc", "ip"),
    _j("sop", "lex"),
    _j("pap", "ilo"),
    _j("zim", "pl"),
    _j("cb", "c"),
    _j("cl", "p"),
    _j("coi", "n-or"),
    _j("coi", "nor"),
    _j("gl", "pk"),
    _j("or-", "tools"),
    _j("ort", "ools"),
    _j("qso", "pt_ex"),
    _j("qso", "pt"),
    _j("symp", "hony"),
    _j("bon", "min"),
    _j("cou", "enne"),
    _j("ipo", "pt"),
    _j("cuo", "pt"),
    _j("cup", "dlp"),
    _j("pd", "lp"),
    _j("lin", "do"),
    _j("kni", "tro"),
    _j("bar", "on"),
    _j("octe", "ract"),
    _j("co", "pt"),
    _j("mind", "opt"),
    _j("mip", "cl"),
    _j("ec", "os"),
    _j("clara", "bel"),
    _j("os", "qp"),
    _j("mino", "taur"),
    _j("anti", "gone"),
)

SOLVER_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in SOLVER_NAMES) + r")\b",
    re.IGNORECASE,
)

MILESTONE_LOWER_RE = re.compile(
    r"\b" + _j("r", r"(?:1[1-9]|2[0-9])") + r"\b(?!-)",
)

MILESTONE_CASEFOLD_RE = re.compile(
    r"\b(?:"
    + _j("r", r"(?:1[0-9]|2[0-9])[a-z]+")
    + "|"
    + _j("r", r"(?:1[0-9]|2[0-9])-[a-z0-9-]+")
    + "|"
    + _j("wt", r"-[0-9]+")
    + r")\b",
    re.IGNORECASE,
)


def scan_text(
    origin: str, text: str, *, check_jargon: bool = True
) -> list[tuple[str, int, str]]:
    """Return `(origin, 1-based line, message)` violations found in `text`."""
    violations: list[tuple[str, int, str]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        lower = line.lower()
        for label, needle, case_insensitive in PATH_LITERALS:
            haystack = lower if case_insensitive else line
            target = needle.lower() if case_insensitive else needle
            if target in haystack:
                violations.append((origin, line_no, f"{label} `{needle}`"))
        for label, needle in AI_LITERALS:
            if needle.lower() in lower:
                violations.append((origin, line_no, f"{label} `{needle}`"))
        if check_jargon:
            for label, needle in JARGON_LITERALS:
                if needle.lower() in lower:
                    violations.append((origin, line_no, f"{label} `{needle}`"))
        for match in SOLVER_RE.finditer(line):
            violations.append(
                (origin, line_no, f"external solver name `{match.group(0)}`")
            )
        for regex in (MILESTONE_LOWER_RE, MILESTONE_CASEFOLD_RE):
            for match in regex.finditer(line):
                violations.append(
                    (origin, line_no, f"internal milestone/pass code `{match.group(0)}`")
                )
    return violations


def should_scan_path(rel_path: str) -> bool:
    """Return True if a repository-relative tracked path is within clean-room scan scope."""
    if rel_path.startswith(TRACKED_PREFIXES):
        return True
    return "/" not in rel_path and rel_path.endswith(".md")


def list_tracked_files() -> list[pathlib.Path]:
    """Return tracked files matching the clean-room scan scope."""
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=WORKSPACE_ROOT,
        check=True,
        capture_output=True,
    )
    paths: list[pathlib.Path] = []
    for raw_entry in proc.stdout.split(b"\x00"):
        if not raw_entry:
            continue
        rel = raw_entry.decode("utf-8", errors="surrogateescape")
        if should_scan_path(rel):
            paths.append(WORKSPACE_ROOT / rel)
    return sorted(paths)


def scan_tracked_files() -> tuple[int, list[tuple[str, int, str]]]:
    """Scan all scoped tracked files and return `(file_count, violations)`."""
    files = list_tracked_files()
    violations: list[tuple[str, int, str]] = []
    scanned = 0
    for path in files:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        rel = str(path.relative_to(WORKSPACE_ROOT))
        violations.extend(
            scan_text(rel, text, check_jargon=rel not in SKIP_JARGON_PATHS)
        )
    return scanned, violations


def scan_commits(rev_range: str) -> tuple[int, list[tuple[str, int, str]]]:
    """Scan commit messages in `rev_range` and return `(commit_count, violations)`."""
    proc = subprocess.run(
        ["git", "log", "--format=%H%x1f%B%x1e", rev_range],
        cwd=WORKSPACE_ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"git log exited with status {proc.returncode}"
        raise RuntimeError(err)

    violations: list[tuple[str, int, str]] = []
    commit_count = 0
    for record in proc.stdout.split("\x1e"):
        if not record.strip():
            continue
        sha, _, body = record.partition("\x1f")
        sha = sha.strip()
        if not sha:
            continue
        commit_count += 1
        violations.extend(scan_text(f"commit {sha[:12]}", body))
    return commit_count, violations


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check tracked repository files or commit messages for clean-room hygiene."
    )
    parser.add_argument(
        "--commits",
        metavar="REV_RANGE",
        help="Scan commit messages in `git log --format=%%B <REV_RANGE>` instead of tracked files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.commits is not None:
        try:
            count, violations = scan_commits(args.commits)
        except RuntimeError as exc:
            print(f"check_clean_room.py: error: {exc}", file=sys.stderr)
            return 2
        subject = f"{count} commit(s) in `{args.commits}`"
    else:
        count, violations = scan_tracked_files()
        subject = f"{count} tracked file(s)"

    if violations:
        for origin, line_no, msg in violations:
            print(f"{origin}:{line_no}: clean-room violation: {msg}", file=sys.stderr)
        print(
            f"\nFound {len(violations)} clean-room violation(s) across {subject}.",
            file=sys.stderr,
        )
        return 1

    print(f"check_clean_room.py: PASS ({subject} checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

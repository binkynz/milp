#!/usr/bin/env python3
"""Enforce import grouping and forbid non-deterministic hash collections across the workspace."""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib

WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[1]

MOD_DECL_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*(;|\{)"
)
HASH_COLLECTION_RE = re.compile(r"\b(?:HashMap|HashSet)\b")

STD_ROOTS = {"std", "core", "alloc"}
CRATE_LOCAL_ROOTS = {"crate", "super", "self"}
EXEMPT_DERIVE_MACRO_PATHS = frozenset(
    {
        "thiserror::Error",
        "serde::Serialize",
        "serde::Deserialize",
        "clap::Args",
        "clap::Parser",
        "clap::Subcommand",
        "clap::ValueEnum",
    }
)
EXEMPT_MODULE_PATHS = frozenset({"proptest::sample"})
EXEMPT_EXTERNAL_MACROS = frozenset({"libfuzzer_sys::fuzz_target"})
# Monotonic ratchet ceiling for remaining bare non-std type/enum/const/fn imports.
MAX_BARE_NON_STD_IMPORTS = 0

MOD_NAME_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)"
)
TRAIT_NAME_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)"
)
TYPE_NAME_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:struct|enum|type)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
MACRO_NAME_RE = re.compile(r"\bmacro_rules!\s+([A-Za-z_][A-Za-z0-9_]*)")


def discover_workspace_crates() -> dict[str, str]:
    """Auto-discover workspace crate idents from `Cargo.toml` manifests."""
    manifest = tomllib.loads((WORKSPACE_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    ws = manifest.get("workspace", {})
    members = ws.get("members", [])
    excludes = ws.get("exclude", [])

    excluded: set[pathlib.Path] = set()
    for pat in excludes:
        for match in WORKSPACE_ROOT.glob(pat):
            excluded.add(match.resolve())

    crates: dict[str, str] = {}
    for pat in members:
        for match in WORKSPACE_ROOT.glob(pat):
            resolved = match.resolve()
            if not match.is_dir() or resolved in excluded:
                continue
            pkg_toml = match / "Cargo.toml"
            if not pkg_toml.is_file():
                continue
            pkg_data = tomllib.loads(pkg_toml.read_text(encoding="utf-8"))
            pkg_name = pkg_data.get("package", {}).get("name")
            if not pkg_name:
                continue
            lib_name = pkg_data.get("lib", {}).get("name") or pkg_name
            crates[lib_name.replace("-", "_")] = pkg_name

    # Standalone fuzz crate is excluded from the root workspace but uses local
    # crate imports alongside workspace crates (Rule-4 group 3).
    fuzz_toml = WORKSPACE_ROOT / "fuzz" / "Cargo.toml"
    if fuzz_toml.is_file():
        pkg_data = tomllib.loads(fuzz_toml.read_text(encoding="utf-8"))
        pkg_name = pkg_data.get("package", {}).get("name")
        if pkg_name:
            lib_name = pkg_data.get("lib", {}).get("name") or pkg_name
            crates[lib_name.replace("-", "_")] = pkg_name
    return crates


WORKSPACE_CRATES = discover_workspace_crates()


def import_group(root: str) -> int:
    """Return Rule-4 import group index (1=std, 2=external, 3=workspace, 4=crate/super)."""
    if root in STD_ROOTS:
        return 1
    if root in CRATE_LOCAL_ROOTS:
        return 4
    if root in WORKSPACE_CRATES:
        return 3
    return 2


def strip_comments_and_strings(source: str) -> str:
    """Return source with comments and string/byte literals replaced by spaces."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if source.startswith("//", i):
            end = source.find("\n", i)
            if end == -1:
                break
            out.append(" " * (end - i))
            out.append("\n")
            i = end + 1
            continue
        if source.startswith("/*", i):
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if source.startswith("/*", j):
                    depth += 1
                    j += 2
                elif source.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            out.append("".join("\n" if c == "\n" else " " for c in source[i:j]))
            i = j
            continue
        if (ch == "r" or source.startswith("br", i)) and i + 1 < n:
            offset = 2 if source.startswith("br", i) else 1
            k = i + offset
            hashes = 0
            while k < n and source[k] == "#":
                hashes += 1
                k += 1
            if k < n and source[k] == '"':
                closing = '"' + "#" * hashes
                end = source.find(closing, k + 1)
                j = n if end == -1 else end + len(closing)
                out.append('""' + "".join("\n" if c == "\n" else " " for c in source[i + 2 : j]))
                i = j
                continue
        if ch == '"' or source.startswith('b"', i):
            start_q = i + 1 if source.startswith('b"', i) else i
            j = start_q + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                elif source[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append('""' + "".join("\n" if c == "\n" else " " for c in source[i + 2 : j]))
            i = j
            continue
        if ch == "'" or source.startswith("b'", i):
            q_at = i + 1 if source.startswith("b'", i) else i
            if q_at + 2 < n and source[q_at + 1] != "\\" and source[q_at + 2] == "'":
                out.append("' '")
                i = q_at + 3
                continue
            if q_at + 3 < n and source[q_at + 1] == "\\" and source[q_at + 3] == "'":
                out.append("' '")
                i = q_at + 4
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def src_module_path(crate_dir: pathlib.Path, file_path: pathlib.Path) -> list[str]:
    """Return module segments under `src/` relative to crate root."""
    sub = list(file_path.relative_to(crate_dir / "src").parts)
    if sub == ["lib.rs"] or sub == ["main.rs"]:
        return []
    stem = sub[-1][:-3]
    if stem == "mod":
        return sub[:-1]
    return sub[:-1] + [stem]


def test_target_for_file(crate_dir: pathlib.Path, file_path: pathlib.Path) -> tuple[str, list[str]]:
    """Return `(target_key, mod_path)` for an integration test or example file."""
    rel = file_path.relative_to(crate_dir)
    kind = rel.parts[0]  # "tests" or "examples"
    rest = rel.parts[1:]
    if len(rest) == 1:
        stem = rest[0][:-3]
        return (f"{crate_dir.name}::{kind}::{stem}", [])
    stem = rest[0]
    sub = list(rest[1:])
    mod_stem = sub[-1][:-3]
    mod_path = sub[:-1] if mod_stem == "mod" else sub[:-1] + [mod_stem]
    return (f"{crate_dir.name}::{kind}::{stem}", mod_path)


def extract_scoped_use_statements(
    clean_source: str,
    base_mod_path: tuple[str, ...],
) -> list[tuple[int, bool, tuple[str, ...], str]]:
    """Extract `(line_number, is_pub_facade, effective_mod_path, statement_body)`."""
    results: list[tuple[int, bool, tuple[str, ...], str]] = []
    use_re = re.compile(r"(pub(?:\s*\([^)]*\))?\s+)?use\s+")
    brace_depth = 0
    stack: list[tuple[int, str]] = []
    i = 0
    n = len(clean_source)
    line_no = 1
    while i < n:
        ch = clean_source[i]
        if ch == "\n":
            line_no += 1
            i += 1
            continue
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            while stack and stack[-1][0] == brace_depth:
                stack.pop()
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        is_ident_start = i == 0 or clean_source[i - 1] in ";{}\n\r\t "
        if is_ident_start and (clean_source.startswith("mod", i) or clean_source.startswith("pub", i)):
            mm = MOD_DECL_RE.match(clean_source, i)
            if mm:
                name = mm.group(1)
                term = mm.group(2)
                line_no += clean_source[i : mm.end()].count("\n")
                if term == "{":
                    brace_depth += 1
                    stack.append((brace_depth, name))
                i = mm.end()
                continue
        if is_ident_start and (clean_source.startswith("use", i) or clean_source.startswith("pub", i)):
            um = use_re.match(clean_source, i)
            if um:
                vis = um.group(1)
                is_pub_facade = vis is not None and "(" not in vis
                stmt_start = um.end()
                stmt_line = line_no
                eff_mod = base_mod_path + tuple(s[1] for s in stack)
                u_depth = 0
                j = stmt_start
                while j < n:
                    uc = clean_source[j]
                    if uc == "{":
                        u_depth += 1
                    elif uc == "}":
                        u_depth = max(0, u_depth - 1)
                    elif uc == ";" and u_depth == 0:
                        body = clean_source[stmt_start:j]
                        results.append((stmt_line, is_pub_facade, eff_mod, body))
                        line_no += clean_source[i : j + 1].count("\n")
                        i = j + 1
                        break
                    j += 1
                else:
                    i = n
                continue
        i += 1
    return results


def split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            part = text[start:idx].strip()
            if part:
                parts.append(part)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def expand_use_tree(tree_text: str) -> list[tuple[list[str], str | None]]:
    text = tree_text.strip()
    if not text:
        return []
    brace_idx = text.find("{")
    if brace_idx == -1:
        alias: str | None = None
        norm = re.sub(r"\s+", " ", text)
        if " as " in norm:
            raw_path, _, raw_alias = norm.partition(" as ")
            path_str = raw_path.strip()
            alias = raw_alias.strip()
        else:
            path_str = text
        segs = [s.strip() for s in path_str.split("::") if s.strip()]
        return [(segs, alias)]

    prefix = text[:brace_idx].strip()
    if prefix.endswith("::"):
        prefix = prefix[:-2].strip()
    prefix_segs = [s.strip() for s in prefix.split("::") if s.strip()] if prefix else []
    close_idx = text.rfind("}")
    inner = text[brace_idx + 1 : close_idx]
    out: list[tuple[list[str], str | None]] = []
    for item in split_top_level_commas(inner):
        for sub_segs, alias in expand_use_tree(item):
            out.append((prefix_segs + sub_segs, alias))
    return out


def check_import_groups(
    rel: pathlib.Path,
    raw_lines: list[str],
    clean_lines: list[str],
    scoped_uses: list[tuple[int, bool, tuple[str, ...], str]],
) -> list[tuple[pathlib.Path, int, str]]:
    """Enforce Rule-4 4-group ordering and blank-line separators on contiguous import blocks."""
    issues: list[tuple[pathlib.Path, int, str]] = []
    by_mod: dict[tuple[str, ...], list[tuple[int, int, str]]] = {}

    for line_no, is_pub, eff_mod, body in scoped_uses:
        if is_pub:
            continue
        roots = {import_group(segs[0]) for segs, _ in expand_use_tree(body) if segs}
        if not roots:
            continue
        if len(roots) > 1:
            issues.append(
                (rel, line_no, f"mixed Rule-4 import groups in `{body.strip()}`")
            )
            continue
        grp = next(iter(roots))
        by_mod.setdefault(eff_mod, []).append((line_no, grp, body))

    for items in by_mod.values():
        for idx in range(1, len(items)):
            prev_lno, prev_grp, _ = items[idx - 1]
            lno, grp, _ = items[idx]

            p_end = prev_lno - 1
            while p_end < len(clean_lines) and ";" not in clean_lines[p_end]:
                p_end += 1

            is_contiguous = True
            has_blank = False
            for bl_idx in range(p_end + 2, lno):
                clean_s = clean_lines[bl_idx - 1].strip()
                if not clean_s:
                    if raw_lines[bl_idx - 1].strip() == "":
                        has_blank = True
                    continue
                if (
                    clean_s.startswith("#[")
                    or clean_s.startswith("#")
                    or clean_s.startswith("]")
                    or clean_s.startswith("cfg(")
                ):
                    continue
                is_contiguous = False
                break

            if not is_contiguous:
                continue

            if grp < prev_grp:
                issues.append(
                    (
                        rel,
                        lno,
                        f"Rule-4 import order violation: group {grp} appears after group {prev_grp}",
                    )
                )
            elif grp == prev_grp and has_blank:
                issues.append(
                    (
                        rel,
                        lno,
                        f"Rule-4 import violation: blank line splits group {grp} imports",
                    )
                )
            elif grp > prev_grp and not has_blank:
                issues.append(
                    (
                        rel,
                        lno,
                        f"Rule-4 import violation: missing blank line between group {prev_grp} and group {grp}",
                    )
                )

    return issues


def active_workspace_paths() -> list[pathlib.Path]:
    """Return active workspace crate directories from `Cargo.toml`."""
    manifest = tomllib.loads((WORKSPACE_ROOT / "Cargo.toml").read_text())
    ws = manifest.get("workspace", {})
    members = ws.get("members", ["crates/*"])
    excludes = ws.get("exclude", ["fuzz"])

    excluded: set[pathlib.Path] = set()
    for pat in excludes:
        for match in WORKSPACE_ROOT.glob(pat):
            excluded.add(match.resolve())

    included: set[pathlib.Path] = set()
    for pat in members:
        for match in WORKSPACE_ROOT.glob(pat):
            if match.is_dir() and match.resolve() not in excluded:
                included.add(match.resolve())

    crates_root = (WORKSPACE_ROOT / "crates").resolve()
    bench_dir = (WORKSPACE_ROOT / "bench").resolve()
    crate_dirs = sorted(
        p
        for p in included
        if (p.parent == crates_root or p == bench_dir) and (p / "Cargo.toml").is_file()
    )
    return crate_dirs


def collect_bare_non_std_imports(
    parsed_files: list[
        tuple[
            pathlib.Path,
            str,
            pathlib.Path,
            str,
            list[tuple[int, bool, tuple[str, ...], str]],
        ]
    ],
) -> list[tuple[pathlib.Path, int, str]]:
    """Return remaining bare non-`std` type/enum/const/free-fn imports.

    Exempts `std`/`core`/`alloc`, unrestricted `pub use` facades, `as _`,
    single-segment imports, `self`/`*`/`super`, derive macros, workspace
    `macro_rules!`, traits (when not shadowed by a type of the same name), and
    owning module imports.
    """
    src_decl_mods: set[str] = set()
    target_decl_mods: dict[str, set[str]] = {}
    decl_traits: set[str] = set()
    decl_types: set[str] = set()
    decl_macros: set[str] = set()

    for crate_dir, root_key, rs_file, clean, _scoped_uses in parsed_files:
        rel_parts = rs_file.relative_to(crate_dir).parts
        if rel_parts[0] == "src":
            stem = rs_file.stem
            if stem not in ("lib", "main", "mod"):
                src_decl_mods.add(stem)
            for part in rel_parts[1:-1]:
                src_decl_mods.add(part)
            for m in MOD_NAME_RE.finditer(clean):
                src_decl_mods.add(m.group(1))
        else:
            tmods = target_decl_mods.setdefault(root_key, set())
            for m in MOD_NAME_RE.finditer(clean):
                tmods.add(m.group(1))
        for m in TRAIT_NAME_RE.finditer(clean):
            decl_traits.add(m.group(1))
        for m in TYPE_NAME_RE.finditer(clean):
            decl_types.add(m.group(1))
        for m in MACRO_NAME_RE.finditer(clean):
            decl_macros.add(m.group(1))

    hits: list[tuple[pathlib.Path, int, str]] = []
    for crate_dir, root_key, rs_file, _clean, scoped_uses in parsed_files:
        rel = rs_file.relative_to(WORKSPACE_ROOT)
        if "tests/ui" in rel.as_posix():
            continue
        is_src = rs_file.relative_to(crate_dir).parts[0] == "src"
        for line_no, is_pub, _eff_mod, body in scoped_uses:
            if is_pub:
                continue
            for segs, alias in expand_use_tree(body):
                if not segs or segs[0] in STD_ROOTS or len(segs) == 1:
                    continue
                last = segs[-1]
                if last in ("self", "*", "super") or alias == "_":
                    continue
                path = "::".join(segs)
                if (
                    path in EXEMPT_DERIVE_MACRO_PATHS
                    or path in EXEMPT_EXTERNAL_MACROS
                    or path in EXEMPT_MODULE_PATHS
                    or last in decl_macros
                ):
                    continue
                if last in decl_traits and last not in decl_types:
                    continue
                if last.isupper() and len(last) > 1:
                    kind = "const"
                elif last[0].isupper():
                    kind = "type"
                elif last not in src_decl_mods and (
                    is_src or last not in target_decl_mods.get(root_key, ())
                ):
                    kind = "fn"
                else:
                    continue
                suffix = f" as {alias}" if alias else ""
                hits.append(
                    (
                        rel,
                        line_no,
                        f"bare non-std {kind} import `{path}{suffix}`; qualify via owning module",
                    )
                )
    return hits


def main() -> int:
    files_to_check: list[tuple[pathlib.Path, str, list[str], pathlib.Path]] = []
    crate_dirs = active_workspace_paths()
    for crate_dir in crate_dirs:
        src_dir = crate_dir / "src"
        if src_dir.is_dir():
            for rs_file in sorted(src_dir.rglob("*.rs")):
                files_to_check.append(
                    (crate_dir, crate_dir.name, src_module_path(crate_dir, rs_file), rs_file)
                )
        for kind in ("tests", "examples"):
            kdir = crate_dir / kind
            if kdir.is_dir():
                for rs_file in sorted(kdir.rglob("*.rs")):
                    tkey, mod_path = test_target_for_file(crate_dir, rs_file)
                    files_to_check.append((crate_dir, tkey, mod_path, rs_file))

    fuzz_targets_dir = WORKSPACE_ROOT / "fuzz" / "fuzz_targets"
    if fuzz_targets_dir.is_dir():
        for rs_file in sorted(fuzz_targets_dir.glob("*.rs")):
            files_to_check.append(
                (WORKSPACE_ROOT / "fuzz", f"milp-fuzz::{rs_file.stem}", [], rs_file)
            )

    violations: list[tuple[pathlib.Path, int, str]] = []
    parsed_for_bare: list[
        tuple[
            pathlib.Path,
            str,
            pathlib.Path,
            str,
            list[tuple[int, bool, tuple[str, ...], str]],
        ]
    ] = []
    for crate_dir, root_key, mod_path, rs_file in files_to_check:
        raw = rs_file.read_text(encoding="utf-8")
        clean = strip_comments_and_strings(raw)
        clean_lines = clean.splitlines()
        rel = rs_file.relative_to(WORKSPACE_ROOT)

        # Strict determinism ban: zero HashMap / HashSet anywhere in code.
        for line_no, line in enumerate(clean_lines, start=1):
            m = HASH_COLLECTION_RE.search(line)
            if m:
                violations.append(
                    (
                        rel,
                        line_no,
                        f"forbidden non-deterministic collection `{m.group(0)}`; use BTreeMap/BTreeSet, sorted Vec, or dense index table",
                    )
                )

        # Keep 4-group import sanity (leaf imports of workspace crate items are allowed).
        scoped_uses = extract_scoped_use_statements(clean, tuple(mod_path))
        for rel_path, line_no, msg in check_import_groups(
            rel, raw.splitlines(), clean_lines, scoped_uses
        ):
            violations.append((rel_path, line_no, msg))
        parsed_for_bare.append((crate_dir, root_key, rs_file, clean, scoped_uses))

    bare_imports = collect_bare_non_std_imports(parsed_for_bare)
    if len(bare_imports) > MAX_BARE_NON_STD_IMPORTS:
        for rel_path, line_no, msg in bare_imports:
            violations.append((rel_path, line_no, msg))
        violations.append(
            (
                pathlib.Path("scripts/check_imports.py"),
                1,
                f"bare non-std import ratchet regressed: {len(bare_imports)} > {MAX_BARE_NON_STD_IMPORTS}",
            )
        )

    if violations:
        for rel, line_no, msg in violations:
            print(f"{rel}:{line_no}: {msg}")
        print(f"\nFound {len(violations)} import/collection violation(s).", file=sys.stderr)
        return 1

    print(
        f"check_imports.py: PASS ({len(files_to_check)} files checked, "
        f"{len(WORKSPACE_CRATES)} workspace crates discovered, "
        f"bare_non_std_imports={len(bare_imports)}/{MAX_BARE_NON_STD_IMPORTS})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Enforce module-level Rust imports across the workspace."""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib

WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[1]

MOD_DECL_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*(;|\{)"
)

WORKSPACE_CRATES = {
    "milp": "milp",
    "milp_exact": "milp-exact",
    "milp_core": "milp-core",
    "milp_simplex": "milp-simplex",
    "milp_format": "milp-format",
    "milp_mip": "milp-mip",
    "milp_cli": "milp-cli",
    "milp_bench": "bench",
}

STD_ROOTS = {"std", "core", "alloc"}
CRATE_LOCAL_ROOTS = {"crate", "super", "self"}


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


def extract_nested_inline_mods(
    clean_source: str,
    base_mod_path: tuple[str, ...],
    tree: dict[tuple[str, ...], set[str]],
) -> None:
    """Scan inline `mod foo { ... }` blocks and register arbitrarily nested module paths."""
    brace_depth = 0
    stack: list[tuple[int, str]] = []
    i = 0
    n = len(clean_source)
    while i < n:
        ch = clean_source[i]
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
        if (i == 0 or not (clean_source[i - 1].isalnum() or clean_source[i - 1] == "_")) and (
            clean_source.startswith("mod", i) or clean_source.startswith("pub", i)
        ):
            m = MOD_DECL_RE.match(clean_source, i)
            if m:
                name = m.group(1)
                term = m.group(2)
                cur_parent = base_mod_path + tuple(s[1] for s in stack)
                tree.setdefault(cur_parent, set()).add(name)
                if term == "{":
                    brace_depth += 1
                    stack.append((brace_depth, name))
                i = m.end()
                continue
        i += 1


def extract_scoped_use_statements(
    clean_source: str,
    base_mod_path: tuple[str, ...],
) -> list[tuple[int, bool, tuple[str, ...], str]]:
    """Extract `(line_number, is_pub, effective_mod_path, statement_body)`."""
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
                is_pub = um.group(1) is not None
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
                        results.append((stmt_line, is_pub, eff_mod, body))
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


def active_workspace_paths() -> tuple[list[pathlib.Path], bool, bool]:
    """Return `(crate_dirs, include_microbench, include_fuzz)` from `Cargo.toml`."""
    manifest = tomllib.loads((WORKSPACE_ROOT / "Cargo.toml").read_text())
    ws = manifest.get("workspace", {})
    members = ws.get("members", ["crates/*", "microbench"])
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
    include_microbench = (WORKSPACE_ROOT / "microbench").resolve() in included
    fuzz_resolved = (WORKSPACE_ROOT / "fuzz").resolve()
    include_fuzz = fuzz_resolved in included and fuzz_resolved not in excluded
    return crate_dirs, include_microbench, include_fuzz


def build_workspace_trees() -> tuple[
    dict[str, dict[tuple[str, ...], set[str]]],
    dict[str, dict[tuple[str, ...], tuple[str, list[str]]]],
    dict[str, list[tuple[tuple[str, ...], str]]],
]:
    """Collect module children, `pub use ...` aliases, and wildcard module re-exports."""
    trees: dict[str, dict[tuple[str, ...], set[str]]] = {}
    reexports: dict[str, dict[tuple[str, ...], tuple[str, list[str]]]] = {}
    wildcards: dict[str, list[tuple[tuple[str, ...], str]]] = {}

    crate_dirs, include_microbench, include_fuzz = active_workspace_paths()
    all_roots: list[tuple[str, pathlib.Path]] = [(p.name, p) for p in crate_dirs]
    microbench_dir = WORKSPACE_ROOT / "microbench"
    if include_microbench and microbench_dir.is_dir():
        all_roots.append(("milp-microbench", microbench_dir))
    fuzz_dir = WORKSPACE_ROOT / "fuzz"
    if include_fuzz and (fuzz_dir / "fuzz_targets").is_dir():
        all_roots.append(("milp-fuzz", fuzz_dir))

    for crate_key, crate_dir in all_roots:
        tree: dict[tuple[str, ...], set[str]] = {}
        reexp: dict[tuple[str, ...], tuple[str, list[str]]] = {}
        wcards: list[tuple[tuple[str, ...], str]] = []

        src_dir = crate_dir / "src"
        if src_dir.is_dir():
            for rs_file in sorted(src_dir.rglob("*.rs")):
                mod_path = src_module_path(crate_dir, rs_file)
                if mod_path:
                    tree.setdefault(tuple(mod_path[:-1]), set()).add(mod_path[-1])
                clean = strip_comments_and_strings(rs_file.read_text())
                extract_nested_inline_mods(clean, tuple(mod_path), tree)
                for _, is_pub, _, stmt in extract_scoped_use_statements(clean, tuple(mod_path)):
                    if not is_pub:
                        continue
                    for segs, alias in expand_use_tree(stmt):
                        if not segs or segs[0] not in WORKSPACE_CRATES:
                            continue
                        target_crate = WORKSPACE_CRATES[segs[0]]
                        if segs[-1] == "*":
                            # e.g. `pub use milp_exact::*;` inside `exact.rs`
                            if len(segs) == 2:
                                wcards.append((tuple(mod_path), target_crate))
                        else:
                            pub_name = alias or segs[-1]
                            if pub_name == "self" or segs[-1] == "self":
                                continue
                            reexp[(*mod_path, pub_name)] = (target_crate, segs[1:])

        # Register integration test and example targets separately.
        for kind in ("tests", "examples"):
            kdir = crate_dir / kind
            if not kdir.is_dir():
                continue
            for rs_file in sorted(kdir.rglob("*.rs")):
                tkey, mod_path = test_target_for_file(crate_dir, rs_file)
                ttree = trees.setdefault(tkey, {})
                if mod_path:
                    ttree.setdefault(tuple(mod_path[:-1]), set()).add(mod_path[-1])
                clean = strip_comments_and_strings(rs_file.read_text())
                extract_nested_inline_mods(clean, tuple(mod_path), ttree)

        trees[crate_key] = tree
        reexports[crate_key] = reexp
        wildcards[crate_key] = wcards

    return trees, reexports, wildcards


def resolve_module_path(
    target_crate: str,
    segs: list[str],
    trees: dict[str, dict[tuple[str, ...], set[str]]],
    reexports: dict[str, dict[tuple[str, ...], tuple[str, list[str]]]],
    wildcards: dict[str, list[tuple[tuple[str, ...], str]]],
    depth: int = 0,
) -> bool:
    """Return True if `target_crate::segs` names a module (including re-exported modules)."""
    if depth > 6:
        return False
    if not segs:
        return True

    tree = trees.get(target_crate, {})
    reexp = reexports.get(target_crate, {})
    cur: tuple[str, ...] = ()

    for idx, seg in enumerate(segs):
        children = tree.get(cur, set())
        if seg in children:
            cur = (*cur, seg)
            continue

        # Check explicit `pub use other_crate::mod_path as seg`.
        alias_target = reexp.get((*cur, seg))
        if alias_target is not None:
            alt_crate, alt_prefix = alias_target
            return resolve_module_path(
                alt_crate,
                alt_prefix + segs[idx + 1 :],
                trees,
                reexports,
                wildcards,
                depth + 1,
            )

        # Check `pub use other_crate::*;` on `cur`.
        for w_mod, w_crate in wildcards.get(target_crate, []):
            if w_mod == cur and resolve_module_path(
                w_crate,
                segs[idx:],
                trees,
                reexports,
                wildcards,
                depth + 1,
            ):
                return True
        return False

    return True


def main() -> int:
    trees, reexports, wildcards = build_workspace_trees()

    files_to_check: list[tuple[str, list[str], pathlib.Path]] = []
    crate_dirs, include_microbench, include_fuzz = active_workspace_paths()
    for crate_dir in crate_dirs:
        src_dir = crate_dir / "src"
        if src_dir.is_dir():
            for rs_file in sorted(src_dir.rglob("*.rs")):
                files_to_check.append((crate_dir.name, src_module_path(crate_dir, rs_file), rs_file))
        for kind in ("tests", "examples"):
            kdir = crate_dir / kind
            if kdir.is_dir():
                for rs_file in sorted(kdir.rglob("*.rs")):
                    tkey, mod_path = test_target_for_file(crate_dir, rs_file)
                    files_to_check.append((tkey, mod_path, rs_file))

    microbench_dir = WORKSPACE_ROOT / "microbench"
    if include_microbench and microbench_dir.is_dir():
        for rs_file in sorted(microbench_dir.glob("*.rs")):
            files_to_check.append((f"milp-microbench::{rs_file.stem}", [], rs_file))

    fuzz_targets_dir = WORKSPACE_ROOT / "fuzz" / "fuzz_targets"
    if include_fuzz and fuzz_targets_dir.is_dir():
        for rs_file in sorted(fuzz_targets_dir.glob("*.rs")):
            files_to_check.append((f"milp-fuzz::{rs_file.stem}", [], rs_file))

    violations: list[tuple[pathlib.Path, int, str]] = []
    for root_key, mod_path, rs_file in files_to_check:
        raw = rs_file.read_text()
        clean = strip_comments_and_strings(raw)
        scoped_uses = extract_scoped_use_statements(clean, tuple(mod_path))
        rel = rs_file.relative_to(WORKSPACE_ROOT)
        for rel_path, line_no, msg in check_import_groups(
            rel, raw.splitlines(), clean.splitlines(), scoped_uses
        ):
            violations.append((rel_path, line_no, msg))
        for line_no, is_pub, eff_mod_path, stmt in scoped_uses:
            if is_pub:
                continue
            for segs, alias in expand_use_tree(stmt):
                if not segs:
                    continue
                if segs[0] not in {"crate", "super", "self"} and segs[0] not in WORKSPACE_CRATES:
                    continue
                if alias == "_" and segs[-1] != "*":
                    continue
                if segs[-1] == "*":
                    violations.append((rs_file.relative_to(WORKSPACE_ROOT), line_no, "::".join(segs)))
                    continue

                eff = list(segs)
                if eff[-1] == "self":
                    eff.pop()
                if not eff:
                    continue

                root = eff[0]
                rest = eff[1:]
                if root == "crate":
                    target_crate = root_key
                    resolved = rest
                elif root == "super":
                    target_crate = root_key
                    super_count = 1
                    idx = 0
                    while idx < len(rest) and rest[idx] == "super":
                        super_count += 1
                        idx += 1
                    base = list(eff_mod_path)
                    for _ in range(super_count):
                        if base:
                            base.pop()
                    resolved = base + rest[idx:]
                elif root == "self":
                    target_crate = root_key
                    resolved = list(eff_mod_path) + rest
                else:
                    target_crate = WORKSPACE_CRATES[root]
                    resolved = rest

                if not resolve_module_path(target_crate, resolved, trees, reexports, wildcards):
                    pretty = "::".join(segs) + (f" as {alias}" if alias else "")
                    violations.append((rs_file.relative_to(WORKSPACE_ROOT), line_no, pretty))

    if violations:
        for rel, line_no, msg in violations:
            if msg.startswith("Rule-4 ") or msg.startswith("mixed Rule-4"):
                print(f"{rel}:{line_no}: {msg}")
            else:
                print(
                    f"{rel}:{line_no}: leaf/glob internal import `{msg}` violates module-level import rule"
                )
        print(f"\nFound {len(violations)} workspace import violation(s).", file=sys.stderr)
        return 1

    print(f"check_imports.py: PASS ({len(files_to_check)} files checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

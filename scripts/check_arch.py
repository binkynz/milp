#!/usr/bin/env python3
"""Enforce structural architecture rules and monotonic debt ratchets for `milp`."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tomllib

WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[1]
RATCHET_PATH = WORKSPACE_ROOT / "scripts" / "arch-ratchet.toml"

PROD_LINE_CEILING = 700
STRUCT_FIELD_CEILING = 12
SUBSYSTEM_LOC_THRESHOLD = 500

UNPUBLISHED_CRATES = {"milp-cli", "milp-bench", "milp-testkit"}
LIVE_TRAIT_DISPATCH_CHECKS = (
    "ExactLpRelaxation",
    "PresolveRule",
    "CutSeparator",
    "CutSink",
    "PrimalHeuristic",
)
MILP_LP_FORBIDDEN_NORMAL_DEPS = {
    "milp-format",
    "milp-model",
    "milp-presolve",
    "milp-cuts",
    "milp-sym",
    "milp-heur",
    "milp-cert",
    "milp-search",
    "serde",
    "flate2",
    "clap",
    "rayon",
    "tokio",
    "milp-cli",
    "milp-bench",
    "milp-testkit",
}
LEAF_CRATES = (
    "milp-presolve",
    "milp-cuts",
    "milp-sym",
    "milp-heur",
    "milp-cert",
)
ALGORITHMIC_CRATES = (
    "milp-exact",
    "milp-simplex",
    "milp-lp",
    "milp-model",
    "milp-presolve",
    "milp-cuts",
    "milp-sym",
    "milp-heur",
    "milp-cert",
    "milp-search",
)

STRUCT_DECL_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
MOD_HEADER_RE = re.compile(
    r"(?:unsafe\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*[;{]"
)
MOD_DECL_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*(;|\{)"
)
PUB_IN_CRATE_RE = re.compile(r"\bpub\s*\(\s*in\s+crate::([A-Za-z0-9_:]+)\s*\)")
DEBUG_ASSERT_FALSE_RE = re.compile(r"\bdebug_assert!\s*\(\s*false\b")
WALL_CLOCK_NOW_RE = re.compile(r"\b(?:Instant|SystemTime)::now\b")
PUB_VIS_RE = re.compile(r"pub(?:\s*\([^)]*\))?\s+")
WS_RE = re.compile(r"\s+")
PROPTEST_FORBIDDEN_RE = re.compile(
    r"\b(?:ProptestConfig::with_cases|RngSeed::Fixed)\s*\("
)
PUB_USE_SUPER_RE = re.compile(r"\bpub\s+use\s+super::")
TRYBUILD_COMPILE_FAIL_RE = re.compile(r'\.compile_fail\(\s*"([^"]+)"\s*\)')
SKILL_TABLE_RE = re.compile(r"\.agents/skills/([A-Za-z0-9_-]+)/SKILL\.md")
TEST_ATTR_RE = re.compile(r"#\s*\[\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*test\s*\]")
ATTR_START_RE = re.compile(r"#\s*!?\s*\[")
DEAD_CODE_LINT_HEAD_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:allow|expect)\s*\(")
DEAD_CODE_KW_RE = re.compile(r"\bdead_code\b")
IMPL_KW_RE = re.compile(r"\bimpl\b")
FOR_KW_RE = re.compile(r"\bfor\b")
USE_STMT_RE = re.compile(r"(?:pub(?:\s*\([^)]*\))?\s+)?use\s+[^;]*;")


def strip_comments_and_strings(source: str, preserve_strings: bool = False) -> str:
    """Replace Rust comments (and optionally string literals) with spaces, keeping newlines."""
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
                if preserve_strings:
                    out.append(source[i:j])
                else:
                    out.append(
                        '""'
                        + "".join("\n" if c == "\n" else " " for c in source[i + 2 : j])
                    )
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
            if preserve_strings:
                out.append(source[i:j])
            else:
                out.append(
                    '""'
                    + "".join("\n" if c == "\n" else " " for c in source[i + 2 : j])
                )
            i = j
            continue
        if ch == "'" or source.startswith("b'", i):
            q_at = i + 1 if source.startswith("b'", i) else i
            if q_at + 2 < n and source[q_at + 1] != "\\" and source[q_at + 2] == "'":
                out.append(source[i : q_at + 3] if preserve_strings else "' '")
                i = q_at + 3
                continue
            if q_at + 3 < n and source[q_at + 1] == "\\" and source[q_at + 3] == "'":
                out.append(source[i : q_at + 4] if preserve_strings else "' '")
                i = q_at + 4
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching `close_ch` for `open_ch` at `start`, or -1."""
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def is_test_filename(path: pathlib.Path) -> bool:
    """Return True for dedicated unit-test files under `src/`."""
    if path.name == "tests.rs" or path.name.endswith("_tests.rs"):
        return True
    return "tests" in path.parts[path.parts.index("src") + 1 : -1] if "src" in path.parts else False


def match_mod_after_attr(text: str, pos: int) -> int | None:
    """Linear-time check for optional attrs/visibility followed by `mod <name> {` or `;`."""
    n = len(text)
    i = pos
    while i < n:
        wm = WS_RE.match(text, i)
        if wm:
            i = wm.end()
            continue
        if text[i] == "#":
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] == "[":
                close = find_matching_delim(text, j, "[", "]")
                if close == -1:
                    return None
                i = close + 1
                continue
            return None
        pm = PUB_VIS_RE.match(text, i)
        if pm:
            i = pm.end()
            continue
        break
    mm = MOD_HEADER_RE.match(text, i)
    return mm.end() if mm else None


def mask_cfg_test_mods(clean: str) -> tuple[str, list[tuple[int, int]]]:
    """Mask top-level `#[cfg(test)] mod ... { ... }` blocks and return their byte ranges."""
    chars = list(clean)
    spans: list[tuple[int, int]] = []
    brace_depth = 0
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if brace_depth == 0 and ch == "#":
            m = CFG_TEST_RE.match(clean, i)
            if m:
                end_pos = match_mod_after_attr(clean, m.end())
                if end_pos is not None:
                    if clean[end_pos - 1] == "{":
                        close_idx = find_matching_delim(clean, end_pos - 1, "{", "}")
                        span_end = n if close_idx == -1 else close_idx + 1
                    else:
                        span_end = end_pos
                    spans.append((m.start(), span_end))
                    for k in range(m.start(), span_end):
                        if chars[k] != "\n":
                            chars[k] = " "
                    i = span_end
                    continue
        i += 1
    return "".join(chars), spans


def count_prod_lines(raw: str, spans: list[tuple[int, int]]) -> int:
    """Count lines in `raw` excluding line spans covered by `#[cfg(test)] mod ...` blocks."""
    total_lines = len(raw.splitlines())
    if not spans:
        return total_lines
    excluded: set[int] = set()
    # Map character offsets to 0-based line indices.
    for start, end in spans:
        first_line = raw.count("\n", 0, start)
        last_line = raw.count("\n", 0, max(start, end - 1))
        for lno in range(first_line, last_line + 1):
            excluded.add(lno)
    return max(0, total_lines - len(excluded))


def count_struct_fields(body: str) -> int:
    """Count top-level named field declarations inside a struct `{ ... }` body."""
    i = 0
    n = len(body)
    # Strip attributes `#[...]` respecting bracket nesting.
    stripped: list[str] = []
    while i < n:
        if body[i] == "#":
            j = i + 1
            while j < n and body[j].isspace():
                j += 1
            if j < n and body[j] == "[":
                close = find_matching_delim(body, j, "[", "]")
                if close != -1:
                    stripped.append(" ")
                    i = close + 1
                    continue
        stripped.append(body[i])
        i += 1
    text = "".join(stripped)

    fields = 0
    depth_brace = 0
    depth_paren = 0
    depth_bracket = 0
    depth_angle = 0
    seg_start = 0
    for idx, ch in enumerate(text):
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif ch == "<":
            depth_angle += 1
        elif ch == ">":
            # Ignore `->` return-type arrows.
            if idx == 0 or text[idx - 1] != "-":
                depth_angle = max(0, depth_angle - 1)
        elif ch == "," and (depth_brace == depth_paren == depth_bracket == depth_angle == 0):
            if ":" in text[seg_start:idx]:
                fields += 1
            seg_start = idx + 1
    tail = text[seg_start:].strip()
    if tail and ":" in tail:
        fields += 1
    return fields


def find_large_structs(prod_clean: str) -> list[tuple[str, int]]:
    """Return `(struct_name, field_count)` for named structs with > STRUCT_FIELD_CEILING fields."""
    found: list[tuple[str, int]] = []
    n = len(prod_clean)
    for m in STRUCT_DECL_RE.finditer(prod_clean):
        pos = m.start()
        if pos > 0 and (prod_clean[pos - 1].isalnum() or prod_clean[pos - 1] == "_"):
            continue
        name = m.group(1)
        # Advance past optional generics and `where` clause to `{`, `(`, or `;`.
        j = m.end()
        angle = 0
        while j < n:
            ch = prod_clean[j]
            if ch == "<":
                angle += 1
            elif ch == ">":
                if j == 0 or prod_clean[j - 1] != "-":
                    angle = max(0, angle - 1)
            elif angle == 0:
                if ch == "{":
                    close = find_matching_delim(prod_clean, j, "{", "}")
                    if close != -1:
                        nfields = count_struct_fields(prod_clean[j + 1 : close])
                        if nfields > STRUCT_FIELD_CEILING:
                            found.append((name, nfields))
                    break
                if ch in ("(", ";"):
                    break
            j += 1
    return found


def count_cfg_test_prod_hooks(prod_clean: str) -> int:
    """Count `#[cfg(test)]` attributes remaining outside `#[cfg(test)] mod ...` blocks."""
    return len(CFG_TEST_RE.findall(prod_clean))


def load_cargo_metadata() -> dict:
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=WORKSPACE_ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"cargo metadata exited with {proc.returncode}"
        raise RuntimeError(err)
    return json.loads(proc.stdout)


def active_normal_deps_with_features(
    pkg: dict,
    enabled_features: frozenset[str],
) -> list[tuple[str, bool, frozenset[str]]]:
    """Return `(dep_name, uses_default_features, dep_features)` active under `enabled_features`."""
    deps = [d for d in pkg.get("dependencies", []) if d.get("kind") in (None, "normal")]
    by_alias: dict[str, dict] = {}
    active_names: set[str] = set()
    extra_feats: dict[str, set[str]] = {}
    for d in deps:
        alias = d.get("rename") or d["name"]
        by_alias[alias] = d
        extra_feats.setdefault(alias, set()).update(d.get("features", []))
        if not d.get("optional", False):
            active_names.add(alias)

    features: dict[str, list[str]] = pkg.get("features", {})
    visited: set[str] = set()
    queue = list(enabled_features)
    while queue:
        entry = queue.pop()
        if entry in visited:
            continue
        visited.add(entry)
        if entry.startswith("dep:"):
            target = entry[4:]
            if target in by_alias:
                active_names.add(target)
            continue
        if "/" in entry:
            dep_part, feat_part = entry.split("/", 1)
            weak = dep_part.endswith("?")
            dep_alias = dep_part[:-1] if weak else dep_part
            if dep_alias in by_alias:
                extra_feats.setdefault(dep_alias, set()).add(feat_part)
                if not weak:
                    active_names.add(dep_alias)
            continue
        if entry in features:
            queue.extend(features[entry])
        elif entry in by_alias:
            active_names.add(entry)

    result: list[tuple[str, bool, frozenset[str]]] = []
    for alias in sorted(active_names):
        d = by_alias[alias]
        result.append(
            (
                d["name"],
                bool(d.get("uses_default_features", True)),
                frozenset(extra_feats.get(alias, set())),
            )
        )
    return result


def transitive_feature_deps(
    root: str,
    root_feats: frozenset[str],
    packages_by_name: dict[str, dict],
) -> set[str]:
    """Return transitive normal dependency names reachable from `root` under `root_feats`."""
    seen_deps: set[str] = set()
    visited_states: set[tuple[str, frozenset[str]]] = {(root, root_feats)}
    stack: list[tuple[str, frozenset[str]]] = [(root, root_feats)]
    while stack:
        cur_name, cur_feats = stack.pop()
        cur_pkg = packages_by_name.get(cur_name)
        if cur_pkg is None:
            continue
        for dep_name, uses_default, dep_feats in active_normal_deps_with_features(
            cur_pkg, cur_feats
        ):
            seen_deps.add(dep_name)
            dep_pkg = packages_by_name.get(dep_name)
            if dep_pkg is None:
                continue
            next_feats = set(dep_feats)
            if uses_default and "default" in dep_pkg.get("features", {}):
                next_feats.add("default")
            state = (dep_name, frozenset(next_feats))
            if state not in visited_states:
                visited_states.add(state)
                stack.append(state)
    return seen_deps


def transitive_default_deps(
    root: str,
    packages_by_name: dict[str, dict],
) -> set[str]:
    """Return transitive default-feature normal dependency names reachable from `root`."""
    pkg_root = packages_by_name[root]
    root_feats = frozenset(["default"] if "default" in pkg_root.get("features", {}) else [])
    return transitive_feature_deps(root, root_feats, packages_by_name)


def check_crate_dag(metadata: dict) -> list[str]:
    """Verify acyclic normal workspace DAG and critical crate boundary invariants."""
    errors: list[str] = []
    packages = metadata.get("packages", [])
    by_name = {p["name"]: p for p in packages}
    ws_names = set(by_name)

    # Cycle detection across workspace normal dependencies (DFS coloring).
    graph: dict[str, list[str]] = {}
    for name, pkg in by_name.items():
        edges = sorted(
            {
                d["name"]
                for d in pkg.get("dependencies", [])
                if d.get("kind") in (None, "normal") and d["name"] in ws_names
            }
        )
        graph[name] = edges

    color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    reported_cycles: set[tuple[str, ...]] = set()

    def dfs(node: str) -> None:
        color[node] = 1
        stack.append(node)
        for nxt in graph.get(node, []):
            state = color.get(nxt, 0)
            if state == 1:
                idx = stack.index(nxt)
                cyc = (*stack[idx:], nxt)
                if cyc not in reported_cycles:
                    reported_cycles.add(cyc)
                    errors.append(
                        f"DAG cycle detected: {' -> '.join(cyc)}\n"
                        f"  fix: break the cycle by lowering shared types/traits into a lower crate "
                        f"(e.g., `milp-core` or `milp-model`) or inverting the edge with a trait."
                    )
            elif state == 0:
                dfs(nxt)
        stack.pop()
        color[node] = 2

    for name in sorted(ws_names):
        if color.get(name, 0) == 0:
            dfs(name)

    def reachable_normal_deps(root: str) -> set[str]:
        reachable: set[str] = set()
        dfs_stack = [root]
        while dfs_stack:
            cur = dfs_stack.pop()
            cur_pkg = by_name.get(cur)
            if cur_pkg is None:
                continue
            for d in cur_pkg.get("dependencies", []):
                if d.get("kind") in (None, "normal"):
                    dep = d["name"]
                    if dep not in reachable:
                        reachable.add(dep)
                        if dep in by_name:
                            dfs_stack.append(dep)
        return reachable

    if "milp-exact" in by_name:
        exact_defaults = sorted(transitive_default_deps("milp-exact", by_name))
        if exact_defaults:
            errors.append(
                f"milp-exact default normal deps must be empty, found: {', '.join(exact_defaults)}\n"
                f"  fix: mark optional crates `optional = true` in `crates/milp-exact/Cargo.toml` "
                f"and exclude them from `[features].default`."
            )

    if "milp-core" in by_name:
        forbidden = sorted(
            {
                "num-bigint",
                "num-rational",
                "milp-simplex",
                "milp-format",
                "milp-lp",
                "milp-model",
            }
            & transitive_default_deps("milp-core", by_name)
        )
        if forbidden:
            errors.append(
                f"milp-core default normal deps forbid {', '.join(forbidden)}\n"
                f"  fix: keep `milp-core` free of optional bigint and higher-layer dependencies."
            )

    if "milp-simplex" in by_name:
        forbidden = sorted(
            {"num-bigint", "num-rational", "milp-format", "milp-lp", "milp-model"}
            & transitive_default_deps("milp-simplex", by_name)
        )
        if forbidden:
            errors.append(
                f"milp-simplex default normal deps forbid {', '.join(forbidden)}\n"
                f"  fix: move arbitrary-precision or I/O logic out of `milp-simplex` into "
                f"`milp-format`, `milp-lp`, or `milp-model`."
            )

    if "milp-format" in by_name:
        forbidden = sorted(
            {
                "milp-simplex",
                "milp-lp",
                "milp-model",
                *LEAF_CRATES,
                "milp-search",
            }
            & reachable_normal_deps("milp-format")
        )
        if forbidden:
            errors.append(
                f"milp-format normal deps forbid {', '.join(forbidden)}\n"
                f"  fix: keep `milp-format` free of LP/MIP engine dependencies."
            )
        vipr_deps = transitive_feature_deps("milp-format", frozenset(["vipr"]), by_name)
        if "flate2" in vipr_deps:
            errors.append(
                "milp-format --no-default-features --features vipr must exclude `flate2`\n"
                "  fix: keep `flate2` gated solely behind feature `mps` in `crates/milp-format/Cargo.toml`."
            )

    if "milp-lp" in by_name:
        forbidden = sorted(
            MILP_LP_FORBIDDEN_NORMAL_DEPS & reachable_normal_deps("milp-lp")
        )
        if forbidden:
            errors.append(
                f"milp-lp normal deps forbid {', '.join(forbidden)}\n"
                f"  fix: keep `milp-lp` restricted to pure exact-rational LP dependencies "
                f"and move test/IO/orchestration crates out of `[dependencies]`."
            )

    if "milp-model" in by_name:
        forbidden = sorted(
            {"milp-format", "flate2", *LEAF_CRATES, "milp-search"}
            & reachable_normal_deps("milp-model")
        )
        if forbidden:
            errors.append(
                f"milp-model normal deps forbid {', '.join(forbidden)}\n"
                f"  fix: keep `milp-model` as the shared MIP data layer below leaf and search crates."
            )

    for leaf in LEAF_CRATES:
        if leaf not in by_name:
            continue
        other_forbidden = (set(LEAF_CRATES) | {"milp-search"}) - {leaf}
        normal_bad = sorted(other_forbidden & reachable_normal_deps(leaf))
        if normal_bad:
            errors.append(
                f"leaf crate `{leaf}` has forbidden normal dep(s): {', '.join(normal_bad)}\n"
                f"  fix: lower shared types/traits into `milp-model` or invert via trait injection from `milp-search`."
            )
        dev_reachable: set[str] = set()
        for d in by_name[leaf].get("dependencies", []):
            if d.get("kind") == "dev":
                dep = d["name"]
                dev_reachable.add(dep)
                if dep in by_name:
                    dev_reachable.update(reachable_normal_deps(dep))
        dev_bad = sorted(other_forbidden & dev_reachable)
        if dev_bad:
            errors.append(
                f"leaf crate `{leaf}` has forbidden dev-dep(s): {', '.join(dev_bad)}\n"
                f"  fix: move cross-leaf or search-level tests to `milp-search` or `milp` integration tests."
            )

    if "milp-cert" in by_name:
        if "flate2" in transitive_default_deps("milp-cert", by_name):
            errors.append(
                "milp-cert default normal deps forbid `flate2`\n"
                "  fix: depend on `milp-format` with `default-features = false, features = [\"vipr\"]`."
            )

    if "milp" in by_name:
        forbidden = sorted(
            {"milp-format", "flate2", "serde", "clap", "rayon", "tokio"}
            & transitive_default_deps("milp", by_name)
        )
        if forbidden:
            errors.append(
                f"milp default normal deps forbid {', '.join(forbidden)}\n"
                f"  fix: gate these dependencies behind optional Cargo features excluded from "
                f"`[features].default` in `crates/milp/Cargo.toml`."
            )

    for name, pkg in sorted(by_name.items()):
        is_published = pkg.get("publish") != []
        if not is_published:
            continue
        bad = sorted(UNPUBLISHED_CRATES & reachable_normal_deps(name))
        if bad:
            errors.append(
                f"published crate `{name}` has transitive normal dep(s) on unpublished crate(s): {', '.join(bad)}\n"
                f"  fix: move `{', '.join(bad)}` to `[dev-dependencies]` in "
                f"`{pathlib.Path(pkg['manifest_path']).relative_to(WORKSPACE_ROOT)}` or remove the edge."
            )

    return errors


def scan_codebase() -> tuple[dict[str, int], dict[str, int], int, dict[str, int]]:
    """Collect prod file lengths, large structs, `#[cfg(test)]` prod hooks, and untested subsystems."""
    prod_lines: dict[str, int] = {}
    large_structs: dict[str, int] = {}
    cfg_test_hooks = 0

    subsystem_loc: dict[str, int] = {}
    subsystem_has_test: dict[str, bool] = {}

    crates_root = WORKSPACE_ROOT / "crates"
    for crate_dir in sorted(crates_root.iterdir()):
        src_dir = crate_dir / "src"
        if not crate_dir.is_dir() or not src_dir.is_dir():
            continue

        # Identify top-level subsystem directories under `src/`.
        for entry in sorted(src_dir.iterdir()):
            if entry.is_dir() and entry.name != "tests":
                key = str(entry.relative_to(WORKSPACE_ROOT))
                subsystem_loc[key] = 0
                # Integration test file matching subsystem name counts as coverage.
                int_file = crate_dir / "tests" / f"{entry.name}.rs"
                int_dir = crate_dir / "tests" / entry.name
                subsystem_has_test[key] = int_file.is_file() or int_dir.is_dir()

        for rs_file in sorted(src_dir.rglob("*.rs")):
            rel_to_src = rs_file.relative_to(src_dir)
            raw = rs_file.read_text(encoding="utf-8")
            clean = strip_comments_and_strings(raw)

            # Determine owning subsystem directory (if any).
            sub_key: str | None = None
            if len(rel_to_src.parts) >= 2:
                candidate = str((src_dir / rel_to_src.parts[0]).relative_to(WORKSPACE_ROOT))
                if candidate in subsystem_loc:
                    sub_key = candidate
            elif rel_to_src.suffix == ".rs":
                candidate = str((src_dir / rel_to_src.stem).relative_to(WORKSPACE_ROOT))
                if candidate in subsystem_loc:
                    sub_key = candidate

            if sub_key is not None and TEST_ATTR_RE.search(clean):
                subsystem_has_test[sub_key] = True

            if is_test_filename(rs_file):
                continue

            prod_clean, test_spans = mask_cfg_test_mods(clean)
            if sub_key is not None and test_spans:
                subsystem_has_test[sub_key] = True

            loc = count_prod_lines(raw, test_spans)
            rel_str = str(rs_file.relative_to(WORKSPACE_ROOT))
            if loc > PROD_LINE_CEILING:
                prod_lines[rel_str] = loc

            if sub_key is not None:
                subsystem_loc[sub_key] += loc

            for sname, nfields in find_large_structs(prod_clean):
                large_structs[f"{rel_str}::{sname}"] = nfields

            # Dev-only crate: `contract_suite!` macro legitimately emits `#[cfg(test)] mod ...`.
            if crate_dir.name != "milp-testkit":
                cfg_test_hooks += count_cfg_test_prod_hooks(prod_clean)

    untested: dict[str, int] = {}
    for key, loc in sorted(subsystem_loc.items()):
        if loc > SUBSYSTEM_LOC_THRESHOLD and not subsystem_has_test.get(key, False):
            untested[key] = loc

    return prod_lines, large_structs, cfg_test_hooks, untested


def check_test_hygiene() -> list[str]:
    """Check proptest overrides, empty trybuild globs, and tracked proptest-regressions."""
    errors: list[str] = []

    # 1. Ban ProptestConfig::with_cases( and RngSeed::Fixed( in crates/ and fuzz/.
    testkit_src = (WORKSPACE_ROOT / "crates" / "milp-testkit" / "src").resolve()
    for root_name in ("crates", "fuzz"):
        root_dir = WORKSPACE_ROOT / root_name
        if not root_dir.is_dir():
            continue
        for rs_file in sorted(root_dir.rglob("*.rs")):
            resolved = rs_file.resolve()
            if resolved == testkit_src or testkit_src in resolved.parents:
                continue
            if "target" in rs_file.relative_to(WORKSPACE_ROOT).parts:
                continue
            clean = strip_comments_and_strings(rs_file.read_text(encoding="utf-8"))
            for line_no, line in enumerate(clean.splitlines(), start=1):
                m = PROPTEST_FORBIDDEN_RE.search(line)
                if m:
                    rel = rs_file.relative_to(WORKSPACE_ROOT)
                    errors.append(
                        f"{rel}:{line_no}: forbidden `{m.group(0)}...)` overrides PROPTEST_CASES / seed discipline\n"
                        f"  fix: use `ProptestConfig::default()` (or the shared `milp-testkit` config helper) so "
                        f"`PROPTEST_CASES` and CI/stress settings are honored."
                    )

    # 2. Check trybuild .compile_fail("...") globs match >= 1 file relative to crate root.
    crates_root = WORKSPACE_ROOT / "crates"
    if crates_root.is_dir():
        for crate_dir in sorted(crates_root.iterdir()):
            if not crate_dir.is_dir():
                continue
            for kind in ("tests", "src"):
                kdir = crate_dir / kind
                if not kdir.is_dir():
                    continue
                for rs_file in sorted(kdir.rglob("*.rs")):
                    clean = strip_comments_and_strings(
                        rs_file.read_text(encoding="utf-8"), preserve_strings=True
                    )
                    for m in TRYBUILD_COMPILE_FAIL_RE.finditer(clean):
                        pattern = m.group(1)
                        matches = [p for p in crate_dir.glob(pattern) if p.is_file()]
                        if not matches:
                            rel = rs_file.relative_to(WORKSPACE_ROOT)
                            line_no = clean.count("\n", 0, m.start()) + 1
                            errors.append(
                                f"{rel}:{line_no}: trybuild `.compile_fail(\"{pattern}\")` matches 0 files\n"
                                f"  fix: update the glob relative to `{crate_dir.relative_to(WORKSPACE_ROOT)}/` "
                                f"or remove the dead trybuild test."
                            )

    # 3. Forbid backward-compat `pub use super::` re-export shims in crates/.
    if crates_root.is_dir():
        for rs_file in sorted(crates_root.rglob("*.rs")):
            if "target" in rs_file.relative_to(WORKSPACE_ROOT).parts:
                continue
            clean = strip_comments_and_strings(rs_file.read_text(encoding="utf-8"))
            for line_no, line in enumerate(clean.splitlines(), start=1):
                if PUB_USE_SUPER_RE.search(line):
                    rel = rs_file.relative_to(WORKSPACE_ROOT)
                    errors.append(
                        f"{rel}:{line_no}: forbidden `pub use super::` re-export shim\n"
                        f"  fix: move the sibling module under the owning directory and re-export "
                        f"via `pub use self::...`, or update callers to import the owning module directly."
                    )

    # 4. Forbid tracked proptest-regressions files.
    proc = subprocess.run(
        ["git", "ls-files", "*proptest-regressions*"],
        cwd=WORKSPACE_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_reg = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if tracked_reg:
        listed = "\n".join(f"    - {p}" for p in tracked_reg)
        errors.append(
            f"tracked proptest-regressions file(s) found:\n{listed}\n"
            f"  fix: promote each shrunk counterexample into a named regression test and remove "
            f"the `proptest-regressions` file(s) with `git rm`."
        )

    return errors


def check_skills_sync() -> list[str]:
    """Verify `.agents/skills/*/SKILL.md` matches the skills table in root `AGENTS.md` 1:1."""
    skills_dir = WORKSPACE_ROOT / ".agents" / "skills"
    agents_md = WORKSPACE_ROOT / "AGENTS.md"
    if not skills_dir.is_dir() or not agents_md.is_file():
        return []

    on_disk = sorted(
        p.parent.name for p in skills_dir.glob("*/SKILL.md") if p.is_file()
    )
    listed = sorted(set(SKILL_TABLE_RE.findall(agents_md.read_text(encoding="utf-8"))))

    if on_disk == listed:
        return []

    missing_in_doc = sorted(set(on_disk) - set(listed))
    missing_on_disk = sorted(set(listed) - set(on_disk))
    details: list[str] = []
    if missing_in_doc:
        details.append(f"missing from AGENTS.md: {', '.join(missing_in_doc)}")
    if missing_on_disk:
        details.append(f"missing on disk: {', '.join(missing_on_disk)}")
    return [
        f"AGENTS.md skills table out of sync with .agents/skills/ ({'; '.join(details)})\n"
        f"  fix: update the skills table in `AGENTS.md` so every `.agents/skills/<name>/SKILL.md` "
        f"appears exactly once."
    ]


def find_matching_angle(text: str, start: int) -> int:
    """Return index of matching `>` for `<` at `start`, ignoring `->` arrows, or -1."""
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "<":
            depth += 1
        elif ch == ">" and (idx == 0 or text[idx - 1] != "-"):
            depth -= 1
            if depth == 0:
                return idx
    return -1


def find_trait_impl_spans(prod_clean: str, trait_name: str) -> list[tuple[int, int]]:
    """Return `(start, end)` spans of `impl [<generics>] [path::]<trait_name> for` headers."""
    spans: list[tuple[int, int]] = []
    n = len(prod_clean)
    trait_pat = re.compile(rf"(?:[A-Za-z_][A-Za-z0-9_]*::)*{re.escape(trait_name)}\b")
    for m in IMPL_KW_RE.finditer(prod_clean):
        pos = m.end()
        while pos < n and prod_clean[pos].isspace():
            pos += 1
        if pos < n and prod_clean[pos] == "<":
            close = find_matching_angle(prod_clean, pos)
            if close == -1:
                continue
            pos = close + 1
            while pos < n and prod_clean[pos].isspace():
                pos += 1
        tm = trait_pat.match(prod_clean, pos)
        if tm is None:
            continue
        after = tm.end()
        while after < n and prod_clean[after].isspace():
            after += 1
        fm = FOR_KW_RE.match(prod_clean, after)
        if fm is not None:
            spans.append((m.start(), fm.end()))
    return spans


def mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Replace character ranges in `text` with spaces while preserving newlines."""
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for k in range(start, end):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


def check_live_trait_dispatch() -> list[str]:
    """Verify core abstraction traits have at least one live prod impl and prod caller."""
    errors: list[str] = []
    crates_root = WORKSPACE_ROOT / "crates"
    if not crates_root.is_dir():
        return errors

    prod_files: list[tuple[str, str]] = []
    for crate_dir in sorted(crates_root.iterdir()):
        src_dir = crate_dir / "src"
        if not crate_dir.is_dir() or not src_dir.is_dir():
            continue
        for rs_file in sorted(src_dir.rglob("*.rs")):
            if is_test_filename(rs_file):
                continue
            clean = strip_comments_and_strings(rs_file.read_text(encoding="utf-8"))
            prod_clean, _ = mask_cfg_test_mods(clean)
            prod_files.append((str(rs_file.relative_to(WORKSPACE_ROOT)), prod_clean))

    for trait_name in LIVE_TRAIT_DISPATCH_CHECKS:
        trait_ref_re = re.compile(rf"\b{re.escape(trait_name)}\b")
        trait_decl_re = re.compile(
            rf"(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+{re.escape(trait_name)}\b"
        )
        impl_files: list[str] = []
        caller_files: list[str] = []

        for rel_str, prod_clean in prod_files:
            impl_spans = find_trait_impl_spans(prod_clean, trait_name)
            if impl_spans:
                impl_files.append(rel_str)
            residual = mask_spans(prod_clean, impl_spans)
            residual = USE_STMT_RE.sub(lambda m: " " * len(m.group(0)), residual)
            residual = trait_decl_re.sub(lambda m: " " * len(m.group(0)), residual)
            if trait_ref_re.search(residual):
                caller_files.append(rel_str)

        if not impl_files:
            errors.append(
                f"trait `{trait_name}` has 0 live production `impl` blocks under `crates/*/src/`\n"
                f"  fix: implement `{trait_name}` for the production engine type outside test modules."
            )
        if not caller_files:
            errors.append(
                f"trait `{trait_name}` has 0 live production callers under `crates/*/src/`\n"
                f"  fix: route production code through `{trait_name}` (trait bound, `impl {trait_name}`, "
                f"or `dyn {trait_name}`) instead of bypassing the trait."
            )

    return errors


def find_dead_code_suppressions(prod_clean: str) -> list[tuple[int, str]]:
    """Return `(line_no, snippet)` for `allow`/`expect` `dead_code` attributes in `prod_clean`."""
    hits: list[tuple[int, str]] = []
    pos = 0
    while True:
        attr_match = ATTR_START_RE.search(prod_clean, pos)
        if attr_match is None:
            break
        open_bracket = attr_match.end() - 1
        close_bracket = find_matching_delim(prod_clean, open_bracket, "[", "]")
        if close_bracket == -1:
            break
        attr_body = prod_clean[open_bracket + 1 : close_bracket]
        body_pos = 0
        while True:
            head = DEAD_CODE_LINT_HEAD_RE.search(attr_body, body_pos)
            if head is None:
                break
            open_paren = head.end() - 1
            close_paren = find_matching_delim(attr_body, open_paren, "(", ")")
            if close_paren == -1:
                break
            args = attr_body[open_paren + 1 : close_paren]
            if DEAD_CODE_KW_RE.search(args):
                abs_start = open_bracket + 1 + head.start()
                abs_end = open_bracket + 1 + close_paren + 1
                line_no = prod_clean.count("\n", 0, abs_start) + 1
                snippet = WS_RE.sub(" ", prod_clean[abs_start:abs_end]).strip()
                hits.append((line_no, snippet))
            body_pos = close_paren + 1
        pos = close_bracket + 1
    return hits


def check_no_mod_rs() -> list[str]:
    """Forbid `mod.rs` files anywhere under `crates/` and `bench/` (skipping `target/`)."""
    errors: list[str] = []
    for root_name in ("crates", "bench"):
        root_dir = WORKSPACE_ROOT / root_name
        if not root_dir.is_dir():
            continue
        for mod_rs in sorted(root_dir.rglob("mod.rs")):
            rel = mod_rs.relative_to(WORKSPACE_ROOT)
            if "target" in rel.parts:
                continue
            errors.append(
                f"{rel}: forbidden Rust 2015 `mod.rs` layout\n"
                f"  fix: replace `{rel}` with a sibling `<dir>.rs` file using Rust 2024 module layout."
            )
    return errors


def check_no_prod_debug_assert_false() -> list[str]:
    """Forbid `debug_assert!(false` in production `crates/*/src/`."""
    errors: list[str] = []
    crates_root = WORKSPACE_ROOT / "crates"
    if not crates_root.is_dir():
        return errors

    for crate_dir in sorted(crates_root.iterdir()):
        src_dir = crate_dir / "src"
        if not crate_dir.is_dir() or not src_dir.is_dir():
            continue
        for rs_file in sorted(src_dir.rglob("*.rs")):
            if is_test_filename(rs_file):
                continue
            clean = strip_comments_and_strings(rs_file.read_text(encoding="utf-8"))
            prod_clean, _ = mask_cfg_test_mods(clean)
            for line_no, line in enumerate(prod_clean.splitlines(), start=1):
                if DEBUG_ASSERT_FALSE_RE.search(line):
                    rel = rs_file.relative_to(WORKSPACE_ROOT)
                    errors.append(
                        f"{rel}:{line_no}: forbidden `debug_assert!(false, ...)` in production code\n"
                        f"  fix: return a loud typed `Err(...)` (`milp_core::invariant::Error` or crate error) instead."
                    )
    return errors


def check_no_algo_wall_clock() -> list[str]:
    """Forbid `Instant::now` and `SystemTime::now` in production `src/` of algorithmic crates."""
    errors: list[str] = []
    crates_root = WORKSPACE_ROOT / "crates"
    for crate_name in ALGORITHMIC_CRATES:
        src_dir = crates_root / crate_name / "src"
        if not src_dir.is_dir():
            continue
        for rs_file in sorted(src_dir.rglob("*.rs")):
            if is_test_filename(rs_file):
                continue
            clean = strip_comments_and_strings(rs_file.read_text(encoding="utf-8"))
            prod_clean, _ = mask_cfg_test_mods(clean)
            for line_no, line in enumerate(prod_clean.splitlines(), start=1):
                m = WALL_CLOCK_NOW_RE.search(line)
                if m:
                    rel = rs_file.relative_to(WORKSPACE_ROOT)
                    errors.append(
                        f"{rel}:{line_no}: forbidden wall-clock call `{m.group(0)}` in algorithmic crate `{crate_name}`\n"
                        f"  fix: read deterministic work via `ClockView` or observe external `CancelToken` instead."
                    )
    return errors


def src_module_path(crate_dir: pathlib.Path, file_path: pathlib.Path) -> tuple[str, ...]:
    """Return module segments under `src/` relative to crate root."""
    sub = list(file_path.relative_to(crate_dir / "src").parts)
    if sub == ["lib.rs"] or sub == ["main.rs"]:
        return ()
    stem = sub[-1][:-3]
    if stem == "mod":
        return tuple(sub[:-1])
    return tuple(sub[:-1] + [stem])


def _check_pub_in_crate_match(
    pm: re.Match[str],
    base_mod: tuple[str, ...],
    stack: list[tuple[int, str]],
    rel: pathlib.Path,
    line_no: int,
    errors: list[str],
) -> None:
    """Append an error if `pm` names the current module or its immediate parent."""
    target_segs = tuple(s for s in pm.group(1).split("::") if s)
    eff_mod = base_mod + tuple(name for _, name in stack)
    if target_segs == eff_mod:
        errors.append(
            f"{rel}:{line_no}: redundant `{pm.group(0)}` equals current module `crate::{'::'.join(eff_mod)}`\n"
            f"  fix: remove `pub(in crate::{pm.group(1)})` and use private visibility."
        )
    elif eff_mod and target_segs == eff_mod[:-1]:
        errors.append(
            f"{rel}:{line_no}: verbose `{pm.group(0)}` equals immediate parent module `crate::{'::'.join(eff_mod[:-1])}`\n"
            f"  fix: replace `pub(in crate::{pm.group(1)})` with `pub(super)`."
        )


def check_no_redundant_pub_in_crate() -> list[str]:
    """Flag `pub(in crate::...)` targeting the item's own module or immediate parent module."""
    errors: list[str] = []
    crates_root = WORKSPACE_ROOT / "crates"
    if not crates_root.is_dir():
        return errors

    for crate_dir in sorted(crates_root.iterdir()):
        src_dir = crate_dir / "src"
        if not crate_dir.is_dir() or not src_dir.is_dir():
            continue
        for rs_file in sorted(src_dir.rglob("*.rs")):
            clean = strip_comments_and_strings(rs_file.read_text(encoding="utf-8"))
            base_mod = src_module_path(crate_dir, rs_file)
            rel = rs_file.relative_to(WORKSPACE_ROOT)
            brace_depth = 0
            stack: list[tuple[int, str]] = []
            i = 0
            n = len(clean)
            line_no = 1
            while i < n:
                ch = clean[i]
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
                is_ident_start = i == 0 or not (clean[i - 1].isalnum() or clean[i - 1] == "_")
                if is_ident_start and (clean.startswith("mod", i) or clean.startswith("pub", i)):
                    mm = MOD_DECL_RE.match(clean, i)
                    if mm:
                        if clean.startswith("pub", i):
                            pm = PUB_IN_CRATE_RE.match(clean, i)
                            if pm and pm.end() < mm.end():
                                _check_pub_in_crate_match(pm, base_mod, stack, rel, line_no, errors)
                        name = mm.group(1)
                        term = mm.group(2)
                        line_no += clean[i : mm.end()].count("\n")
                        if term == "{":
                            brace_depth += 1
                            stack.append((brace_depth, name))
                        i = mm.end()
                        continue
                if is_ident_start and clean.startswith("pub", i):
                    pm = PUB_IN_CRATE_RE.match(clean, i)
                    if pm:
                        _check_pub_in_crate_match(pm, base_mod, stack, rel, line_no, errors)
                        line_no += clean[i : pm.end()].count("\n")
                        i = pm.end()
                        continue
                i += 1
    return errors


def check_no_prod_dead_code() -> list[str]:
    """Forbid `allow(dead_code)` and `expect(dead_code)` suppressions in production `crates/*/src/`."""
    errors: list[str] = []
    crates_root = WORKSPACE_ROOT / "crates"
    if not crates_root.is_dir():
        return errors

    for crate_dir in sorted(crates_root.iterdir()):
        src_dir = crate_dir / "src"
        if not crate_dir.is_dir() or not src_dir.is_dir():
            continue
        for rs_file in sorted(src_dir.rglob("*.rs")):
            if is_test_filename(rs_file):
                continue
            clean = strip_comments_and_strings(rs_file.read_text(encoding="utf-8"))
            prod_clean, _ = mask_cfg_test_mods(clean)
            for line_no, snippet in find_dead_code_suppressions(prod_clean):
                rel = rs_file.relative_to(WORKSPACE_ROOT)
                errors.append(
                    f"{rel}:{line_no}: forbidden production `dead_code` suppression `{snippet}`\n"
                    f"  fix: delete the dead item, update tests to call the live API, or move "
                    f"test-only helpers into `#[cfg(test)] mod tests`, `tests.rs`, `*_tests.rs`, "
                    f"or a `tests/` subdirectory."
                )

    return errors


def check_crate_licenses_and_readme(metadata: dict) -> list[str]:
    """Verify every workspace crate has byte-identical dual licenses, README.md, and matching metadata."""
    errors: list[str] = []
    license_names = ("LICENSE-APACHE", "LICENSE-MIT")
    root_licenses: dict[str, bytes] = {}
    for lic_name in license_names:
        root_lic = WORKSPACE_ROOT / lic_name
        if not root_lic.is_file():
            errors.append(
                f"missing root `{lic_name}`\n"
                f"  fix: restore `{lic_name}` at the repository root."
            )
            continue
        root_licenses[lic_name] = root_lic.read_bytes()

    root_manifest = tomllib.loads((WORKSPACE_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    expected_license = root_manifest.get("workspace", {}).get("package", {}).get("license")
    if not expected_license:
        errors.append(
            "missing `[workspace.package].license` in root `Cargo.toml`\n"
            "  fix: set `license = \"MIT OR Apache-2.0\"` under `[workspace.package]`."
        )

    for pkg in sorted(metadata.get("packages", []), key=lambda p: p["name"]):
        pkg_name = pkg["name"]
        pkg_dir = pathlib.Path(pkg["manifest_path"]).parent
        rel_dir = pkg_dir.relative_to(WORKSPACE_ROOT)

        for lic_name, expected_bytes in root_licenses.items():
            crate_lic = pkg_dir / lic_name
            if not crate_lic.is_file():
                errors.append(
                    f"{rel_dir}/{lic_name}: missing dual license file for `{pkg_name}`\n"
                    f"  fix: copy root `{lic_name}` to `{rel_dir}/{lic_name}`."
                )
            elif crate_lic.read_bytes() != expected_bytes:
                errors.append(
                    f"{rel_dir}/{lic_name}: differs from root `{lic_name}`\n"
                    f"  fix: overwrite `{rel_dir}/{lic_name}` with a byte-identical copy of root `{lic_name}`."
                )

        if expected_license and pkg.get("license") != expected_license:
            errors.append(
                f"{rel_dir}/Cargo.toml: `license` is `{pkg.get('license')!r}`, expected `{expected_license!r}`\n"
                f"  fix: set `license.workspace = true` under `[package]` in `{rel_dir}/Cargo.toml`."
            )

        readme_path = pkg_dir / "README.md"
        if not readme_path.is_file():
            errors.append(
                f"{rel_dir}/README.md: missing crate README for `{pkg_name}`\n"
                f"  fix: add a concise clean-room `{rel_dir}/README.md`."
            )
        if pkg.get("readme") != "README.md":
            errors.append(
                f"{rel_dir}/Cargo.toml: `readme` metadata is `{pkg.get('readme')!r}`, expected `'README.md'`\n"
                f"  fix: set `readme = \"README.md\"` under `[package]` in `{rel_dir}/Cargo.toml`."
            )

    return errors


def check_boundary_sync() -> list[str]:
    """Verify `scripts/ci.sh`, `.github/workflows/ci.yml`, and `flake.nix` share 13-crate boundary checks."""
    targets = [
        ("scripts/ci.sh", WORKSPACE_ROOT / "scripts" / "ci.sh"),
        (".github/workflows/ci.yml", WORKSPACE_ROOT / ".github" / "workflows" / "ci.yml"),
        ("flake.nix", WORKSPACE_ROOT / "flake.nix"),
    ]
    present = [(label, path) for label, path in targets if path.is_file()]
    if len(present) < 2:
        return []

    errors: list[str] = []
    required_checks = [
        (
            "milp-model",
            re.compile(r"cargo tree\s+-p\s+milp-model\s+-e\s+normal\s+--locked.*milp-format"),
            "check `! cargo tree -p milp-model -e normal --locked | grep -Eq '\\b(milp-format|...)'`",
        ),
        (
            "milp-cert",
            re.compile(r"cargo tree\s+-p\s+milp-cert\s+-e\s+normal\s+--locked.*flate2"),
            "check `! cargo tree -p milp-cert -e normal --locked | grep -Eq '\\bflate2\\b'`",
        ),
        (
            "milp-format-vipr",
            re.compile(
                r"cargo tree\s+-p\s+milp-format\s+--no-default-features\s+--features\s+vipr\s+-e\s+normal\s+--locked.*flate2"
            ),
            "check `! cargo tree -p milp-format --no-default-features --features vipr -e normal --locked | grep -Eq '\\bflate2\\b'`",
        ),
        (
            "leaf-isolation",
            re.compile(r"for\s+leaf\s+in\s+milp-presolve\s+milp-cuts\s+milp-sym\s+milp-heur\s+milp-cert;"),
            "loop over all 5 leaf crates asserting zero normal and dev-dep edges to siblings or `milp-search`",
        ),
    ]

    for label, path in present:
        text = path.read_text(encoding="utf-8")
        for check_name, pattern, fix in required_checks:
            if not pattern.search(text):
                errors.append(
                    f"{label}: missing synchronized `{check_name}` boundary assertion\n"
                    f"  fix: {fix} in `{label}`."
                )

    return errors


def format_toml_key(key: str) -> str:
    return json.dumps(key)


def write_ratchet(
    prod_lines: dict[str, int],
    large_structs: dict[str, int],
    cfg_test_hooks: int,
    untested: dict[str, int],
) -> None:
    lines: list[str] = [
        "# Monotonic architecture debt ratchet for `scripts/check_arch.py`.",
        "# Counts may only decrease; never raise a ceiling or add new entries.",
        "# Re-sync downward after cleanup with: python3 scripts/check_arch.py --update-ratchet",
        "",
        "[counts]",
        f"cfg_test_prod_hooks = {cfg_test_hooks}",
        "",
        f"# Production files exceeding {PROD_LINE_CEILING} lines (excluding `#[cfg(test)] mod ...` and `*_tests.rs`).",
        "[max_prod_lines]",
    ]
    for path in sorted(prod_lines):
        lines.append(f"{format_toml_key(path)} = {prod_lines[path]}")
    lines.extend(
        [
            "",
            f"# Production named structs exceeding {STRUCT_FIELD_CEILING} fields.",
            "[max_struct_fields]",
        ]
    )
    for key in sorted(large_structs):
        lines.append(f"{format_toml_key(key)} = {large_structs[key]}")
    lines.extend(
        [
            "",
            f"# Subsystems exceeding {SUBSYSTEM_LOC_THRESHOLD} prod LOC with zero `#[test]` or matching `tests/<subsystem>.rs`.",
            "[untested_subsystems]",
        ]
    )
    for key in sorted(untested):
        lines.append(f"{format_toml_key(key)} = {untested[key]}")
    lines.append("")
    RATCHET_PATH.write_text("\n".join(lines), encoding="utf-8")


def check_ratchet(
    prod_lines: dict[str, int],
    large_structs: dict[str, int],
    cfg_test_hooks: int,
    untested: dict[str, int],
) -> list[str]:
    if not RATCHET_PATH.is_file():
        return [
            f"missing ratchet file `{RATCHET_PATH.relative_to(WORKSPACE_ROOT)}`\n"
            f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to initialize baselines."
        ]
    data = tomllib.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []

    ratchet_hooks = int(data.get("counts", {}).get("cfg_test_prod_hooks", 0))
    if cfg_test_hooks > ratchet_hooks:
        errors.append(
            f"cfg_test_prod_hooks regressed: {cfg_test_hooks} > ratcheted {ratchet_hooks}\n"
            f"  fix: remove `#[cfg(test)]` hooks from production structs/modules; inject test seams "
            f"via traits (`ExactLpRelaxation`, `CutSink`, `DetClock`) instead."
        )
    elif ratchet_hooks > cfg_test_hooks:
        errors.append(
            f"cfg_test_prod_hooks ratchet is loose: current {cfg_test_hooks} < ratcheted {ratchet_hooks}\n"
            f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to tighten the baseline."
        )

    ratchet_lines: dict[str, int] = data.get("max_prod_lines", {})
    for path, loc in sorted(prod_lines.items()):
        if path not in ratchet_lines:
            errors.append(
                f"{path}: {loc} prod lines exceeds ceiling {PROD_LINE_CEILING}\n"
                f"  fix: split cohesive submodules into sibling files under ~200-500 lines each."
            )
        elif loc > int(ratchet_lines[path]):
            errors.append(
                f"{path}: {loc} prod lines exceeds ratcheted ceiling {ratchet_lines[path]}\n"
                f"  fix: move new logic into a cohesive sibling module so `{path}` stays <= {ratchet_lines[path]} prod lines."
            )
    for path, ceiling in sorted(ratchet_lines.items()):
        if path not in prod_lines:
            errors.append(
                f"stale max_prod_lines ratchet entry `{path}` (ratcheted {ceiling})\n"
                f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to remove stale entries."
            )
        elif int(ceiling) > prod_lines[path]:
            errors.append(
                f"{path}: max_prod_lines ratchet is loose: current {prod_lines[path]} < ratcheted {ceiling}\n"
                f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to tighten the baseline."
            )

    ratchet_structs: dict[str, int] = data.get("max_struct_fields", {})
    for key, nfields in sorted(large_structs.items()):
        if key not in ratchet_structs:
            errors.append(
                f"{key}: {nfields} fields exceeds ceiling {STRUCT_FIELD_CEILING}\n"
                f"  fix: decompose flat fields into <= 4 borrow-cadence sub-structs."
            )
        elif nfields > int(ratchet_structs[key]):
            errors.append(
                f"{key}: {nfields} fields exceeds ratcheted ceiling {ratchet_structs[key]}\n"
                f"  fix: group new state into an existing or new sub-struct rather than adding fields to `{key}`."
            )
    for key, ceiling in sorted(ratchet_structs.items()):
        if key not in large_structs:
            errors.append(
                f"stale max_struct_fields ratchet entry `{key}` (ratcheted {ceiling})\n"
                f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to remove stale entries."
            )
        elif int(ceiling) > large_structs[key]:
            errors.append(
                f"{key}: max_struct_fields ratchet is loose: current {large_structs[key]} < ratcheted {ceiling}\n"
                f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to tighten the baseline."
            )

    ratchet_untested: dict[str, int] = data.get("untested_subsystems", {})
    for key, loc in sorted(untested.items()):
        if key not in ratchet_untested:
            errors.append(
                f"{key}: {loc} prod LOC with zero `#[test]` and no matching `tests/<subsystem>.rs`\n"
                f"  fix: add unit tests inside `{key}/` or create a matching integration test file."
            )
        elif loc > int(ratchet_untested[key]):
            errors.append(
                f"{key}: {loc} untested prod LOC exceeds ratcheted ceiling {ratchet_untested[key]}\n"
                f"  fix: add unit tests inside `{key}/` or a matching integration test file instead of growing `{key}` untested."
            )
    for key, ceiling in sorted(ratchet_untested.items()):
        if key not in untested:
            errors.append(
                f"stale untested_subsystems ratchet entry `{key}` (ratcheted {ceiling})\n"
                f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to remove stale entries."
            )
        elif int(ceiling) > untested[key]:
            errors.append(
                f"{key}: untested_subsystems ratchet is loose: current {untested[key]} < ratcheted {ceiling}\n"
                f"  fix: run `python3 scripts/check_arch.py --update-ratchet` to tighten the baseline."
            )

    return errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enforce milp structural architecture checks and debt ratchets."
    )
    parser.add_argument(
        "--update-ratchet",
        action="store_true",
        help="Write exact current ratchet baselines to scripts/arch-ratchet.toml.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        metadata = load_cargo_metadata()
    except RuntimeError as exc:
        print(f"check_arch.py: error loading cargo metadata: {exc}", file=sys.stderr)
        return 2

    prod_lines, large_structs, cfg_test_hooks, untested = scan_codebase()

    if args.update_ratchet:
        write_ratchet(prod_lines, large_structs, cfg_test_hooks, untested)
        skill_warns = check_skills_sync()
        for w in skill_warns:
            print(f"check_arch.py: warning (not blocking --update-ratchet): {w}", file=sys.stderr)
        print(
            f"check_arch.py: updated {RATCHET_PATH.relative_to(WORKSPACE_ROOT)} "
            f"(cfg_test_prod_hooks={cfg_test_hooks}, max_prod_lines={len(prod_lines)}, "
            f"max_struct_fields={len(large_structs)}, untested_subsystems={len(untested)})"
        )
        return 0

    errors: list[str] = []
    errors.extend(check_crate_dag(metadata))
    errors.extend(check_crate_licenses_and_readme(metadata))
    errors.extend(check_ratchet(prod_lines, large_structs, cfg_test_hooks, untested))
    errors.extend(check_test_hygiene())
    errors.extend(check_skills_sync())
    errors.extend(check_boundary_sync())
    errors.extend(check_live_trait_dispatch())
    errors.extend(check_no_prod_dead_code())
    errors.extend(check_no_mod_rs())
    errors.extend(check_no_prod_debug_assert_false())
    errors.extend(check_no_algo_wall_clock())
    errors.extend(check_no_redundant_pub_in_crate())

    if errors:
        for err in errors:
            print(f"ERROR: {err}\n", file=sys.stderr)
        print(
            f"check_arch.py: FAIL ({len(errors)} violation(s)).",
            file=sys.stderr,
        )
        return 1

    print(
        f"check_arch.py: PASS "
        f"(cfg_test_prod_hooks={cfg_test_hooks}, max_prod_lines={len(prod_lines)}, "
        f"max_struct_fields={len(large_structs)}, untested_subsystems={len(untested)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

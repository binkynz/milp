# Contributing

Thank you for contributing to `milp`. This repository enforces strict exactness, determinism, clean-room discipline, and architectural consistency.

## Prerequisites

- Rust stable with `rustfmt`, `clippy`, and `wasm32-unknown-unknown` target (pinned by `rust-toolchain.toml`).
- Nightly `rustfmt` (used by `just fmt` / `just fmt-check`).
- `cargo-dylint` + `dylint-link` and the pinned nightly toolchain referenced by `tools/dylint`.
- `just`, `cargo-nextest`, `cargo-deny`, `ripgrep`, and `jq`.
- Optional: `cargo-modules`, `wasm-pack`, `taplo`, `typos`, `hyperfine`. On NixOS, `nix develop` provisions the devShell defined in `flake.nix`.

## Daily Workflow

Use [justfile](justfile) as the single command entry point:

```bash
just fmt          # format with nightly rustfmt
just fast         # clean-room, hygiene, fmt-check, clippy, dylint, dylint-test, nextest [profile.fast]
just verify       # check-boundaries, wasm, doc (-D warnings), deny
just ci           # full gate: fast + verify + test + examples
just test milp    # single-crate test run
```

`[profile.fast]` skips tests named `slow_*` or `deep_*` and runs 32 property cases; `just test` and `just ci` run every test under `[profile.ci]` with 128 cases. Set `PROPTEST_CASES` to override either count.

## Clean-Room & Safety Rules

- **Zero unsafe code:** `#![forbid(unsafe_code)]` is set workspace-wide.
- **Strict clean-room:** Do not mention external or commercial solver names, AI tool/model/vendor names or session strings, local filesystem paths, or internal planning identifiers in code, docs, tests, or commit messages.
- **No tracked problem datasets:** Never commit `.mps`, `.mps.gz`, or `proptest-regressions/` files.

## Concrete Patterns (Before / After)

### Deterministic Collections

```rust
// Before (denied by clippy.toml)
let mut seen: std::collections::HashSet<OrigCol> = HashSet::new();

// After
let mut seen: std::collections::BTreeSet<OrigCol> = BTreeSet::new();
```

### No Panicking Indexing or Unwraps

```rust
// Before (denied by Cargo.toml)
let col = cols[idx];
let val = opt.unwrap();

// After
let col = cols.get(idx).ok_or(ModelError::InvalidCol(idx))?;
let val = opt.ok_or(ModelError::MissingValue)?;
```

### Typed Time / Work Budgets

```rust
// Before (denied by clippy.toml)
let start = std::time::Instant::now();

// After
let mark = budget.mark();
budget.charge(Ops::new(1))?;
let elapsed: Work = budget.since(mark);
```

### Typed Column Spaces

```rust
// Before (raw usize mixes index spaces)
fn tighten(col_idx: usize, lb: Rational) { /* ... */ }

// After (compiler prevents mixing OrigCol vs PresolvedCol vs LpCol)
fn tighten(col: PresolvedCol, side: BoundSide, bound: Endpoint) { /* ... */ }
```

### Canonical Conversions & Bit Iteration

Use the shared primitives in `milp_core::util` instead of ad-hoc `try_from(...).unwrap_or(...)` workarounds or hand-rolled `trailing_zeros` loops:

- **Lossless widenings and splits:** `u32_to_usize`, `usize_to_u64`, `split_u64`, `saturating_u64`, `u64_to_f64`, and `i64_to_f64`.
- **Saturating float-to-integer truncation:** `f64_to_u64_saturating` (backed by `milp_exact::Dyadic::from_f64`).
- **Set-bit iteration:** `set_bits(mask)` (`BitIter`, implementing `ExactSizeIterator` and `FusedIterator`).
- **Fallible narrowing:** validate genuinely narrowing casts (for example, `usize -> u32` matrix or table offsets) at construction boundaries and return `Result` instead of clamping silently with `.unwrap_or(0)` or `.unwrap_or(u32::MAX)` (`SWALLOWED_CONVERSION_ERROR`).
- **Placement rule:** check `core`/`std` first, then `milp-exact`, `milp-core::util`, or an `impl` on the owning type — never park foreign-signature helpers in a higher crate (`FOREIGN_FREE_FN`).
- **Methods & domain types:** prefer methods or compact newtypes (for example, `Deadline`, `PositiveRational`) over free helpers.
- **No speculative `pub fn`s:** default helpers to private or `pub(crate)`.
- **Fix the root type:** never silence Clippy with `.unwrap_or(0)`, raw `to_bits`/`from_bits`, or fallback `const fn` constructors (`finite_f64!` fails compilation on non-finite constants).

### Algebraic Enums Over Tagged Structs

```rust
// Before (dead sibling fields in non-Devex modes, untyped Vec, raw config float)
pub struct EdgeTable {
    mode: WeightMode,
    weights: Vec<f64>,
    reference: Bitmap,
    min_weight: f64,
}

// After (illegal states are unrepresentable)
pub enum PricingWeights {
    Dantzig,
    SteepestEdge { weights: IndexVec<Position, f64>, min_weight: FiniteF64 },
    Devex { weights: IndexVec<Position, f64>, framework: Bitmap, min_weight: FiniteF64 },
}
```

### Crate-Level Errors vs. `InvariantError`

```rust
// Before (per-file micro-enums, String payloads, or InvariantError for capacity limits)
Err(InvariantError::new(Origin::Simplex, "row table exceeded u32::MAX"))

// After (one crate-level thiserror enum; InvariantError is strictly for internal bugs)
Err(Error::CapacityExceeded { kind: "rows", count, max: u32::MAX })
```

### `IndexVec` Tables & `FiniteF64` Boundaries

```rust
// Before (manual enumerate + fallible cast on a dense Row-keyed table)
for (idx, &val) in spike.iter().enumerate() {
    let row = u32::try_from(idx).unwrap_or(u32::MAX);
}

// After (typed keys directly from IndexVec; FiniteF64 at configs/ordered keys)
for (row, &val) in spike.iter() { /* row: Row */ }
```

Raw `f64` stays inside numerical kernels only, uses `f64::total_cmp` for ordering, and never derives `PartialEq` (`DERIVED_FLOAT_PARTIAL_EQ`).

## Naming & Canonical Vocabulary

### Canonical Terms

| Concept | Canonical Type / Name | Notes |
| --- | --- | --- |
| Decision variable | `Var` | Public modeling handle |
| Original column index | `OrigCol` | Input problem space |
| Presolved column index | `PresolvedCol` | Post-presolve space |
| Block column index | `BlockCol` | Decomposed block space |
| LP column index | `LpCol` | Simplex tableau/basis space |
| Bound direction | `BoundSide` | `Lower` / `Upper` |
| Bound endpoint | `Endpoint` | Finite `Rational` or unbounded |
| Variable domain | `Interval` | Pair of lower/upper `Endpoint`s |
| Objective direction | `ObjSense` | `Minimize` / `Maximize` |
| Constraint sense | `RelSense` | `Le` / `Eq` / `Ge` |
| Work unit / snapshot | `Work`, `WorkMark` | Deterministic cost accounting |
| Operation count | `Ops` | Fine-grained work input |
| Limits | `BudgetCap`, `StopCap` | Phase/solve stop conditions |
| Ratios | `PerMille`, `Ppm` | Exact integer-scaled fractions |
| Compiled model | `CompiledModel` | Immutable canonical IR |
| Domain owner | `DomainEngine` | Single owner of bounds & trail |
| Exact scalar | `Rational` | Workspace canonical exact number |
| Stable IDs | `NodeId`, `WorkerId`, `CutId`, `RuleId`, `FamilyId` | Typed identifiers |

### Naming Principles

- Use the Canonical Vocabulary Table above for shared concepts, index spaces, work units, and IDs.
- Never repeat a type's unit in the field or parameter name (for example, `budget: Work`, not `budget_sub_ticks: Work`).
- Avoid cryptic ad-hoc abbreviations outside standard LP/MIP terms (`lp`, `mip`, `milp`, `lb`, `ub`, `rhs`, `lhs`, `obj`, `col`, `row`, `var`, `sym`, `heur`, `cert`, `gcd`, `lcm`, `lu`, `vipr`, `mps`, `ppm`, `id`).
- Avoid module stuttering in qualified paths (prefer `domain::Engine`, `cuts::Pool`, and `lp::Session`).
- Follow standard Rust method prefixes—`as_` (cheap borrow), `to_` (expensive/allocating conversion), `into_` (consuming conversion), and `is_` (boolean predicate)—enforced by Clippy.
- Prefer `Self` in constructor return types, `is_*`/`has_*` prefixes on boolean fields, and `len() -> usize` (or `*_count() -> usize` for domain counts).

## One Canonical Way Registry

| Need | Canonical Choice | Avoid |
| --- | --- | --- |
| Ordered map / set | `BTreeMap` / `BTreeSet` | `HashMap` / `HashSet` / `RandomState` |
| Float ordering | `f64::total_cmp` / `f32::total_cmp` | `partial_cmp` |
| Float max tracking | `milp_core::units::Peak` | `f64::max` / `f64::min` / `total_cmp` loops |
| Float bit encoding | `milp_exact::Dyadic` / `mul_pow2` | Ad-hoc `to_bits` / `from_bits` |
| Effort / timeout | `Work` / `WorkMark` / `Deadline` / `BudgetCap` / `StopCap` | `Instant::now` / `SystemTime::now` |
| Errors | `thiserror::Error` enums | `unwrap()` / `expect()` / `panic!()` |
| Parallelism | Unified `W = 1..N` pool | `rayon`, `tokio` |
| Module layout | `foo.rs` + `foo/*.rs` | `foo/mod.rs` (`mod_module_files = "deny"`) |
| Exact scalars | `Rational` (`milp-exact`) | Ad-hoc unverified floats |

## File, Module, Function & Visibility Limits

| Dimension | Target / Hard Limit | Enforced By |
| --- | --- | --- |
| File length | 200–800 LOC cohesive target | Code review |
| Function length | `<= 150` lines | `clippy::too_many_lines` |
| Cognitive complexity | `<= 30` | `clippy::cognitive_complexity` |
| Function arguments | `<= 6` | `clippy::too_many_arguments` |
| Booleans in struct / fn | `<= 1` | `clippy::struct_excessive_bools`, `fn_params_excessive_bools` |
| Unit tests | Sibling `tests.rs` or `tests/` directory | Convention |
| Module specs | `//!` rustdoc on every module | `just doc` (`-D warnings`) |
| Visibility | Minimal (`pub(crate)` by default; no `unreachable_pub`) | `rustc` |

## Custom Dylint Lints (`tools/dylint`)

All sixteen structural lints run under `just dylint` (with `--all-features`; UI tests run under `just dylint-test`; on NixOS, `rustup` must precede the Nix Rust toolchain on `PATH` so `tools/dylint/rust-toolchain.toml` is honored). All of them skip macro expansions (except `DERIVED_FLOAT_PARTIAL_EQ` and `DERIVED_FLOAT_PARTIAL_ORD`, which inspect derive expansions); all except `CFG_TEST_IN_PROD`, `FORBID_DYLINT_SUPPRESSION`, and `MODULE_LAYERS` also skip test code (`MODULE_LAYERS` skips `#[cfg(test)]` declarations during its unclassified-module check).

| Lint | Rejects |
| --- | --- |
| `MIXED_FIELD_VISIBILITY` | Structs whose fields do not all share one visibility (`pub`, `pub(crate)`, `pub(super)`, or private) |
| `TUPLE_REF_PARAMS` | Function parameters, destructured or not, whose type is a tuple with two or more references |
| `MUT_BORROW_BAG` | Structs with four or more `&mut` fields, looking through `Option` and `Box` |
| `STRUCT_FIELD_LIMIT` | Structs with more than 8 fields |
| `REDUNDANT_LEN_FIELD` | Structs storing a redundant integer length/count field alongside a collection (`Vec`, `IndexVec`, `BTreeMap`, `BTreeSet`, `VecDeque`, `Lines`, `Matrix`) |
| `MIXED_SCRATCH_OWNER` | Structs mixing 2 or more scratch fields with domain/model state or borrows (including one level into private helper structs) |
| `SWALLOWED_INVARIANT_ERROR` | Discarding or defaulting (`.ok()`, `.unwrap_or*()`, `.map_or*()`, `let Ok(...)`, `let _ = ...`, `_ = ...`) a `Result` whose error type transitively contains `milp_core::invariant::Error` |
| `SWALLOWED_CONVERSION_ERROR` | Silently defaulting (`.unwrap_or*()`, `.map_or*()`, `.ok().unwrap_or*()`, `let Ok(...)`) a `TryFrom`/`TryInto` result or any `Result<_, TryFromIntError>` |
| `FOREIGN_FREE_FN` | Free functions (outside `milp-exact` and `milp-core::util`) whose signature references zero non-error local types or traits |
| `ORPHAN_FREE_FN` | Free functions with parameters (outside `milp-exact` and `milp-core::util`) whose non-error local types and traits all come from a single unrelated module |
| `CFG_TEST_IN_PROD` | `#[cfg(test)]` on production struct fields, enum variants, or statements/expressions in non-test functions |
| `FORBID_DYLINT_SUPPRESSION` | `#[expect]`/`#[allow]` (direct or via `cfg_attr`) suppressing Dylint lints or structural Clippy limits (`too_many_arguments`, `too_many_lines`, `cognitive_complexity`, `struct_excessive_bools`) in production code |
| `EXACT_CRATE_PURITY` | Raw `f64`/`f32` literals, `to_f64`, or float arithmetic inside `milp_exact` outside allowlisted IEEE-754 codec modules |
| `MODULE_LAYERS` | Imports, inline paths, and unclassified non-test top-level modules across `milp_exact`, `milp_core`, `milp_format`, `milp_simplex`, and `milp` (strictly downward 0..17 table for `milp_simplex` root + `engine` modules) |
| `DERIVED_FLOAT_PARTIAL_EQ` | `#[derive(PartialEq)]` on structs or enums containing raw `f64`/`f32` fields (use `FiniteF64`, implement `PartialEq` via `total_cmp`, or omit the derive) |
| `DERIVED_FLOAT_PARTIAL_ORD` | `#[derive(PartialOrd)]` on structs or enums containing raw `f64`/`f32` fields (use `FiniteF64`, implement `PartialOrd` via `total_cmp`, or omit the derive) |

Dimensional work units (`Work`, `WorkMark`, `Ops`, `BudgetCap`, `StopCap`) are enforced directly by the type system rather than by a name-based raw-integer lint. Structural naming is handled natively by Clippy's `module_name_repetitions`, `enum_variant_names`, and `wrong_self_convention`.

## Release Order

Because workspace crates use exact internal version pins (`=X.Y.Z`), publish in strict topological order:

1. `milp-exact`
2. `milp-core`
3. `milp-format`
4. `milp-simplex`
5. `milp`
6. `milp-cli`

Ensure `just ci` passes on the release commit, update `CHANGELOG.md`, and tag `vX.Y.Z` before triggering the release workflow.

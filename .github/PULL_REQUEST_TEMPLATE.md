## Summary

<!-- Describe what this PR changes and why. -->

## Related Issues

<!-- e.g. Fixes #123 -->

## Checklist

- [ ] `just fast` passes locally (clean-room, hygiene, nightly `fmt-check`, `clippy`, `dylint`, `nextest`).
- [ ] `just verify` passes locally (`check-boundaries`, `wasm`, `doc`, `deny`).
- [ ] No `unsafe` code, no `HashMap`/`HashSet`/`RandomState`, and no wall-clock calls added.
- [ ] Module-level `//!` rustdoc updated for any new or changed invariants.
- [ ] Canonical vocabulary and naming rules from `CONTRIBUTING.md` followed.
- [ ] Clean-room verified: no external/commercial solver names, AI tool/model/vendor strings, local paths, or internal planning jargon in code, docs, or commit messages.
- [ ] No `.mps`, `.mps.gz`, or `proptest-regressions/` files committed.
- [ ] If any lint, crate boundary, public API, or certificate format changed, escalation gate noted below.

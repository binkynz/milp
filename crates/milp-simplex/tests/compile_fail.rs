#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Compile-fail UI tests verifying opaque handle and proof-token invariants of `milp-simplex`.

#[test]
fn compile_fail_ui() {
    let cases = trybuild::TestCases::new();
    cases.compile_fail("tests/ui/*.rs");
}

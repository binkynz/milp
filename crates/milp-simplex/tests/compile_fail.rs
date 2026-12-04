#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Compile-fail UI tests verifying opaque handle and proof-token invariants of `milp-simplex`.

#[test]
fn compile_fail_ui() {
    if !on_pinned_toolchain() {
        return;
    }

    let cases = trybuild::TestCases::new();
    cases.compile_fail("tests/ui/*.rs");
}

// The ids and proof tokens the engine hands out cannot be made outside the crate, so a caller can
// only name a basis position, column, row, row-set version, proof binding or renumbering the
// engine itself gave it. Each case must fail to compile.
#[test]
fn ids_cannot_be_minted_outside_the_crate() {
    if !on_pinned_toolchain() {
        return;
    }

    trybuild::TestCases::new().compile_fail("tests/minting/*.rs");
}

const TOOLCHAIN: &str = "1.97.1";

fn on_pinned_toolchain() -> bool {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = std::process::Command::new(rustc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .unwrap_or_default();
    let pinned = version.starts_with(&format!("rustc {TOOLCHAIN} "));
    if !pinned {
        eprintln!(
            "skipping compile-fail UI tests: expected rustc {TOOLCHAIN}, got {}",
            version.trim()
        );
    }

    pinned
}

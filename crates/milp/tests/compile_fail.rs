#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Compile-fail UI tests verifying type-level guarantees of the public `milp` API.
//!
//! Regenerate expected `.stderr` files on the pinned toolchain with:
//! `TRYBUILD=overwrite cargo test -p milp --test compile_fail`

#[test]
fn public_api_compile_fail_guarantees() {
    if !on_pinned_toolchain() {
        return;
    }

    let cases = trybuild::TestCases::new();
    cases.compile_fail("tests/ui/*.rs");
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

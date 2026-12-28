//! Declares the `kani` cfg so proof harnesses do not trip the `unexpected_cfgs` lint.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(kani)");
}

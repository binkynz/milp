// compile-flags: --crate-name milp_simplex
#![allow(dead_code, foreign_free_fn)]

struct Scattered;
struct BitSet;
struct Model;

struct TenFieldsEnforced {
    f1: u32,
    f2: u32,
    f3: u32,
    f4: u32,
    f5: u32,
    f6: u32,
    f7: u32,
    f8: u32,
    f9: u32,
    f10: u32,
}

struct RedundantLenEnforced {
    len: usize,
    items: Vec<u32>,
}

struct MixedScratchEnforced<'a> {
    model: &'a Model,
    a: Scattered,
    b: BitSet,
}

fn enforced_conversion_checks(flag: bool, x: usize) -> u32 {
    let a = if let Ok(v) = u32::try_from(x) { v } else { 0 };
    let b = if flag && let Ok(v) = u32::try_from(x) { v } else { 0 };
    let c = u32::try_from(x).ok().unwrap_or(0);
    a + b + c
}

fn main() {}

// compile-flags: --crate-name milp_core
#![allow(dead_code)]

use std::collections::BTreeMap;

struct IndexVec<T>(Vec<T>);
struct Lines<T>(Vec<T>);

struct BadVec {
    len: usize,
    items: Vec<u32>,
}

struct BadIndexVec {
    dim: u32,
    items: IndexVec<u32>,
}

struct BadMap {
    entry_count: u64,
    entries: BTreeMap<u32, u32>,
}

struct BadLines {
    original_vars: usize,
    original_rows: u32,
    lines: Lines<u32>,
}

struct OkNoCollection {
    len: usize,
    dim: u32,
}

struct OkSignedOrOtherName {
    len: i32,
    total: usize,
    items: Vec<u32>,
}

fn main() {}

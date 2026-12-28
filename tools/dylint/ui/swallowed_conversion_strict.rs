// compile-flags: --crate-name milp_core
#![allow(dead_code, foreign_free_fn)]

fn bad_if_let_ok(x: usize) -> u32 {
    if let Ok(val) = u32::try_from(x) { val } else { 0 }
}

fn bad_let_chain_ok(flag: bool, x: usize) -> u32 {
    if flag && let Ok(val) = u32::try_from(x) { val } else { 0 }
}

fn bad_ok_unwrap_or(x: usize) -> u32 {
    u32::try_from(x).ok().unwrap_or(0)
}

fn bad_ok_unwrap_or_default(x: usize) -> u32 {
    u32::try_from(x).ok().unwrap_or_default()
}

fn bad_ok_unwrap_or_else(x: usize) -> u32 {
    u32::try_from(x).ok().unwrap_or_else(|| 7)
}

fn ok_plain_ok(x: usize) -> Option<u32> {
    u32::try_from(x).ok()
}

fn ok_propagate(x: usize) -> Result<u32, std::num::TryFromIntError> {
    let val = u32::try_from(x)?;
    Ok(val)
}

fn main() {}

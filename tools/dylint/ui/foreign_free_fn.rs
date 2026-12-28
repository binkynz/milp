#![allow(dead_code)]

struct LocalType(u32);
trait LocalTrait {}

impl LocalType {
    fn mix(x: u64) -> u64 {
        x.wrapping_mul(3)
    }
}

fn ok_zero_arg() -> u32 {
    7
}

fn ok_uses_local_param(val: &LocalType) -> u32 {
    val.0
}

fn ok_uses_local_return(x: u32) -> LocalType {
    LocalType(x)
}

fn ok_uses_local_bound<T: LocalTrait>(_val: T) {}

fn ok_uses_local_opaque(_x: u32) -> impl LocalTrait {
    struct Impl;
    impl LocalTrait for Impl {}
    Impl
}

fn bad_primitive_helper(x: u64) -> Option<i32> {
    x.checked_ilog2().map(|v| i32::from_le_bytes(v.to_le_bytes()))
}

fn bad_option_combinator(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a.zip(b).map(|(x, y)| x.min(y)).or(a).or(b)
}

#[cfg(test)]
mod tests {
    fn allowed_in_tests(x: u64) -> u64 {
        x + 1
    }
}

fn main() {}

#![allow(dead_code)]

struct LocalType(u32);
struct LocalError;
trait LocalTrait {}

mod other_mod {
    pub struct OtherType(pub u32);
}

mod consumer_mod {
    use super::other_mod::OtherType;

    pub fn bad_orphan_free_fn(o: &OtherType) -> u32 {
        o.0
    }
}

impl LocalType {
    fn ok_associated_helper(x: u64) -> u64 {
        x.wrapping_mul(3)
    }

    fn ok_zero_arg() -> u32 {
        7
    }

    fn ok_self_method(&self, x: u64) -> u64 {
        x.wrapping_add(u64::from(self.0))
    }

    fn ok_returns_self(x: u32) -> Self {
        Self(x)
    }

    fn ok_static_other_module_type(o: &other_mod::OtherType) -> u32 {
        o.0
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

fn bad_error_only_free(x: u64) -> Result<u64, LocalError> {
    Ok(x)
}

#[cfg(test)]
mod tests {
    fn allowed_in_tests(x: u64) -> u64 {
        x + 1
    }
}

fn main() {}

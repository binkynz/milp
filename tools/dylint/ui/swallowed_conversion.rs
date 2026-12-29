#![allow(dead_code)]

struct CustomErr;
struct Num(i32);

impl TryFrom<i32> for Num {
    type Error = CustomErr;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        if value >= 0 { Ok(Self(value)) } else { Err(CustomErr) }
    }
}

fn ok_option_propagation(x: usize) -> Option<u32> {
    u32::try_from(x).ok()
}

fn ok_try_question_mark(x: usize) -> Result<u32, std::num::TryFromIntError> {
    let val = u32::try_from(x)?;
    Ok(val)
}

fn ok_infallible_try_from(x: usize) -> usize {
    usize::try_from(x).map_or(0, |v| v) + usize::try_from(x).map_or_else(|_| 0, |v| v)
}

fn bad_map_or(x: usize) -> u32 {
    u32::try_from(x).map_or(0, |v| v)
}

fn bad_map_or_else(x: usize) -> u32 {
    u32::try_from(x).map_or_else(|_| 0, |v| v)
}

#[cfg(any(test, unix))]
fn bad_cfg_any_bypass(x: usize) -> u32 {
    u32::try_from(x).unwrap_or(0)
}

fn bad_try_from_unwrap_or(x: usize) -> u32 {
    u32::try_from(x).unwrap_or(0)
}

fn bad_try_from_multiline_chain(x: u128) -> u64 {
    u64::try_from(x)
        .or_else(|_| u64::try_from(x % 7))
        .unwrap_or(0)
}

fn bad_try_into_default(x: usize) -> u32 {
    x.try_into().unwrap_or_default()
}

fn bad_custom_try_from(x: i32) -> Num {
    Num::try_from(x).unwrap_or_else(|_| Num(0))
}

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

fn bad_ok_map_or(x: usize) -> u32 {
    u32::try_from(x).ok().map_or(0, |v| v)
}

fn bad_ok_map_or_else(x: usize) -> u32 {
    u32::try_from(x).ok().map_or_else(|| 0, |v| v)
}

fn bad_ufcs_unwrap_or(x: usize) -> u32 {
    Result::unwrap_or(u32::try_from(x), 0)
}

fn bad_let_underscore(x: usize) {
    let _ = u32::try_from(x);
}

fn bad_wild_assign(x: usize) {
    _ = u32::try_from(x);
}

fn bad_ref_try_from_int_err(res: Result<u32, &std::num::TryFromIntError>) -> u32 {
    res.unwrap_or(0)
}

#[cfg(test)]
mod tests {
    fn allowed_in_tests(x: usize) -> u32 {
        u32::try_from(x).unwrap_or(0)
    }
}

fn main() {}

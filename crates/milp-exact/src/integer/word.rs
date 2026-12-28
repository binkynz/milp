//! Single-word building blocks shared by every multi-word kernel in the crate.
//!
//! Every function is total: carries and high halves are returned, never dropped. Bit
//! reinterpretation between signed and unsigned words goes through native-endian bytes, so no
//! function relies on a truncating cast.

/// Bits in one limb.
pub(crate) const BITS: u32 = u64::BITS;

/// Low 64 bits of a double word.
#[inline]
pub(crate) const fn low(value: u128) -> u64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = value.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
}

/// High 64 bits of a double word.
#[inline]
pub(crate) const fn high(value: u128) -> u64 {
    let [.., b0, b1, b2, b3, b4, b5, b6, b7] = value.to_le_bytes();
    u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
}

/// Lossless conversion from `usize` to `u64` on targets up to 64 bits wide.
#[inline]
pub(crate) fn usize_to_u64(value: usize) -> u64 {
    const {
        assert!(usize::BITS <= u64::BITS);
    }
    let mut out = 0_u64;
    for &byte in value.to_le_bytes().iter().rev() {
        out = (out << 8) | u64::from(byte);
    }
    out
}

/// The double word `high * 2^64 + low`.
#[inline]
pub(crate) fn join(low: u64, high: u64) -> u128 {
    u128::from(low) | (u128::from(high) << 64)
}

/// Two's-complement bit pattern of a signed double word.
#[inline]
pub(crate) const fn to_bits(value: i128) -> u128 {
    u128::from_ne_bytes(value.to_ne_bytes())
}

/// Signed double word with the two's-complement pattern `bits`.
#[inline]
pub(crate) const fn from_bits(bits: u128) -> i128 {
    i128::from_ne_bytes(bits.to_ne_bytes())
}

/// Computes `a + b + carry`, returning the sum modulo `2^64` and the carry out.
#[inline]
pub(crate) fn add_carry(a: u64, b: u64, carry: bool) -> (u64, bool) {
    let (sum, first) = a.overflowing_add(b);
    let (sum, second) = sum.overflowing_add(u64::from(carry));
    (sum, first || second)
}

/// Computes `a - b - borrow`, returning the difference modulo `2^64` and the borrow out.
#[inline]
pub(crate) fn sub_borrow(a: u64, b: u64, borrow: bool) -> (u64, bool) {
    let (difference, first) = a.overflowing_sub(b);
    let (difference, second) = difference.overflowing_sub(u64::from(borrow));
    (difference, first || second)
}

/// Computes `a * b + c + d` as `(low, high)`; the total never exceeds `2^128 - 1`.
#[inline]
pub(crate) fn mul_add(a: u64, b: u64, c: u64, d: u64) -> (u64, u64) {
    let total = u128::from(a) * u128::from(b) + u128::from(c) + u128::from(d);
    (low(total), high(total))
}

/// Full 256-bit product of two double words as `(high, low)`, which orders lexicographically.
pub(crate) fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    let (p0, carry) = mul_add(low(a), low(b), 0, 0);
    let (p1, p2) = mul_add(low(a), high(b), carry, 0);
    let (p1, carry) = mul_add(high(a), low(b), p1, 0);
    let (p2, p3) = mul_add(high(a), high(b), p2, carry);
    (join(p2, p3), join(p0, p1))
}

/// Inverse of an odd `value` modulo `2^64`.
///
/// `value * value == 1 (mod 8)`, so `value` is its own inverse to 3 bits and each of the five
/// Newton steps doubles that precision.
#[inline]
pub(crate) const fn inverse(value: u64) -> u64 {
    let mut inverse = value;
    let mut step = 0;
    while step < 5 {
        inverse = inverse.wrapping_mul(2_u64.wrapping_sub(value.wrapping_mul(inverse)));
        step += 1;
    }
    inverse
}

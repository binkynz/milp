//! Unsigned little-endian limb kernels shared by the fixed-width integers.
//!
//! Every kernel works on plain slices, so [`super::Wide`] and [`crate::vast::Vast`] use the same
//! code at their own widths. Carries, borrows, and truncation are part of each contract; signs and
//! range checks belong to the callers.
//!
//! # References
//!
//! - D. E. Knuth (1997), *The Art of Computer Programming*, volume 2, section 4.3.1, Algorithm D
//!   (long division).

use std::cmp::Ordering;

use crate::integer::word;

/// Largest power of ten below `2^64`, and its digit count is the chunk width in [`decimal`].
const DECIMAL_CHUNK: u64 = 10_000_000_000_000_000_000;

/// Number of limbs up to and including the highest nonzero one.
#[inline]
pub(crate) fn significant(limbs: &[u64]) -> usize {
    limbs
        .iter()
        .rposition(|&limb| limb != 0)
        .map_or(0, |at| at + 1)
}

/// `limbs` without its high zero limbs.
#[inline]
pub(crate) fn trim(limbs: &[u64]) -> &[u64] {
    limbs.get(..significant(limbs)).unwrap_or_default()
}

/// The low `N` limbs of `limbs`, zero-extended when it is shorter.
#[inline]
pub(crate) fn resize<const N: usize>(limbs: &[u64]) -> [u64; N] {
    let mut resized = [0; N];
    for (slot, &limb) in resized.iter_mut().zip(limbs) {
        *slot = limb;
    }
    resized
}

/// Position of the highest set bit plus one, or `0` for zero.
pub(crate) fn bit_length(limbs: &[u64]) -> u32 {
    let mut length = 0;
    for (place, &limb) in (0_u32..).step_by(64).zip(limbs) {
        if limb != 0 {
            length = place + (word::BITS - limb.leading_zeros());
        }
    }
    length
}

/// Position of the lowest set bit, or `None` for zero.
pub(crate) fn trailing_zeros(limbs: &[u64]) -> Option<u32> {
    (0_u32..)
        .step_by(64)
        .zip(limbs)
        .find(|&(_, &limb)| limb != 0)
        .map(|(place, limb)| place + limb.trailing_zeros())
}

/// Compares two values; the slices may differ in length.
pub(crate) fn compare(first: &[u64], second: &[u64]) -> Ordering {
    let (first, second) = (trim(first), trim(second));
    first
        .len()
        .cmp(&second.len())
        .then_with(|| first.iter().rev().cmp(second.iter().rev()))
}

/// Compares `first * second` with `third * fourth` exactly, given that both fit in `N` limbs.
pub(crate) fn compare_products<const N: usize>(
    first: &[u64],
    second: &[u64],
    third: &[u64],
    fourth: &[u64],
) -> Ordering {
    let mut left = [0; N];
    let mut right = [0; N];
    multiply(&mut left, trim(first), trim(second));
    multiply(&mut right, trim(third), trim(fourth));
    compare(&left, &right)
}

/// Computes `target += addend` modulo the width of `target` and returns the carry out.
///
/// `addend` must not be longer than `target`.
pub(crate) fn add_assign(target: &mut [u64], addend: &[u64]) -> bool {
    let mut carry = false;
    let mut digits = addend.iter().copied();
    for slot in target {
        let digit = match digits.next() {
            Some(digit) => digit,
            None if carry => 0,
            None => return false,
        };
        (*slot, carry) = word::add_carry(*slot, digit, carry);
    }
    carry
}

/// Computes `target -= subtrahend` modulo the width of `target` and returns the borrow out.
///
/// `subtrahend` must not be longer than `target`.
pub(crate) fn sub_assign(target: &mut [u64], subtrahend: &[u64]) -> bool {
    let mut borrow = false;
    let mut digits = subtrahend.iter().copied();
    for slot in target {
        let digit = match digits.next() {
            Some(digit) => digit,
            None if borrow => 0,
            None => return false,
        };
        (*slot, borrow) = word::sub_borrow(*slot, digit, borrow);
    }
    borrow
}

/// Two's-complement negation modulo the width of `limbs`.
pub(crate) fn negate(limbs: &mut [u64]) {
    let mut carry = true;
    for limb in limbs {
        (*limb, carry) = (!*limb).overflowing_add(u64::from(carry));
    }
}

/// Writes `first * second` modulo the width of `product`, which must be zeroed on entry.
pub(crate) fn multiply(product: &mut [u64], first: &[u64], second: &[u64]) {
    for (offset, &digit) in first.iter().enumerate() {
        let mut carry = 0;
        let mut slots = product.iter_mut().skip(offset);
        for (&other, slot) in second.iter().zip(slots.by_ref()) {
            (*slot, carry) = word::mul_add(digit, other, *slot, carry);
        }
        // Earlier rows end one limb lower, so this slot is still zero.
        if let Some(slot) = slots.next() {
            *slot = carry;
        }
    }
}

/// Shifts left by `bits` modulo the width of `limbs`.
pub(crate) fn shift_left(limbs: &mut [u64], bits: u32) {
    let (words, rest) = split_shift(bits);
    let words = min_words(words, limbs.len());
    if words > 0 {
        limbs.rotate_right(words);
        limbs.iter_mut().take(words).for_each(|limb| *limb = 0);
    }
    if rest > 0 {
        let mut carry = 0;
        for limb in limbs {
            let next = *limb >> (word::BITS - rest);
            *limb = (*limb << rest) | carry;
            carry = next;
        }
    }
}

/// Shifts right by `bits`, feeding `fill` (all zeros or all ones) in from above.
pub(crate) fn shift_right(limbs: &mut [u64], bits: u32, fill: u64) {
    let (words, rest) = split_shift(bits);
    let words = min_words(words, limbs.len());
    if words > 0 {
        limbs.rotate_left(words);
        limbs
            .iter_mut()
            .rev()
            .take(words)
            .for_each(|limb| *limb = fill);
    }
    if rest > 0 {
        let mut carry = fill << (word::BITS - rest);
        for limb in limbs.iter_mut().rev() {
            let next = *limb << (word::BITS - rest);
            *limb = (*limb >> rest) | carry;
            carry = next;
        }
    }
}

/// Reduces `limbs` modulo `2^bits`.
pub(crate) fn mask_low(limbs: &mut [u64], bits: u32) {
    let (words, rest) = split_shift(bits);
    let words = min_words(words, limbs.len());
    let mut tail = limbs.iter_mut().skip(words);
    if rest > 0
        && let Some(limb) = tail.next()
    {
        *limb &= (1 << rest) - 1;
    }
    tail.for_each(|limb| *limb = 0);
}

/// Divides `limbs` in place by a nonzero single limb and returns the remainder.
pub(crate) fn divide_small(limbs: &mut [u64], divisor: u64) -> u64 {
    let wide_divisor = u128::from(divisor);
    let mut remainder = 0;
    for limb in limbs.iter_mut().rev() {
        let partial = word::join(*limb, remainder);
        // `remainder < divisor`, so the quotient digit fits in one limb.
        *limb = word::low(partial / wide_divisor);
        remainder = word::low(partial % wide_divisor);
    }
    remainder
}

/// Long division: leaves the remainder in `numerator` and writes the quotient.
///
/// `numerator` needs at least one high zero limb of headroom. `quotient` must be zeroed; digits
/// past its end are discarded, so an empty slice computes the remainder alone. `divisor` is
/// normalized in place and restored. Returns `None` for a zero divisor or missing headroom.
pub(crate) fn divide(
    numerator: &mut [u64],
    divisor: &mut [u64],
    quotient: &mut [u64],
) -> Option<()> {
    let used = significant(divisor);
    let divisor = divisor.get_mut(..used)?;
    let shift = divisor.last()?.leading_zeros();
    let length = significant(numerator);
    let numerator = numerator.get_mut(..=length)?;

    if let [single] = &*divisor {
        let remainder = divide_small(numerator, *single);
        for (slot, &digit) in quotient.iter_mut().zip(numerator.iter()) {
            *slot = digit;
        }
        numerator.fill(0);
        *numerator.first_mut()? = remainder;
        return Some(());
    }
    let Some(last) = length.checked_sub(used) else {
        return Some(());
    };

    shift_left(divisor, shift);
    shift_left(numerator, shift);
    for offset in (0..=last).rev() {
        let window = numerator.get_mut(offset..=offset + used)?;
        let digit = quotient_digit(window, divisor)?;
        if let Some(slot) = quotient.get_mut(offset) {
            *slot = digit;
        }
    }
    shift_right(divisor, shift, 0);
    shift_right(numerator, shift, 0);
    Some(())
}

/// Computes one quotient digit and subtracts its multiple of `divisor` from `window`.
///
/// `divisor` is normalized with at least two limbs, `window` is one limb longer, and the window
/// without its lowest limb is below `divisor`.
fn quotient_digit(window: &mut [u64], divisor: &[u64]) -> Option<u64> {
    let [.., second, top] = *divisor else {
        return None;
    };
    let [.., low, middle, high] = *window else {
        return None;
    };
    let mut digit = u64::MAX;
    if high < top {
        let leading = word::join(middle, high);
        let mut rest = leading % u128::from(top);
        digit = word::low(leading / u128::from(top));
        while word::high(rest) == 0
            && u128::from(digit) * u128::from(second) > word::join(low, word::low(rest))
        {
            digit -= 1;
            rest += u128::from(top);
        }
    }

    let mut carry = 0;
    let mut borrow = false;
    for (slot, &limb) in window.iter_mut().zip(divisor) {
        let (product, next) = word::mul_add(digit, limb, carry, 0);
        (*slot, borrow) = word::sub_borrow(*slot, product, borrow);
        carry = next;
    }
    let last = window.last_mut()?;
    (*last, borrow) = word::sub_borrow(*last, carry, borrow);
    // The estimate never falls short; add back while the window is negative.
    while borrow {
        digit -= 1;
        borrow = !add_assign(window, divisor);
    }
    Some(digit)
}

/// Decimal digits of the value, consuming `limbs`.
pub(crate) fn decimal(limbs: &mut [u64]) -> String {
    let mut chunks = Vec::new();
    while significant(limbs) > 0 {
        chunks.push(divide_small(limbs, DECIMAL_CHUNK));
    }
    let padded: Vec<String> = chunks
        .iter()
        .rev()
        .map(|chunk| format!("{chunk:019}"))
        .collect();
    let digits = padded.concat();
    match digits.trim_start_matches('0') {
        "" => "0".to_owned(),
        digits => digits.to_owned(),
    }
}

/// Splits a bit shift into whole limbs and the bits left over.
fn split_shift(bits: u32) -> (u32, u32) {
    (bits / word::BITS, bits % word::BITS)
}

/// Caps a limb count at `len` without truncating casts.
fn min_words(words: u32, len: usize) -> usize {
    match usize::try_from(words) {
        Ok(count) => count.min(len),
        Err(_) => len,
    }
}

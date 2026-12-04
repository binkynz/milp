//! Unsigned 64-bit limb helpers for the 384-bit [`super::Wide`] integer.

use std::cmp::Ordering;

// Unsigned arithmetic on little-endian six-limb arrays.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limbs;

impl Limbs {
    pub(super) fn leading_zeros(limbs: [u64; 6]) -> u32 {
        let mut zeros = 0;
        for limb in limbs.iter().rev() {
            if *limb != 0 {
                return zeros + limb.leading_zeros();
            }
            zeros += 64;
        }
        zeros
    }

    pub(super) fn bit(limbs: [u64; 6], bit: u32) -> u64 {
        limbs
            .get((bit / 64) as usize)
            .map_or(0, |limb| (limb >> (bit % 64)) & 1)
    }

    pub(super) fn shift_left(limbs: [u64; 6], bits: u32) -> [u64; 6] {
        let words = (bits / 64) as usize;
        let rest = bits % 64;
        let mut shifted = [0; 6];
        // Each limb from `words` up takes the limb that many below, its bits raised, and the top
        // bits of the limb below that one.
        let mut below = 0;
        for (out, &limb) in shifted.iter_mut().skip(words).zip(limbs.iter()) {
            *out = if rest == 0 {
                limb
            } else {
                (limb << rest) | below
            };
            below = if rest == 0 { 0 } else { limb >> (64 - rest) };
        }
        shifted
    }

    pub(super) fn shift_right(limbs: [u64; 6], bits: u32, fill: u64) -> [u64; 6] {
        let words = (bits / 64) as usize;
        let rest = bits % 64;
        // A limb past the top reads as the fill, so every limb the shift empties is the fill.
        let mut shifted = [fill; 6];
        let pairs = limbs.iter().skip(words).zip(
            limbs
                .iter()
                .skip(words.saturating_add(1))
                .chain(std::iter::once(&fill)),
        );
        for (out, (&low, &high)) in shifted.iter_mut().zip(pairs) {
            *out = if rest == 0 {
                low
            } else {
                (low >> rest) | (high << (64 - rest))
            };
        }
        shifted
    }

    pub(super) fn compare(first: [u64; 6], second: [u64; 6]) -> Ordering {
        first
            .iter()
            .rev()
            .zip(second.iter().rev())
            .map(|(a, b)| a.cmp(b))
            .find(|ordering| ordering.is_ne())
            .unwrap_or(Ordering::Equal)
    }

    // Active-limb checked 384-bit unsigned product, returning None on overflow past 384 bits.
    #[inline]
    pub(super) fn product_checked(first: [u64; 6], second: [u64; 6]) -> Option<[u64; 6]> {
        let used_first = first
            .iter()
            .rposition(|&limb| limb != 0)
            .map_or(0, |at| at + 1);
        let used_second = second
            .iter()
            .rposition(|&limb| limb != 0)
            .map_or(0, |at| at + 1);
        if used_first == 0 || used_second == 0 {
            return Some([0; 6]);
        }
        if used_first == 1 && used_second == 1 {
            let total = u128::from(first[0]) * u128::from(second[0]);
            return Some([total as u64, (total >> 64) as u64, 0, 0, 0, 0]);
        }
        if used_first + used_second - 2 >= 6 {
            return None;
        }
        let mut product = [0_u64; 7];
        for (offset, &limb) in first.iter().enumerate().take(used_first) {
            if limb == 0 {
                continue;
            }
            let mut carry: u128 = 0;
            for (slot, &digit) in product
                .iter_mut()
                .skip(offset)
                .zip(second.iter().take(used_second))
            {
                let total = u128::from(limb) * u128::from(digit) + u128::from(*slot) + carry;
                *slot = total as u64;
                carry = total >> 64;
            }
            if let Some(slot) = product.get_mut(offset + used_second) {
                *slot = carry as u64;
            }
        }
        let [a, b, c, d, e, f, g] = product;
        (g == 0).then_some([a, b, c, d, e, f])
    }

    // Low 384 bits of the product `first * second`, skipping high cross terms.
    #[inline]
    pub(super) fn product_low(first: [u64; 6], second: [u64; 6]) -> [u64; 6] {
        let mut product = [0_u64; 6];
        for (offset, &limb) in first.iter().enumerate() {
            if limb == 0 {
                continue;
            }
            let mut carry: u128 = 0;
            for (slot, &digit) in product
                .iter_mut()
                .skip(offset)
                .zip(second.iter().take(6 - offset))
            {
                let total = u128::from(limb) * u128::from(digit) + u128::from(*slot) + carry;
                *slot = total as u64;
                carry = total >> 64;
            }
        }
        product
    }

    pub(super) fn subtract(first: [u64; 6], second: [u64; 6]) -> [u64; 6] {
        let mut limbs = [0; 6];
        let mut borrow = false;
        for ((out, a), b) in limbs.iter_mut().zip(first).zip(second) {
            let (difference, first) = a.overflowing_sub(b);
            let (difference, second) = difference.overflowing_sub(u64::from(borrow));
            *out = difference;
            borrow = first || second;
        }
        limbs
    }
}

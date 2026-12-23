//! Exact big-integer division shared by hold lowering and Farkas conflict rounding.

use num_traits::{Signed as _, Zero as _};

/// Computes exact mathematical `floor(num / den)` for nonzero `den` of either sign.
pub(crate) fn floor_div(num: &num_bigint::BigInt, den: &num_bigint::BigInt) -> num_bigint::BigInt {
    let (quot, rem) = (num / den, num % den);
    if !rem.is_zero() && (num.is_negative() != den.is_negative()) {
        quot - 1_i64
    } else {
        quot
    }
}

#[cfg(test)]
mod tests {
    use milp_core::util;

    fn floor_div(num: i128, den: i128) -> num_bigint::BigInt {
        super::floor_div(
            &num_bigint::BigInt::from(num),
            &num_bigint::BigInt::from(den),
        )
    }

    #[test]
    fn floor_div_matches_the_i128_floor_for_every_sign_pair() {
        for num in -13_i128..=13 {
            for den in (-5_i128..=5).filter(|&d| d != 0) {
                let want = util::floor_div_i128(num, den).unwrap();
                assert_eq!(
                    floor_div(num, den),
                    num_bigint::BigInt::from(want),
                    "{num} / {den}"
                );
            }
        }
    }

    #[test]
    fn floor_div_stays_exact_beyond_i128() {
        let want = num_bigint::BigInt::from(i128::MAX) + 1_i64;
        assert_eq!(floor_div(i128::MIN, -1), want);

        let huge = num_bigint::BigInt::from(i128::MIN) * 4_i64 - 1_i64;
        let four = num_bigint::BigInt::from(4_i64);
        let below = num_bigint::BigInt::from(i128::MIN) - 1_i64;
        assert_eq!(super::floor_div(&huge, &four), below);
    }
}

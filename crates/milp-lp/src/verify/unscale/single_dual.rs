//! Reduced costs pinned by a single non-integral dual multiplier.
//!
//! When the only non-integral scaled dual in column `j`'s support is `y_r = p / d` (lowest terms),
//! `rc_j + a * y_r` is an integer `K`. The identity is certified exactly by
//! `D | (rc_num_j + a * y_num_r)` over the shared dual denominator `D`, after which
//! `rc_j = (K d - a p) / d` reduces by the word-sized `gcd(|a|, d)` instead of a full-width GCD
//! against `D`. Columns that fail the certificate keep the shared-denominator reduction.

#[cfg(test)]
mod tests;

use num_traits::{ToPrimitive as _, Zero as _};

use milp_exact::{integer, number};

/// Non-integral dual rows met by one column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    /// No non-integral dual row meets the column.
    Free,
    /// Exactly one non-integral dual row, with the column's summed coefficient in that row.
    One { row: usize, coeff: i128 },
    /// Several (or unclassified) dual rows meet the column.
    Many,
}

/// Per-column single-dual links plus lowest-terms scaled duals of non-integral rows.
pub(super) struct Links {
    links: Vec<Link>,
    scaled: Vec<Option<num_rational::BigRational>>,
}

impl Links {
    /// Classifies every column against the rows whose canonical unscaled duals `out_duals` are
    /// non-integral once mapped back to scaled space.
    pub(super) fn build(
        rows: &[crate::MirrorRow],
        out_duals: &[number::Rational],
        col_count: usize,
        inv_sigma: &number::Rational,
    ) -> Self {
        let mut links = vec![Link::Free; col_count];
        let mut scaled = vec![None; rows.len()];
        for (r_idx, (row, out)) in rows.iter().zip(out_duals).enumerate() {
            if out.is_zero() {
                continue;
            }
            let y = scaled_dual(out, &row.scale, inv_sigma);
            if y.as_ref().is_some_and(number::Rational::is_integer) {
                continue;
            }
            let classified = y.is_some();
            if let (Some(y), Some(dst)) = (y, scaled.get_mut(r_idx)) {
                *dst = Some(y.into_big_rational());
            }
            for &(c_idx, coeff) in &row.terms {
                if coeff == 0 {
                    continue;
                }
                if let Some(link) = links.get_mut(c_idx) {
                    *link = next_link(*link, classified, r_idx, coeff);
                }
            }
        }
        Self { links, scaled }
    }

    /// Returns the canonical unscaled reduced cost `rc_num / y_den * scale * inv_sigma` of
    /// column `col` when its single-dual link certifies, else `None`.
    pub(super) fn reduce<'a>(
        &self,
        col: usize,
        rc_num: &num_bigint::BigInt,
        y_den: &num_bigint::BigInt,
        y_num: impl Fn(usize) -> Option<&'a num_bigint::BigInt>,
        scale: &number::Rational,
        inv_sigma: &number::Rational,
    ) -> Option<number::Rational> {
        let Link::One { row, coeff } = *self.links.get(col)? else {
            return None;
        };
        let y = self.scaled.get(row)?.as_ref()?;
        let ratio = super::scale_ratio(scale, inv_sigma);
        if ratio.is_zero() || ratio.as_ratio_i128().is_none() {
            return None;
        }
        let certified = rc_num + y_num(row)? * coeff;
        if !(&certified % y_den).is_zero() {
            return None;
        }
        let k = certified / y_den;
        let rc = pinned_rc(&k, coeff, y)?;
        Some(&rc * ratio.as_ref())
    }
}

fn next_link(link: Link, classified: bool, r_idx: usize, coeff: i64) -> Link {
    if !classified {
        return Link::Many;
    }
    match link {
        Link::Free => Link::One {
            row: r_idx,
            coeff: i128::from(coeff),
        },
        Link::One { row, coeff: acc } if row == r_idx => match acc.checked_add(i128::from(coeff)) {
            Some(0) => Link::Free,
            Some(sum) => Link::One { row, coeff: sum },
            None => Link::Many,
        },
        Link::One { .. } | Link::Many => Link::Many,
    }
}

/// Maps a canonical unscaled dual back to lowest-terms scaled space via a word-sized ratio.
fn scaled_dual(
    out: &number::Rational,
    row_scale: &number::Rational,
    inv_sigma: &number::Rational,
) -> Option<number::Rational> {
    let ratio = super::scale_ratio(row_scale, inv_sigma);
    let (rn, rd) = ratio.as_ratio_i128()?;
    if rn == 0 {
        return None;
    }
    let inverse = number::Rational::new(rd, rn).ok()?;
    Some(out * &inverse)
}

/// Returns canonical `k - coeff * y` for lowest-terms `y = p / d`, `d > 0`.
///
/// `gcd(k d - coeff p, d) = gcd(coeff p, d) = gcd(|coeff|, d)` because `gcd(p, d) = 1`, so one
/// word-sized GCD yields lowest terms.
fn pinned_rc(
    k: &num_bigint::BigInt,
    coeff: i128,
    y: &num_rational::BigRational,
) -> Option<number::Rational> {
    let (p, d) = (y.numer(), y.denom());
    let coeff_mag = coeff.unsigned_abs();
    if coeff_mag == 0 {
        return None;
    }
    let h = if coeff_mag == 1 {
        1
    } else {
        let d_rem = (d.magnitude() % num_bigint::BigUint::from(coeff_mag)).to_u128()?;
        integer::gcd_u128(d_rem, coeff_mag)
    };
    let mut numer = k * d - p * coeff;
    let mut denom = d.clone();
    if h > 1 {
        let h_big = num_bigint::BigInt::from(h);
        numer /= &h_big;
        denom /= &h_big;
    }
    Some(number::Rational::from_big(
        num_rational::BigRational::new_raw(numer, denom),
    ))
}

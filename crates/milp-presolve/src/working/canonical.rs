//! Exact GCD-normalized row forms, ratio comparison, and parallel row merging logic.

use std::cmp::Ordering;

use milp_core::domain;
use milp_core::model::column;

use crate::working::{row, strengthen};

/// Normalized row support `(slot, c_j)` with `gcd(|c_j|) = 1` and first nonzero `c_0 > 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CanonicalRow {
    pub(crate) key: Vec<(u32, i128)>,
    pub(crate) lower: Option<(i128, u128)>,
    pub(crate) upper: Option<(i128, u128)>,
}

/// Outcome of attempting to merge two parallel rows into one normalized constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MergeResult {
    Merged {
        terms: Vec<(u32, i64)>,
        lower: Option<i128>,
        upper: Option<i128>,
    },
    Infeasible,
    Invalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Orientation {
    Positive,
    Negated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoeffGuard {
    Admissible,
    Unbounded,
}

/// Exact rational-free normalization and parallel-row merging.
pub(crate) struct Canonical;

impl Canonical {
    /// Extracts normalized `(key, lower_ratio, upper_ratio)` ignoring fixed columns.
    ///
    /// Returns `None` when fewer than 2 unfixed live terms remain.
    pub(crate) fn normalize(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        kinds: &[column::Integrality],
    ) -> Option<CanonicalRow> {
        let mut live: Vec<(u32, i64)> = Vec::new();
        let mut fixed_sum = 0_i128;
        let mut all_integral = true;
        let mut g = 0_u128;
        for &(slot, a) in terms {
            if a == 0 {
                continue;
            }
            let idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(idx)?;
            let open = *opens.get(idx)?;
            let kind = *kinds.get(idx)?;
            if open.both_bounded() && bounds.is_fixed() {
                fixed_sum = fixed_sum
                    .checked_add(i128::from(a).checked_mul(i128::from(bounds.lower()))?)?;
                continue;
            }
            if kind != column::Integrality::Integer {
                all_integral = false;
            }
            g = strengthen::RowMath::gcd_u128(g, u128::from(a.unsigned_abs()));
            live.push((slot, a));
        }
        if live.len() < 2 || g == 0 {
            return None;
        }
        live.sort_unstable_by_key(|&(slot, _)| slot);
        let sign = match live.first() {
            Some(&(_, first_a)) if first_a < 0 => -1_i128,
            Some(_) => 1_i128,
            None => return None,
        };
        let scale = i128::try_from(g).ok()?;
        let key: Vec<(u32, i128)> = live
            .iter()
            .map(|&(slot, a)| {
                let reduced = (i128::from(a) / scale).checked_mul(sign)?;
                Some((slot, reduced))
            })
            .collect::<Option<Vec<_>>>()?;

        let lo_adj = match lower {
            Some(lo) => Some(lo.checked_sub(fixed_sum)?),
            None => None,
        };
        let hi_adj = match upper {
            Some(hi) => Some(hi.checked_sub(fixed_sum)?),
            None => None,
        };
        let (signed_lo, signed_hi) = if sign > 0 {
            (lo_adj, hi_adj)
        } else {
            (
                match hi_adj {
                    Some(v) => Some(v.checked_neg()?),
                    None => None,
                },
                match lo_adj {
                    Some(v) => Some(v.checked_neg()?),
                    None => None,
                },
            )
        };
        let lo_ratio = match signed_lo {
            Some(v) if all_integral => {
                let rounded = strengthen::RowMath::ceil_div(v, scale)?;
                Some((rounded, 1))
            }
            Some(v) => {
                let rg = strengthen::RowMath::gcd_u128(v.unsigned_abs(), g);
                let p = v / i128::try_from(rg).ok()?;
                let q = g / rg;
                Some((p, q))
            }
            None => None,
        };
        let hi_ratio = match signed_hi {
            Some(v) if all_integral => {
                let rounded = strengthen::RowMath::floor_div(v, scale)?;
                Some((rounded, 1))
            }
            Some(v) => {
                let rg = strengthen::RowMath::gcd_u128(v.unsigned_abs(), g);
                let p = v / i128::try_from(rg).ok()?;
                let q = g / rg;
                Some((p, q))
            }
            None => None,
        };

        Some(CanonicalRow {
            key,
            lower: lo_ratio,
            upper: hi_ratio,
        })
    }

    pub(crate) fn cmp_ratio(a: (i128, u128), b: (i128, u128)) -> Ordering {
        if a.0 >= 0 && b.0 < 0 {
            return Ordering::Greater;
        }
        if a.0 < 0 && b.0 >= 0 {
            return Ordering::Less;
        }
        let lhs = mul_wide(a.0.unsigned_abs(), b.1);
        let rhs = mul_wide(b.0.unsigned_abs(), a.1);
        if a.0 >= 0 {
            lhs.cmp(&rhs)
        } else {
            rhs.cmp(&lhs)
        }
    }

    pub(crate) fn merge_rows(
        first: (&[(u32, i64)], Option<i128>, Option<i128>),
        second: (&[(u32, i64)], Option<i128>, Option<i128>),
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        kinds: &[column::Integrality],
    ) -> MergeResult {
        let Some(c1) = Self::normalize(first.0, first.1, first.2, boxes, opens, kinds) else {
            return MergeResult::Invalid;
        };
        let Some(c2) = Self::normalize(second.0, second.1, second.2, boxes, opens, kinds) else {
            return MergeResult::Invalid;
        };
        if c1.key != c2.key {
            return MergeResult::Invalid;
        }
        let best_lo = match (c1.lower, c2.lower) {
            (Some(a), Some(b)) => match Self::cmp_ratio(a, b) {
                Ordering::Less => Some(b),
                Ordering::Equal | Ordering::Greater => Some(a),
            },
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let best_hi = match (c1.upper, c2.upper) {
            (Some(a), Some(b)) => match Self::cmp_ratio(a, b) {
                Ordering::Greater => Some(b),
                Ordering::Equal | Ordering::Less => Some(a),
            },
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let (Some(lo), Some(hi)) = (best_lo, best_hi)
            && Self::cmp_ratio(lo, hi) == Ordering::Greater
        {
            return MergeResult::Infeasible;
        }
        let dominates = |a_lo: Option<(i128, u128)>,
                         a_hi: Option<(i128, u128)>,
                         b_lo: Option<(i128, u128)>,
                         b_hi: Option<(i128, u128)>|
         -> bool {
            let lo_ok = match (a_lo, b_lo) {
                (_, None) => true,
                (None, Some(_)) => false,
                (Some(a), Some(b)) => Self::cmp_ratio(a, b) != Ordering::Less,
            };
            let hi_ok = match (a_hi, b_hi) {
                (_, None) => true,
                (None, Some(_)) => false,
                (Some(a), Some(b)) => Self::cmp_ratio(a, b) != Ordering::Greater,
            };

            lo_ok && hi_ok
        };
        let dominance_fallback = || -> MergeResult {
            if dominates(c1.lower, c1.upper, c2.lower, c2.upper) {
                MergeResult::Merged {
                    terms: first.0.to_vec(),
                    lower: first.1,
                    upper: first.2,
                }
            } else if dominates(c2.lower, c2.upper, c1.lower, c1.upper) {
                MergeResult::Merged {
                    terms: second.0.to_vec(),
                    lower: second.1,
                    upper: second.2,
                }
            } else {
                MergeResult::Invalid
            }
        };
        let Some(k) = strengthen::RowMath::lcm_u128(
            best_lo.map_or(1, |(_, q)| q),
            best_hi.map_or(1, |(_, q)| q),
        ) else {
            return dominance_fallback();
        };
        let Ok(k_i128) = i128::try_from(k) else {
            return dominance_fallback();
        };
        let scale_bound = |bound: Option<(i128, u128)>| -> Option<Option<i128>> {
            match bound {
                None => Some(None),
                Some((p, q)) => {
                    let mult = i128::try_from(k / q).ok()?;
                    Some(Some(p.checked_mul(mult)?))
                }
            }
        };
        let (Some(lower_pos), Some(upper_pos)) = (scale_bound(best_lo), scale_bound(best_hi))
        else {
            return dominance_fallback();
        };
        let coeff_limit = domain::Coefficient::LIMIT.unsigned_abs();
        let coeff_guard = match first
            .0
            .iter()
            .chain(second.0.iter())
            .all(|&(_, a)| a.unsigned_abs() <= coeff_limit)
        {
            true => CoeffGuard::Admissible,
            false => CoeffGuard::Unbounded,
        };
        if let Some(built) = pack_scaled(
            &c1.key,
            k_i128,
            lower_pos,
            upper_pos,
            Orientation::Positive,
            coeff_guard,
        ) {
            return MergeResult::Merged {
                terms: built.terms,
                lower: built.lower,
                upper: built.upper,
            };
        }
        if let Some(built) = pack_scaled(
            &c1.key,
            k_i128,
            lower_pos,
            upper_pos,
            Orientation::Negated,
            coeff_guard,
        ) {
            return MergeResult::Merged {
                terms: built.terms,
                lower: built.lower,
                upper: built.upper,
            };
        }

        dominance_fallback()
    }

    pub(crate) fn parallel_conflict(
        first: (&[(u32, i64)], Option<i128>, Option<i128>),
        second: (&[(u32, i64)], Option<i128>, Option<i128>),
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        kinds: &[column::Integrality],
    ) -> bool {
        matches!(
            Self::merge_rows(first, second, boxes, opens, kinds),
            MergeResult::Infeasible
        )
    }

    pub(crate) fn hash_key(key: &[(u32, i128)]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &(slot, c) in key {
            h ^= u64::from(slot);
            h = h.wrapping_mul(0x0100_0000_01b3);
            let raw = c.cast_unsigned();
            let lo = u64::try_from(raw & u128::from(u64::MAX)).unwrap_or(0);
            let hi = u64::try_from(raw >> 64).unwrap_or(0);
            h ^= lo;
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= hi;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }

        h
    }
}

struct PackedRow {
    terms: Vec<(u32, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
}

fn pack_scaled(
    key: &[(u32, i128)],
    k: i128,
    lower_pos: Option<i128>,
    upper_pos: Option<i128>,
    orientation: Orientation,
    coeff_guard: CoeffGuard,
) -> Option<PackedRow> {
    let mut terms = Vec::with_capacity(key.len());
    for &(slot, c) in key {
        let scaled = c.checked_mul(k)?;
        let signed = match orientation {
            Orientation::Negated => scaled.checked_neg()?,
            Orientation::Positive => scaled,
        };
        let coeff = i64::try_from(signed).ok()?;
        if coeff == 0
            || (coeff_guard == CoeffGuard::Admissible
                && coeff.unsigned_abs() > domain::Coefficient::LIMIT.unsigned_abs())
        {
            return None;
        }
        terms.push((slot, coeff));
    }
    let (lower, upper) = match orientation {
        Orientation::Positive => (lower_pos, upper_pos),
        Orientation::Negated => (
            match upper_pos {
                Some(u) => Some(u.checked_neg()?),
                None => None,
            },
            match lower_pos {
                Some(l) => Some(l.checked_neg()?),
                None => None,
            },
        ),
    };
    if lower.is_some_and(|v| !strengthen::side_fits(v))
        || upper.is_some_and(|v| !strengthen::side_fits(v))
    {
        return None;
    }

    Some(PackedRow {
        terms,
        lower,
        upper,
    })
}

fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    let mask = u128::from(u64::MAX);
    let (a_lo, a_hi) = (a & mask, a >> 64);
    let (b_lo, b_hi) = (b & mask, b >> 64);
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 64) + (p1 & mask) + (p2 & mask);
    let lo = (p0 & mask) | (mid << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);

    (hi, lo)
}

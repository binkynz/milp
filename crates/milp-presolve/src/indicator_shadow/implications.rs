//! Singleton and two-variable implication collectors for complementary indicator pairing.

use std::collections::BTreeMap;

use milp_core::{domain, problem};

use super::super::{math, working};

fn record_implied_singleton_bounds(
    ws: &working::Working,
    col: u32,
    coeff: i64,
    lower: Option<i128>,
    upper: Option<i128>,
    map: &mut BTreeMap<u32, (Option<i64>, Option<i64>)>,
) {
    if coeff == 0 {
        return;
    }
    let is_int = ws
        .cols
        .kinds
        .get(col as usize)
        .copied()
        .is_some_and(|k| matches!(k, problem::column::Integrality::Integer));
    let coeff_w = i128::from(coeff);
    let (raw_lo, raw_hi) = if coeff > 0 {
        (lower, upper)
    } else {
        (upper, lower)
    };
    let imp_lo = raw_lo.and_then(|num| {
        let raw = if is_int {
            math::RowMath::ceil_div(num, coeff_w)?
        } else {
            math::RowMath::floor_div(num, coeff_w)?
        };
        domain::Bounds::admits(raw)
            .then(|| i64::try_from(raw).ok())
            .flatten()
    });
    let imp_hi = raw_hi.and_then(|num| {
        let raw = if is_int {
            math::RowMath::floor_div(num, coeff_w)?
        } else {
            math::RowMath::ceil_div(num, coeff_w)?
        };
        domain::Bounds::admits(raw)
            .then(|| i64::try_from(raw).ok())
            .flatten()
    });
    let entry = map.entry(col).or_insert((None, None));
    if let Some(v) = imp_lo {
        entry.0 = Some(entry.0.map_or(v, |cur| cur.max(v)));
    }
    if let Some(v) = imp_hi {
        entry.1 = Some(entry.1.map_or(v, |cur| cur.min(v)));
    }
}

pub(super) fn collect_singleton_implications(
    ws: &working::Working,
    ind_indices: &[usize],
) -> BTreeMap<u32, (Option<i64>, Option<i64>)> {
    let mut map: BTreeMap<u32, (Option<i64>, Option<i64>)> = BTreeMap::new();
    for &i_idx in ind_indices {
        let Some(ind) = ws.form.indicators.get(i_idx) else {
            continue;
        };
        if ind.terms.len() != 1 {
            continue;
        }
        let Some(&(col, coeff)) = ind.terms.first() else {
            continue;
        };
        record_implied_singleton_bounds(ws, col, coeff, ind.lower, ind.upper, &mut map);
    }

    map
}

pub(super) fn collect_linear_two_var_implications(
    ws: &working::Working,
    lit: u32,
    row_indices: &[usize],
    lit_val: i64,
    map: &mut BTreeMap<u32, (Option<i64>, Option<i64>)>,
) {
    for &r_idx in row_indices {
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row.live || row.terms.len() != 2 {
            continue;
        }
        let (Some(&(c0, a0)), Some(&(c1, a1))) = (row.terms.first(), row.terms.get(1)) else {
            continue;
        };
        let (a_lit, col, a_col) = if c0 == lit {
            (a0, c1, a1)
        } else if c1 == lit {
            (a1, c0, a0)
        } else {
            continue;
        };
        let Some(shift) = i128::from(a_lit).checked_mul(i128::from(lit_val)) else {
            continue;
        };
        let rem_lo = row.lower.and_then(|l| l.checked_sub(shift));
        let rem_hi = row.upper.and_then(|u| u.checked_sub(shift));
        record_implied_singleton_bounds(ws, col, a_col, rem_lo, rem_hi, map);
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use super::{collect_linear_two_var_implications, collect_singleton_implications};
    use crate::working;

    #[test]
    fn singleton_and_two_var_implications_respect_integrality_and_sign() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let xi = b.add_integer(0, 10).expect("xi");
        let xc = b.add_continuous(0, 10).expect("xc");
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        // 2 * xi >= 3 => xi >= 2 (integer ceil), -2 * xc >= -3 => xc <= 2 (continuous ceil)
        b.add_indicator(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(xi, 2)],
            problem::scalar::LinearRange::ge(3),
            tag(0),
        )
        .expect("ind");
        b.add_linear_domain(vec![(z, 3), (xc, -2)], domain::Range::AtLeast(0), tag(1))
            .expect("lin");
        b.objective(vec![(z, 1)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

        let ind_map = collect_singleton_implications(&ws, &[0]);
        assert_eq!(ind_map.get(&1).copied(), Some((Some(2), None)));

        let mut lin_map = std::collections::BTreeMap::new();
        collect_linear_two_var_implications(&ws, 0, &[0], 1, &mut lin_map);
        assert_eq!(lin_map.get(&2).copied(), Some((None, Some(2))));
    }
}

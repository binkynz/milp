//! Complementary indicator branch pairing and common-bound intersection.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, util};

use super::super::{record, working};
use super::implications;

fn bound_pair_infeasible(
    ws: &working::Working,
    col: u32,
    lo: Option<i64>,
    hi: Option<i64>,
) -> bool {
    if matches!((lo, hi), (Some(a), Some(b)) if a > b) {
        return true;
    }
    let (Some(&bx), Some(&open)) = (
        ws.cols.boxes.get(col as usize),
        ws.cols.opens.get(col as usize),
    ) else {
        return false;
    };
    let eff_lo = match (lo, !open.lower_open) {
        (Some(a), true) => Some(a.max(bx.lower())),
        (Some(a), false) => Some(a),
        (None, true) => Some(bx.lower()),
        (None, false) => None,
    };
    let eff_hi = match (hi, !open.upper_open) {
        (Some(b), true) => Some(b.min(bx.upper())),
        (Some(b), false) => Some(b),
        (None, true) => Some(bx.upper()),
        (None, false) => None,
    };
    matches!((eff_lo, eff_hi), (Some(a), Some(b)) if a > b)
}

#[derive(Default)]
struct LiteralBranchBucket {
    ones: Vec<usize>,
    zeros: Vec<usize>,
    linear_rows: Vec<usize>,
}

pub(crate) fn pair_complementary_branches(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    let mut by_lit: BTreeMap<u32, LiteralBranchBucket> = BTreeMap::new();

    for (i_idx, ind) in ws.form.indicators.iter().enumerate() {
        if !ind.live || !ind.mode.includes_if() || !ws.is_binary(ind.literal) {
            continue;
        }
        let entry = by_lit.entry(ind.literal).or_default();
        match ind.active_on {
            problem::constraint::ActiveOn::One => entry.ones.push(i_idx),
            problem::constraint::ActiveOn::Zero => entry.zeros.push(i_idx),
        }
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ws.form.rows.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if !row.live || row.shadow_of_indicator.is_some() || row.terms.len() != 2 {
            continue;
        }
        let (Some(&(c0, a0)), Some(&(c1, a1))) = (row.terms.first(), row.terms.get(1)) else {
            continue;
        };
        if a0 == 0 || a1 == 0 || c0 == c1 {
            continue;
        }
        if ws.is_binary(c0) {
            by_lit.entry(c0).or_default().linear_rows.push(r_idx);
        }
        if ws.is_binary(c1) {
            by_lit.entry(c1).or_default().linear_rows.push(r_idx);
        }
    }

    for (lit, bucket) in by_lit {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if !ws.is_binary(lit) {
            continue;
        }
        let one_count = bucket.ones.len().saturating_add(bucket.linear_rows.len());
        let zero_count = bucket.zeros.len().saturating_add(bucket.linear_rows.len());
        if one_count == 0
            || zero_count == 0
            || (bucket.ones.is_empty() && bucket.zeros.is_empty() && bucket.linear_rows.len() < 2)
        {
            continue;
        }
        // Without native indicators, a linear-only bucket can tighten or refute `lit` beyond
        // single-row activity only when two rows share the same partner column, or a single
        // two-sided row has a non-unit integer partner coefficient.
        if bucket.ones.is_empty()
            && bucket.zeros.is_empty()
            && !linear_bucket_needs_pairing(ws, lit, &bucket.linear_rows, clock)
        {
            continue;
        }
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(one_count.saturating_add(zero_count)),
        );

        let mut one_bounds = implications::collect_singleton_implications(ws, &bucket.ones);
        let mut zero_bounds = implications::collect_singleton_implications(ws, &bucket.zeros);
        implications::collect_linear_two_var_implications(
            ws,
            lit,
            &bucket.linear_rows,
            1,
            &mut one_bounds,
        );
        implications::collect_linear_two_var_implications(
            ws,
            lit,
            &bucket.linear_rows,
            0,
            &mut zero_bounds,
        );

        let one_infeasible = one_bounds
            .iter()
            .any(|(&col, &(lo1, hi1))| bound_pair_infeasible(ws, col, lo1, hi1));
        let zero_infeasible = zero_bounds
            .iter()
            .any(|(&col, &(lo0, hi0))| bound_pair_infeasible(ws, col, lo0, hi0));
        if one_infeasible && zero_infeasible {
            let c = record::Contradiction::ProbeBothInfeasible {
                column: problem::column::Id::new(lit),
                low_witness: None,
                high_witness: None,
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }
        let mut fixed_lit: Option<i64> = None;
        if one_infeasible {
            match ws.fix_column(lit, 0, record::Fixing::IndicatorOrCardinality, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(lit),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    progress = true;
                    fixed_lit = Some(0);
                }
                working::BoundUpdate::Unchanged => fixed_lit = Some(0),
            }
        }
        if zero_infeasible {
            match ws.fix_column(lit, 1, record::Fixing::IndicatorOrCardinality, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(lit),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    progress = true;
                    fixed_lit = Some(1);
                }
                working::BoundUpdate::Unchanged => fixed_lit = Some(1),
            }
        }
        if fixed_lit.is_some() {
            continue;
        }

        for (&col, &(lo1, hi1)) in &one_bounds {
            if let Some(&(lo0, hi0)) = zero_bounds.get(&col) {
                let common_lo = match (lo1, lo0) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    _ => None,
                };
                let common_hi = match (hi1, hi0) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
                if let Some(lo) = common_lo {
                    match ws.tighten_bound(
                        col,
                        domain::Side::Lower,
                        lo,
                        record::Fixing::IndicatorOrCardinality,
                        None,
                    ) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.log.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: None,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => progress = true,
                        working::BoundUpdate::Unchanged => {}
                    }
                }
                if let Some(hi) = common_hi {
                    match ws.tighten_bound(
                        col,
                        domain::Side::Upper,
                        hi,
                        record::Fixing::IndicatorOrCardinality,
                        None,
                    ) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.log.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: None,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => progress = true,
                        working::BoundUpdate::Unchanged => {}
                    }
                }
            }
        }
    }

    Ok(progress)
}

/// Returns whether a linear-only two-variable bucket around `lit` can yield a tightening or
/// infeasibility beyond single-row activity propagation.
fn linear_bucket_needs_pairing(
    ws: &working::Working,
    lit: u32,
    row_indices: &[usize],
    clock: &mut clock::DetClock,
) -> bool {
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(row_indices.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut partners: Vec<u32> = Vec::with_capacity(row_indices.len());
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
        let (partner, a_partner) = if c0 == lit {
            (c1, a1)
        } else if c1 == lit {
            (c0, a0)
        } else {
            continue;
        };
        if row.lower.is_some()
            && row.upper.is_some()
            && a_partner.unsigned_abs() > 1
            && ws
                .cols
                .kinds
                .get(partner as usize)
                .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
        {
            return true;
        }
        partners.push(partner);
    }
    if partners.len() < 2 {
        return false;
    }
    if partners.len() <= 8 {
        for i in 0..partners.len() {
            let Some(&p) = partners.get(i) else {
                continue;
            };
            if partners
                .get(i.saturating_add(1)..)
                .is_some_and(|rest| rest.contains(&p))
            {
                return true;
            }
        }
        return false;
    }
    partners.sort_unstable();
    partners.windows(2).any(|w| matches!(w, [a, b] if a == b))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::working;

    #[test]
    fn linear_bucket_filter_skips_disjoint_single_sided_and_keeps_shared_or_ranged_int() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_integer(0, 10).expect("y");
        let z = b.add_integer(0, 10).expect("z");
        let r_disjoint_a = b
            .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(5), tag(0))
            .expect("ra");
        let r_disjoint_b = b
            .add_linear_domain(vec![(x, 1), (z, 1)], domain::Range::AtMost(5), tag(1))
            .expect("rb");
        let r_shared_y = b
            .add_linear_domain(vec![(x, -1), (y, 1)], domain::Range::AtLeast(1), tag(2))
            .expect("rc");
        let r_ranged_int = b
            .add_linear_domain(vec![(x, 2), (z, 3)], domain::Range::Equal(3), tag(3))
            .expect("rd");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

        assert!(!super::linear_bucket_needs_pairing(
            &ws,
            0,
            &[r_disjoint_a.slot(), r_disjoint_b.slot()],
            &mut clk
        ));
        assert!(super::linear_bucket_needs_pairing(
            &ws,
            0,
            &[r_disjoint_a.slot(), r_shared_y.slot()],
            &mut clk
        ));
        assert!(super::linear_bucket_needs_pairing(
            &ws,
            0,
            &[r_disjoint_a.slot(), r_ranged_int.slot()],
            &mut clk
        ));
    }
}

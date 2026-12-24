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

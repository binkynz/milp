//! Exact doubleton box projection and substitution helpers.

use milp_core::{clock, domain, problem};

use super::super::{math, record, reduce, working};

/// Result of projecting a doubleton pivot's box bounds onto the companion column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DoubletonProjection {
    /// Projected bounds fit (or slacken against existing closed bounds) cleanly.
    Projected {
        q_slot: u32,
        q_lo: Option<i64>,
        q_hi: Option<i64>,
    },
    /// Projected bounds immediately conflict with each other or the companion's closed box.
    Infeasible { q_slot: u32 },
}

fn clamp_doubleton_endpoint(
    raw_opt: Option<i128>,
    side: domain::Side,
    b_q: domain::Bounds,
    o_q: math::Open,
) -> Option<Option<i64>> {
    let Some(raw) = raw_opt else {
        return Some(None);
    };
    if domain::Bounds::admits(raw) {
        return i64::try_from(raw).ok().map(Some);
    }
    // Out-of-range bounds that are strictly looser than an existing closed same-side bound
    // carry no restriction when `x_p` is eliminated. Out-of-range bounds on open/tightening
    // directions cannot be represented in `Bounds` without dropping an active `x_p` bound,
    // so decline the substitution cleanly rather than dropping the bound or falsely failing.
    let slackening = match side {
        domain::Side::Lower => !o_q.lower_open && raw <= i128::from(b_q.lower()),
        domain::Side::Upper => !o_q.upper_open && raw >= i128::from(b_q.upper()),
    };
    slackening.then_some(None)
}

/// Projects box bounds `[l_p, u_p]` of doubleton pivot `x_p = (rhs + coeff_q * x_q) / denom`
/// cleanly onto exact bounds for surviving variable `x_q`.
pub(super) fn doubleton_box_projection(
    ws: &working::Working,
    formula: &working::Formula,
) -> Option<DoubletonProjection> {
    if formula.terms.len() != 1 {
        return None;
    }
    let &(q_slot, coeff_q) = formula.terms.first()?;
    if coeff_q == 0 || q_slot == formula.column {
        return None;
    }
    let p_idx = usize::try_from(formula.column).ok()?;
    let q_idx = usize::try_from(q_slot).ok()?;
    let (&b_p, &o_p) = (ws.cols.boxes.get(p_idx)?, ws.cols.opens.get(p_idx)?);
    let (&b_q, &o_q, q_kind) = (
        ws.cols.boxes.get(q_idx)?,
        ws.cols.opens.get(q_idx)?,
        ws.cols.kinds.get(q_idx).copied()?,
    );
    let q_is_int = matches!(q_kind, problem::column::Integrality::Integer);

    let denom_i = i128::from(formula.denom);
    let coeff_q_i = i128::from(coeff_q);
    let rhs_i = formula.rhs;

    let mut q_lo_raw: Option<i128> = None;
    let mut q_hi_raw: Option<i128> = None;
    let bound_checks = [
        (
            !o_p.lower_open,
            b_p.lower(),
            if coeff_q > 0 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            },
        ),
        (
            !o_p.upper_open,
            b_p.upper(),
            if coeff_q > 0 {
                domain::Side::Upper
            } else {
                domain::Side::Lower
            },
        ),
    ];
    for (bounded, p_bound, side) in bound_checks {
        if !bounded {
            continue;
        }
        let num = denom_i
            .checked_mul(i128::from(p_bound))?
            .checked_sub(rhs_i)?;
        if !q_is_int && num % coeff_q_i != 0 {
            return None;
        }
        let projected = math::RowMath::round_implied_div(num, coeff_q_i, q_kind, side)?;
        match side {
            domain::Side::Lower => {
                q_lo_raw = Some(q_lo_raw.map_or(projected, |cur| cur.max(projected)));
            }
            domain::Side::Upper => {
                q_hi_raw = Some(q_hi_raw.map_or(projected, |cur| cur.min(projected)));
            }
        }
    }

    if let (Some(lo), Some(hi)) = (q_lo_raw, q_hi_raw)
        && lo > hi
    {
        return Some(DoubletonProjection::Infeasible { q_slot });
    }
    if q_lo_raw.is_some_and(|lo| !o_q.upper_open && lo > i128::from(b_q.upper()))
        || q_hi_raw.is_some_and(|hi| !o_q.lower_open && hi < i128::from(b_q.lower()))
    {
        return Some(DoubletonProjection::Infeasible { q_slot });
    }

    let q_lo = clamp_doubleton_endpoint(q_lo_raw, domain::Side::Lower, b_q, o_q)?;
    let q_hi = clamp_doubleton_endpoint(q_hi_raw, domain::Side::Upper, b_q, o_q)?;

    Some(DoubletonProjection::Projected { q_slot, q_lo, q_hi })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SubstitutionStatus {
    NotApplied,
    Applied,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundProjectionStatus {
    Unchanged,
    Updated,
}

pub(super) struct DoubletonOutcome {
    pub(super) substitution: SubstitutionStatus,
    pub(super) bound_projection: BoundProjectionStatus,
    pub(super) q_slot: u32,
}

pub(super) fn apply_doubleton_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: &working::Formula,
    row_edits: &mut reduce::subst::edit::RowEdits,
    clock: &mut clock::DetClock,
) -> Result<DoubletonOutcome, record::Contradiction> {
    let (q_slot, q_lo, q_hi) = match doubleton_box_projection(ws, formula) {
        Some(DoubletonProjection::Projected { q_slot, q_lo, q_hi }) => (q_slot, q_lo, q_hi),
        Some(DoubletonProjection::Infeasible { q_slot }) => {
            // Fail before substituting the pivot row so the contradiction stays clean.
            let contradiction = record::Contradiction::Column {
                column: problem::column::Id::new(q_slot),
                row: pivot_row_id,
            };
            ws.record_contradiction(contradiction.clone());
            return Err(contradiction);
        }
        None => {
            return Ok(DoubletonOutcome {
                substitution: SubstitutionStatus::NotApplied,
                bound_projection: BoundProjectionStatus::Unchanged,
                q_slot: 0,
            });
        }
    };

    // Tighten companion bounds before substituting so `BoundTightened`/`ColumnFixed`
    // records precede `Substituted`/`ScaledSubstituted` in the replay log.
    let mut bound_projection = BoundProjectionStatus::Unchanged;
    for (side, val_opt) in [(domain::Side::Lower, q_lo), (domain::Side::Upper, q_hi)] {
        let Some(val) = val_opt else {
            continue;
        };
        match ws.tighten_bound(q_slot, side, val, record::Fixing::Activity, pivot_row_id) {
            working::BoundUpdate::Infeasible => {
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(q_slot),
                        row: pivot_row_id,
                    },
                ));
            }
            working::BoundUpdate::Updated => bound_projection = BoundProjectionStatus::Updated,
            working::BoundUpdate::Unchanged => {}
        }
    }

    let applied = reduce::subst::apply::apply_formula_substitution_tracking(
        ws,
        pivot_row_idx,
        pivot_row_id,
        formula.clone(),
        reduce::subst::SubstitutionRecordKind::Equality,
        row_edits,
        clock,
    )?;

    Ok(DoubletonOutcome {
        substitution: if applied {
            SubstitutionStatus::Applied
        } else {
            SubstitutionStatus::NotApplied
        },
        bound_projection,
        q_slot,
    })
}

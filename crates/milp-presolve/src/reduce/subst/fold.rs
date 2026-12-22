//! Continuous inequality slack folding and blocking predicates.

use milp_core::{clock, domain, problem, space};

use super::super::super::{math, record, working};
use super::super::{self as reduce, witness};

const MAX_FOLD_DEGREE: usize = 2;

#[derive(Clone, Copy)]
struct RowIncident {
    row_idx: usize,
    coeff: i64,
}

#[derive(Clone, Copy)]
struct FoldCandidate {
    col_slot: u32,
    bounds: domain::Bounds,
    open: math::Open,
    all_nonneg: bool,
    all_nonpos: bool,
}

pub(crate) fn fold_direction(
    coeff: i64,
    lower: Option<i128>,
    upper: Option<i128>,
) -> Option<(i128, super::FoldDirection)> {
    match (lower, upper) {
        (None, Some(hi)) => Some((
            hi,
            if coeff > 0 {
                super::FoldDirection::Increase
            } else {
                super::FoldDirection::Decrease
            },
        )),
        (Some(lo), None) => Some((
            lo,
            if coeff > 0 {
                super::FoldDirection::Decrease
            } else {
                super::FoldDirection::Increase
            },
        )),
        _ => None,
    }
}

pub(crate) fn row_blocks_fold(
    other: &working::WorkingRow,
    other_coeff: i64,
    dir: super::FoldDirection,
) -> bool {
    if other.guard == working::Guard::Protected || other.shadow_of_indicator.is_some() {
        return true;
    }
    match dir {
        super::FoldDirection::Increase => {
            (other_coeff > 0 && other.upper.is_some()) || (other_coeff < 0 && other.lower.is_some())
        }
        super::FoldDirection::Decrease => {
            (other_coeff > 0 && other.lower.is_some()) || (other_coeff < 0 && other.upper.is_some())
        }
    }
}

pub(crate) fn fold_continuous_inequalities(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }

    let mut progress = false;
    for idx in 0..ws.cols.boxes.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.cols.eliminated.get(idx).copied().unwrap_or(true)
            || ws.cols.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.cols.level_cols.get(idx).copied().unwrap_or(false)
            || reduce::has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let (Some(&bounds), Some(&open), Some(&kind)) = (
            ws.cols.boxes.get(idx),
            ws.cols.opens.get(idx),
            ws.cols.kinds.get(idx),
        ) else {
            continue;
        };
        if !matches!(kind, problem::column::Integrality::Continuous)
            || (open.both_bounded() && bounds.is_fixed())
        {
            continue;
        }

        let Some(incidents) = collect_open_fold_incidents(ws, idx, slot, clock) else {
            continue;
        };
        let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(slot);
        let cand = FoldCandidate {
            col_slot: slot,
            bounds,
            open,
            all_nonneg,
            all_nonpos,
        };
        match incidents {
            FoldIncidents::One(a) => {
                if try_fold_continuous_slack(ws, cand, a, None, clock)? {
                    progress = true;
                }
            }
            FoldIncidents::Two(a, b) => {
                for (def_inc, other_inc) in [(a, Some(b)), (b, Some(a))] {
                    if try_fold_continuous_slack(ws, cand, def_inc, other_inc, clock)? {
                        progress = true;
                        break;
                    }
                }
            }
        }
    }

    Ok(progress)
}

enum FoldIncidents {
    One(RowIncident),
    Two(RowIncident, RowIncident),
}

fn collect_open_fold_incidents(
    ws: &working::Working,
    col_idx: usize,
    col_slot: u32,
    clock: &mut clock::DetClock,
) -> Option<FoldIncidents> {
    let inc = ws.inc.row_inc.get(col_idx)?;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(inc.len().max(1)).unwrap_or(u64::MAX),
    );
    let mut first: Option<RowIncident> = None;
    let mut second: Option<RowIncident> = None;
    for &r_idx in inc {
        let row = ws.form.rows.get(r_idx)?;
        if !row.live {
            continue;
        }
        let coeff = reduce::row_coeff(&row.terms, col_slot);
        if coeff == 0 {
            continue;
        }
        if row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
            return None;
        }
        let inc_entry = RowIncident {
            row_idx: r_idx,
            coeff,
        };
        match (first, second) {
            (None, _) => first = Some(inc_entry),
            (Some(a), None) => {
                if a.row_idx == r_idx {
                    return None;
                }
                second = Some(inc_entry);
            }
            (Some(_), Some(_)) => return None,
        }
    }
    match (first, second) {
        (Some(a), None) => Some(FoldIncidents::One(a)),
        (Some(a), Some(b)) => Some(FoldIncidents::Two(a, b)),
        _ => None,
    }
}

fn try_fold_continuous_slack(
    ws: &mut working::Working,
    cand: FoldCandidate,
    def_inc: RowIncident,
    other_inc: Option<RowIncident>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let Some(def_row) = ws.form.rows.get(def_inc.row_idx) else {
        return Ok(false);
    };
    if def_row.terms.len() < 2 {
        return Ok(false);
    }
    let Some((rhs, dir)) = fold_direction(def_inc.coeff, def_row.lower, def_row.upper) else {
        return Ok(false);
    };
    let cost_ok = match dir {
        super::FoldDirection::Increase => cand.all_nonpos,
        super::FoldDirection::Decrease => cand.all_nonneg,
    };
    if !cost_ok {
        return Ok(false);
    }

    let other_row = match other_inc {
        Some(other) => {
            let Some(row) = ws.form.rows.get(other.row_idx) else {
                return Ok(false);
            };
            if row_blocks_fold(row, other.coeff, dir) {
                return Ok(false);
            }
            Some(row)
        }
        None => None,
    };

    let Some(formula) = super::build_formula(
        ws,
        cand.col_slot,
        def_inc.coeff,
        rhs,
        &def_row.terms,
        problem::column::Integrality::Continuous,
    ) else {
        return Ok(false);
    };
    if other_inc.is_some() {
        let max_fill = if formula.denom == 1 {
            super::MAX_SUBSTITUTE_FILL
        } else {
            super::MAX_SCALED_SUBSTITUTE_FILL
        };
        if !super::substitution_preserves_sparsity(def_row.terms.len(), MAX_FOLD_DEGREE, max_fill) {
            return Ok(false);
        }
    }
    if !witness::is_implied_free_with_witness(ws, &formula, cand.bounds, cand.open, other_row) {
        return Ok(false);
    }
    let def_orig_id = def_row.orig_id;

    super::apply::apply_formula_substitution(
        ws,
        def_inc.row_idx,
        def_orig_id,
        formula,
        super::SubstitutionRecordKind::SlackFold,
        clock,
    )
}

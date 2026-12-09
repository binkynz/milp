//! Replay verification of terminal presolve contradictions and shared working-state helpers.

use std::collections::BTreeSet;

use milp_core::model::column;
use milp_core::{clock, domain};

use crate::clique::bounds;
use crate::pass::{dominated, indicator as pass_indicator, probe as pass_probe};
use crate::replay::probe;
use crate::working;
use crate::working::{canonical, probe as working_probe, row as working_row, strengthen};
use crate::{implied, outcome, scheduler};

pub(super) struct ReplayState {
    pub(super) rows: Vec<working_row::Row>,
    pub(super) by_column: Vec<Vec<(u32, i64)>>,
    pub(super) boxes: Vec<domain::Bounds>,
    pub(super) opens: Vec<working_row::Open>,
    pub(super) kinds: Vec<column::Integrality>,
    pub(super) cliques: probe::ReplayCliqueIndex,
    pub(super) indicators: Vec<working::WorkingIndicator>,
}

pub(super) fn verify_contradiction(
    state: &mut ReplayState,
    contradiction: &outcome::Contradiction,
) -> bool {
    match contradiction {
        outcome::Contradiction::Row(row_id) => {
            let Some(listed) = state.rows.get(row_id.slot()) else {
                return false;
            };
            let Some(span) = working_row::Span::over(listed.terms(), &state.boxes, &state.opens)
            else {
                return false;
            };
            let (open_lo, open_hi) = span.open();
            listed
                .lower()
                .is_some_and(|l| open_hi == 0 && span.most() < l)
                || listed
                    .upper()
                    .is_some_and(|u| open_lo == 0 && span.least() > u)
        }
        outcome::Contradiction::CliqueRow { row, witness: _ } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            let terms = listed.terms();
            let row_lower = listed.lower();
            let row_upper = listed.upper();
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            let Some(table) = state.cliques.get_or_update(&state.rows, col_view) else {
                return false;
            };
            let allow = |_: usize, w: u32| w != row.get();
            let (c_lo, c_hi, _, _) = bounds::row_clique_bounds_filtered(
                table,
                terms,
                col_view,
                bounds::EvalColumnMode::All,
                &allow,
            );
            row_lower.is_some_and(|l| c_hi.is_some_and(|m| m < l))
                || row_upper.is_some_and(|u| c_lo.is_some_and(|m| m > u))
        }
        outcome::Contradiction::Column { column, row } => {
            let (Some(&b), Some(&o), Some(&k)) = (
                state.boxes.get(column.slot()),
                state.opens.get(column.slot()),
                state.kinds.get(column.slot()),
            ) else {
                return false;
            };
            if let Some(listed) = state.rows.get(row.slot())
                && let Some(span) =
                    working_row::Span::over(listed.terms(), &state.boxes, &state.opens)
                && let Some(coeff) = listed
                    .terms()
                    .iter()
                    .find(|&&(c, _)| c == column.get())
                    .map(|&(_, a)| a)
            {
                let ded =
                    implied::Implied::of(&span, (listed.lower(), listed.upper()), coeff, (b, o), k);
                if ded.into_iter().flatten().any(|(side, val)| match side {
                    domain::Side::Lower => !o.is_upper_open() && val > i128::from(b.upper()),
                    domain::Side::Upper => !o.is_lower_open() && val < i128::from(b.lower()),
                }) {
                    return true;
                }
            }
            if strengthen::RowMath::is_unit_span_integer(
                column.slot(),
                &state.boxes,
                &state.opens,
                &state.kinds,
            ) {
                let mut work_clock =
                    clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
                let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
                let engine = working_probe::ProbeEngine::new(
                    &state.rows,
                    &state.by_column,
                    &state.boxes,
                    &state.opens,
                    &state.kinds,
                );
                let o_lo =
                    engine.probe_branch(column.get(), b.lower(), 1_024, &mut dummy_sched, None);
                let o_hi =
                    engine.probe_branch(column.get(), b.upper(), 1_024, &mut dummy_sched, None);
                if matches!(
                    (o_lo, o_hi),
                    (
                        working_probe::BranchOutcome::Infeasible { .. },
                        working_probe::BranchOutcome::Infeasible { .. }
                    )
                ) {
                    return true;
                }
            }
            if pass_probe::replay_verify_contradiction_column(
                pass_probe::ReplayView {
                    rows: &state.rows,
                    by_column: &state.by_column,
                    boxes: &state.boxes,
                    opens: &state.opens,
                    kinds: &state.kinds,
                    indicators: &state.indicators,
                },
                &mut state.cliques,
                *column,
            ) {
                return true;
            }
            false
        }
        outcome::Contradiction::CliqueColumn {
            column,
            row,
            witness,
        } => {
            verify_contradiction(
                state,
                &outcome::Contradiction::CliqueRow {
                    row: *row,
                    witness: *witness,
                },
            ) || verify_contradiction(
                state,
                &outcome::Contradiction::Column {
                    column: *column,
                    row: *row,
                },
            )
        }
        outcome::Contradiction::RowDivisor { row, .. } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            matches!(
                strengthen::RowMath::scale_row(
                    listed.terms(),
                    listed.lower(),
                    listed.upper(),
                    col_view,
                ),
                strengthen::ScaleResult::Infeasible
            )
        }
        outcome::Contradiction::ParallelRows { first, second } => {
            let (Some(r1), Some(r2)) =
                (state.rows.get(first.slot()), state.rows.get(second.slot()))
            else {
                return false;
            };
            canonical::Canonical::parallel_conflict(
                (r1.terms(), r1.lower(), r1.upper()),
                (r2.terms(), r2.lower(), r2.upper()),
                &state.boxes,
                &state.opens,
                &state.kinds,
            )
        }
        outcome::Contradiction::ComplementaryPair {
            binary,
            column,
            first,
            second,
        } => {
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            pass_indicator::verify_complementary_contradiction(
                &state.rows,
                pass_indicator::ComplementarySpec {
                    first: *first,
                    second: *second,
                    binary: *binary,
                    partner: *column,
                },
                col_view,
            )
        }
    }
}

pub(super) fn verify_dominated_fix(state: &ReplayState, column: column::Id, value: i64) -> bool {
    let col_i = column.get();
    let c_i = column.slot();
    let (Some(&b_i), Some(&o_i), Some(&k_i)) = (
        state.boxes.get(c_i),
        state.opens.get(c_i),
        state.kinds.get(c_i),
    ) else {
        return false;
    };
    let can_dec = !o_i.is_lower_open() && value == b_i.lower();
    let can_inc = !o_i.is_upper_open() && value == b_i.upper();
    if !can_dec && !can_inc {
        return false;
    }
    let Some(inc_i) = state.by_column.get(c_i) else {
        return false;
    };
    let mut partners = BTreeSet::new();
    for &(row_slot, coeff_i) in inc_i {
        if coeff_i == 0 {
            continue;
        }
        let Ok(r_idx) = usize::try_from(row_slot) else {
            continue;
        };
        let Some(listed) = state.rows.get(r_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live {
            continue;
        }
        for &(col_j, coeff_j) in listed.terms() {
            if col_j != col_i && coeff_j != 0 {
                partners.insert(col_j);
            }
        }
    }
    for col_j in partners {
        let Ok(c_j) = usize::try_from(col_j) else {
            continue;
        };
        let (Some(&b_j), Some(&o_j), Some(&k_j)) = (
            state.boxes.get(c_j),
            state.opens.get(c_j),
            state.kinds.get(c_j),
        ) else {
            continue;
        };
        if (o_j.both_bounded() && b_j.is_fixed())
            || (k_i == column::Integrality::Continuous && k_j == column::Integrality::Integer)
        {
            continue;
        }
        if can_dec
            && o_j.is_upper_open()
            && dominated::shift_dominates(
                &state.rows,
                &state.by_column,
                col_i,
                col_j,
                dominated::ShiftDirection::DecreaseFirst,
            )
        {
            return true;
        }
        if can_inc
            && o_j.is_lower_open()
            && dominated::shift_dominates(
                &state.rows,
                &state.by_column,
                col_i,
                col_j,
                dominated::ShiftDirection::IncreaseFirst,
            )
        {
            return true;
        }
    }

    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AbsorbMode {
    Continuous,
    SameWeightInteger(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PushDirection {
    Max,
    Min,
}

struct MarginalContext<'a> {
    rows: &'a [working_row::Row],
    by_column: &'a [Vec<(u32, i64)>],
    boxes: &'a [domain::Bounds],
    opens: &'a [working_row::Open],
    kinds: &'a [column::Integrality],
}

pub(super) fn verify_dual_fix(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
    kinds: &[column::Integrality],
    column: column::Id,
    value: i64,
) -> bool {
    let (Some(&bounds), Some(&open), Some(&kind)) = (
        boxes.get(column.slot()),
        opens.get(column.slot()),
        kinds.get(column.slot()),
    ) else {
        return false;
    };
    let mut locks = working_row::Locks::default();
    let mut single_row: Option<(usize, i64)> = None;
    let mut live_count = 0_u32;
    if let Some(inc) = by_column.get(column.slot()) {
        for &(r_slot, coeff) in inc {
            if let Ok(r_idx) = usize::try_from(r_slot)
                && let Some(listed) = rows.get(r_idx)
                && listed.liveness() == working_row::Liveness::Live
            {
                locks.add_term(
                    coeff,
                    working_row::SideBound::from_present(listed.lower().is_some()),
                    working_row::SideBound::from_present(listed.upper().is_some()),
                );
                if coeff != 0 {
                    live_count = live_count.saturating_add(1);
                    single_row = Some((r_idx, coeff));
                }
            }
        }
    }
    if (!open.is_lower_open() && value == bounds.lower() && locks.down() == 0)
        || (!open.is_upper_open() && value == bounds.upper() && locks.up() == 0)
    {
        return true;
    }

    // Marginal degree-1 fix: `column` sits in a single live open row where absorbable degree-1
    // columns guarantee feasibility under worst-case activities of all remaining columns.
    let (1, Some((r_idx, coeff))) = (live_count, single_row) else {
        return false;
    };
    if !open.both_bounded() || bounds.lower() >= bounds.upper() {
        return false;
    }
    let Some(listed) = rows.get(r_idx) else {
        return false;
    };
    if listed.liveness() != working_row::Liveness::Live
        || listed.guard() != working_row::Guard::Open
    {
        return false;
    }
    let direction =
        if (coeff > 0 && value == bounds.upper()) || (coeff < 0 && value == bounds.lower()) {
            PushDirection::Max
        } else if (coeff > 0 && value == bounds.lower()) || (coeff < 0 && value == bounds.upper()) {
            PushDirection::Min
        } else {
            return false;
        };
    let Some(col_act) = i128::from(coeff).checked_mul(i128::from(value)) else {
        return false;
    };
    let ctx = MarginalContext {
        rows,
        by_column,
        boxes,
        opens,
        kinds,
    };

    if marginal_row_absorbs(
        &ctx,
        listed,
        column.slot(),
        col_act,
        direction,
        AbsorbMode::Continuous,
    ) {
        return true;
    }
    if kind == column::Integrality::Integer {
        return marginal_row_absorbs(
            &ctx,
            listed,
            column.slot(),
            col_act,
            direction,
            AbsorbMode::SameWeightInteger(coeff.unsigned_abs()),
        );
    }
    false
}

fn has_single_live_row(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    col: usize,
) -> bool {
    let Some(inc) = by_column.get(col) else {
        return false;
    };
    let mut live_count = 0_u32;
    for &(r_slot, coeff) in inc {
        if coeff != 0
            && let Ok(r_idx) = usize::try_from(r_slot)
            && let Some(listed) = rows.get(r_idx)
            && listed.liveness() == working_row::Liveness::Live
        {
            live_count = live_count.saturating_add(1);
            if live_count > 1 {
                return false;
            }
        }
    }
    live_count == 1
}

fn term_activity_bounds(
    coeff: i64,
    bounds: domain::Bounds,
    open: working_row::Open,
) -> Option<(Option<i128>, Option<i128>)> {
    let a = i128::from(coeff);
    if coeff > 0 {
        let min = if open.is_lower_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        let max = if open.is_upper_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        Some((min, max))
    } else {
        let min = if open.is_upper_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        let max = if open.is_lower_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        Some((min, max))
    }
}

fn marginal_row_absorbs(
    ctx: &MarginalContext<'_>,
    listed: &working_row::Row,
    col_slot: usize,
    col_act: i128,
    direction: PushDirection,
    mode: AbsorbMode,
) -> bool {
    let mut absorbers_bound = 0_i128;
    let mut rest_bound = 0_i128;
    for &(slot, coeff) in listed.terms() {
        if coeff == 0 {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return false;
        };
        if idx == col_slot {
            continue;
        }
        let (Some(&bounds), Some(&open), Some(&kind)) =
            (ctx.boxes.get(idx), ctx.opens.get(idx), ctx.kinds.get(idx))
        else {
            return false;
        };
        let Some((min_opt, max_opt)) = term_activity_bounds(coeff, bounds, open) else {
            return false;
        };
        let is_absorber_kind = match mode {
            AbsorbMode::Continuous => kind == column::Integrality::Continuous,
            AbsorbMode::SameWeightInteger(w) => {
                kind == column::Integrality::Integer && coeff.unsigned_abs() == w
            }
        };
        let is_absorber = o_both_bounded(open, bounds)
            && is_absorber_kind
            && has_single_live_row(ctx.rows, ctx.by_column, idx);
        if is_absorber {
            let add = match direction {
                PushDirection::Max => min_opt,
                PushDirection::Min => max_opt,
            };
            let Some(val) = add else {
                return false;
            };
            let Some(next) = absorbers_bound.checked_add(val) else {
                return false;
            };
            absorbers_bound = next;
        } else {
            let add = match direction {
                PushDirection::Max => max_opt,
                PushDirection::Min => min_opt,
            };
            let Some(val) = add else {
                return false;
            };
            let Some(next) = rest_bound.checked_add(val) else {
                return false;
            };
            rest_bound = next;
        }
    }
    let Some(total) = col_act
        .checked_add(absorbers_bound)
        .and_then(|v| v.checked_add(rest_bound))
    else {
        return false;
    };
    match direction {
        PushDirection::Max => listed.upper().is_some_and(|u| total <= u),
        PushDirection::Min => listed.lower().is_some_and(|l| total >= l),
    }
}

fn o_both_bounded(open: working_row::Open, bounds: domain::Bounds) -> bool {
    open.both_bounded() && bounds.lower() < bounds.upper()
}

pub(super) fn apply_box_update(
    boxes: &mut [domain::Bounds],
    opens: &mut [working_row::Open],
    slot: usize,
    side: domain::Side,
    value: i64,
) -> bool {
    let (Some(&cur), Some(&open)) = (boxes.get(slot), opens.get(slot)) else {
        return false;
    };
    let (mut lo, mut hi, lo_open, hi_open) = match side {
        domain::Side::Lower => (
            if open.is_lower_open() {
                value
            } else {
                cur.lower().max(value)
            },
            cur.upper(),
            false,
            open.is_upper_open(),
        ),
        domain::Side::Upper => (
            cur.lower(),
            if open.is_upper_open() {
                value
            } else {
                cur.upper().min(value)
            },
            open.is_lower_open(),
            false,
        ),
    };
    if hi_open && lo > hi {
        hi = domain::Bounds::LIMIT;
    }
    if lo_open && lo > hi {
        lo = -domain::Bounds::LIMIT;
    }
    let Ok(next) = domain::Bounds::new(lo, hi) else {
        return false;
    };
    if let Some(b) = boxes.get_mut(slot) {
        *b = next;
    }
    if let Some(o) = opens.get_mut(slot) {
        *o = working_row::Open::new(
            working_row::SideFreedom::from_open(lo_open),
            working_row::SideFreedom::from_open(hi_open),
        );
    }

    true
}

pub(super) fn build_incidence(rows: &[working_row::Row], num_cols: usize) -> Vec<Vec<(u32, i64)>> {
    let mut by_column = vec![Vec::new(); num_cols];
    for (r_idx, listed) in rows.iter().enumerate() {
        if listed.liveness() != working_row::Liveness::Live {
            continue;
        }
        let Ok(r_slot) = u32::try_from(r_idx) else {
            break;
        };
        for &(col_slot, coeff) in listed.terms() {
            if let Ok(c_idx) = usize::try_from(col_slot)
                && let Some(bucket) = by_column.get_mut(c_idx)
            {
                bucket.push((r_slot, coeff));
            }
        }
    }

    by_column
}

pub(super) fn remove_row_from_incidence(
    by_column: &mut [Vec<(u32, i64)>],
    row_slot: u32,
    terms: &[(u32, i64)],
) {
    for &(col_slot, _) in terms {
        if let Ok(c_idx) = usize::try_from(col_slot)
            && let Some(bucket) = by_column.get_mut(c_idx)
        {
            bucket.retain(|&(r, _)| r != row_slot);
        }
    }
}

pub(super) fn update_row_coeff_in_incidence(
    by_column: &mut [Vec<(u32, i64)>],
    row_slot: u32,
    col_slot: u32,
    new_coeff: i64,
) {
    if let Ok(c_idx) = usize::try_from(col_slot)
        && let Some(bucket) = by_column.get_mut(c_idx)
        && let Ok(pos) = bucket.binary_search_by_key(&row_slot, |&(r, _)| r)
        && let Some(entry) = bucket.get_mut(pos)
    {
        entry.1 = new_coeff;
    }
}

pub(super) fn rewrite_row_incidence(
    by_column: &mut [Vec<(u32, i64)>],
    row_slot: u32,
    old_terms: &[(u32, i64)],
    new_terms: &[(u32, i64)],
) {
    let mut sorted_new: Vec<u32> = new_terms.iter().map(|&(c, _)| c).collect();
    sorted_new.sort_unstable();
    for &(col_slot, _) in old_terms {
        if sorted_new.binary_search(&col_slot).is_ok() {
            continue;
        }
        if let Ok(c_idx) = usize::try_from(col_slot)
            && let Some(bucket) = by_column.get_mut(c_idx)
        {
            bucket.retain(|&(r, _)| r != row_slot);
        }
    }
    for &(col_slot, coeff) in new_terms {
        if let Ok(c_idx) = usize::try_from(col_slot)
            && let Some(bucket) = by_column.get_mut(c_idx)
        {
            match bucket.binary_search_by_key(&row_slot, |&(r, _)| r) {
                Ok(pos) => {
                    if let Some(entry) = bucket.get_mut(pos) {
                        entry.1 = coeff;
                    }
                }
                Err(pos) => bucket.insert(pos, (row_slot, coeff)),
            }
        }
    }
}

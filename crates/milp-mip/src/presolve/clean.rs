//! Primal fixpoint cleanup: empty/singleton rows, sparse activity propagation,
//! GCD scaling, implied integers, zero-lock columns, and native cardinality normalization.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, domain, problem, space};

use super::{math, record, working};

/// Runs one fixpoint round of sparse dirty-queue cleanup, GCD scaling, implied integer
/// detection, empty column elimination, and native cardinality propagation.
///
/// Returns `Ok(true)` if progress occurred cleanly without hitting work limits/cancel,
/// `Ok(false)` if stopped early by `DetClock` frame expiration or `CancelToken`, or
/// `Err(Contradiction)` on exact primal infeasibility.
pub fn run(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut implied_buf = Vec::new();
    let mut steps = 0_usize;
    let max_steps = ws
        .rows
        .len()
        .saturating_add(ws.cardinalities.len())
        .saturating_mul(8)
        .max(64);

    loop {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(false);
        }
        steps = steps.saturating_add(1);
        if steps > max_steps {
            break;
        }

        let mut any_change = false;
        any_change |= process_dirty_rows(ws, &mut implied_buf, cancel, clock)?;
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(false);
        }
        any_change |= reduce_cardinalities(ws, cancel, clock)?;
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(false);
        }
        any_change |= infer_implied_integers(ws, cancel, clock);
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(false);
        }
        any_change |= eliminate_trivial_columns(ws, acceptance, clock);

        if !any_change && ws.dirty_rows.is_empty() {
            break;
        }
    }

    Ok(true)
}

fn process_dirty_rows(
    ws: &mut working::Working,
    implied_buf: &mut Vec<math::ImpliedBound>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    while let Some(r_idx) = ws.dirty_rows.pop() {
        if let Some(f) = ws.row_in_queue.get_mut(r_idx) {
            *f = false;
        }
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(false);
        }

        let Some(row_ref) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row_ref.live {
            continue;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ref.terms.len().max(1)).unwrap_or(u64::MAX),
        );

        match ws.fold_linear_row_in_place(r_idx) {
            Some(working::BoundUpdate::Updated) => progress = true,
            Some(working::BoundUpdate::Infeasible) => {
                return Err(contradiction_for_row(ws, r_idx, 0, 0));
            }
            Some(working::BoundUpdate::Unchanged) => {}
            None => {}
        }

        let Some(row_ref) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row_ref.live {
            continue;
        }
        let orig_id = row_ref.orig_id;
        let is_open_guard = row_ref.guard == working::Guard::Open;

        if row_ref.terms.is_empty() {
            let lo_bad = row_ref.lower.is_some_and(|lo| lo > 0);
            let hi_bad = row_ref.upper.is_some_and(|hi| hi < 0);
            if lo_bad || hi_bad {
                let c = record::Contradiction::Row {
                    row: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                    least: 0,
                    most: 0,
                };
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            if is_open_guard && let Some(r) = ws.rows.get_mut(r_idx) {
                r.live = false;
                ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                if let Some(id) = orig_id {
                    ws.records.push(record::Record::RowRemoved { row: id });
                }
                progress = true;
            }
            continue;
        }

        if row_ref.terms.len() == 1 {
            let (slot, coeff) = row_ref.terms.first().copied().unwrap_or((0, 0));
            let lower = row_ref.lower;
            let upper = row_ref.upper;
            if simplify_singleton_row(ws, r_idx, slot, coeff, lower, upper, is_open_guard)? {
                progress = true;
            }
            continue;
        }

        // Exact GCD scaling.
        let scale_res = {
            let Some(row_ref) = ws.rows.get(r_idx) else {
                continue;
            };
            math::RowMath::scale_row(
                &row_ref.terms,
                row_ref.lower,
                row_ref.upper,
                &ws.boxes,
                &ws.opens,
                &ws.kinds,
            )
        };
        match scale_res {
            math::ScaleResult::Infeasible => {
                let c = contradiction_for_row(ws, r_idx, 0, 0);
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            math::ScaleResult::Tautological => {
                if is_open_guard && let Some(r) = ws.rows.get_mut(r_idx) {
                    r.live = false;
                    ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                    if let Some(id) = orig_id {
                        ws.records.push(record::Record::RowRemoved { row: id });
                    }
                    progress = true;
                    continue;
                }
            }
            math::ScaleResult::Scaled {
                terms,
                lower,
                upper,
                gcd,
            } => {
                if let Some(r) = ws.rows.get_mut(r_idx) {
                    r.lower = lower;
                    r.upper = upper;
                }
                ws.replace_row_terms(r_idx, terms);
                if let Some(id) = orig_id {
                    ws.records.push(record::Record::RowScaled { row: id, gcd });
                }
                progress = true;
            }
            math::ScaleResult::Unchanged | math::ScaleResult::Invalid => {}
        }

        let Some(row_ref) = ws.rows.get(r_idx) else {
            continue;
        };
        let Some(span) = math::Span::over(&row_ref.terms, &ws.boxes, &ws.opens) else {
            continue;
        };
        let (lo_side, hi_side) = (row_ref.lower, row_ref.upper);
        let orig_id = row_ref.orig_id;

        if span.is_infeasible(lo_side, hi_side) {
            let c = record::Contradiction::Row {
                row: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                least: span.least,
                most: span.most,
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }

        if is_open_guard && span.always_satisfied(lo_side, hi_side) {
            if let Some(r) = ws.rows.get_mut(r_idx) {
                r.live = false;
                ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                if let Some(id) = orig_id {
                    ws.records.push(record::Record::RowRemoved { row: id });
                }
            }
            progress = true;
            continue;
        }

        // Check exact forcing rows: least == upper (all non-fixed vars forced to their upper/lower minimizing endpoint)
        // or most == lower (all vars forced to their maximizing endpoint).
        if let Some(hi) = hi_side
            && span.open_least == 0
            && span.least == hi
        {
            let terms_copy = row_ref.terms.clone();
            if force_all_terms_at_extreme(ws, &terms_copy, true, orig_id)? {
                progress = true;
            }
        }
        if let Some(lo) = lo_side
            && span.open_most == 0
            && span.most == lo
        {
            let Some(row_ref) = ws.rows.get(r_idx) else {
                continue;
            };
            let terms_copy = row_ref.terms.clone();
            if force_all_terms_at_extreme(ws, &terms_copy, false, orig_id)? {
                progress = true;
            }
        }

        // Standard exact implied bounds propagation over row activity slack.
        let Some(row_ref) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row_ref.live {
            continue;
        }
        let Some(span) = math::Span::over(&row_ref.terms, &ws.boxes, &ws.opens) else {
            continue;
        };
        math::RowMath::collect_implied_bounds(
            &row_ref.terms,
            row_ref.lower,
            row_ref.upper,
            span,
            math::ColumnDomains {
                boxes: &ws.boxes,
                opens: &ws.opens,
                kinds: &ws.kinds,
            },
            implied_buf,
        );
        for imp in implied_buf.iter() {
            match ws.tighten_bound(
                imp.col,
                imp.side,
                imp.value,
                record::Fixing::Activity,
                orig_id,
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or_else(|| {
                        record::Contradiction::Column {
                            column: problem::column::Id::new(imp.col),
                            row: orig_id,
                        }
                    }));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    Ok(progress)
}

fn simplify_singleton_row(
    ws: &mut working::Working,
    r_idx: usize,
    slot: u32,
    coeff: i64,
    lower: Option<i128>,
    upper: Option<i128>,
    is_open_guard: bool,
) -> Result<bool, record::Contradiction> {
    let witness = ws.rows.get(r_idx).and_then(|r| r.orig_id);
    if coeff == 0 {
        let bad = lower.is_some_and(|lo| lo > 0) || upper.is_some_and(|hi| hi < 0);
        if bad {
            let c = record::Contradiction::Row {
                row: witness.unwrap_or_else(|| problem::constraint::Id::new(0)),
                least: 0,
                most: 0,
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }
        if is_open_guard && let Some(r) = ws.rows.get_mut(r_idx) {
            r.live = false;
            ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
            if let Some(id) = witness {
                ws.records.push(record::Record::RowRemoved { row: id });
            }
            return Ok(true);
        }
        return Ok(false);
    }

    let is_int = ws
        .kinds
        .get(slot as usize)
        .copied()
        .is_some_and(|k| matches!(k, problem::column::Integrality::Integer));
    let coeff_w = i128::from(coeff);
    let mut updated = false;

    let (eff_lo_raw, eff_hi_raw) = if coeff > 0 {
        (lower, upper)
    } else {
        (upper, lower)
    };

    if is_int {
        if let Some(num) = eff_lo_raw
            && let Some(val) = math::RowMath::ceil_div(num, coeff_w)
            && let Ok(v64) = i64::try_from(val)
            && domain::Bounds::admits(i128::from(v64))
        {
            match ws.tighten_bound(
                slot,
                domain::Side::Lower,
                v64,
                record::Fixing::SingletonRow,
                witness,
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: witness,
                        },
                    ));
                }
                working::BoundUpdate::Updated => updated = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
        if let Some(num) = eff_hi_raw
            && let Some(val) = math::RowMath::floor_div(num, coeff_w)
            && let Ok(v64) = i64::try_from(val)
            && domain::Bounds::admits(i128::from(v64))
        {
            match ws.tighten_bound(
                slot,
                domain::Side::Upper,
                v64,
                record::Fixing::SingletonRow,
                witness,
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: witness,
                        },
                    ));
                }
                working::BoundUpdate::Updated => updated = true,
                working::BoundUpdate::Unchanged => {}
            }
        }

        if is_open_guard && let Some(r) = ws.rows.get_mut(r_idx) {
            r.live = false;
            ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
            if let Some(id) = witness {
                ws.records.push(record::Record::RowRemoved { row: id });
            }
            updated = true;
        }
    } else {
        // Continuous singleton only propagates EXACT integer divisions (e.g. coeff divides side cleanly).
        if let Some(num) = eff_lo_raw
            && num % coeff_w == 0
            && let Ok(v64) = i64::try_from(num / coeff_w)
            && domain::Bounds::admits(i128::from(v64))
        {
            match ws.tighten_bound(
                slot,
                domain::Side::Lower,
                v64,
                record::Fixing::SingletonRow,
                witness,
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: witness,
                        },
                    ));
                }
                working::BoundUpdate::Updated => updated = true,
                working::BoundUpdate::Unchanged => {}
            }
            if is_open_guard
                && eff_hi_raw.is_none_or(|hi| hi % coeff_w == 0)
                && let Some(r) = ws.rows.get_mut(r_idx)
            {
                r.live = false;
                ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                if let Some(id) = witness {
                    ws.records.push(record::Record::RowRemoved { row: id });
                }
                updated = true;
            }
        }
        if let Some(num) = eff_hi_raw
            && num % coeff_w == 0
            && let Ok(v64) = i64::try_from(num / coeff_w)
            && domain::Bounds::admits(i128::from(v64))
        {
            match ws.tighten_bound(
                slot,
                domain::Side::Upper,
                v64,
                record::Fixing::SingletonRow,
                witness,
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: witness,
                        },
                    ));
                }
                working::BoundUpdate::Updated => updated = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    Ok(updated)
}

fn force_all_terms_at_extreme(
    ws: &mut working::Working,
    terms: &[(u32, i64)],
    minimize_activity: bool,
    witness: Option<problem::constraint::Id>,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        let idx = slot as usize;
        let (Some(&bounds), Some(&open)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            continue;
        };
        if open.both_bounded() && bounds.is_fixed() {
            continue;
        }
        let target = if minimize_activity {
            if a > 0 {
                bounds.lower()
            } else {
                bounds.upper()
            }
        } else if a > 0 {
            bounds.upper()
        } else {
            bounds.lower()
        };
        match ws.fix_column(slot, target, record::Fixing::Activity, witness) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(slot),
                        row: witness,
                    }));
            }
            working::BoundUpdate::Updated => progress = true,
            working::BoundUpdate::Unchanged => {}
        }
    }

    Ok(progress)
}

/// Normalizes and propagates all native [`problem::constraint::CardinalityConstraint`]s.
///
/// Handles fixed `0`/`1` binaries cleanly (`rhs` reduction, tight forced 0/1 fixings,
/// redundant tautology retirement, and exact infeasibility witnesses).
pub fn reduce_cardinalities(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for k_idx in 0..ws.cardinalities.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(card) = ws.cardinalities.get(k_idx) else {
            continue;
        };
        if !card.live {
            continue;
        }
        let sense = card.sense;
        let mut rhs = card.rhs;
        let orig_id = card.orig_id;
        let cols_snapshot = card.columns.clone();

        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(cols_snapshot.len().max(1)).unwrap_or(u64::MAX),
        );

        let mut free_cols = Vec::with_capacity(cols_snapshot.len());
        let mut fixed_ones = 0_u32;
        let mut changed_members = false;

        for slot in cols_snapshot {
            match ws.fixed_value(slot) {
                Some(1) => {
                    fixed_ones = fixed_ones.saturating_add(1);
                    changed_members = true;
                }
                Some(0) => {
                    changed_members = true;
                }
                Some(_) => {
                    let c = record::Contradiction::Column {
                        column: problem::column::Id::new(slot),
                        row: orig_id,
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                }
                None => free_cols.push(slot),
            }
        }

        if changed_members {
            if fixed_ones > rhs
                && matches!(
                    sense,
                    problem::constraint::CardinalitySense::AtMost
                        | problem::constraint::CardinalitySense::Equal
                )
            {
                let c = record::Contradiction::Cardinality {
                    constraint: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                    min_sum: fixed_ones,
                    max_sum: fixed_ones
                        .saturating_add(u32::try_from(free_cols.len()).unwrap_or(u32::MAX)),
                    rhs,
                };
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            rhs = rhs.saturating_sub(fixed_ones);
            if let Some(card_mut) = ws.cardinalities.get_mut(k_idx) {
                card_mut.columns = free_cols.clone();
                card_mut.rhs = rhs;
            }
            ws.counts.cardinalities_reduced = ws.counts.cardinalities_reduced.saturating_add(1);
            if let Some(id) = orig_id {
                ws.records
                    .push(record::Record::CardinalityReduced { constraint: id });
            }
            progress = true;
        }

        let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
        match sense {
            problem::constraint::CardinalitySense::AtMost => {
                if rhs >= free_u32 {
                    if let Some(c) = ws.cardinalities.get_mut(k_idx) {
                        c.live = false;
                        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                        progress = true;
                    }
                } else if rhs == 0 {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            0,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    if let Some(c) = ws.cardinalities.get_mut(k_idx) {
                        c.live = false;
                        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                        progress = true;
                    }
                }
            }
            problem::constraint::CardinalitySense::AtLeast => {
                if rhs == 0 {
                    if let Some(c) = ws.cardinalities.get_mut(k_idx) {
                        c.live = false;
                        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                        progress = true;
                    }
                } else if free_u32 < rhs {
                    let c = record::Contradiction::Cardinality {
                        constraint: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                        min_sum: fixed_ones,
                        max_sum: fixed_ones.saturating_add(free_u32),
                        rhs: fixed_ones.saturating_add(rhs),
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                } else if free_u32 == rhs {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            1,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    if let Some(c) = ws.cardinalities.get_mut(k_idx) {
                        c.live = false;
                        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                        progress = true;
                    }
                }
            }
            problem::constraint::CardinalitySense::Equal => {
                if free_u32 < rhs {
                    let c = record::Contradiction::Cardinality {
                        constraint: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                        min_sum: fixed_ones,
                        max_sum: fixed_ones.saturating_add(free_u32),
                        rhs: fixed_ones.saturating_add(rhs),
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                } else if rhs == 0 {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            0,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    if let Some(c) = ws.cardinalities.get_mut(k_idx) {
                        c.live = false;
                        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                        progress = true;
                    }
                } else if free_u32 == rhs {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            1,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    if let Some(c) = ws.cardinalities.get_mut(k_idx) {
                        c.live = false;
                        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                        progress = true;
                    }
                }
            }
        }
    }

    Ok(progress)
}

fn infer_implied_integers(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut progress = false;
    for r_idx in 0..ws.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return progress;
        }
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        let (Some(lo), Some(hi)) = (row.lower, row.upper) else {
            continue;
        };
        if lo != hi || row.terms.is_empty() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
        );

        let mut cont_cand: Option<(u32, i64)> = None;
        let mut multiple_cont = false;
        for &(slot, a) in &row.terms {
            if a == 0 {
                continue;
            }
            if ws
                .kinds
                .get(slot as usize)
                .copied()
                .is_some_and(|k| matches!(k, problem::column::Integrality::Continuous))
            {
                if cont_cand.is_some() {
                    multiple_cont = true;
                    break;
                }
                cont_cand = Some((slot, a));
            }
        }
        if multiple_cont {
            continue;
        }
        let Some((target, a_k)) = cont_cand else {
            continue;
        };
        if a_k.unsigned_abs() != 1 {
            continue;
        }
        if let Some(kind) = ws.kinds.get_mut(target as usize) {
            *kind = problem::column::Integrality::Integer;
            ws.records.push(record::Record::ImpliedInteger {
                column: problem::column::Id::new(target),
            });
            ws.mark_col_rows_dirty(target);
            progress = true;
        }
    }

    progress
}

fn eliminate_trivial_columns(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    clock: &mut clock::DetClock,
) -> bool {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return false;
    }
    let mut progress = false;
    let n = ws.boxes.len();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ws.rows.len().saturating_add(n)).unwrap_or(u64::MAX),
    );
    let mut col_touched = vec![false; n];
    for row in &ws.rows {
        if row.live {
            for &(s, _) in &row.terms {
                if let Some(f) = col_touched.get_mut(s as usize) {
                    *f = true;
                }
            }
        }
    }
    for ind in &ws.indicators {
        if ind.live {
            if let Some(f) = col_touched.get_mut(ind.literal as usize) {
                *f = true;
            }
            for &(s, _) in &ind.terms {
                if let Some(f) = col_touched.get_mut(s as usize) {
                    *f = true;
                }
            }
        }
    }
    for card in &ws.cardinalities {
        if card.live {
            for &s in &card.columns {
                if let Some(f) = col_touched.get_mut(s as usize) {
                    *f = true;
                }
            }
        }
    }

    for slot in 0..n {
        let Ok(slot_u32) = u32::try_from(slot) else {
            break;
        };
        if ws.eliminated.get(slot).copied().unwrap_or(true) {
            continue;
        }
        if ws.col_guards.get(slot).copied() == Some(working::Guard::Protected) {
            continue;
        }
        if col_touched.get(slot).copied().unwrap_or(false) {
            continue;
        }
        let (all_zero, all_nonneg, all_nonpos) = ws.column_cost_sign(slot_u32);
        let Some(&b) = ws.boxes.get(slot) else {
            continue;
        };
        let Some(&o) = ws.opens.get(slot) else {
            continue;
        };
        if o.both_bounded() && b.is_fixed() {
            if let Some(elim) = ws.eliminated.get_mut(slot) {
                *elim = true;
                ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
                progress = true;
            }
            continue;
        }
        let target = if (all_zero || all_nonneg) && !o.lower_open {
            Some(b.lower())
        } else if all_nonpos && !o.upper_open {
            Some(b.upper())
        } else {
            None
        };
        if let Some(val) = target
            && ws.fix_column(slot_u32, val, record::Fixing::Dual, None)
                != working::BoundUpdate::Infeasible
            && let Some(elim) = ws.eliminated.get_mut(slot)
        {
            *elim = true;
            ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
            progress = true;
        }
    }

    progress
}

fn contradiction_for_row(
    ws: &working::Working,
    r_idx: usize,
    least: i128,
    most: i128,
) -> record::Contradiction {
    let id = ws
        .rows
        .get(r_idx)
        .and_then(|r| r.orig_id)
        .unwrap_or_else(|| problem::constraint::Id::new(0));

    record::Contradiction::Row {
        row: id,
        least,
        most,
    }
}

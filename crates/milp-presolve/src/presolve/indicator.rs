//! Six-phase native indicator constraint preprocessing.
//!
//! Handles general `ActiveOn::{Zero, One}` and `IndicatorMode::{If, OnlyIf, Iff}`
//! constraints across arbitrary row lengths without dimension cutoffs or truncation:
//! 1. Fixed trigger literal resolution and IFF binary chain compression.
//! 2. Global constraint + objective lock accounting across all native forms.
//! 3. Dual-lock sense simplification and tautological/contradictory trigger fixing.
//! 4. Within-payload exact folding, GCD scaling, and conditional unit-span coeff tightening.
//! 5. Synchronized Big-M LP shadow row materialization within `big_m_numeric_limit`.
//! 6. Work-metered complementary binary branch pairing (all literal buckets, no `<= 16` cliff).
//!
//! # References
//!
//! - Pietro Belotti, Pierre Bonami, Matteo Fischetti, Andrea Lodi, Michele Monaci,
//!   Amaya Nogales-Gomez, and Domenico Salvagnin (2016). Handling indicator
//!   constraints in mixed integer programming. Mathematical Programming Computation 8:313-342.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, problem, space};
use milp_model::policy;

use super::{indicator_shadow, math, record, working};

/// Runs native indicator presolve according to `mode` and `big_m_numeric_limit`.
pub fn run(
    ws: &mut working::Working,
    problem: &problem::Problem,
    mode: policy::IndicatorPresolveMode,
    big_m_limit: u64,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(mode, policy::IndicatorPresolveMode::Off) {
        return Ok(false);
    }

    let mut progress = false;

    if !ws.indicators.is_empty() {
        // Phase 0 (both Basic and SixPhase): resolve fixed trigger literals.
        progress |= resolve_fixed_triggers(ws, cancel, clock)?;
        if matches!(mode, policy::IndicatorPresolveMode::Basic)
            || clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
        {
            return Ok(progress);
        }

        // Phase 1: Fold fixed payload terms, GCD-scale integer payloads, tighten conditional coeffs,
        // and compress simple IFF single-binary equivalences.
        progress |= normalize_indicator_payloads(ws, cancel, clock)?;
        progress |= compress_iff_equivalences(ws, problem, acceptance, cancel, clock)?;
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }

        // Phase 2 & 3: Recompute global locks across all forms and simplify contrapositives/senses.
        ws.recompute_locks(problem, clock);
        progress |= simplify_spans_and_dual_locks(ws, acceptance, cancel, clock)?;
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }

        // Phase 5: Conditional Big-M LP shadow row materialization & synchronization.
        progress |= indicator_shadow::synchronize_big_m_shadows(ws, big_m_limit, cancel, clock);
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }

        // Phase 5b: Tighten linear Big-M payload slacks against current indicator boxes.
        progress |= indicator_shadow::tighten_indicator_big_m(ws, cancel, clock);
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
    } else if matches!(mode, policy::IndicatorPresolveMode::Basic)
        || clock::CancelToken::any_cancelled(cancel)
        || clock.is_frame_expired()
    {
        return Ok(false);
    }

    // Phase 6: Complementary binary branch pairing across indicator and 2-var linear trigger buckets.
    progress |= indicator_shadow::pair_complementary_branches(ws, cancel, clock)?;

    Ok(progress)
}

fn resolve_fixed_triggers(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(ind) = ws.indicators.get(i_idx) else {
            continue;
        };
        if !ind.live {
            continue;
        }
        let Some(lit_val) = ws.fixed_value(ind.literal) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
        );
        progress |= apply_fixed_trigger_indicator(ws, i_idx, lit_val, working::RecordLog::Emit)?;
    }

    Ok(progress)
}

pub(super) fn apply_fixed_trigger_indicator(
    ws: &mut working::Working,
    i_idx: usize,
    lit_val: i64,
    log: working::RecordLog,
) -> Result<bool, record::Contradiction> {
    let Some(ind) = ws.indicators.get(i_idx).cloned() else {
        return Ok(false);
    };
    if !ind.live {
        return Ok(false);
    }

    let is_active = ind.active_on.matches_i64(lit_val);
    if is_active {
        if ind.mode.includes_if() {
            // Trigger fixed ON -> promote payload to an unconditional linear row.
            let promoted = working::WorkingRow {
                terms: ind.terms,
                lower: ind.lower,
                upper: ind.upper,
                live: true,
                guard: working::Guard::Open,
                origin: ind.origin,
                orig_id: ind.orig_id,
                shadow_of_indicator: None,
            };
            ws.push_linear_row(promoted);
        }
        retire_indicator_and_shadow_with_log(ws, i_idx, ind.shadow_row, ind.orig_id, log);
        return Ok(true);
    }

    // Trigger fixed OFF:
    if !ind.mode.includes_only_if() {
        // `If` is vacuously satisfied when trigger is off.
        retire_indicator_and_shadow_with_log(ws, i_idx, ind.shadow_row, ind.orig_id, log);
        return Ok(true);
    }

    // `OnlyIf`/`Iff` requires NOT(payload)! Check whether payload is always satisfied
    // (immediate contradiction) or a pure-integer one-sided linear constraint we can negate!
    let Some(span) = math::Span::over(&ind.terms, &ws.boxes, &ws.opens) else {
        return Ok(false);
    };
    if span.always_satisfied(ind.lower, ind.upper) {
        let c = record::Contradiction::Row {
            row: ind
                .orig_id
                .unwrap_or_else(|| problem::constraint::Id::new(0)),
            least: span.least,
            most: span.most,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }
    if span.is_infeasible(ind.lower, ind.upper) {
        retire_indicator_and_shadow_with_log(ws, i_idx, ind.shadow_row, ind.orig_id, log);
        return Ok(true);
    }
    let all_int = ind.terms.iter().all(|&(s, _)| {
        ws.kinds
            .get(s as usize)
            .copied()
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
    });
    if all_int {
        match (ind.lower, ind.upper) {
            (None, Some(u)) if math::side_fits(u.saturating_add(1)) => {
                let negated = working::WorkingRow {
                    terms: ind.terms,
                    lower: Some(u.saturating_add(1)),
                    upper: None,
                    live: true,
                    guard: working::Guard::Open,
                    origin: ind.origin,
                    orig_id: ind.orig_id,
                    shadow_of_indicator: None,
                };
                ws.push_linear_row(negated);
                retire_indicator_and_shadow_with_log(ws, i_idx, ind.shadow_row, ind.orig_id, log);
                return Ok(true);
            }
            (Some(l), None) if math::side_fits(l.saturating_sub(1)) => {
                let negated = working::WorkingRow {
                    terms: ind.terms,
                    lower: None,
                    upper: Some(l.saturating_sub(1)),
                    live: true,
                    guard: working::Guard::Open,
                    origin: ind.origin,
                    orig_id: ind.orig_id,
                    shadow_of_indicator: None,
                };
                ws.push_linear_row(negated);
                retire_indicator_and_shadow_with_log(ws, i_idx, ind.shadow_row, ind.orig_id, log);
                return Ok(true);
            }
            _ => {}
        }
    }

    Ok(false)
}

pub(super) fn fold_indicator_payload_in_place(
    ws: &mut working::Working,
    i_idx: usize,
) -> working::BoundUpdate {
    let Some(ind_snap) = ws.indicators.get(i_idx).cloned() else {
        return working::BoundUpdate::Unchanged;
    };
    if !ind_snap.live {
        return working::BoundUpdate::Unchanged;
    }

    let mut fixed_sum = 0_i128;
    let mut kept = Vec::with_capacity(ind_snap.terms.len());
    let mut changed = false;

    for &(slot, coeff) in &ind_snap.terms {
        if coeff == 0 {
            changed = true;
            continue;
        }
        if slot == ind_snap.literal
            && matches!(ind_snap.mode, problem::constraint::IndicatorMode::If)
        {
            // Trigger equals `active_on.value()` whenever payload activates under `If`.
            let act_v = i128::from(ind_snap.active_on.value());
            let Some(prod) = i128::from(coeff).checked_mul(act_v) else {
                return working::BoundUpdate::Unchanged;
            };
            let Some(sum) = fixed_sum.checked_add(prod) else {
                return working::BoundUpdate::Unchanged;
            };
            fixed_sum = sum;
            changed = true;
            continue;
        }
        if let Some(val) = ws.fixed_value(slot) {
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(val)) else {
                return working::BoundUpdate::Unchanged;
            };
            let Some(sum) = fixed_sum.checked_add(prod) else {
                return working::BoundUpdate::Unchanged;
            };
            fixed_sum = sum;
            changed = true;
        } else {
            kept.push((slot, coeff));
        }
    }
    if !changed {
        return working::BoundUpdate::Unchanged;
    }

    let new_lo = match ind_snap.lower {
        Some(l) => l.checked_sub(fixed_sum).filter(|&v| math::side_fits(v)),
        None => None,
    };
    let new_hi = match ind_snap.upper {
        Some(u) => u.checked_sub(fixed_sum).filter(|&v| math::side_fits(v)),
        None => None,
    };
    let sides_ok = (ind_snap.lower.is_none() || new_lo.is_some())
        && (ind_snap.upper.is_none() || new_hi.is_some());
    if !sides_ok {
        return working::BoundUpdate::Unchanged;
    }

    if let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
        ind_mut.lower = new_lo;
        ind_mut.upper = new_hi;
        ws.replace_indicator_terms(i_idx, kept);
        return working::BoundUpdate::Updated;
    }

    working::BoundUpdate::Unchanged
}

fn normalize_indicator_payloads(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(ind_snap) = ws.indicators.get(i_idx) else {
            continue;
        };
        if !ind_snap.live {
            continue;
        }
        let orig_id = ind_snap.orig_id;
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ind_snap.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
        );

        if fold_indicator_payload_in_place(ws, i_idx) == working::BoundUpdate::Updated {
            if let Some(id) = orig_id {
                ws.records
                    .push(record::Record::IndicatorReduced { constraint: id });
            }
            ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
            progress = true;
        }

        // Exact GCD scaling & conditional unit-span coefficient tightening inside payload row.
        let Some(ind_now) = ws.indicators.get(i_idx).cloned() else {
            continue;
        };
        let scale = math::RowMath::scale_row(
            &ind_now.terms,
            ind_now.lower,
            ind_now.upper,
            &ws.boxes,
            &ws.opens,
            &ws.kinds,
        );
        if let math::ScaleResult::Scaled {
            terms,
            lower,
            upper,
            gcd,
        } = scale
            && let Some(ind_mut) = ws.indicators.get_mut(i_idx)
        {
            ind_mut.lower = lower;
            ind_mut.upper = upper;
            ws.replace_indicator_terms(i_idx, terms);
            if let Some(id) = ind_now.orig_id {
                ws.records.push(record::Record::RowScaled { row: id, gcd });
            }
            ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
            progress = true;
        }

        // Conditional coefficient tightening inside the payload when `If` / `Iff` one-sided:
        // Safe for `If`: points with `lit != active_on` ignore payload entirely, while points with
        // `lit == active_on` must satisfy the payload over the active box!
        let Some(ind_now) = ws.indicators.get(i_idx).cloned() else {
            continue;
        };
        if matches!(ind_now.mode, problem::constraint::IndicatorMode::If)
            && let Some(mut span) = math::Span::over(&ind_now.terms, &ws.boxes, &ws.opens)
        {
            let mut cur_lo = ind_now.lower;
            let mut cur_hi = ind_now.upper;
            let mut updated_terms = ind_now.terms;
            let mut coeff_changed = false;

            for pos in 0..updated_terms.len() {
                let Some(&(slot, a)) = updated_terms.get(pos) else {
                    continue;
                };
                if !math::RowMath::is_unit_span_integer(
                    slot as usize,
                    &ws.boxes,
                    &ws.opens,
                    &ws.kinds,
                ) {
                    continue;
                }
                let (Some(&bounds), Some(&open)) =
                    (ws.boxes.get(slot as usize), ws.opens.get(slot as usize))
                else {
                    continue;
                };
                if let Some(step) = math::RowMath::try_step_unit_span_tighten(
                    (cur_lo, cur_hi),
                    span,
                    bounds.lower(),
                    a,
                ) {
                    if let Some(entry) = updated_terms.get_mut(pos) {
                        entry.1 = step.new_coeff;
                    }
                    cur_lo = step.next_lower;
                    cur_hi = step.next_upper;
                    if !span.adjust_term_coeff(a, step.new_coeff, bounds, open) {
                        if let Some(next_span) =
                            math::Span::over(&updated_terms, &ws.boxes, &ws.opens)
                        {
                            span = next_span;
                        } else {
                            break;
                        }
                    }
                    coeff_changed = true;
                    ws.counts.coeffs_tightened = ws.counts.coeffs_tightened.saturating_add(1);
                    if let Some(id) = ind_now.orig_id {
                        ws.records.push(record::Record::CoefficientTightened {
                            row: id,
                            column: problem::column::Id::new(slot),
                            coeff: step.new_coeff,
                        });
                    }
                }
            }
            if coeff_changed {
                updated_terms.retain(|&(_, c)| c != 0);
                if let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
                    ind_mut.lower = cur_lo;
                    ind_mut.upper = cur_hi;
                    ws.replace_indicator_terms(i_idx, updated_terms);
                    progress = true;
                }
            }
        }
    }

    Ok(progress)
}

fn compress_iff_equivalences(
    ws: &mut working::Working,
    _problem: &problem::Problem,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = false;

    for i_idx in 0..ws.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if try_compress_iff_equivalence(ws, i_idx, working::RecordLog::Emit) {
            clock.record(clock::CounterFamily::Propagation, 4);
            progress = true;
        }
    }

    Ok(progress)
}

pub(super) fn try_compress_iff_equivalence(
    ws: &mut working::Working,
    i_idx: usize,
    log: working::RecordLog,
) -> bool {
    let Some(ind) = ws.indicators.get(i_idx) else {
        return false;
    };
    if !ind.live || !matches!(ind.mode, problem::constraint::IndicatorMode::Iff) {
        return false;
    }
    if ind.terms.len() != 1 {
        return false;
    }
    let (target_col, a) = ind.terms.first().copied().unwrap_or((0, 0));
    if target_col == ind.literal
        || !ws.is_binary(ind.literal)
        || !ws.is_binary(target_col)
        || a == 0
    {
        return false;
    }
    let (Some(lo), Some(hi)) = (ind.lower, ind.upper) else {
        return false;
    };
    if lo != hi {
        return false;
    }
    // `lit == active_on <=> a * target_col == lo` where target_col in {0, 1}:
    let zero_sat = 0_i128 == lo;
    let one_sat = i128::from(a) == lo;
    if zero_sat == one_sat {
        return false;
    }
    let active_target = if one_sat { 1_i64 } else { 0_i64 };
    let same_polarity = (matches!(ind.active_on, problem::constraint::ActiveOn::One)
        && active_target == 1)
        || (matches!(ind.active_on, problem::constraint::ActiveOn::Zero) && active_target == 0);

    // Emit linear exact equivalence equality row `target_col - lit = 0` or `target_col + lit = 1`
    // so downstream substitution eliminates `target_col` cleanly with LIFO postsolve!
    let (lit_coeff, rhs_val) = if same_polarity {
        (-1_i64, 0_i128)
    } else {
        (1_i64, 1_i128)
    };
    let eq_row = working::WorkingRow {
        terms: if target_col < ind.literal {
            vec![(target_col, 1), (ind.literal, lit_coeff)]
        } else {
            vec![(ind.literal, lit_coeff), (target_col, 1)]
        },
        lower: Some(rhs_val),
        upper: Some(rhs_val),
        live: true,
        guard: working::Guard::Open,
        origin: ind.origin,
        orig_id: ind.orig_id,
        shadow_of_indicator: None,
    };
    let shadow_row = ind.shadow_row;
    let orig_id = ind.orig_id;
    ws.push_linear_row(eq_row);
    retire_indicator_and_shadow_with_log(ws, i_idx, shadow_row, orig_id, log);

    true
}

fn simplify_spans_and_dual_locks(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(ind) = ws.indicators.get(i_idx).cloned() else {
            continue;
        };
        if !ind.live {
            continue;
        }
        if let Some(lit_val) = ws.fixed_value(ind.literal) {
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
            );
            progress |=
                apply_fixed_trigger_indicator(ws, i_idx, lit_val, working::RecordLog::Emit)?;
            continue;
        }
        let Some(span) = math::Span::over(&ind.terms, &ws.boxes, &ws.opens) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ind.terms.len().max(1)).unwrap_or(u64::MAX),
        );

        if span.always_satisfied(ind.lower, ind.upper) {
            if ind.mode.includes_only_if() {
                // Payload always holds and `payload => lit == active_on` -> fix `lit = active_on`!
                let val = ind.active_on.value();
                match ws.fix_column(
                    ind.literal,
                    val,
                    record::Fixing::IndicatorOrCardinality,
                    ind.orig_id,
                ) {
                    working::BoundUpdate::Infeasible => {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ind.literal),
                                row: ind.orig_id,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {}
                }
            }
            retire_indicator_and_shadow(ws, i_idx, ind.shadow_row, ind.orig_id);
            progress = true;
            continue;
        }

        if span.is_infeasible(ind.lower, ind.upper) {
            if ind.mode.includes_if() {
                // Payload impossible under current bounds -> trigger MUST stay off!
                let off_val = ind.active_on.other().value();
                match ws.fix_column(
                    ind.literal,
                    off_val,
                    record::Fixing::IndicatorOrCardinality,
                    ind.orig_id,
                ) {
                    working::BoundUpdate::Infeasible => {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ind.literal),
                                row: ind.orig_id,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {}
                }
            }
            retire_indicator_and_shadow(ws, i_idx, ind.shadow_row, ind.orig_id);
            progress = true;
            continue;
        }

        // Drop non-binding side of a two-sided `If` indicator payload when always satisfied.
        if try_drop_non_binding_indicator_side(ws, i_idx, working::RecordLog::Emit) {
            progress = true;
        }

        // Dual-lock sense simplification for `Iff` -> `If` when objective pushes `literal` toward
        // `active_on` and zero locks oppose moving in that direction!
        if !matches!(acceptance, space::Acceptance::Refusing)
            && let Some(ind_now) = ws.indicators.get(i_idx)
            && can_weaken_iff_to_if_preconditions(ws, ind_now)
        {
            let orig_id = ind_now.orig_id;
            let lit_slot = ind_now.literal;
            let locks = ws.lock_counts(lit_slot);
            let push_off_safe = match ind_now.active_on {
                problem::constraint::ActiveOn::One => locks.up <= 1,
                problem::constraint::ActiveOn::Zero => locks.down <= 1,
            };
            if push_off_safe && let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
                ind_mut.mode = problem::constraint::IndicatorMode::If;
                ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
                if let Some(id) = orig_id {
                    ws.records
                        .push(record::Record::IndicatorReduced { constraint: id });
                }
                progress = true;
            }
        }
    }

    Ok(progress)
}

pub(super) fn can_weaken_iff_to_if_preconditions(
    ws: &working::Working,
    ind: &working::WorkingIndicator,
) -> bool {
    let lit_slot = ind.literal;
    if !matches!(ind.mode, problem::constraint::IndicatorMode::Iff)
        || !ws.is_binary(lit_slot)
        || ws.fixed_value(lit_slot).is_some()
        || ws.col_guards.get(lit_slot as usize).copied() != Some(working::Guard::Open)
        || ws
            .level_cols
            .get(lit_slot as usize)
            .copied()
            .unwrap_or(false)
        || ws.objectives.len() > 1
        || ind.terms.iter().any(|&(s, _)| s == lit_slot)
    {
        return false;
    }
    let (all_zero, all_nonneg, all_nonpos) = ws.column_cost_sign(lit_slot);
    !all_zero
        && match ind.active_on {
            problem::constraint::ActiveOn::One => all_nonpos,
            problem::constraint::ActiveOn::Zero => all_nonneg,
        }
}

pub(super) fn try_drop_non_binding_indicator_side(
    ws: &mut working::Working,
    i_idx: usize,
    log: working::RecordLog,
) -> bool {
    let Some(ind) = ws.indicators.get(i_idx) else {
        return false;
    };
    if !ind.live
        || !matches!(ind.mode, problem::constraint::IndicatorMode::If)
        || ws.fixed_value(ind.literal).is_some()
        || ind.lower.is_none()
        || ind.upper.is_none()
    {
        return false;
    }
    let Some(span) = math::Span::over(&ind.terms, &ws.boxes, &ws.opens) else {
        return false;
    };
    let drop_lo = ind
        .lower
        .is_some_and(|lo| span.open_least == 0 && span.least >= lo);
    let drop_hi = ind
        .upper
        .is_some_and(|hi| span.open_most == 0 && span.most <= hi);
    if !(drop_lo || drop_hi) {
        return false;
    }
    let orig_id = ind.orig_id;
    if let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
        if drop_lo {
            ind_mut.lower = None;
        }
        if drop_hi {
            ind_mut.upper = None;
        }
        ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
        if matches!(log, working::RecordLog::Emit)
            && let Some(id) = orig_id
        {
            ws.records
                .push(record::Record::IndicatorReduced { constraint: id });
        }
        return true;
    }
    false
}

pub(super) fn retire_indicator_and_shadow(
    ws: &mut working::Working,
    i_idx: usize,
    shadow_row: Option<usize>,
    orig_id: Option<problem::constraint::Id>,
) {
    retire_indicator_and_shadow_with_log(ws, i_idx, shadow_row, orig_id, working::RecordLog::Emit);
}

pub(super) fn retire_indicator_and_shadow_with_log(
    ws: &mut working::Working,
    i_idx: usize,
    shadow_row: Option<usize>,
    orig_id: Option<problem::constraint::Id>,
    log: working::RecordLog,
) {
    ws.retire_indicator(i_idx);
    if let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
        ind_mut.shadow_row = None;
    }
    if let Some(sr) = shadow_row {
        ws.retire_row(sr);
    }
    ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
    if matches!(log, working::RecordLog::Emit)
        && let Some(id) = orig_id
    {
        ws.records
            .push(record::Record::IndicatorReduced { constraint: id });
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::policy;

    use crate::presolve::{indicator, working};

    #[test]
    fn complementary_pairing_runs_on_pure_linear_vubs_without_native_indicators() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let y = b.add_binary().unwrap();
        let x = b.add_integer(0, 100).unwrap();
        // y == 0 => x <= 7, y == 1 => x <= 17
        b.add_linear_domain(vec![(x, 1), (y, -10)], domain::Range::AtMost(7), tag(0))
            .unwrap();
        // y == 0 => x <= 17, y == 1 => x <= 9
        b.add_linear_domain(vec![(x, 1), (y, 8)], domain::Range::AtMost(17), tag(1))
            .unwrap();
        b.objective(vec![(x, 1), (y, 2)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(ws.indicators.is_empty());

        let progressed = indicator::run(
            &mut ws,
            &prob,
            policy::IndicatorPresolveMode::SixPhase,
            10_000,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(progressed);
        assert_eq!(ws.boxes.get(x.slot()).map(|bx| bx.upper()), Some(9));
    }
}

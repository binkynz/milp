//! Indicator payload normalization and dual-lock/span simplification passes.

use milp_core::{clock, problem, space, util};

use super::super::{math, pacer, record, working};
use super::retire;

pub(super) fn normalize_indicator_payloads(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.form.indicators.len() {
        if pacer::interrupted(cancel, clock) {
            return Ok(progress);
        }
        let Some(ind_snap) = ws.form.indicators.get(i_idx) else {
            continue;
        };
        if !ind_snap.live || ind_snap.guard == working::Guard::Protected {
            continue;
        }
        let orig_id = ind_snap.orig_id;
        clock.record_scan(ind_snap.terms.len().saturating_add(1));

        if let Some(span) = math::Span::over(&ind_snap.terms, &ws.cols.boxes, &ws.cols.opens)
            && (span.always_satisfied(ind_snap.lower, ind_snap.upper)
                || span.is_infeasible(ind_snap.lower, ind_snap.upper))
        {
            // Leave tautological/infeasible indicators for `simplify_spans_and_dual_locks`
            // so replay sees one retirement record instead of a fold followed by a retire.
            continue;
        }

        if super::fold_indicator_payload_in_place(ws, i_idx) == working::BoundUpdate::Updated {
            ws.note_indicator_reduced(orig_id, working::RecordLog::Emit);
            progress = true;
        }
        progress |= scale_payload(ws, i_idx);
        progress |= tighten_payload_coefficients(ws, i_idx);
    }

    Ok(progress)
}

/// Divides an indicator payload by its GCD, returning whether it changed.
fn scale_payload(ws: &mut working::Working, i_idx: usize) -> bool {
    let Some(ind) = ws.form.indicators.get(i_idx) else {
        return false;
    };
    let orig_id = ind.orig_id;
    let math::ScaleResult::Scaled {
        terms,
        lower,
        upper,
        gcd,
    } = math::RowMath::scale_row(
        &ind.terms,
        ind.lower,
        ind.upper,
        &ws.cols.boxes,
        &ws.cols.opens,
        &ws.cols.kinds,
    )
    else {
        return false;
    };
    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        ind_mut.lower = lower;
        ind_mut.upper = upper;
    }
    ws.replace_indicator_terms(i_idx, terms);
    if let Some(id) = orig_id {
        ws.log
            .records
            .push(record::Record::RowScaled { row: id, gcd });
    }
    ws.log.counts.special.indicators_reduced =
        ws.log.counts.special.indicators_reduced.saturating_add(1);
    true
}

/// Tightens unit-span coefficients inside a one-sided `If` payload, returning whether any changed.
///
/// Safe for `If`: points with `lit != active_on` ignore payload entirely, while points with
/// `lit == active_on` must satisfy the payload over the active box!
fn tighten_payload_coefficients(ws: &mut working::Working, i_idx: usize) -> bool {
    let Some(ind) = ws.form.indicators.get(i_idx) else {
        return false;
    };
    if !matches!(ind.mode, problem::constraint::IndicatorMode::If) {
        return false;
    }
    let Some(mut span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    let orig_id = ind.orig_id;
    let mut sides = (ind.lower, ind.upper);
    let mut updated_terms = ind.terms.clone();
    let mut coeff_changed = false;
    for pos in 0..updated_terms.len() {
        let Some(&(slot, a)) = updated_terms.get(pos) else {
            continue;
        };
        if !math::RowMath::is_unit_span_integer(
            slot as usize,
            &ws.cols.boxes,
            &ws.cols.opens,
            &ws.cols.kinds,
        ) {
            continue;
        }
        let (Some(&bounds), Some(&open)) = (
            ws.cols.boxes.get(slot as usize),
            ws.cols.opens.get(slot as usize),
        ) else {
            continue;
        };
        let Some(step) = math::RowMath::try_step_unit_span_tighten(sides, span, bounds.lower(), a)
        else {
            continue;
        };
        if let Some(entry) = updated_terms.get_mut(pos) {
            entry.1 = step.new_coeff;
        }
        sides = (step.next_lower, step.next_upper);
        if !span.adjust_term_coeff(a, step.new_coeff, bounds, open) {
            if let Some(next_span) =
                math::Span::over(&updated_terms, &ws.cols.boxes, &ws.cols.opens)
            {
                span = next_span;
            } else {
                break;
            }
        }
        coeff_changed = true;
        ws.log.counts.coeffs_tightened = ws.log.counts.coeffs_tightened.saturating_add(1);
        if let Some(id) = orig_id {
            ws.log.records.push(record::Record::CoefficientTightened {
                row: id,
                column: problem::column::Id::new(slot),
                coeff: step.new_coeff,
            });
        }
    }
    if !coeff_changed {
        return false;
    }
    updated_terms.retain(|&(_, c)| c != 0);
    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        (ind_mut.lower, ind_mut.upper) = sides;
    }
    ws.replace_indicator_terms(i_idx, updated_terms);
    true
}

/// Retires an indicator whose payload is decided, first fixing its literal to `fixing`.
fn retire_decided(
    ws: &mut working::Working,
    i_idx: usize,
    ind: &working::WorkingIndicator,
    fixing: Option<i64>,
) -> Result<(), record::Contradiction> {
    if let Some(value) = fixing {
        let kind = record::Fixing::IndicatorOrCardinality;
        ws.try_fix(ind.literal, value, kind, ind.orig_id)?;
    }
    retire::retire_indicator_and_shadow(ws, i_idx);
    Ok(())
}

/// Weakens `Iff` to `If` when the objective pushes the literal toward `active_on` and no other
/// lock opposes that direction, returning whether it did.
fn weaken_iff(ws: &mut working::Working, i_idx: usize) -> bool {
    let Some(ind) = ws.form.indicators.get(i_idx) else {
        return false;
    };
    if !retire::can_weaken_iff_to_if_preconditions(ws, ind) {
        return false;
    }
    let orig_id = ind.orig_id;
    let locks = ws.lock_counts(ind.literal);
    let push_off_safe = match ind.active_on {
        problem::constraint::ActiveOn::One => locks.up <= 1,
        problem::constraint::ActiveOn::Zero => locks.down <= 1,
    };
    // Mutable access alone moves the revision rule gates compare.
    if !push_off_safe {
        return false;
    }
    let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) else {
        return false;
    };
    ind_mut.mode = problem::constraint::IndicatorMode::If;
    ws.note_indicator_reduced(orig_id, working::RecordLog::Emit);
    true
}

pub(super) fn simplify_spans_and_dual_locks(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.form.indicators.len() {
        if pacer::interrupted(cancel, clock) {
            return Ok(progress);
        }
        let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
            continue;
        };
        if !ind.live || ind.guard == working::Guard::Protected {
            continue;
        }
        if let Some(lit_val) = ws.fixed_value(ind.literal) {
            clock.record(
                clock::CounterFamily::Propagation,
                util::sat_u64(ind.terms.len().saturating_add(1)),
            );
            progress |=
                super::apply_fixed_trigger_indicator(ws, i_idx, lit_val, working::RecordLog::Emit)?;
            continue;
        }
        let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
            continue;
        };
        clock.record_scan(ind.terms.len().max(1));

        if span.always_satisfied(ind.lower, ind.upper) {
            // Payload always holds and `payload => lit == active_on` -> fix `lit = active_on`!
            let fixing = ind.mode.includes_only_if().then(|| ind.active_on.value());
            retire_decided(ws, i_idx, &ind, fixing)?;
            progress = true;
            continue;
        }
        if span.is_infeasible(ind.lower, ind.upper) {
            // Payload impossible under current bounds -> trigger MUST stay off!
            let fixing = ind
                .mode
                .includes_if()
                .then(|| ind.active_on.other().value());
            retire_decided(ws, i_idx, &ind, fixing)?;
            progress = true;
            continue;
        }

        // Fold any payload terms fixed earlier in this sweep, then check `Iff` compression
        // before dropping a non-binding side or weakening `Iff -> If`, matching replay order.
        if super::fold_indicator_payload_in_place(ws, i_idx) == working::BoundUpdate::Updated {
            ws.note_indicator_reduced(ind.orig_id, working::RecordLog::Emit);
            progress = true;
        }
        if super::try_compress_iff_equivalence(ws, i_idx, working::RecordLog::Emit) {
            progress = true;
            continue;
        }

        // Drop non-binding side of a two-sided `If` indicator payload when always satisfied.
        if retire::try_drop_non_binding_indicator_side(ws, i_idx, working::RecordLog::Emit) {
            progress = true;
        }

        // Dual-lock sense simplification for `Iff` -> `If` when objective pushes `literal` toward
        // `active_on` and zero locks oppose moving in that direction!
        progress |= !matches!(acceptance, space::Acceptance::Refusing) && weaken_iff(ws, i_idx);
    }

    Ok(progress)
}

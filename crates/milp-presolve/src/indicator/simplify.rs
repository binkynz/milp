//! Indicator payload normalization and dual-lock/span simplification passes.

use milp_core::{clock, problem, space};

use super::super::{math, record, working};
use super::retire;

pub(super) fn normalize_indicator_payloads(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.form.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(ind_snap) = ws.form.indicators.get(i_idx) else {
            continue;
        };
        if !ind_snap.live || ind_snap.guard == working::Guard::Protected {
            continue;
        }
        let orig_id = ind_snap.orig_id;
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ind_snap.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
        );

        if let Some(span) = math::Span::over(&ind_snap.terms, &ws.cols.boxes, &ws.cols.opens)
            && (span.always_satisfied(ind_snap.lower, ind_snap.upper)
                || span.is_infeasible(ind_snap.lower, ind_snap.upper))
        {
            // Leave tautological/infeasible indicators for `simplify_spans_and_dual_locks`
            // so replay sees one retirement record instead of a fold followed by a retire.
            continue;
        }

        if super::fold_indicator_payload_in_place(ws, i_idx) == working::BoundUpdate::Updated {
            if let Some(id) = orig_id {
                ws.log
                    .records
                    .push(record::Record::IndicatorReduced { constraint: id });
            }
            ws.log.counts.special.indicators_reduced =
                ws.log.counts.special.indicators_reduced.saturating_add(1);
            progress = true;
        }

        // Exact GCD scaling & conditional unit-span coefficient tightening inside payload row.
        let Some(ind_now) = ws.form.indicators.get(i_idx).cloned() else {
            continue;
        };
        let scale = math::RowMath::scale_row(
            &ind_now.terms,
            ind_now.lower,
            ind_now.upper,
            &ws.cols.boxes,
            &ws.cols.opens,
            &ws.cols.kinds,
        );
        if let math::ScaleResult::Scaled {
            terms,
            lower,
            upper,
            gcd,
        } = scale
            && let Some(ind_mut) = ws.form.indicators.get_mut(i_idx)
        {
            ind_mut.lower = lower;
            ind_mut.upper = upper;
            ws.replace_indicator_terms(i_idx, terms);
            if let Some(id) = ind_now.orig_id {
                ws.log
                    .records
                    .push(record::Record::RowScaled { row: id, gcd });
            }
            ws.log.counts.special.indicators_reduced =
                ws.log.counts.special.indicators_reduced.saturating_add(1);
            progress = true;
        }

        // Conditional coefficient tightening inside the payload when `If` / `Iff` one-sided:
        // Safe for `If`: points with `lit != active_on` ignore payload entirely, while points with
        // `lit == active_on` must satisfy the payload over the active box!
        let Some(ind_now) = ws.form.indicators.get(i_idx).cloned() else {
            continue;
        };
        if matches!(ind_now.mode, problem::constraint::IndicatorMode::If)
            && let Some(mut span) = math::Span::over(&ind_now.terms, &ws.cols.boxes, &ws.cols.opens)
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
                            math::Span::over(&updated_terms, &ws.cols.boxes, &ws.cols.opens)
                        {
                            span = next_span;
                        } else {
                            break;
                        }
                    }
                    coeff_changed = true;
                    ws.log.counts.coeffs_tightened =
                        ws.log.counts.coeffs_tightened.saturating_add(1);
                    if let Some(id) = ind_now.orig_id {
                        ws.log.records.push(record::Record::CoefficientTightened {
                            row: id,
                            column: problem::column::Id::new(slot),
                            coeff: step.new_coeff,
                        });
                    }
                }
            }
            if coeff_changed {
                updated_terms.retain(|&(_, c)| c != 0);
                if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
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

pub(super) fn simplify_spans_and_dual_locks(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.form.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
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
                u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
            );
            progress |=
                super::apply_fixed_trigger_indicator(ws, i_idx, lit_val, working::RecordLog::Emit)?;
            continue;
        }
        let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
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
                        return Err(ws.log.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ind.literal),
                                row: ind.orig_id,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {}
                }
            }
            retire::retire_indicator_and_shadow(ws, i_idx);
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
                        return Err(ws.log.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ind.literal),
                                row: ind.orig_id,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {}
                }
            }
            retire::retire_indicator_and_shadow(ws, i_idx);
            progress = true;
            continue;
        }

        // Fold any payload terms fixed earlier in this sweep, then check `Iff` compression
        // before dropping a non-binding side or weakening `Iff -> If`, matching replay order.
        if super::fold_indicator_payload_in_place(ws, i_idx) == working::BoundUpdate::Updated {
            if let Some(id) = ind.orig_id {
                ws.log
                    .records
                    .push(record::Record::IndicatorReduced { constraint: id });
            }
            ws.log.counts.special.indicators_reduced =
                ws.log.counts.special.indicators_reduced.saturating_add(1);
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
        if !matches!(acceptance, space::Acceptance::Refusing)
            && let Some(ind_now) = ws.form.indicators.get(i_idx)
            && retire::can_weaken_iff_to_if_preconditions(ws, ind_now)
        {
            let orig_id = ind_now.orig_id;
            let lit_slot = ind_now.literal;
            let locks = ws.lock_counts(lit_slot);
            let push_off_safe = match ind_now.active_on {
                problem::constraint::ActiveOn::One => locks.up <= 1,
                problem::constraint::ActiveOn::Zero => locks.down <= 1,
            };
            if push_off_safe && let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
                ind_mut.mode = problem::constraint::IndicatorMode::If;
                ws.log.counts.special.indicators_reduced =
                    ws.log.counts.special.indicators_reduced.saturating_add(1);
                if let Some(id) = orig_id {
                    ws.log
                        .records
                        .push(record::Record::IndicatorReduced { constraint: id });
                }
                progress = true;
            }
        }
    }

    Ok(progress)
}

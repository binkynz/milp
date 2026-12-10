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

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};

use super::{math, record, working};
use crate::policy;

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
    if matches!(mode, policy::IndicatorPresolveMode::Off) || ws.indicators.is_empty() {
        return Ok(false);
    }

    let mut progress = false;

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
    progress |= synchronize_big_m_shadows(ws, big_m_limit, cancel, clock);
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(progress);
    }

    // Phase 6: Complementary binary branch pairing across all trigger buckets (DetClock metered).
    progress |= pair_complementary_branches(ws, cancel, clock)?;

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

        let ind = ind.clone();
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
        );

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
            retire_indicator_and_shadow(ws, i_idx, ind.shadow_row, ind.orig_id);
            progress = true;
        } else {
            // Trigger fixed OFF:
            if !ind.mode.includes_only_if() {
                // `If` is vacuously satisfied when trigger is off.
                retire_indicator_and_shadow(ws, i_idx, ind.shadow_row, ind.orig_id);
                progress = true;
            } else {
                // `OnlyIf`/`Iff` requires NOT(payload)! Check whether payload is always satisfied
                // (immediate contradiction) or a pure-integer one-sided linear constraint we can negate!
                let Some(span) = math::Span::over(&ind.terms, &ws.boxes, &ws.opens) else {
                    continue;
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
                    retire_indicator_and_shadow(ws, i_idx, ind.shadow_row, ind.orig_id);
                    progress = true;
                    continue;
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
                            retire_indicator_and_shadow(ws, i_idx, ind.shadow_row, ind.orig_id);
                            progress = true;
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
                            retire_indicator_and_shadow(ws, i_idx, ind.shadow_row, ind.orig_id);
                            progress = true;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Ok(progress)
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
        let Some(ind_snap) = ws.indicators.get(i_idx).cloned() else {
            continue;
        };
        if !ind_snap.live {
            continue;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ind_snap.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
        );

        let mut fixed_sum = 0_i128;
        let mut kept = Vec::with_capacity(ind_snap.terms.len());
        let mut overflow = false;
        let mut changed = false;

        for &(slot, coeff) in &ind_snap.terms {
            if coeff == 0 {
                changed = true;
                continue;
            }
            if slot == ind_snap.literal {
                // Trigger equals `active_on.value()` whenever payload activates under `If`.
                if matches!(ind_snap.mode, problem::constraint::IndicatorMode::If) {
                    let act_v = i128::from(ind_snap.active_on.value());
                    if let Some(prod) = i128::from(coeff).checked_mul(act_v)
                        && let Some(sum) = fixed_sum.checked_add(prod)
                    {
                        fixed_sum = sum;
                        changed = true;
                        continue;
                    }
                    overflow = true;
                    break;
                }
            }
            if let Some(val) = ws.fixed_value(slot) {
                let Some(prod) = i128::from(coeff).checked_mul(i128::from(val)) else {
                    overflow = true;
                    break;
                };
                let Some(sum) = fixed_sum.checked_add(prod) else {
                    overflow = true;
                    break;
                };
                fixed_sum = sum;
                changed = true;
            } else {
                kept.push((slot, coeff));
            }
        }
        if overflow {
            continue;
        }

        if changed {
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
            if sides_ok && let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
                ind_mut.terms = kept;
                ind_mut.lower = new_lo;
                ind_mut.upper = new_hi;
                if let Some(id) = ind_snap.orig_id {
                    ws.records
                        .push(record::Record::IndicatorReduced { constraint: id });
                }
                ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
                progress = true;
            }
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
            ..
        } = scale
            && let Some(ind_mut) = ws.indicators.get_mut(i_idx)
        {
            ind_mut.terms = terms;
            ind_mut.lower = lower;
            ind_mut.upper = upper;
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
                let Some(&bounds) = ws.boxes.get(slot as usize) else {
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
                    if let Some(next_span) = math::Span::over(&updated_terms, &ws.boxes, &ws.opens)
                    {
                        span = next_span;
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
            if coeff_changed && let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
                ind_mut.terms = updated_terms;
                ind_mut.lower = cur_lo;
                ind_mut.upper = cur_hi;
                progress = true;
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
        let Some(ind) = ws.indicators.get(i_idx) else {
            continue;
        };
        if !ind.live || !matches!(ind.mode, problem::constraint::IndicatorMode::Iff) {
            continue;
        }
        if ind.terms.len() != 1 {
            continue;
        }
        let (target_col, a) = ind.terms.first().copied().unwrap_or((0, 0));
        if target_col == ind.literal
            || !ws.is_binary(ind.literal)
            || !ws.is_binary(target_col)
            || a == 0
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (ind.lower, ind.upper) else {
            continue;
        };
        if lo != hi {
            continue;
        }
        // `lit == active_on <=> a * target_col == lo` where target_col in {0, 1}:
        let zero_sat = 0_i128 == lo;
        let one_sat = i128::from(a) == lo;
        if zero_sat == one_sat {
            continue;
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
        retire_indicator_and_shadow(ws, i_idx, shadow_row, orig_id);
        clock.record(clock::CounterFamily::Propagation, 4);
        progress = true;
    }

    Ok(progress)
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
        if matches!(ind.mode, problem::constraint::IndicatorMode::If) {
            let drop_lo = ind
                .lower
                .is_some_and(|lo| span.open_least == 0 && span.least >= lo);
            let drop_hi = ind
                .upper
                .is_some_and(|hi| span.open_most == 0 && span.most <= hi);
            if (drop_lo || drop_hi)
                && let Some(ind_mut) = ws.indicators.get_mut(i_idx)
            {
                if drop_lo {
                    ind_mut.lower = None;
                }
                if drop_hi {
                    ind_mut.upper = None;
                }
                ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
                progress = true;
            }
        }

        // Dual-lock sense simplification for `Iff` -> `If` when objective pushes `literal` toward
        // `active_on` and zero locks oppose moving in that direction!
        if !matches!(acceptance, space::Acceptance::Refusing)
            && let Some(ind_now) = ws.indicators.get(i_idx)
            && matches!(ind_now.mode, problem::constraint::IndicatorMode::Iff)
            && ws.col_guards.get(ind_now.literal as usize).copied() == Some(working::Guard::Open)
        {
            let orig_id = ind_now.orig_id;
            let lit_slot = ind_now.literal;
            let locks = ws.lock_counts(lit_slot);
            let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(lit_slot);
            let push_off_safe = match ind_now.active_on {
                problem::constraint::ActiveOn::One => locks.down <= 1 && all_nonneg,
                problem::constraint::ActiveOn::Zero => locks.up <= 1 && all_nonpos,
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

fn synchronize_big_m_shadows(
    ws: &mut working::Working,
    big_m_limit: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut progress = false;
    let max_m = i128::from(big_m_limit);

    for i_idx in 0..ws.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return progress;
        }
        let Some(ind) = ws.indicators.get(i_idx).cloned() else {
            continue;
        };
        if !ind.live || !ind.mode.includes_if() || !ws.is_binary(ind.literal) {
            continue;
        }
        // Single-sided Big-M shadow valid for LP relaxation when payload span is finite & bounded.
        let Some(span) = math::Span::over(&ind.terms, &ws.boxes, &ws.opens) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Setup,
            u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
        );

        if let Some(spec) = build_big_m_shadow(&ind, span, max_m) {
            if let Some(existing_r) = ind.shadow_row {
                let needs_update = ws.rows.get(existing_r).is_some_and(|r| {
                    r.terms != spec.terms || r.lower != spec.lower || r.upper != spec.upper
                });
                if needs_update {
                    if let Some(r) = ws.rows.get_mut(existing_r) {
                        r.lower = spec.lower;
                        r.upper = spec.upper;
                        r.live = true;
                    }
                    ws.replace_row_terms(existing_r, spec.terms);
                    ws.counts.shadows_materialized =
                        ws.counts.shadows_materialized.saturating_add(1);
                    progress = true;
                }
            } else {
                let row = working::WorkingRow {
                    terms: spec.terms,
                    lower: spec.lower,
                    upper: spec.upper,
                    live: true,
                    guard: working::Guard::Open,
                    origin: ind.origin,
                    orig_id: None,
                    shadow_of_indicator: Some(i_idx),
                };
                let r_idx = ws.push_linear_row(row);
                if let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
                    ind_mut.shadow_row = Some(r_idx);
                }
                ws.counts.shadows_materialized = ws.counts.shadows_materialized.saturating_add(1);
                if let Some(id) = ind.orig_id {
                    ws.records.push(record::Record::ShadowMaterialized {
                        indicator: id,
                        big_m: spec.big_m,
                    });
                }
                progress = true;
            }
        }
    }

    progress
}

struct BigMShadowSpec {
    terms: Vec<(u32, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
    big_m: i64,
}

fn build_big_m_shadow(
    ind: &working::WorkingIndicator,
    span: math::Span,
    max_m: i128,
) -> Option<BigMShadowSpec> {
    match (ind.lower, ind.upper) {
        (None, Some(u)) if span.open_most == 0 && span.most > u => {
            let needed = span.most.checked_sub(u)?;
            if needed <= 0 || needed > max_m {
                return None;
            }
            let m64 = i64::try_from(needed).ok()?;
            if !domain::Coefficient::admits(i128::from(m64)) {
                return None;
            }
            let (lit_delta, new_u) = match ind.active_on {
                problem::constraint::ActiveOn::One => (needed, u.checked_add(needed)?),
                problem::constraint::ActiveOn::Zero => (-needed, u),
            };
            if !math::side_fits(new_u) {
                return None;
            }
            let terms = combine_shadow_terms(&ind.terms, ind.literal, lit_delta)?;
            Some(BigMShadowSpec {
                terms,
                lower: None,
                upper: Some(new_u),
                big_m: m64,
            })
        }
        (Some(l), None) if span.open_least == 0 && span.least < l => {
            let needed = l.checked_sub(span.least)?;
            if needed <= 0 || needed > max_m {
                return None;
            }
            let m64 = i64::try_from(needed).ok()?;
            if !domain::Coefficient::admits(i128::from(m64)) {
                return None;
            }
            let (lit_delta, new_l) = match ind.active_on {
                problem::constraint::ActiveOn::One => (-needed, l.checked_sub(needed)?),
                problem::constraint::ActiveOn::Zero => (needed, l),
            };
            if !math::side_fits(new_l) {
                return None;
            }
            let terms = combine_shadow_terms(&ind.terms, ind.literal, lit_delta)?;
            Some(BigMShadowSpec {
                terms,
                lower: Some(new_l),
                upper: None,
                big_m: m64,
            })
        }
        _ => None,
    }
}

fn combine_shadow_terms(
    base_terms: &[(u32, i64)],
    literal: u32,
    lit_delta: i128,
) -> Option<Vec<(u32, i64)>> {
    let mut map: BTreeMap<u32, i128> = BTreeMap::new();
    for &(col, a) in base_terms {
        map.insert(col, i128::from(a));
    }
    let e = map.entry(literal).or_insert(0);
    *e = (*e).checked_add(lit_delta)?;

    let mut out = Vec::with_capacity(map.len());
    for (col, v) in map {
        if v == 0 {
            continue;
        }
        if !domain::Coefficient::admits(v) {
            return None;
        }
        out.push((col, i64::try_from(v).ok()?));
    }

    Some(out)
}

fn pair_complementary_branches(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    let mut by_lit: BTreeMap<u32, (Vec<usize>, Vec<usize>)> = BTreeMap::new();

    for (i_idx, ind) in ws.indicators.iter().enumerate() {
        if !ind.live || !ind.mode.includes_if() || !ws.is_binary(ind.literal) {
            continue;
        }
        let entry = by_lit.entry(ind.literal).or_default();
        match ind.active_on {
            problem::constraint::ActiveOn::One => entry.0.push(i_idx),
            problem::constraint::ActiveOn::Zero => entry.1.push(i_idx),
        }
    }

    for (lit, (ones, zeros)) in by_lit {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if ones.is_empty() || zeros.is_empty() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(ones.len().saturating_add(zeros.len())).unwrap_or(u64::MAX),
        );

        let one_bounds = collect_singleton_implications(ws, &ones);
        let zero_bounds = collect_singleton_implications(ws, &zeros);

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
                            return Err(ws.contradiction.clone().unwrap_or(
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
                            return Err(ws.contradiction.clone().unwrap_or(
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
                // Check branch contradiction when `x` in `col` is impossible on one branch (`lo1 > hi1`):
                if let (Some(a), Some(b)) = (lo1, hi1)
                    && a > b
                {
                    match ws.fix_column(lit, 0, record::Fixing::IndicatorOrCardinality, None) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(lit),
                                    row: None,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => progress = true,
                        working::BoundUpdate::Unchanged => {}
                    }
                }
                if let (Some(a), Some(b)) = (lo0, hi0)
                    && a > b
                {
                    match ws.fix_column(lit, 1, record::Fixing::IndicatorOrCardinality, None) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(lit),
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

fn collect_singleton_implications(
    ws: &working::Working,
    ind_indices: &[usize],
) -> BTreeMap<u32, (Option<i64>, Option<i64>)> {
    let mut map: BTreeMap<u32, (Option<i64>, Option<i64>)> = BTreeMap::new();
    for &i_idx in ind_indices {
        let Some(ind) = ws.indicators.get(i_idx) else {
            continue;
        };
        if ind.terms.len() != 1 {
            continue;
        }
        let Some(&(col, coeff)) = ind.terms.first() else {
            continue;
        };
        if coeff == 0 {
            continue;
        }
        let is_int = ws
            .kinds
            .get(col as usize)
            .copied()
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer));
        let coeff_w = i128::from(coeff);
        let (raw_lo, raw_hi) = if coeff > 0 {
            (ind.lower, ind.upper)
        } else {
            (ind.upper, ind.lower)
        };
        let imp_lo = raw_lo.and_then(|num| {
            if is_int {
                math::RowMath::ceil_div(num, coeff_w).and_then(|v| i64::try_from(v).ok())
            } else if num % coeff_w == 0 {
                i64::try_from(num / coeff_w).ok()
            } else {
                None
            }
        });
        let imp_hi = raw_hi.and_then(|num| {
            if is_int {
                math::RowMath::floor_div(num, coeff_w).and_then(|v| i64::try_from(v).ok())
            } else if num % coeff_w == 0 {
                i64::try_from(num / coeff_w).ok()
            } else {
                None
            }
        });
        let entry = map.entry(col).or_insert((None, None));
        if let Some(v) = imp_lo {
            entry.0 = Some(entry.0.map_or(v, |cur| cur.max(v)));
        }
        if let Some(v) = imp_hi {
            entry.1 = Some(entry.1.map_or(v, |cur| cur.min(v)));
        }
    }

    map
}

fn retire_indicator_and_shadow(
    ws: &mut working::Working,
    i_idx: usize,
    shadow_row: Option<usize>,
    orig_id: Option<problem::constraint::Id>,
) {
    if let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
        ind_mut.live = false;
        ind_mut.shadow_row = None;
    }
    if let Some(sr) = shadow_row
        && let Some(row_mut) = ws.rows.get_mut(sr)
    {
        row_mut.live = false;
    }
    ws.counts.indicators_reduced = ws.counts.indicators_reduced.saturating_add(1);
    if let Some(id) = orig_id {
        ws.records
            .push(record::Record::IndicatorReduced { constraint: id });
    }
}

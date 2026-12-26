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

pub(super) mod retire;
mod simplify;

use milp_core::{clock, problem, space, util};
use milp_model::policy;

use super::{indicator_shadow, math, record, working};

/// Runs native indicator presolve according to `mode` and `big_m_numeric_limit`.
pub fn run(
    ws: &mut working::Working,
    problem: &problem::Problem,
    mode: policy::IndicatorPresolveMode,
    big_m_limit: Option<u64>,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(mode, policy::IndicatorPresolveMode::Off) {
        return Ok(false);
    }

    let mut progress = false;

    if !ws.form.indicators.is_empty() {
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
        progress |= simplify::normalize_indicator_payloads(ws, cancel, clock)?;
        progress |= compress_iff_equivalences(ws, acceptance, cancel, clock)?;
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }

        // Phase 2 & 3: Recompute global locks across all forms and simplify contrapositives/senses.
        ws.recompute_locks(problem, clock);
        progress |= simplify::simplify_spans_and_dual_locks(ws, acceptance, cancel, clock)?;
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }

        // Phase 5: Conditional Big-M LP shadow row materialization & synchronization.
        if let Some(limit) = big_m_limit {
            progress |= indicator_shadow::synchronize_big_m_shadows(ws, limit, cancel, clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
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
    progress |= indicator_shadow::pairing::pair_complementary_branches(ws, cancel, clock)?;

    Ok(progress)
}

fn resolve_fixed_triggers(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for i_idx in 0..ws.form.indicators.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(ind) = ws.form.indicators.get(i_idx) else {
            continue;
        };
        if !ind.live || ind.guard == working::Guard::Protected {
            continue;
        }
        let Some(lit_val) = ws.fixed_value(ind.literal) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(ind.terms.len().saturating_add(1)),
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
    let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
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
        retire::retire_indicator_and_shadow_with_log(ws, i_idx, log);
        return Ok(true);
    }

    // Trigger fixed OFF:
    if !ind.mode.includes_only_if() {
        // `If` is vacuously satisfied when trigger is off.
        retire::retire_indicator_and_shadow_with_log(ws, i_idx, log);
        return Ok(true);
    }

    // `OnlyIf`/`Iff` requires NOT(payload)! Check whether payload is always satisfied
    // (immediate contradiction) or a pure-integer one-sided linear constraint we can negate!
    let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
        return Ok(false);
    };
    if span.always_satisfied(ind.lower, ind.upper) {
        let c =
            record::Contradiction::Row {
                row: ind.orig_id.map(record::RowRef::Original).unwrap_or(
                    record::RowRef::Synthetic(record::SyntheticRow::new(u32::MAX)),
                ),
                least: span.least,
                most: span.most,
            };
        ws.record_contradiction(c.clone());
        return Err(c);
    }
    if span.is_infeasible(ind.lower, ind.upper) {
        retire::retire_indicator_and_shadow_with_log(ws, i_idx, log);
        return Ok(true);
    }
    let all_int = ind.terms.iter().all(|&(s, _)| {
        ws.cols
            .kinds
            .get(s as usize)
            .copied()
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
    });
    if all_int
        && let Some((lower, upper)) = match (ind.lower, ind.upper) {
            (None, Some(u)) if math::side_fits(u.saturating_add(1)) => {
                Some((Some(u.saturating_add(1)), None))
            }
            (Some(l), None) if math::side_fits(l.saturating_sub(1)) => {
                Some((None, Some(l.saturating_sub(1))))
            }
            _ => None,
        }
    {
        ws.push_linear_row(working::WorkingRow {
            terms: ind.terms,
            lower,
            upper,
            live: true,
            guard: working::Guard::Open,
            origin: ind.origin,
            orig_id: ind.orig_id,
            shadow_of_indicator: None,
        });
        retire::retire_indicator_and_shadow_with_log(ws, i_idx, log);
        return Ok(true);
    }

    Ok(false)
}

pub(super) fn fold_indicator_payload_in_place(
    ws: &mut working::Working,
    i_idx: usize,
) -> working::BoundUpdate {
    let Some(ind_snap) = ws.form.indicators.get(i_idx).cloned() else {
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

    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        ind_mut.lower = new_lo;
        ind_mut.upper = new_hi;
        ws.replace_indicator_terms(i_idx, kept);
        return working::BoundUpdate::Updated;
    }

    working::BoundUpdate::Unchanged
}

fn compress_iff_equivalences(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = false;

    for i_idx in 0..ws.form.indicators.len() {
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
    let Some(ind) = ws.form.indicators.get(i_idx) else {
        return false;
    };
    if !ind.live
        || ind.guard == working::Guard::Protected
        || !matches!(ind.mode, problem::constraint::IndicatorMode::Iff)
    {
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
    ws.push_linear_row(eq_row);
    retire::retire_indicator_and_shadow_with_log(ws, i_idx, log);

    true
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::policy;

    use crate::{indicator, working};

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
        assert!(ws.form.indicators.is_empty());

        let progressed = indicator::run(
            &mut ws,
            &prob,
            policy::IndicatorPresolveMode::SixPhase,
            Some(10_000),
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(progressed);
        assert_eq!(ws.cols.boxes.get(x.slot()).map(|bx| bx.upper()), Some(9));
    }

    #[test]
    fn protected_indicator_and_cardinality_guards_block_mutation_and_retirement() {
        struct ProtectCons(Vec<problem::constraint::Id>);
        impl space::hold::HoldLowering for ProtectCons {
            fn support(
                &self,
                _level: problem::objective::LevelId,
            ) -> (Vec<problem::column::Id>, Vec<problem::constraint::Id>) {
                (Vec::new(), self.0.clone())
            }
            fn hold(
                &self,
                _level: problem::objective::LevelId,
                _value: i128,
            ) -> Result<space::hold::Effect, milp_core::invariant::Error> {
                Err(milp_core::invariant::Error::new(&"test"))
            }
            fn cap(
                &self,
                _level: problem::objective::LevelId,
                _value: i128,
            ) -> Result<space::hold::Effect, milp_core::invariant::Error> {
                Err(milp_core::invariant::Error::new(&"test"))
            }
        }

        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let lit = b.add_binary().expect("lit");
        let x = b.add_binary().expect("x");
        let ind_id = b
            .add_indicator(
                lit,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(x, 1)],
                problem::scalar::LinearRange::le(0),
                tag(0),
            )
            .expect("ind");
        let card_id = b
            .add_cardinality(
                vec![lit, x],
                problem::constraint::CardinalitySense::AtMost,
                2,
                tag(1),
            )
            .expect("card");
        b.objective(vec![(lit, 1), (x, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let hold = ProtectCons(vec![ind_id, card_id]);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, Some(&hold), &mut clk).expect("ws");
        assert_eq!(
            ws.form.indicators.first().map(|i| i.guard),
            Some(working::Guard::Protected)
        );
        assert_eq!(
            ws.form.cardinalities.first().map(|c| c.guard),
            Some(working::Guard::Protected)
        );

        let _ = ws.fix_column(
            u32::try_from(lit.slot()).expect("lit"),
            0,
            crate::record::Fixing::FixedInitially,
            None,
        );
        assert!(
            !indicator::run(
                &mut ws,
                &prob,
                policy::IndicatorPresolveMode::SixPhase,
                Some(10_000),
                space::Acceptance::Every,
                None,
                &mut clk,
            )
            .expect("indicator run")
        );
        assert!(ws.form.indicators.first().is_some_and(|i| i.live));

        assert!(
            !crate::clean::reduce_cardinalities(&mut ws, None, &mut clk)
                .expect("reduce_cardinalities")
        );
        assert!(ws.form.cardinalities.first().is_some_and(|c| c.live));
        assert_eq!(
            ws.form.cardinalities.first().map(|c| c.columns.len()),
            Some(2)
        );
    }
}

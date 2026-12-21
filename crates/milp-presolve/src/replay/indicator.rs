//! Indicator reduction record replay helper.

use milp_core::{clock, problem};

use super::super::{indicator, indicator_shadow, math, working};

pub(super) fn replay_indicator_reduced_step(
    ws: &mut working::Working,
    orig_problem: &problem::Problem,
    constraint: problem::constraint::Id,
    prev_ind_witness: Option<(u32, problem::constraint::Id)>,
    idx: usize,
    clock: &mut clock::DetClock,
) -> Result<(), super::ReplayError> {
    let Some(i_idx) = ws
        .form
        .indicators
        .iter()
        .position(|ind| ind.live && ind.orig_id == Some(constraint))
    else {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    };
    let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    };

    if prev_ind_witness == Some((ind.literal, constraint))
        && let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens)
    {
        let lit_val = ws.fixed_value(ind.literal);
        let always_ok = span.always_satisfied(ind.lower, ind.upper)
            && ind.mode.includes_only_if()
            && lit_val == Some(ind.active_on.value());
        let infeas_ok = span.is_infeasible(ind.lower, ind.upper)
            && ind.mode.includes_if()
            && lit_val == Some(ind.active_on.other().value());
        if always_ok || infeas_ok {
            indicator::retire::retire_indicator_and_shadow_with_log(
                ws,
                i_idx,
                working::RecordLog::Suppress,
            );
            return Ok(());
        }
    }

    if let Some(lit_val) = ws.fixed_value(ind.literal) {
        match indicator::apply_fixed_trigger_indicator(
            ws,
            i_idx,
            lit_val,
            working::RecordLog::Suppress,
        ) {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(_) => return Err(super::ReplayError::InvalidRecord { index: idx }),
        }
    }

    if let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) {
        let always = span.always_satisfied(ind.lower, ind.upper);
        let infeasible = span.is_infeasible(ind.lower, ind.upper);
        if (always && !ind.mode.includes_only_if()) || (infeasible && !ind.mode.includes_if()) {
            indicator::retire::retire_indicator_and_shadow_with_log(
                ws,
                i_idx,
                working::RecordLog::Suppress,
            );
            return Ok(());
        }
        // Without a preceding witness fixing the trigger literal (handled above),
        // retiring a tautological `OnlyIf`/`Iff` would drop its implied fixing, and
        // `try_linearize_single_var_if` only accepts `If`.
        if always && ind.mode.includes_only_if() {
            return Err(super::ReplayError::InvalidRecord { index: idx });
        }
        // Likewise, an infeasible `If`/`Iff` can only retire via single-var `If`
        // linearization, which preserves the implied fixing of the trigger literal.
        if infeasible && ind.mode.includes_if() {
            return if indicator_shadow::try_linearize_single_var_if(
                ws,
                i_idx,
                i128::from(u64::MAX),
                working::RecordLog::Suppress,
            ) {
                Ok(())
            } else {
                Err(super::ReplayError::InvalidRecord { index: idx })
            };
        }
    }

    if indicator::fold_indicator_payload_in_place(ws, i_idx) == working::BoundUpdate::Updated {
        return Ok(());
    }

    if indicator::try_compress_iff_equivalence(ws, i_idx, working::RecordLog::Suppress) {
        return Ok(());
    }

    if indicator::retire::try_drop_non_binding_indicator_side(
        ws,
        i_idx,
        working::RecordLog::Suppress,
    ) {
        return Ok(());
    }

    if matches!(ind.mode, problem::constraint::IndicatorMode::Iff)
        && indicator::retire::can_weaken_iff_to_if_preconditions(ws, &ind)
    {
        ws.recompute_locks(orig_problem, clock);
        let locks = ws.lock_counts(ind.literal);
        let push_off_safe = match ind.active_on {
            problem::constraint::ActiveOn::One => locks.up <= 1,
            problem::constraint::ActiveOn::Zero => locks.down <= 1,
        };
        if push_off_safe && let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
            ind_mut.mode = problem::constraint::IndicatorMode::If;
            return Ok(());
        }
    }

    if indicator_shadow::try_linearize_single_var_if(
        ws,
        i_idx,
        i128::from(u64::MAX),
        working::RecordLog::Suppress,
    ) {
        return Ok(());
    }

    Err(super::ReplayError::InvalidRecord { index: idx })
}

/// Replays a `ShadowMaterialized` record by reconstructing the exact Big-M shadow row
/// from the live indicator and current workspace bounds.
pub(super) fn replay_shadow_materialized(
    ws: &mut working::Working,
    indicator_id: problem::constraint::Id,
    big_m: i64,
) -> bool {
    let Some(i_idx) = ws
        .form
        .indicators
        .iter()
        .position(|ind| ind.live && ind.orig_id == Some(indicator_id))
    else {
        return false;
    };
    let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
        return false;
    };
    if !ind.mode.includes_if()
        || !ws.is_binary(ind.literal)
        || indicator_shadow::can_linearize_single_var_if(&ind)
        || ind.shadow_row.is_some()
    {
        return false;
    }
    let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    let Some(spec) = indicator_shadow::build_big_m_shadow(&ind, span, i128::from(big_m)) else {
        return false;
    };
    if spec.big_m != big_m {
        return false;
    }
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
    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        ind_mut.shadow_row = Some(r_idx);
    }

    true
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::{record, replay, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    fn origin(tag: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
    }

    #[test]
    fn prev_ind_witness_does_not_drop_non_tautological_iff_payload() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let x = b.add_integer(0, 10).expect("x");
        let ind = b
            .add_indicator(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::Iff,
                vec![(x, 1)],
                problem::scalar::LinearRange::le(5),
                origin(1),
            )
            .expect("ind");
        b.objective(vec![(z, -1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let z_slot = u32::try_from(z.slot()).expect("z slot");
        assert_eq!(
            ws.fix_column(z_slot, 1, record::Fixing::IndicatorOrCardinality, Some(ind)),
            working::BoundUpdate::Updated
        );
        super::replay_indicator_reduced_step(&mut ws, &prob, ind, Some((z_slot, ind)), 1, &mut clk)
            .expect("fixed trigger promotes payload");

        // `x <= 5` must still be enforced as a live linear row, never silently dropped.
        assert!(ws.form.rows.iter().any(|r| {
            r.live
                && r.terms == vec![(u32::try_from(x.slot()).expect("x"), 1)]
                && r.upper == Some(5)
        }));
    }

    #[test]
    fn iff_to_if_weakening_rejects_when_trigger_has_extra_locks() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let x = b.add_integer(0, 10).expect("x");
        let ind = b
            .add_indicator(
                z,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::Iff,
                vec![(x, 1)],
                problem::scalar::LinearRange::le(5),
                origin(1),
            )
            .expect("ind");
        // Extra upper lock on z (locks.up[z] == 2) forbids weakening Iff -> If.
        b.add_linear_domain(vec![(z, 1)], domain::Range::AtMost(0), origin(2))
            .expect("r1");
        b.objective(vec![(z, -1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        assert!(matches!(
            replay::verify_replay(
                &prob,
                &[record::Record::IndicatorReduced { constraint: ind }],
                None,
                &mut clk,
            ),
            Err(replay::ReplayError::InvalidRecord { index: 0 })
        ));
    }
}

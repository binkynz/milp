//! Indicator weakening, non-binding side removal, and retirement helpers.

use milp_core::problem;

use super::super::{math, record, working};

pub(crate) fn can_weaken_iff_to_if_preconditions(
    ws: &working::Working,
    ind: &working::WorkingIndicator,
) -> bool {
    let lit_slot = ind.literal;
    if !matches!(ind.mode, problem::constraint::IndicatorMode::Iff)
        || !ws.is_binary(lit_slot)
        || ws.fixed_value(lit_slot).is_some()
        || ws.cols.col_guards.get(lit_slot as usize).copied() != Some(working::Guard::Open)
        || ws
            .cols
            .level_cols
            .get(lit_slot as usize)
            .copied()
            .unwrap_or(false)
        || ws.form.objectives.len() > 1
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

pub(crate) fn try_drop_non_binding_indicator_side(
    ws: &mut working::Working,
    i_idx: usize,
    log: working::RecordLog,
) -> bool {
    let Some(ind) = ws.form.indicators.get(i_idx) else {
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
    let Some(span) = math::Span::over(&ind.terms, &ws.cols.boxes, &ws.cols.opens) else {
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
    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        if drop_lo {
            ind_mut.lower = None;
        }
        if drop_hi {
            ind_mut.upper = None;
        }
        ws.log.counts.special.indicators_reduced =
            ws.log.counts.special.indicators_reduced.saturating_add(1);
        if matches!(log, working::RecordLog::Emit)
            && let Some(id) = orig_id
        {
            ws.log
                .records
                .push(record::Record::IndicatorReduced { constraint: id });
        }
        return true;
    }
    false
}

pub(crate) fn retire_indicator_and_shadow(
    ws: &mut working::Working,
    i_idx: usize,
    shadow_row: Option<usize>,
    orig_id: Option<problem::constraint::Id>,
) {
    retire_indicator_and_shadow_with_log(ws, i_idx, shadow_row, orig_id, working::RecordLog::Emit);
}

pub(crate) fn retire_indicator_and_shadow_with_log(
    ws: &mut working::Working,
    i_idx: usize,
    shadow_row: Option<usize>,
    orig_id: Option<problem::constraint::Id>,
    log: working::RecordLog,
) {
    ws.retire_indicator(i_idx);
    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        ind_mut.shadow_row = None;
    }
    if let Some(sr) = shadow_row {
        ws.retire_row(sr);
    }
    ws.log.counts.special.indicators_reduced =
        ws.log.counts.special.indicators_reduced.saturating_add(1);
    if matches!(log, working::RecordLog::Emit)
        && let Some(id) = orig_id
    {
        ws.log
            .records
            .push(record::Record::IndicatorReduced { constraint: id });
    }
}

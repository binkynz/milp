//! Indicator constraint projection for auxiliary sub-MIP construction.

use milp_core::{clock, domain, problem};
use milp_model::kernel::model;

use crate::verify;

pub(super) struct EmitCtx<'a> {
    pub(super) builder: &'a mut problem::builder::Builder,
    pub(super) fixed_dense: &'a [Option<i64>],
    pub(super) lower_dense: &'a mut [domain::Endpoint],
    pub(super) upper_dense: &'a mut [domain::Endpoint],
    pub(super) old_to_new: &'a [Option<problem::column::Id>],
    pub(super) new_to_old: &'a [usize],
    pub(super) tag_counter: &'a mut u32,
    pub(super) emitted_terms: &'a mut usize,
}

impl EmitCtx<'_> {
    pub(super) fn next_origin(&mut self) -> problem::constraint::Origin {
        let origin =
            problem::constraint::Origin::Model(problem::constraint::Tag::new(*self.tag_counter));
        *self.tag_counter = self.tag_counter.saturating_add(1);
        origin
    }

    pub(super) fn emit_linear_if_active(
        &mut self,
        mapped: Vec<(problem::column::Id, i64)>,
        range: domain::Range,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        match super::classify_linear_row(
            self.lower_dense,
            self.upper_dense,
            self.new_to_old,
            &mapped,
            range,
        ) {
            super::RowActivityStatus::Infeasible => return false,
            super::RowActivityStatus::Redundant => return true,
            super::RowActivityStatus::Active => {}
        }
        let origin = self.next_origin();
        *self.emitted_terms = self.emitted_terms.saturating_add(mapped.len());
        if self
            .builder
            .add_linear_domain(mapped, range, origin)
            .is_err()
        {
            return false;
        }
        frame.record(clock::CounterFamily::Setup, 1);
        true
    }
}

fn negate_indicator_range(
    km: &model::Model,
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
    shifted: domain::Range,
) -> Option<domain::Range> {
    let all_int = mapped.iter().all(|&(new_col, coeff)| {
        coeff == 0
            || new_to_old
                .get(new_col.slot())
                .and_then(|&old_slot| km.columns().get(old_slot))
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
    });
    if !all_int {
        return None;
    }
    match shifted {
        domain::Range::AtLeast(lo) => Some(domain::Range::AtMost(lo.checked_sub(1)?)),
        domain::Range::AtMost(hi) => Some(domain::Range::AtLeast(hi.checked_add(1)?)),
        domain::Range::Equal(_) | domain::Range::Between(_) => None,
    }
}

pub(super) fn project_indicator(
    km: &model::Model,
    ind_slot: usize,
    ind: &model::IndicatorSpec,
    ctx: &mut EmitCtx<'_>,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    let payload = km.indicator_terms(ind_slot);
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(payload.len().saturating_add(1)).unwrap_or(u64::MAX),
    );
    let Some((mapped, shifted)) = super::shift_linear_terms_and_range(
        payload.iter().map(|t| (t.column.slot(), t.coeff)),
        ind.range,
        ctx.fixed_dense,
        ctx.old_to_new,
    ) else {
        return false;
    };

    if let Some(fixed_lit) = ctx.fixed_dense.get(ind.literal.slot()).copied().flatten() {
        if !matches!(
            ind.mode,
            problem::constraint::IndicatorMode::If
                | problem::constraint::IndicatorMode::OnlyIf
                | problem::constraint::IndicatorMode::Iff
        ) {
            return false;
        }
        let active = ind.active_on.matches_i64(fixed_lit);
        if active && ind.mode.includes_if() {
            if mapped.is_empty() {
                return shifted.contains(0);
            }
            return ctx.emit_linear_if_active(mapped, shifted, frame);
        }
        if !active && ind.mode.includes_only_if() {
            if mapped.is_empty() {
                return !shifted.contains(0);
            }
            let Some(neg_range) = negate_indicator_range(km, ctx.new_to_old, &mapped, shifted)
            else {
                return false;
            };
            return ctx.emit_linear_if_active(mapped, neg_range, frame);
        }
        return true;
    }

    let Some(new_lit) = ctx.old_to_new.get(ind.literal.slot()).copied().flatten() else {
        return true;
    };
    if mapped.is_empty() {
        if !matches!(
            ind.mode,
            problem::constraint::IndicatorMode::If
                | problem::constraint::IndicatorMode::OnlyIf
                | problem::constraint::IndicatorMode::Iff
        ) {
            return false;
        }
        let payload_holds = shifted.contains(0);
        let forced_val = if ind.mode.includes_if() && !payload_holds {
            Some(ind.active_on.other().value())
        } else if ind.mode.includes_only_if() && payload_holds {
            Some(ind.active_on.value())
        } else {
            None
        };
        if let Some(val) = forced_val {
            let lit_slot = ind.literal.slot();
            let eff_lo = ctx
                .lower_dense
                .get(lit_slot)
                .copied()
                .unwrap_or(domain::Endpoint::Free);
            let eff_hi = ctx
                .upper_dense
                .get(lit_slot)
                .copied()
                .unwrap_or(domain::Endpoint::Free);
            if !verify::in_endpoint_box_i64(eff_lo, eff_hi, val) {
                return false;
            }
            if let Some(lo_ref) = ctx.lower_dense.get_mut(lit_slot) {
                *lo_ref = domain::Endpoint::Finite(val);
            }
            if let Some(hi_ref) = ctx.upper_dense.get_mut(lit_slot) {
                *hi_ref = domain::Endpoint::Finite(val);
            }
            let origin = ctx.next_origin();
            *ctx.emitted_terms = ctx.emitted_terms.saturating_add(1);
            if ctx
                .builder
                .add_linear_domain(vec![(new_lit, 1)], domain::Range::Equal(val), origin)
                .is_err()
            {
                return false;
            }
            frame.record(clock::CounterFamily::Setup, 1);
        }
        return true;
    }

    let origin = ctx.next_origin();
    *ctx.emitted_terms = ctx
        .emitted_terms
        .saturating_add(mapped.len().saturating_add(1));
    if ctx
        .builder
        .add_indicator_domain(new_lit, ind.active_on, ind.mode, mapped, shifted, origin)
        .is_err()
    {
        return false;
    }
    frame.record(clock::CounterFamily::Setup, 1);
    true
}

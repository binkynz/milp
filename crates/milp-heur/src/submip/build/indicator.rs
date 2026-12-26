//! Indicator constraint projection for auxiliary sub-MIP construction.

use milp_core::{clock, domain, problem, util};
use milp_model::kernel::model;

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

const fn is_known_mode(mode: problem::constraint::IndicatorMode) -> bool {
    matches!(
        mode,
        problem::constraint::IndicatorMode::If
            | problem::constraint::IndicatorMode::OnlyIf
            | problem::constraint::IndicatorMode::Iff
    )
}

/// Terms and range of an indicator row over the new columns.
struct Payload {
    terms: Vec<(problem::column::Id, i64)>,
    range: domain::Range,
}

impl super::SubModelEmitter {
    pub(super) fn add_indicator(
        &mut self,
        km: &model::Model,
        ind_slot: usize,
        ind: &model::IndicatorSpec,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        if frame.is_expired() {
            return None;
        }
        let raw_terms = km.indicator_terms(ind_slot);
        frame.record(
            clock::CounterFamily::Scan,
            util::sat_u64(raw_terms.len().saturating_add(1)),
        );
        let (terms, range) = super::shift_linear_terms_and_range(
            raw_terms.iter().map(|t| (t.column.slot(), t.coeff)),
            ind.range,
            &self.boxes.fixed,
            &self.old_to_new,
        )?;
        let payload = Payload { terms, range };
        if let Some(literal) = self.boxes.fixed_value(ind.literal.slot()) {
            return self.add_decided_payload(km, ind, literal, payload, frame);
        }
        let Some(literal) = self.new_id(ind.literal.slot()) else {
            return Some(());
        };
        if payload.terms.is_empty() {
            return self.add_decided_literal(ind, literal, range, frame);
        }

        let origin = self.next_origin();
        let size = payload.terms.len().saturating_add(1);
        self.builder
            .add_indicator_domain(
                literal,
                ind.active_on,
                ind.mode,
                payload.terms,
                payload.range,
                origin,
            )
            .ok()?;
        self.note_emitted(size, frame);

        Some(())
    }

    /// Emits the row, or its negation, that an indicator with a fixed literal leaves.
    fn add_decided_payload(
        &mut self,
        km: &model::Model,
        ind: &model::IndicatorSpec,
        literal: i64,
        payload: Payload,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        let Payload { terms, range } = payload;
        if !is_known_mode(ind.mode) {
            return None;
        }
        let is_active = ind.active_on.matches_i64(literal);
        if is_active && ind.mode.includes_if() {
            return self.emit_linear(terms, range, frame);
        }
        if is_active || !ind.mode.includes_only_if() {
            return Some(());
        }
        if terms.is_empty() {
            return (!range.contains(0)).then_some(());
        }
        let negated = negate_indicator_range(km, &self.new_to_old, &terms, range)?;

        self.emit_linear(terms, negated, frame)
    }

    /// Fixes the literal of an indicator whose row has no open column, if the row decides it.
    fn add_decided_literal(
        &mut self,
        ind: &model::IndicatorSpec,
        literal: problem::column::Id,
        range: domain::Range,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        if !is_known_mode(ind.mode) {
            return None;
        }
        let row_holds = range.contains(0);
        let forced = if ind.mode.includes_if() && !row_holds {
            ind.active_on.other().value()
        } else if ind.mode.includes_only_if() && row_holds {
            ind.active_on.value()
        } else {
            return Some(());
        };
        self.boxes.fix(ind.literal.slot(), forced)?;
        let origin = self.next_origin();
        self.builder
            .add_linear_domain(vec![(literal, 1)], domain::Range::Equal(forced), origin)
            .ok()?;
        self.note_emitted(1, frame);

        Some(())
    }
}

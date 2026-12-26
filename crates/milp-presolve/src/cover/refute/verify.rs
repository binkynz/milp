//! Independent verification of disjunctive cardinality-covering contradiction witnesses.

use std::ops::ControlFlow;

use milp_core::{clock, problem};
use milp_model::kernel;

use super::super as cover;
use crate::working;

fn card_directly_violated(ws: &working::Working, card: &working::WorkingCardinality) -> bool {
    let mut fixed_ones = 0_u32;
    let mut max_ones = 0_u32;
    for &s in &card.columns {
        match ws.fixed_value(s) {
            Some(1) => {
                fixed_ones = fixed_ones.saturating_add(1);
                max_ones = max_ones.saturating_add(1);
            }
            Some(0) => {}
            Some(_) => return true,
            None => max_ones = max_ones.saturating_add(1),
        }
    }
    card.is_violated(fixed_ones, max_ones)
}

/// Independently re-verifies a [`crate::record::Contradiction::DisjunctiveCover`] witness
/// against the live working state and implication table.
pub(super) fn verify_disjunctive_cover(
    ws: &working::Working,
    implications: &kernel::structure::ImplicationTable,
    target_row: problem::constraint::Id,
    budget_k: u32,
    clock: &mut clock::DetClock,
) -> bool {
    if budget_k == 0 {
        return false;
    }
    if ws.form.cardinalities.iter().any(|card| {
        card.live && card.orig_id == Some(target_row) && card_directly_violated(ws, card)
    }) {
        return true;
    }
    if budget_k == 1
        && ws.form.rows.iter().any(|rw| {
            rw.live
                && rw.orig_id == Some(target_row)
                && rw.lower == Some(1)
                && rw.upper == Some(1)
                && cover::math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens)
                    .is_some_and(|sp| sp.is_infeasible(rw.lower, rw.upper))
        })
    {
        return true;
    }

    let has_live_target_row = ws.form.rows.iter().any(|r| {
        r.live && r.orig_id == Some(target_row) && (r.lower.is_some() || r.upper.is_some())
    });
    let mut groups = cover::extract::extract_covering_groups(ws, clock);
    if !has_live_target_row {
        groups.retain(|g| g.source == Some(target_row));
    }
    if groups.is_empty() {
        return false;
    }
    groups.sort_by_key(|g| g.source != Some(target_row));
    let mut verifier = Verifier {
        ws,
        implications,
        prober: cover::prober::SwitchProber::new(ws),
        target_row,
        budget_k,
    };
    for group in &groups {
        if let ControlFlow::Break(verified) = verifier.check_group(group, clock) {
            return verified;
        }
    }
    false
}

/// Replays covering groups against one claimed witness.
struct Verifier<'a> {
    ws: &'a working::Working,
    implications: &'a kernel::structure::ImplicationTable,
    prober: cover::prober::SwitchProber,
    target_row: problem::constraint::Id,
    budget_k: u32,
}

impl Verifier<'_> {
    /// Breaks with `true` when `group` proves the witness and with `false` when out of budget.
    fn check_group(
        &mut self,
        group: &cover::CoveringGroup,
        clock: &mut clock::DetClock,
    ) -> ControlFlow<bool> {
        if clock.is_frame_expired() {
            return ControlFlow::Break(false);
        }
        let k = group.literals.len();
        if group.budget_k < self.budget_k
            || k < 2
            || group.budget_k == 0
            || group.budget_k as usize >= k
        {
            return ControlFlow::Continue(());
        }
        let Some(switches) = self.probe_switches(group, clock)? else {
            return ControlFlow::Continue(());
        };
        if group.sense == cover::GroupSense::ExactlyOne
            && switches.budget == 1
            && switches.active.is_empty()
            && group.source == Some(self.target_row)
        {
            return ControlFlow::Break(true);
        }
        if !switches.is_binding() || switches.budget != self.budget_k as usize {
            return ControlFlow::Continue(());
        }
        self.check_rows(group, &switches, clock)
    }

    /// Probes every switch of `group`; `None` when some switch stays unsettled.
    fn probe_switches(
        &mut self,
        group: &cover::CoveringGroup,
        clock: &mut clock::DetClock,
    ) -> ControlFlow<bool, Option<cover::margins::ProbedSwitches>> {
        if group.sense == cover::GroupSense::ExactlyOne {
            self.prober.begin_group(&group.literals);
        }
        let mut switches = cover::margins::ProbedSwitches::new(group);
        let mut complete = true;
        for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
            if clock.is_frame_expired() {
                return ControlFlow::Break(false);
            }
            let target = cover::probe::SwitchProbeTarget {
                col,
                trig,
                sense: group.sense,
                track_non_group: false,
            };
            let (outcome, _) = cover::probe::probe_switch_entry(
                self.ws,
                self.implications,
                &mut self.prober,
                target,
                None,
                clock,
            );
            let refuted = match outcome {
                cover::probe::SwitchOutcome::Interrupted => return ControlFlow::Break(false),
                cover::probe::SwitchOutcome::Incomplete => {
                    complete = false;
                    false
                }
                cover::probe::SwitchOutcome::Skip
                | cover::probe::SwitchOutcome::OnInfeasible { .. } => false,
                cover::probe::SwitchOutcome::NonBinaryActive { .. }
                | cover::probe::SwitchOutcome::OffInfeasible { .. } => !switches.spend(),
                cover::probe::SwitchOutcome::BothInfeasible { .. } => true,
                cover::probe::SwitchOutcome::BothFeasible {
                    map_off, map_on, ..
                } => {
                    switches.push((s_idx, col, trig), map_off, map_on);
                    false
                }
            };
            if refuted {
                return if group.source == Some(self.target_row) {
                    ControlFlow::Break(true)
                } else {
                    ControlFlow::Continue(None)
                };
            }
        }
        ControlFlow::Continue(complete.then_some(switches))
    }

    /// Whether any active switch implies a bound on a column in a live row named `target_row`.
    fn touches_target_row(&self, switches: &cover::margins::ProbedSwitches) -> bool {
        for &(s_idx, _, _) in &switches.active {
            let off = switches.off_maps.get(s_idx).into_iter().flatten();
            let on = switches.on_maps.get(s_idx).into_iter().flatten();
            for &(col, _) in off.chain(on) {
                if let Some(r_inc) = self.ws.inc.row_inc.get(col as usize)
                    && r_inc.iter().any(|&r_idx| {
                        self.ws
                            .form
                            .rows
                            .get(r_idx)
                            .is_some_and(|row| row.live && row.orig_id == Some(self.target_row))
                    })
                {
                    return true;
                }
            }
        }
        false
    }

    /// Looks for a target row side out of reach under the remaining budget.
    fn check_rows(
        &self,
        group: &cover::CoveringGroup,
        switches: &cover::margins::ProbedSwitches,
        clock: &clock::DetClock,
    ) -> ControlFlow<bool> {
        if group.source != Some(self.target_row) && !self.touches_target_row(switches) {
            return ControlFlow::Continue(());
        }
        let (col_effects, candidate_rows, _) = cover::margins_cached::build_col_switch_effects(
            self.ws,
            &switches.active,
            &switches.off_maps,
            &switches.on_maps,
        );
        let positions = cover::margins::switch_positions(group.literals.len(), &switches.active);
        let table = switches.table(group.source);
        let indexed = cover::margins::IndexedSwitchEffects {
            col_effects: &col_effects,
            surviving_pos: &positions,
        };
        let mut scratch = cover::margins::MarginScratch::default();
        for r_idx in candidate_rows {
            if clock.is_frame_expired() {
                return ControlFlow::Break(false);
            }
            let Some(row) = self.ws.form.rows.get(r_idx).filter(|row| row.live) else {
                continue;
            };
            if row.orig_id.or(group.source) != Some(self.target_row) {
                continue;
            }
            for goal in cover::margins::row_goals(row) {
                let margins = cover::margins::compute_cover_margins_into(
                    self.ws,
                    row,
                    &table,
                    Some(indexed),
                    None,
                    goal,
                    &mut scratch,
                );
                if margins.is_some_and(|m| cover::margins::is_violated(m.overall_reachable, goal)) {
                    return ControlFlow::Break(true);
                }
            }
        }
        ControlFlow::Continue(())
    }
}

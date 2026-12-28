//! Generalized conditional cardinality-covering refutation and switch fixing pass.

mod verify;

use std::collections::BTreeSet;

use milp_core::{clock, problem};
use milp_model::{kernel, policy};

use super::margins;
use super::margins_cached;
use super::probe;
use super::prober;
use crate::{disjunctive, pacer, record, working};

/// Independently re-verifies a [`record::Contradiction::DisjunctiveCover`] witness
/// against the live working state and implication table.
pub(crate) fn verify_disjunctive_cover(
    ws: &working::Working,
    implications: &kernel::structure::ImplicationTable,
    target_row: problem::constraint::Id,
    budget_k: u32,
    clock: &mut clock::DetClock,
) -> bool {
    verify::verify_disjunctive_cover(ws, implications, target_row, budget_k, clock)
}

/// Evaluates generalized conditional cardinality covering refutations (`sum y_s <= K`, `K >= 1`)
/// in exact `i128` `O(k log k)` across arbitrary row lengths!
///
/// For each covering group `(S, K)`, propagates both `y_s = 0` (inactive) and `y_s = 1`
/// (active) per switch, computes exact per-switch independent scenario deltas `delta_s`,
/// and checks top-`K` activity margins against EVERY linear row touching affected columns:
/// - If `base + top_K < L` (or `base - top_K > U`), returns exact `Contradiction::DisjunctiveCover`.
/// - If omitting `t` breaks feasibility, forces `y_t = 1`.
/// - If activating `t` (`delta_t` + top-`K-1` others) breaks feasibility, forces `y_t = 0`.
pub(crate) fn run_cardinality_covering_refutations(
    ws: &mut working::Working,
    implications: &kernel::structure::ImplicationTable,
    groups: &[super::CoveringGroup],
    cost: &mut super::ProbeCost,
    probing_roi: policy::Switch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if groups.is_empty() || pacer::interrupted(cancel, clock) {
        return Ok(false);
    }

    const MIN_WARMUP_SWITCHES: u64 = 24;
    const MIN_WARMUP_WORK_UNITS: u64 = 1_024;
    const MIN_REDUCTIONS_PER_K_WU: u64 = 2;

    let start_sub = clock.spent_sub_ticks();
    let fruitless_allowance = super::fruitless_allowance(clock);
    let start_fixings = ws.log.counts.probing_fixings;
    let mut pass = CoverPass {
        prober: prober::SwitchProber::new(ws),
        scratch: margins::MarginScratch::default(),
        fixed_in_pass: BTreeSet::new(),
        ws,
        implications,
        cancel,
        progress: false,
        switches_probed: 0,
    };

    for group in groups {
        if pacer::interrupted(cancel, clock) {
            break;
        }
        let spent_sub = clock.spent_sub_ticks().saturating_sub(start_sub);
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(spent_sub);
        let fixings = pass.ws.log.counts.probing_fixings;
        let reductions = u64::try_from(fixings.saturating_sub(start_fixings)).unwrap_or(0);
        if probing_roi.is_on()
            && pass.switches_probed >= MIN_WARMUP_SWITCHES
            && spent_wu >= MIN_WARMUP_WORK_UNITS
            && reductions.saturating_mul(1_000) < spent_wu.saturating_mul(MIN_REDUCTIONS_PER_K_WU)
        {
            break;
        }
        let group_cap = if probing_roi.is_on() && reductions == 0 {
            fruitless_allowance.saturating_sub(spent_sub)
        } else {
            u64::MAX
        };
        let mut group_frame = clock.push_frame_sub_ticks(group_cap);
        let clock = group_frame.clock_mut();
        if clock.is_frame_expired() {
            break;
        }
        let k = group.literals.len();
        if k < 2 || group.budget_k == 0 || group.budget_k as usize >= k || !cost.fits(k, clock) {
            continue;
        }
        let Some(probe) = pass.probe_group(group, cost, clock)? else {
            break;
        };
        if !probe.complete {
            continue;
        }
        if group.sense == super::GroupSense::ExactlyOne && probe.switches.budget == 1 {
            pass.settle_exactly_one(group, &probe, clock)?;
        }
        if probe.switches.is_binding() && !pass.check_rows(group, &probe.switches, clock)? {
            break;
        }
    }

    Ok(pass.progress)
}

/// Switches probed for one covering group.
struct GroupProbe {
    switches: margins::ProbedSwitches,
    /// Columns outside the group that turning each literal on tightens, by literal index.
    non_group_on: Vec<usize>,
    /// Whether every literal was settled; the refutation needs all of them.
    complete: bool,
}

/// State carried across the covering groups of one refutation pass.
struct CoverPass<'a> {
    ws: &'a mut working::Working,
    implications: &'a kernel::structure::ImplicationTable,
    prober: prober::SwitchProber,
    scratch: margins::MarginScratch,
    /// Columns fixed during this pass; invalidates pre-extracted groups referencing them.
    fixed_in_pass: BTreeSet<u32>,
    cancel: Option<&'a clock::CancelToken>,
    progress: bool,
    switches_probed: u64,
}

impl CoverPass<'_> {
    /// Notes a reduction made by this pass, which outdates the prober's row spans.
    fn note_change(&mut self, changed: bool) {
        if changed {
            self.progress = true;
            self.prober.invalidate_base_spans(self.ws);
        }
    }

    fn fix(
        &mut self,
        col: u32,
        value: i64,
        witness: Option<problem::constraint::Id>,
    ) -> Result<(), record::Contradiction> {
        let changed = self.ws.try_fix_probed(col, value, witness)?;
        if changed {
            self.fixed_in_pass.insert(col);
        }
        self.note_change(changed);
        Ok(())
    }

    /// Probes both branches of every switch and applies the fixings they imply; `None` when
    /// interrupted.
    fn probe_group(
        &mut self,
        group: &super::CoveringGroup,
        cost: &mut super::ProbeCost,
        clock: &mut clock::DetClock,
    ) -> Result<Option<GroupProbe>, record::Contradiction> {
        let k = group.literals.len();
        if group.sense == super::GroupSense::ExactlyOne {
            self.prober.begin_group(&group.literals);
        }
        let mut probe = GroupProbe {
            switches: margins::ProbedSwitches::new(group),
            non_group_on: vec![0; k],
            complete: !group
                .literals
                .iter()
                .any(|&(col, _)| self.fixed_in_pass.contains(&col)),
        };
        for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
            if pacer::interrupted(self.cancel, clock) {
                return Ok(None);
            }
            if self.ws.is_binary(col) {
                // Abandon a group that cannot finish.
                if !cost.fits(k.saturating_sub(s_idx), clock) {
                    probe.complete = false;
                    break;
                }
                self.switches_probed = self.switches_probed.saturating_add(1);
            }
            let target = probe::SwitchProbeTarget {
                col,
                trig,
                sense: group.sense,
                track_non_group: true,
            };
            let (outcome, elapsed) = probe::probe_switch_entry(
                self.ws,
                self.implications,
                &mut self.prober,
                target,
                self.cancel,
                clock,
            );
            if let Some(sub_ticks) = elapsed {
                cost.record(sub_ticks);
            }
            if matches!(outcome, probe::SwitchOutcome::Interrupted) {
                return Ok(None);
            }
            self.settle_switch(group, &mut probe, (s_idx, col, trig), outcome, clock)?;
        }
        Ok(Some(probe))
    }

    /// Applies one completed switch probe to the model and to `probe`.
    fn settle_switch(
        &mut self,
        group: &super::CoveringGroup,
        probe: &mut GroupProbe,
        switch: (usize, u32, i64),
        outcome: probe::SwitchOutcome,
        clock: &mut clock::DetClock,
    ) -> Result<(), record::Contradiction> {
        match outcome {
            probe::SwitchOutcome::Interrupted | probe::SwitchOutcome::Incomplete => {
                probe.complete = false;
            }
            probe::SwitchOutcome::Skip => {}
            probe::SwitchOutcome::NonBinaryActive { col } => {
                self.spend(&mut probe.switches, col, group.source)?;
            }
            probe::SwitchOutcome::BothInfeasible { col, witness } => {
                return Err(self.ws.reject(record::Contradiction::ProbeBothInfeasible {
                    column: problem::column::Id::new(col),
                    low_witness: witness,
                    high_witness: witness,
                }));
            }
            probe::SwitchOutcome::OffInfeasible {
                col,
                trig,
                witness,
                on_changes,
            } => {
                let source = witness.or(group.source);
                self.spend(&mut probe.switches, col, source)?;
                self.fix(col, trig, witness)?;
                self.apply_branch_changes(group, probe, col, &on_changes, source, clock)?;
            }
            probe::SwitchOutcome::OnInfeasible {
                col,
                off_val,
                witness,
                off_changes,
            } => {
                let source = witness.or(group.source);
                self.fix(col, off_val, witness)?;
                self.apply_branch_changes(group, probe, col, &off_changes, source, clock)?;
            }
            probe::SwitchOutcome::BothFeasible {
                map_off,
                map_on,
                non_group_on,
            } => {
                probe.switches.push(switch, map_off, map_on);
                if let Some(count) = probe.non_group_on.get_mut(switch.0) {
                    *count = non_group_on;
                }
            }
        }
        Ok(())
    }

    /// Applies global bounds proved when the opposite branch is infeasible.
    ///
    /// Records every newly fixed column so later pre-extracted groups referencing it skip
    /// refutation until re-extracted, and marks `probe.complete = false` if any literal of the
    /// current `group` becomes fixed (active or inactive).
    fn apply_branch_changes(
        &mut self,
        group: &super::CoveringGroup,
        probe: &mut GroupProbe,
        col: u32,
        changes: &[disjunctive::BranchChange],
        source: Option<problem::constraint::Id>,
        clock: &mut clock::DetClock,
    ) -> Result<(), record::Contradiction> {
        if changes.is_empty() {
            return Ok(());
        }
        let units = pacer::scan_units(changes.len());
        clock.record(clock::CounterFamily::Propagation, units);
        let mut applied = false;
        for ch in changes.iter().filter(|ch| ch.col != col) {
            let interval = (ch.lower, ch.upper);
            if self.ws.try_tighten_probed(ch.col, interval, source)? > 0 {
                applied = true;
                if self.ws.fixed_value(ch.col).is_some() {
                    self.fixed_in_pass.insert(ch.col);
                    if probe.complete
                        && group.literals.iter().any(|&(lit_col, _)| lit_col == ch.col)
                    {
                        probe.complete = false;
                    }
                }
            }
        }
        self.note_change(applied);
        Ok(())
    }

    /// Spends budget on `col` being active, rejecting the model when none is left.
    fn spend(
        &mut self,
        switches: &mut margins::ProbedSwitches,
        col: u32,
        row: Option<problem::constraint::Id>,
    ) -> Result<(), record::Contradiction> {
        if switches.spend() {
            return Ok(());
        }
        Err(self.ws.reject(record::Contradiction::Column {
            column: problem::column::Id::new(col),
            row,
        }))
    }

    /// Uses that exactly one remaining switch is on: none refutes the model, a sole one is fixed,
    /// and bounds common to all are applied.
    fn settle_exactly_one(
        &mut self,
        group: &super::CoveringGroup,
        probe: &GroupProbe,
        clock: &mut clock::DetClock,
    ) -> Result<(), record::Contradiction> {
        let active = probe.switches.active.as_slice();
        if active.is_empty()
            && let Some(row) = group.source
        {
            return Err(self.ws.reject(record::Contradiction::DisjunctiveCover {
                row,
                budget_k: 1,
                reachable_bound: 0,
            }));
        }
        if let [(_, col, trig)] = *active {
            self.fix(col, trig, group.source)?;
        }
        let harvested = harvest_exactly_one_bounds(
            self.ws,
            &self.prober,
            probe,
            group.source,
            &mut self.fixed_in_pass,
            clock,
        )?;
        self.note_change(harvested);
        Ok(())
    }

    /// Checks every live linear row touched by `switches` in exact `i128` `O(k log k)` (zero
    /// row-length cutoff!); `false` when interrupted.
    fn check_rows(
        &mut self,
        group: &super::CoveringGroup,
        switches: &margins::ProbedSwitches,
        clock: &mut clock::DetClock,
    ) -> Result<bool, record::Contradiction> {
        let (col_effects, candidate_rows, _) = margins_cached::build_col_switch_effects(
            self.ws,
            &switches.active,
            &switches.off_maps,
            &switches.on_maps,
        );
        let positions = margins::switch_positions(group.literals.len(), &switches.active);
        let table = switches.table(group.source);
        let indexed = margins::IndexedSwitchEffects {
            col_effects: &col_effects,
            surviving_pos: &positions,
        };
        let mut progress = false;
        let mut finished = true;
        for r_idx in candidate_rows {
            if pacer::interrupted(self.cancel, clock) {
                finished = false;
                break;
            }
            let Some(row) = self.ws.form.rows.get(r_idx).filter(|row| row.live) else {
                continue;
            };
            let scanned = row.terms.len().saturating_add(switches.active.len());
            let units = pacer::scan_units(scanned);
            clock.record(clock::CounterFamily::Propagation, units);
            for goal in margins::row_goals(row) {
                progress |= margins::evaluate_cover_side_indexed(
                    self.ws,
                    r_idx,
                    &table,
                    indexed,
                    goal,
                    &mut self.scratch,
                )?;
            }
        }
        if progress {
            for &(_, col, _) in &switches.active {
                if self.ws.fixed_value(col).is_some() {
                    self.fixed_in_pass.insert(col);
                }
            }
        }
        self.note_change(progress);
        Ok(finished)
    }
}

/// Applies the bounds outside the group that every active switch implies when on.
fn harvest_exactly_one_bounds(
    ws: &mut working::Working,
    prober: &prober::SwitchProber,
    probe: &GroupProbe,
    witness: Option<problem::constraint::Id>,
    fixed_in_pass: &mut BTreeSet<u32>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let active_switches = probe.switches.active.as_slice();
    let on_maps = probe.switches.on_maps.as_slice();

    let Some((min_s_idx, min_non_group)) = active_switches
        .iter()
        .filter_map(|&(s_idx, _, _)| probe.non_group_on.get(s_idx).map(|&cnt| (s_idx, cnt)))
        .min_by_key(|&(_, cnt)| cnt)
    else {
        return Ok(false);
    };
    if min_non_group == 0 {
        return Ok(false);
    }
    let Some(base_map) = on_maps.get(min_s_idx) else {
        return Ok(false);
    };

    let mut progress = false;
    let mut ops = 0_usize;
    for &(col, (base_lo, base_hi)) in base_map {
        if prober.is_group_col(col) {
            continue;
        }
        let idx = col as usize;
        let (Some(&cur_box), Some(&cur_open)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx))
        else {
            continue;
        };
        ops = ops.saturating_add(1);
        let mut common_lo = base_lo;
        let mut common_hi = base_hi;
        let mut present_in_all = true;
        for &(s_idx, _, _) in active_switches {
            if s_idx == min_s_idx {
                continue;
            }
            ops = ops.saturating_add(1);
            let Some((lo, hi)) = on_maps
                .get(s_idx)
                .and_then(|mp| super::sorted_bounds_get(mp, col))
            else {
                present_in_all = false;
                break;
            };
            common_lo = common_lo.min(lo);
            common_hi = common_hi.max(hi);
            if !cur_open.lower_open
                && common_lo <= cur_box.lower()
                && !cur_open.upper_open
                && common_hi >= cur_box.upper()
            {
                present_in_all = false;
                break;
            }
        }
        if !present_in_all {
            continue;
        }
        if ws.try_tighten_probed(col, (common_lo, common_hi), witness)? > 0 {
            progress = true;
            if ws.fixed_value(col).is_some() {
                fixed_in_pass.insert(col);
            }
        }
    }
    if ops > 0 {
        clock.record(clock::CounterFamily::Propagation, pacer::scan_units(ops));
    }

    Ok(progress)
}

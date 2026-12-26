//! Conditional cardinality-cover refutation checks during probing.

use std::collections::{BTreeMap, btree_map};
use std::ops::ControlFlow;

use milp_core::{clock, problem};
use milp_model::kernel;

use super::extract;
use super::margins;
use super::margins_cached;
use super::probe;
use super::prober;
use crate::{disjunctive, pacer, record, working};

/// Probe branch state inspected against conditional cardinality covering groups.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProbeRefutationContext<'a> {
    /// Probed binary column slot.
    pub probe_col: u32,
    /// Fixed binary value tested in the probe branch (`0` or `1`).
    pub probe_val: i64,
    /// Bound tightenings discovered while probing `probe_col = probe_val`.
    pub changes: &'a [disjunctive::BranchChange],
}

/// Evaluates whether a feasible probe branch (`probe_ctx.probe_col = probe_ctx.probe_val`) refutes a
/// conditional covering group (`sum y_s <= K`, `K >= 1`) revealed by tightened bounds in `changes`.
///
/// Returns `Ok(Some(witness))` if refuted (never mutating `ws`), or `Ok(None)` otherwise.
pub(crate) fn check_conditional_covering_refutation(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    probe_ctx: ProbeRefutationContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<Option<problem::constraint::Id>>, record::Contradiction> {
    let mut prober_slot: Option<prober::SwitchProber> = None;
    check_conditional_covering_refutation_with_prober(
        ws,
        engine,
        implications,
        probe_ctx,
        &mut prober_slot,
        cancel,
        clock,
    )
}

pub(crate) fn check_conditional_covering_refutation_with_prober(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    probe_ctx: ProbeRefutationContext<'_>,
    prober: &mut Option<prober::SwitchProber>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<Option<problem::constraint::Id>>, record::Contradiction> {
    let probe_col = probe_ctx.probe_col;
    let probe_val = probe_ctx.probe_val;
    let changes = probe_ctx.changes;
    let mut raw_overrides: Vec<(u32, (i64, i64))> = Vec::with_capacity(changes.len() + 1);
    raw_overrides.push((probe_col, (probe_val, probe_val)));
    let mut candidate_rows = Vec::new();

    for ch in changes {
        raw_overrides.push((ch.col, (ch.lower, ch.upper)));
        if ch.col == probe_col {
            continue;
        }
        let col_idx = ch.col as usize;
        let already_fixed = ws
            .cols
            .boxes
            .get(col_idx)
            .zip(ws.cols.opens.get(col_idx))
            .is_some_and(|(b, o)| o.both_bounded() && b.is_fixed());
        if !already_fixed
            && ch.lower == ch.upper
            && let Some(r_inc) = ws.inc.row_inc.get(col_idx)
        {
            candidate_rows.extend_from_slice(r_inc);
        }
    }
    if candidate_rows.is_empty() {
        return Ok(None);
    }
    candidate_rows.sort_unstable();
    candidate_rows.dedup();
    let overrides = super::sorted_bounds_from_iter(raw_overrides);

    let mut literals_buf: Vec<(u32, i64)> = Vec::new();
    let mut synced = false;

    for r_idx in candidate_rows {
        if pacer::interrupted(cancel, clock) {
            return Ok(None);
        }
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if extract::extract_linear_covering_group_with_buf(ws, row, None, &mut literals_buf)
            .is_some()
        {
            continue;
        }
        let Some(group) = extract::extract_linear_covering_group_with_buf(
            ws,
            row,
            Some(&overrides),
            &mut literals_buf,
        ) else {
            continue;
        };
        let sp = prober.get_or_insert_with(|| prober::SwitchProber::new(ws));
        if !synced {
            sp.sync_for_working(ws);
            synced = true;
        }
        let _ = engine;
        match evaluate_covering_group_conditional(
            ws,
            sp,
            implications,
            &group,
            &overrides,
            cancel,
            clock,
        ) {
            GroupEvalOutcome::Refuted(wit) => return Ok(Some(wit)),
            GroupEvalOutcome::NoRefutation => {}
        }
    }

    Ok(None)
}

pub(super) enum GroupEvalOutcome {
    Refuted(Option<problem::constraint::Id>),
    NoRefutation,
}

pub(super) fn evaluate_covering_group_conditional(
    ws: &working::Working,
    prober: &mut prober::SwitchProber,
    implications: &kernel::structure::ImplicationTable,
    group: &super::CoveringGroup,
    overrides: &[(u32, (i64, i64))],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> GroupEvalOutcome {
    let k = group.literals.len();
    if k < 2 || group.budget_k == 0 || group.budget_k as usize >= k {
        return GroupEvalOutcome::NoRefutation;
    }
    let probed = probe_switches(ws, prober, implications, group, cancel, clock);
    let switches = match probed {
        ControlFlow::Continue(switches) => switches,
        ControlFlow::Break(outcome) => return outcome,
    };
    if switches.active.is_empty() || switches.active.len() <= switches.budget {
        return GroupEvalOutcome::NoRefutation;
    }
    let (mut refuter, mut rows) = Refuter::new(ws, group, switches, overrides, clock);
    loop {
        match refuter.round(&rows, cancel, clock) {
            ControlFlow::Continue(next_rows) => rows = next_rows,
            ControlFlow::Break(outcome) => return outcome,
        }
    }
}

/// Probes both branches of every binary switch, breaking once they settle the group.
fn probe_switches(
    ws: &working::Working,
    prober: &mut prober::SwitchProber,
    implications: &kernel::structure::ImplicationTable,
    group: &super::CoveringGroup,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> ControlFlow<GroupEvalOutcome, margins::ProbedSwitches> {
    let mut switches = margins::ProbedSwitches::new(group);
    for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
        if pacer::interrupted(cancel, clock) {
            return ControlFlow::Break(GroupEvalOutcome::NoRefutation);
        }
        let target = probe::SwitchProbeTarget {
            col,
            trig,
            sense: super::GroupSense::AtMost,
            track_non_group: false,
        };
        let (outcome, _) =
            probe::probe_switch_entry(ws, implications, prober, target, cancel, clock);
        match outcome {
            probe::SwitchOutcome::Interrupted => {
                return ControlFlow::Break(GroupEvalOutcome::NoRefutation);
            }
            probe::SwitchOutcome::BothInfeasible { witness, .. } => {
                return ControlFlow::Break(GroupEvalOutcome::Refuted(witness.or(group.source)));
            }
            probe::SwitchOutcome::OffInfeasible { witness, .. } => {
                if !switches.spend() {
                    return ControlFlow::Break(GroupEvalOutcome::Refuted(witness.or(group.source)));
                }
            }
            probe::SwitchOutcome::BothFeasible {
                map_off, map_on, ..
            } => switches.push((s_idx, col, trig), map_off, map_on),
            probe::SwitchOutcome::Skip
            | probe::SwitchOutcome::Incomplete
            | probe::SwitchOutcome::NonBinaryActive { .. }
            | probe::SwitchOutcome::OnInfeasible { .. } => {}
        }
    }
    ControlFlow::Continue(switches)
}

/// Forcing rounds over the undecided switches of one covering group.
struct Refuter<'a> {
    ws: &'a working::Working,
    source: Option<problem::constraint::Id>,
    /// Undecided switches and the budget left for them.
    switches: margins::ProbedSwitches,
    /// Position in `switches.active` of each literal index.
    positions: Vec<Option<usize>>,
    col_effects: margins_cached::ColSwitchEffects,
    /// Column bounds implied by the probe and by every switch forced so far.
    bounds: BTreeMap<u32, (i64, i64)>,
    /// Sorted copy of `bounds` read while evaluating rows.
    frozen: super::SortedBounds,
    row_cache: BTreeMap<usize, margins_cached::CachedCoverRow>,
    scratch: margins::MarginScratch,
    force_on: Vec<bool>,
    force_off: Vec<bool>,
}

impl<'a> Refuter<'a> {
    /// Indexes the switch effects and returns the rows to evaluate first.
    fn new(
        ws: &'a working::Working,
        group: &super::CoveringGroup,
        switches: margins::ProbedSwitches,
        overrides: &[(u32, (i64, i64))],
        clock: &mut clock::DetClock,
    ) -> (Self, Vec<usize>) {
        let (col_effects, rows, setup_ops) = margins_cached::build_col_switch_effects(
            ws,
            &switches.active,
            &switches.off_maps,
            &switches.on_maps,
        );
        clock.record(clock::CounterFamily::Scan, pacer::scan_units(setup_ops));
        let refuter = Self {
            ws,
            source: group.source,
            positions: margins::switch_positions(group.literals.len(), &switches.active),
            switches,
            col_effects,
            bounds: overrides.iter().copied().collect(),
            frozen: overrides.to_vec(),
            row_cache: BTreeMap::new(),
            scratch: margins::MarginScratch::default(),
            force_on: Vec::new(),
            force_off: Vec::new(),
        };
        (refuter, rows)
    }

    /// Evaluates `rows`, applies the switches they force, and returns the rows this affects.
    fn round(
        &mut self,
        rows: &[usize],
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> ControlFlow<GroupEvalOutcome, Vec<usize>> {
        if pacer::interrupted(cancel, clock) {
            return ControlFlow::Break(GroupEvalOutcome::NoRefutation);
        }
        for forced in [&mut self.force_on, &mut self.force_off] {
            forced.clear();
            forced.resize(self.switches.active.len(), false);
        }
        for &r_idx in rows {
            if pacer::interrupted(cancel, clock) {
                return ControlFlow::Break(GroupEvalOutcome::NoRefutation);
            }
            self.evaluate_row(r_idx, clock)?;
        }
        if !self.force_on.contains(&true) && !self.force_off.contains(&true) {
            return ControlFlow::Break(GroupEvalOutcome::NoRefutation);
        }
        self.apply_forced()
    }

    /// Marks the switches that row `r_idx` forces, breaking when the row is out of reach.
    fn evaluate_row(
        &mut self,
        r_idx: usize,
        clock: &mut clock::DetClock,
    ) -> ControlFlow<GroupEvalOutcome> {
        let Some(row) = self.ws.form.rows.get(r_idx).filter(|row| row.live) else {
            return ControlFlow::Continue(());
        };
        if let btree_map::Entry::Vacant(entry) = self.row_cache.entry(r_idx) {
            let units = pacer::scan_units(row.terms.len());
            clock.record(clock::CounterFamily::Propagation, units);
            if let Some(built) = margins_cached::build_cached_cover_row(
                self.ws,
                row,
                &self.col_effects,
                &self.frozen,
            ) {
                entry.insert(built);
            }
        }
        if let Some(cached) = self.row_cache.get_mut(&r_idx) {
            cached.dirty = false;
        }

        for goal in margins::row_goals(row) {
            if let Some(cached) = self.row_cache.get(&r_idx) {
                if margins_cached::span_always_satisfies(cached.span, goal) {
                    continue;
                }
                if margins_cached::span_is_violated(cached.span, goal) {
                    return self.refuted_by(row);
                }
                if self.switches.active.is_empty() || cached.affected_terms.is_empty() {
                    continue;
                }
            }
            let Some(stats) = self.row_margins(r_idx, row, goal, clock) else {
                continue;
            };
            if margins::is_violated(stats.overall_reachable, goal) || self.mark_forced(stats, goal)
            {
                return self.refuted_by(row);
            }
        }
        ControlFlow::Continue(())
    }

    fn refuted_by(&self, row: &working::WorkingRow) -> ControlFlow<GroupEvalOutcome> {
        ControlFlow::Break(GroupEvalOutcome::Refuted(row.orig_id.or(self.source)))
    }

    /// Computes the margins of one row side, from its cached span when that did not overflow.
    fn row_margins(
        &mut self,
        r_idx: usize,
        row: &working::WorkingRow,
        goal: margins::SideGoal,
        clock: &mut clock::DetClock,
    ) -> Option<margins::MarginStats> {
        let surviving_len = self.switches.active.len();
        if let Some(cached) = self.row_cache.get(&r_idx) {
            let (stats, ops) = margins_cached::compute_cover_margins_cached(
                self.ws,
                cached,
                &margins_cached::CachedMarginCtx {
                    col_effects: &self.col_effects,
                    surviving_pos: &self.positions,
                    surviving_len,
                    budget_k: self.switches.budget,
                    overrides: &self.frozen,
                },
                goal,
                &mut self.scratch,
            );
            clock.record(clock::CounterFamily::Propagation, pacer::scan_units(ops));
            return stats;
        }
        let units = pacer::scan_units(row.terms.len().saturating_add(surviving_len));
        clock.record(clock::CounterFamily::Propagation, units);
        margins::compute_cover_margins_into(
            self.ws,
            row,
            &self.switches.table(self.source),
            None,
            Some(&self.frozen),
            goal,
            &mut self.scratch,
        )
    }

    /// Records the switches forced by one row side; `true` when one is forced both ways.
    fn mark_forced(&mut self, stats: margins::MarginStats, goal: margins::SideGoal) -> bool {
        self.scratch.fill_rank_of_pos(self.switches.active.len());
        for (pos, (on, off)) in self
            .force_on
            .iter_mut()
            .zip(&mut self.force_off)
            .enumerate()
        {
            let (need_on, need_off) =
                stats.check_switch_forcing_bounds(&self.scratch, pos, self.switches.budget, goal);
            *on |= need_on;
            *off |= need_off;
            if *on && *off {
                return true;
            }
        }
        false
    }

    /// Fixes every forced switch with the bounds it implies and returns the rows to revisit.
    fn apply_forced(&mut self) -> ControlFlow<GroupEvalOutcome, Vec<usize>> {
        let prev_budget = self.switches.budget;
        let mut rows = Vec::new();
        let active = std::mem::take(&mut self.switches.active);
        let forced = self.force_on.iter().zip(&self.force_off);
        for ((s_idx, col, trig), (&on, &off)) in active.into_iter().zip(forced) {
            if !on && !off {
                self.switches.active.push((s_idx, col, trig));
                continue;
            }
            if on && (off || !self.switches.spend()) {
                return ControlFlow::Break(GroupEvalOutcome::Refuted(self.source));
            }
            let (value, maps) = if on {
                (trig, &self.switches.on_maps)
            } else {
                (1 - trig, &self.switches.off_maps)
            };
            let implied = maps.get(s_idx).into_iter().flatten().copied();
            for (col, (lo, hi)) in std::iter::once((col, (value, value))).chain(implied) {
                if !margins_cached::merge_override_and_touch(
                    self.ws,
                    &mut self.bounds,
                    &mut self.row_cache,
                    &mut rows,
                    (col, lo, hi),
                ) {
                    return ControlFlow::Break(GroupEvalOutcome::Refuted(self.source));
                }
            }
        }

        self.frozen = self.bounds.iter().map(|(&c, &b)| (c, b)).collect();
        self.positions = margins::switch_positions(self.positions.len(), &self.switches.active);
        let recheck_margins =
            !self.switches.active.is_empty() && self.switches.budget < prev_budget;
        for (&r_idx, cached) in &self.row_cache {
            if cached.dirty || (recheck_margins && !cached.affected_terms.is_empty()) {
                rows.push(r_idx);
            }
        }
        rows.sort_unstable();
        rows.dedup();
        ControlFlow::Continue(rows)
    }
}

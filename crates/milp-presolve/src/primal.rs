//! Multi-round exact MILP presolve orchestrator coordinating fixpoint tightening, clique and
//! implication reasoning, probing, substitutions, and column-stage reductions.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

use milp_core::clock;
use milp_core::invariant;
use milp_core::model::{column, level, problem, row};
use milp_core::space::acceptor;
use milp_core::space::hold;

use crate::clique;
use crate::clique::graph as clique_graph;
use crate::clique::pass as clique_pass;
use crate::emit;
use crate::outcome;
use crate::pass;
use crate::pass::{
    coefficient, dominated, dual_fix, parallel, parallel_row, probe as pass_probe, substitute,
};
use crate::record;
use crate::replay;
use crate::scheduler;
use crate::settings;
use crate::structure;
use crate::trigger;
use crate::view;
use crate::working;
use crate::working::row as working_row;

/// Empty [`hold::HoldLowering`] implementation used when presolving models without active holds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct NoHold;

impl NoHold {
    /// Creates a [`NoHold`] handle.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl hold::HoldLowering for NoHold {
    fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (Vec::new(), Vec::new())
    }
}

/// Exact multi-round MILP presolve driver.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Presolve;

impl Presolve {
    /// Creates a [`Presolve`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Presolves `problem` under `settings`, honoring `lowering` holds and `acceptance` semantics,
    /// using an internal worker clock.
    #[must_use]
    pub fn run(
        problem: &problem::MipProblem,
        settings: settings::Settings,
        lowering: &impl hold::HoldLowering,
        acceptance: acceptor::Acceptance,
    ) -> outcome::Outcome {
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);

        Self::run_scheduled(problem, settings, lowering, acceptance, &mut sched)
    }

    /// Presolves `problem` under `settings`, driven by caller-owned [`scheduler::PresolveScheduler`].
    #[must_use]
    pub fn run_scheduled(
        problem: &problem::MipProblem,
        settings: settings::Settings,
        lowering: &impl hold::HoldLowering,
        acceptance: acceptor::Acceptance,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
    ) -> outcome::Outcome {
        let caps = match settings.mode {
            settings::PresolveMode::Off => {
                let mut counts = outcome::Counts::new();
                counts.entries = scheduler.elapsed_raw();
                return outcome::Outcome::Unchanged(counts);
            }
            settings::PresolveMode::On(caps) => caps,
        };

        let mut working = working::Working::from_problem(problem, lowering);
        let cancel = scheduler.cancel_token();
        let nonzeros = u64::try_from(
            problem
                .rows()
                .iter()
                .map(|(_, r)| r.terms().len())
                .sum::<usize>(),
        )
        .unwrap_or(u64::MAX);
        let entry_cap = caps.entries(nonzeros).max(2_048);
        let mut probe_report = pass_probe::ProbeReport::default();
        let mut rounds_done = 0_u32;
        let max_rounds = caps.rounds.get();

        for round in 0..max_rounds {
            if !scheduler.poll().is_continue() {
                return stopped_outcome(problem, &working, rounds_done, scheduler);
            }
            if round > 0 && working.journal.work >= entry_cap {
                break;
            }
            rounds_done = rounds_done.saturating_add(1);
            let records_before = working.journal.records.len();

            // 1. Clean + Activity propagation fixpoint (capped iterations per round).
            if let Err(c) = Self::run_fixpoint(&mut working, scheduler) {
                return infeasible_outcome(problem, &working, c, rounds_done);
            }
            if !scheduler.poll().is_continue() {
                return stopped_outcome(problem, &working, rounds_done, scheduler);
            }

            // 2. Empty column elimination + GCD scaling + Implied integers.
            match pass::Empty::run(&mut working, acceptance, scheduler, cancel) {
                Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                Ok(true) => {}
            }
            match pass::Gcd::run(&mut working, scheduler, cancel) {
                Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                Ok(true) => {}
            }
            match pass::ImpliedInt::run(&mut working, scheduler, cancel) {
                Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                Ok(true) => {}
            }

            let trigger_state = trigger::Trigger::scan(&view::Primal::new(&working));
            if !trigger_state.has_live_rows {
                // Only empty/clean column pass may still run, check remaining.
            }

            // 3. Coefficient tightening & parallel rows.
            if settings.strengthen == settings::StrengthenMode::On && trigger_state.has_binaries {
                match coefficient::Coefficient::run(&mut working, scheduler, cancel) {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                    Ok(true) => {}
                }
            }
            if trigger_state.has_live_rows {
                match parallel_row::ParallelRow::run(&mut working, scheduler, cancel) {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                    Ok(true) => {}
                }
            }

            // 4. Clique extraction, subsumption, clique tightening, and probing + SCC.
            if settings.strengthen == settings::StrengthenMode::On && trigger_state.has_binaries {
                let col_view = working.column_view();
                let live_slices: Vec<(u32, Vec<(u32, i64)>, Option<i128>, Option<i128>, bool)> =
                    working
                        .matrix
                        .rows
                        .iter()
                        .enumerate()
                        .filter(|&(_, listed)| listed.liveness() == working_row::Liveness::Live)
                        .map(|(r_i, listed)| {
                            let r_slot = u32::try_from(r_i).unwrap_or(0);
                            (
                                r_slot,
                                listed.terms().to_vec(),
                                listed.lower(),
                                listed.upper(),
                                listed.guard() == working_row::Guard::Protected,
                            )
                        })
                        .collect();
                let iter_slices = || {
                    live_slices
                        .iter()
                        .map(|(r, terms, lo, hi, aside)| clique::RowSlice {
                            id: row::Id::new(*r),
                            terms,
                            lower: *lo,
                            upper: *hi,
                            aside: *aside,
                        })
                };
                let Some(clique_table) = clique::CliqueTable::extract(
                    iter_slices(),
                    col_view,
                    32_768,
                    Some(scheduler),
                    cancel,
                ) else {
                    return stopped_outcome(problem, &working, rounds_done, scheduler);
                };
                match clique_pass::CliquePass::remove_subsumed(
                    &mut working,
                    &clique_table,
                    scheduler,
                    cancel,
                ) {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                    Ok(true) => {}
                }
                match clique_pass::CliquePass::tighten_bounds(
                    &mut working,
                    &clique_table,
                    scheduler,
                    cancel,
                ) {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                    Ok(true) => {}
                }
                let mut impls = clique_graph::ImplicationGraph::new(working.columns.boxes.len());
                if !impls.populate_from(
                    iter_slices(),
                    &clique_table,
                    working.column_view(),
                    Some(scheduler),
                    cancel,
                ) {
                    return stopped_outcome(problem, &working, rounds_done, scheduler);
                }
                match pass_probe::Probe::run(
                    &mut working,
                    &mut impls,
                    &mut probe_report,
                    scheduler,
                    cancel,
                ) {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                    Ok(true) => {}
                }
                match clique_pass::CliquePass::harvest_scc(&mut working, &impls, scheduler, cancel)
                {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                    Ok(true) => {}
                }
            }

            // 5. Substitutions + column-stage reductions + final clean pass.
            if trigger_state.has_equalities {
                match substitute::Substitute::run(&mut working, scheduler, cancel) {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                    Ok(true) => {}
                }
            }
            match parallel::Parallel::run(
                &mut working,
                problem,
                settings::ColumnStageMode::On(settings::ColumnReach::DEFAULT),
                acceptance,
                scheduler,
                cancel,
            ) {
                Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                Ok(true) => {}
            }
            match dominated::Dominated::run(
                &mut working,
                settings::ColumnStageMode::On(settings::ColumnReach::DEFAULT),
                acceptance,
                scheduler,
                cancel,
            ) {
                Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                Ok(true) => {}
            }
            let dual_mode = match acceptance {
                acceptor::Acceptance::Every => settings::DualFixMode::On,
                acceptor::Acceptance::Refusing => settings::DualFixMode::Off,
            };
            match dual_fix::DualFix::run(&mut working, dual_mode, acceptance, scheduler, cancel) {
                Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                Ok(false) => return stopped_outcome(problem, &working, rounds_done, scheduler),
                Ok(true) => {}
            }
            if let Err(c) = Self::run_fixpoint(&mut working, scheduler) {
                return infeasible_outcome(problem, &working, c, rounds_done);
            }
            if !scheduler.poll().is_continue() {
                return stopped_outcome(problem, &working, rounds_done, scheduler);
            }

            let new_records = working.journal.records.len().saturating_sub(records_before);
            if new_records == 0 {
                break;
            }
        }

        // Emit reduced problem + Postsolve + Structure.
        let (reduced, postsolve) = emit::Emit::run(&working, problem);
        let Some(populated) = structure::extract(
            &reduced,
            &probe_report.observations,
            &postsolve,
            settings.structure,
            scheduler,
        ) else {
            return stopped_outcome(problem, &working, rounds_done, scheduler);
        };
        let mut counts = tally_counts(problem, &working, rounds_done);
        counts.rows = u64::try_from(problem.rows().len().saturating_sub(reduced.rows().len()))
            .unwrap_or(u64::MAX);
        counts.columns = u64::try_from(
            problem
                .columns()
                .len()
                .saturating_sub(reduced.columns().len()),
        )
        .unwrap_or(u64::MAX);
        let orig_nnz: usize = problem.rows().iter().map(|(_, r)| r.terms().len()).sum();
        let red_nnz: usize = reduced.rows().iter().map(|(_, r)| r.terms().len()).sum();
        counts.nonzeros = u64::try_from(orig_nnz.saturating_sub(red_nnz)).unwrap_or(u64::MAX);

        if working.journal.records.is_empty()
            && working.matrix.substitutions.is_empty()
            && populated.cliques.records().is_empty()
            && populated.implications.records().is_empty()
            && populated.vubs.iter().next().is_none()
        {
            return outcome::Outcome::Unchanged(counts);
        }

        match outcome::Reduced::new(reduced, postsolve, counts, problem.families(), populated) {
            Some(res) => outcome::Outcome::Reduced(res),
            None => outcome::Outcome::Unchanged(counts),
        }
    }

    fn run_fixpoint(
        working: &mut working::Working,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
    ) -> Result<(), outcome::Contradiction> {
        let cancel = scheduler.cancel_token();
        for _ in 0..8 {
            if working.journal.dirty_rows.is_empty() {
                break;
            }
            let dirty = std::mem::take(&mut working.journal.dirty_rows);
            if !pass::Clean::run(working, &dirty, scheduler, cancel)? {
                break;
            }
            if !pass::Activity::run(working, &dirty, scheduler, cancel)? {
                break;
            }
        }

        Ok(())
    }
}

fn stopped_outcome(
    problem: &problem::MipProblem,
    working: &working::Working,
    rounds: u32,
    scheduler: &scheduler::PresolveScheduler<'_>,
) -> outcome::Outcome {
    let cause = scheduler
        .poll()
        .cause()
        .unwrap_or(scheduler::StopCause::WorkLimit);
    let mut counts = tally_counts(problem, working, rounds);
    counts.entries = counts.entries.max(scheduler.elapsed_raw());

    outcome::Outcome::Stopped(outcome::Stopped::new(cause, counts))
}

fn infeasible_outcome(
    problem: &problem::MipProblem,
    working: &working::Working,
    contradiction: outcome::Contradiction,
    rounds: u32,
) -> outcome::Outcome {
    let records = working.journal.records.clone();
    let chain = replay::Replay::chain(problem, &records, &contradiction);
    let counts = tally_counts(problem, working, rounds);

    outcome::Outcome::Infeasible(outcome::Infeasible::new(
        records,
        chain,
        contradiction,
        counts,
    ))
}

pub(crate) fn tally_counts(
    _problem: &problem::MipProblem,
    working: &working::Working,
    rounds: u32,
) -> outcome::Counts {
    let mut counts = outcome::Counts::new();
    counts.rounds = rounds;
    counts.entries = working.journal.work;
    for rec in &working.journal.records {
        match rec {
            record::Record::Tightened { .. } | record::Record::CliqueTightened { .. } => {
                counts.tightened = counts.tightened.saturating_add(1);
            }
            record::Record::ProbedTightened { .. } => {
                counts.tightened = counts.tightened.saturating_add(1);
                counts.probed_tightened = counts.probed_tightened.saturating_add(1);
            }
            record::Record::RowScaled { .. } => {
                counts.scaled = counts.scaled.saturating_add(1);
            }
            record::Record::CoefficientTightened { .. }
            | record::Record::CliqueCoefficientTightened { .. }
            | record::Record::ProbedCoefficientTightened { .. } => {
                counts.coefficients = counts.coefficients.saturating_add(1);
            }
            record::Record::RowMerged { .. } => {
                counts.parallel_rows = counts.parallel_rows.saturating_add(1);
            }
            record::Record::ImpliedInteger { .. } => {
                counts.implied_integers = counts.implied_integers.saturating_add(1);
            }
            record::Record::Substituted { .. } | record::Record::BoundSubstituted { .. } => {
                counts.substituted = counts.substituted.saturating_add(1);
            }
            record::Record::ProbedSubstituted { .. } => {
                counts.equivalences = counts.equivalences.saturating_add(1);
                counts.substituted = counts.substituted.saturating_add(1);
            }
            record::Record::CliqueSubsumedRemoved { .. } => {
                counts.clique_removed = counts.clique_removed.saturating_add(1);
            }
            record::Record::SideDropped { .. } | record::Record::CliqueSideDropped { .. } => {
                counts.sides_dropped = counts.sides_dropped.saturating_add(1);
            }
            record::Record::Merged { .. } => {
                counts.merged = counts.merged.saturating_add(1);
            }
            record::Record::Fixed { fixing, .. } => {
                counts.fixed = counts.fixed.saturating_add(1);
                match fixing {
                    record::Fixing::Probed => {
                        counts.probed_fixed = counts.probed_fixed.saturating_add(1);
                    }
                    record::Fixing::Dominated => {
                        counts.dominated = counts.dominated.saturating_add(1);
                    }
                    record::Fixing::Dual => {
                        counts.dual_fixed = counts.dual_fixed.saturating_add(1);
                    }
                    record::Fixing::Forced | record::Fixing::Chosen => {}
                }
            }
            record::Record::RowRemoved { .. }
            | record::Record::CliqueRowRemoved { .. }
            | record::Record::Joined { .. } => {}
        }
    }

    counts
}

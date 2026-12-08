//! Column-stage reductions: parallel column merging, column dominance, and lock-based dual
//! fixing.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use milp_core::clock;
use milp_core::model::problem;
use milp_core::space::acceptor;

use crate::emit;
use crate::outcome;
use crate::pass;
use crate::pass::{dominated, dual_fix, parallel};
use crate::primal;
use crate::record;
use crate::replay;
use crate::scheduler;
use crate::settings;
use crate::structure;
use crate::working;

/// Standalone driver for column-stage reductions (`Parallel`, `Dominated`, `DualFix`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnStage;

impl ColumnStage {
    /// Creates a [`ColumnStage`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs column-stage reductions on `problem` using a standalone worker clock.
    #[must_use]
    pub fn run(
        problem: &problem::MipProblem,
        settings: settings::ColumnSettings,
        acceptance: acceptor::Acceptance,
    ) -> outcome::Outcome {
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);

        Self::run_scheduled(problem, settings, acceptance, &mut sched)
    }

    /// Runs column-stage reductions driven by a caller-supplied [`scheduler::PresolveScheduler`].
    #[must_use]
    pub fn run_scheduled(
        problem: &problem::MipProblem,
        settings: settings::ColumnSettings,
        acceptance: acceptor::Acceptance,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
    ) -> outcome::Outcome {
        if settings.mode == settings::ColumnStageMode::Off
            && settings.dual_fix == settings::DualFixMode::Off
        {
            return outcome::Outcome::Unchanged(outcome::Counts::new());
        }
        let mut working = working::Working::from_problem(problem, &primal::NoHold);
        let cancel = scheduler.cancel_token();

        let step = (|| -> Result<bool, outcome::Contradiction> {
            if !parallel::run(
                &mut working,
                problem,
                settings.mode,
                acceptance,
                scheduler,
                cancel,
            )? {
                return Ok(false);
            }
            if !dominated::run(&mut working, settings.mode, acceptance, scheduler, cancel)? {
                return Ok(false);
            }
            if !dual_fix::run(
                &mut working,
                settings.dual_fix,
                acceptance,
                scheduler,
                cancel,
            )? {
                return Ok(false);
            }
            let dirty = working.journal.dirty.take_rows_sorted();
            if !dirty.is_empty() && !pass::Clean::run(&mut working, &dirty, scheduler, cancel)? {
                return Ok(false);
            }

            Ok(true)
        })();

        match step {
            Err(contradiction) => {
                let records = working.journal.log.records.clone();
                let chain = replay::chain(problem, &records, &contradiction);
                let mut counts = primal::tally_counts(problem, &working, 1);
                counts.work.entries = counts.work.entries.max(scheduler.elapsed_raw());
                outcome::Outcome::Infeasible(outcome::Infeasible::new(
                    records,
                    chain,
                    contradiction,
                    counts,
                ))
            }
            Ok(false) => {
                let cause = scheduler
                    .poll()
                    .cause()
                    .unwrap_or(scheduler::StopCause::WorkLimit);
                let mut counts = primal::tally_counts(problem, &working, 1);
                counts.work.entries = counts.work.entries.max(scheduler.elapsed_raw());
                outcome::Outcome::Stopped(outcome::Stopped::new(cause, counts))
            }
            Ok(true) => {
                if working.journal.log.records.is_empty() && working.matrix.substitutions.is_empty()
                {
                    let counts = primal::tally_counts(problem, &working, 1);
                    return outcome::Outcome::Unchanged(counts);
                }
                let (reduced, postsolve) = emit::run(&working, problem);
                let Some(populated) =
                    structure::extract(&reduced, &[], &postsolve, settings.structure, scheduler)
                else {
                    let cause = scheduler
                        .poll()
                        .cause()
                        .unwrap_or(scheduler::StopCause::WorkLimit);
                    let mut counts = primal::tally_counts(problem, &working, 1);
                    counts.work.entries = counts.work.entries.max(scheduler.elapsed_raw());
                    return outcome::Outcome::Stopped(outcome::Stopped::new(cause, counts));
                };
                let mut counts = primal::tally_counts(problem, &working, 1);
                counts.totals.rows =
                    u64::try_from(problem.rows().len().saturating_sub(reduced.rows().len()))
                        .unwrap_or(u64::MAX);
                counts.totals.columns = u64::try_from(
                    problem
                        .columns()
                        .len()
                        .saturating_sub(reduced.columns().len()),
                )
                .unwrap_or(u64::MAX);
                let orig_nnz: usize = problem.rows().iter().map(|(_, r)| r.terms().len()).sum();
                let red_nnz: usize = reduced.rows().iter().map(|(_, r)| r.terms().len()).sum();
                counts.totals.nonzeros =
                    u64::try_from(orig_nnz.saturating_sub(red_nnz)).unwrap_or(u64::MAX);
                if counts.totals.rows == 0
                    && counts.totals.columns == 0
                    && counts.columns.tightened == 0
                    && working
                        .journal
                        .log
                        .records
                        .iter()
                        .all(|r| matches!(r, record::Record::Fixed { .. }))
                    && counts.columns.fixed == 0
                {
                    return outcome::Outcome::Unchanged(counts);
                }
                match outcome::Reduced::new(
                    reduced,
                    postsolve,
                    counts,
                    problem.families(),
                    populated,
                ) {
                    Some(res) => outcome::Outcome::Reduced(res),
                    None => outcome::Outcome::Unchanged(counts),
                }
            }
        }
    }
}

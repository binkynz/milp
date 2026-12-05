//! Exact primal presolve runner operating over rows, bounds, and optional row strengthening.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

pub mod lazy;
pub mod outcome;
pub mod postsolve;
pub mod record;
pub mod replay;
pub mod settings;
pub mod stage;

pub(crate) mod clique;
pub(crate) mod emit;
pub(crate) mod implied;
pub(crate) mod pass;
pub(crate) mod protected;
pub(crate) mod screen;
pub(crate) mod transaction;
pub(crate) mod trigger;
pub(crate) mod view;
pub(crate) mod working;

#[cfg(test)]
mod tests;

use crate::control::{job, tally};
use crate::model::problem;
use crate::presolve::pass::{
    activity, clean, coefficient, empty, gcd, implied_int, parallel_row, probe, substitute,
};
use crate::presolve::protected::guard;
use crate::presolve::trigger::found;
use crate::presolve::working::probe as working_probe;
use crate::presolve::working::reshape::cost;
use crate::presolve::working::row::liveness;
use crate::space::hold;

/// Exact primal presolve runner preserving every feasible point of the original problem.
///
/// Runs clean-up, activity bound tightening, empty-column fixing, and (when enabled by
/// [`settings::Strengthen::On`]) implied-integer detection, row GCD scaling, binary coefficient
/// tightening, parallel row merging, capped unit-pivot equality substitution, and binary probing.
/// Work caps depend strictly on problem size so every budget that allows presolve to finish sees
/// the same reduced problem.
#[derive(Clone, Copy, Debug)]
pub struct Presolve {
    settings: settings::Settings,
}

impl Presolve {
    /// Creates a primal presolve runner configured with `settings`.
    pub fn new(settings: settings::Settings) -> Presolve {
        Presolve { settings }
    }

    /// Runs primal presolve on `problem`, keeping every column and row named by `lowering`'s
    /// support so subsequent holds remain valid.
    pub fn run(
        &self,
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
    ) -> outcome::Outcome {
        self.within(problem, lowering, None)
    }

    /// Runs primal presolve on `problem` while metering reads against an optional caller `pace`.
    ///
    /// If `pace` stops between rounds, returns [`outcome::Outcome::Stopped`] and discards all
    /// partial reductions.
    pub fn within(
        &self,
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
        pace: Option<&mut job::Pace>,
    ) -> outcome::Outcome {
        let mut idle = job::Pace::idle();
        let pace = pace.unwrap_or(&mut idle);
        let caps = match self.settings.mode {
            settings::Mode::Off => {
                return outcome::Outcome::Unchanged(outcome::Counts::default());
            }
            settings::Mode::On(caps) => caps,
        };
        // A level row that is not its objective's terms would take a different constant than the
        // level's offset.
        if !Presolve::consistent(problem) {
            return outcome::Outcome::Unchanged(outcome::Counts::default());
        }
        let protected = protected::Protected::of(problem, lowering);
        let costs = Presolve::costs(problem);
        let trigger = trigger::Trigger::read(problem, &protected, &costs, self.settings.strengthen);
        if trigger.found() == found::Found::Nothing {
            return Presolve::unchanged(trigger.entries());
        }

        // The copy is read whole, under an idle pace, which never stops it.
        let Ok(mut working) =
            working::Working::new(problem, protected, costs, &mut job::Pace::idle())
        else {
            return Presolve::stopped(trigger.entries());
        };
        working.charge(trigger.entries());
        pace.meter(tally::Tally::read(trigger.entries()));
        if pace.did() != job::Verdict::Go {
            return Presolve::stopped(working.entries());
        }
        // The rows set aside count towards neither the round cap's entries nor the share a
        // reduction must remove: both are of the rows the passes read.
        let nonzeros = working
            .rows()
            .iter()
            .filter(|listed| listed.guard() != guard::Guard::Aside)
            .map(working::row::Row::entries)
            .sum();
        let limit = working.entries().saturating_add(caps.entries(nonzeros));
        let mut queue: Vec<u32> = (0_u32..).take(problem.rows().len()).collect();
        let mut rounds = 0_u32;
        let mut probe_rounds = 0_u32;
        let mut int_probe_rounds = 0_u32;
        let mut int_probe_eligible = true;
        let mut probe_dirty = true;
        let mut total_probe_entries = 0_u64;
        let max_total_probe_budget = nonzeros.saturating_mul(16).clamp(8_192, 1_000_000);
        let mut prev_sub_rewrote = false;
        let mut prev_clique_changed = false;
        let mut prev_implications: Option<clique::ImplicationGraph> = None;
        while !queue.is_empty() && rounds < caps.rounds() && working.entries() < limit {
            let mut before = working.entries();
            let found = clean::Clean::run(&view::Primal::new(&working), &queue);
            if let Err(proof) = Presolve::apply(&mut working, &found) {
                return Presolve::infeasible(problem, working, proof, rounds);
            }
            if !Presolve::meter_pace(&working, &mut before, pace) {
                return Presolve::stopped(working.entries());
            }
            let clean_rows = working.take_rewritten();
            let found = activity::Activity::run(&view::Primal::new(&working), &queue);
            let narrowed = match Presolve::apply(&mut working, &found) {
                Ok(narrowed) => narrowed,
                Err(proof) => return Presolve::infeasible(problem, working, proof, rounds),
            };
            if !Presolve::meter_pace(&working, &mut before, pace) {
                return Presolve::stopped(working.entries());
            }
            let mut next_queue = working.rows_of(&narrowed);
            next_queue = Presolve::merge_queues(&next_queue, &clean_rows);
            if self.settings.strengthen == settings::Strengthen::On {
                let fixed_any = narrowed.iter().any(|column| {
                    usize::try_from(*column)
                        .ok()
                        .is_some_and(|slot| working.settled(slot))
                });
                let implied_queue = Presolve::merge_queues(&queue, &next_queue);
                let (found, scanned) =
                    implied_int::ImpliedInt::run(&view::Primal::new(&working), &implied_queue);
                working.charge(scanned);
                let upgraded = match Presolve::apply(&mut working, &found) {
                    Ok(upgraded) => upgraded,
                    Err(proof) => return Presolve::infeasible(problem, working, proof, rounds),
                };
                if !Presolve::meter_pace(&working, &mut before, pace) {
                    return Presolve::stopped(working.entries());
                }
                let upgraded_rows = working.rows_of(&upgraded);
                let gcd_queue = Presolve::merge_queues(&implied_queue, &upgraded_rows);
                let (found, scanned) = gcd::Gcd::run(&view::Primal::new(&working), &gcd_queue);
                working.charge(scanned);
                if let Err(proof) = Presolve::apply(&mut working, &found) {
                    return Presolve::infeasible(problem, working, proof, rounds);
                }
                if !Presolve::meter_pace(&working, &mut before, pace) {
                    return Presolve::stopped(working.entries());
                }
                let gcd_rows = working.take_rewritten();
                let should_refresh_cliques = rounds == 0
                    || fixed_any
                    || !upgraded.is_empty()
                    || !gcd_rows.is_empty()
                    || prev_sub_rewrote
                    || prev_clique_changed;
                let (mut cliques, mut implications) = if should_refresh_cliques {
                    let Some(ctx) = Presolve::build_clique_context(
                        &mut working,
                        prev_implications.as_ref(),
                        &mut before,
                        pace,
                    ) else {
                        return Presolve::stopped(working.entries());
                    };
                    ctx
                } else {
                    (
                        clique::CliqueTable::default(),
                        prev_implications.take().unwrap_or_default(),
                    )
                };

                let mut clique_rows = Vec::new();
                let mut clique_narrowed_rows = Vec::new();
                if should_refresh_cliques
                    && (!cliques.cliques().is_empty() || !implications.is_empty())
                    && working.entries() < limit
                {
                    let outcome = match clique::CliquePass::run(
                        &mut working,
                        &cliques,
                        &implications,
                        limit,
                        pace,
                    ) {
                        Ok(outcome) => outcome,
                        Err(proof) => return Presolve::infeasible(problem, working, proof, rounds),
                    };
                    before = working.entries();
                    let Some(clique_narrowed) = outcome else {
                        return Presolve::stopped(working.entries());
                    };
                    clique_rows = working.take_rewritten();
                    if !clique_narrowed.is_empty() {
                        clique_narrowed_rows = working.rows_of(&clique_narrowed);
                        probe_dirty = true;
                    }
                    if !clique_narrowed.is_empty() || !clique_rows.is_empty() {
                        prev_clique_changed = true;
                        prev_implications = Some(implications);
                        let Some(ctx) = Presolve::build_clique_context(
                            &mut working,
                            prev_implications.as_ref(),
                            &mut before,
                            pace,
                        ) else {
                            return Presolve::stopped(working.entries());
                        };
                        cliques = ctx.0;
                        implications = ctx.1;
                    } else {
                        prev_clique_changed = false;
                    }
                } else {
                    prev_clique_changed = false;
                }

                let coeff_queue = Presolve::merge_queues(
                    &Presolve::merge_queues(&gcd_queue, &gcd_rows),
                    &clique_rows,
                );
                let (found, scanned) = coefficient::Coefficient::run(
                    &view::Primal::new(&working),
                    &coeff_queue,
                    &cliques,
                    &implications,
                );
                working.charge(scanned);
                if !Presolve::meter_pace(&working, &mut before, pace) {
                    return Presolve::stopped(working.entries());
                }
                match Presolve::apply_within(&mut working, &found, limit, &mut before, pace) {
                    Ok(ApplyWithin::Done | ApplyWithin::LimitReached) => {}
                    Ok(ApplyWithin::PaceStopped) => return Presolve::stopped(working.entries()),
                    Err(proof) => return Presolve::infeasible(problem, working, proof, rounds),
                }
                if !Presolve::meter_pace(&working, &mut before, pace) {
                    return Presolve::stopped(working.entries());
                }
                let coeff_rows = working.take_rewritten();
                let mut merged_rows = Vec::new();
                if (rounds == 0
                    || fixed_any
                    || !upgraded.is_empty()
                    || !gcd_rows.is_empty()
                    || !coeff_rows.is_empty()
                    || !clique_rows.is_empty()
                    || prev_sub_rewrote)
                    && working.entries() < limit
                {
                    if !Presolve::meter_pace(&working, &mut before, pace) {
                        return Presolve::stopped(working.entries());
                    }
                    let (found, scanned, status) =
                        parallel_row::ParallelRow::run(&view::Primal::new(&working), pace);
                    working.charge(scanned);
                    before = working.entries();
                    if status != job::Verdict::Go {
                        return Presolve::stopped(working.entries());
                    }
                    match Presolve::apply_within(&mut working, &found, limit, &mut before, pace) {
                        Ok(ApplyWithin::Done | ApplyWithin::LimitReached) => {}
                        Ok(ApplyWithin::PaceStopped) => {
                            return Presolve::stopped(working.entries());
                        }
                        Err(proof) => return Presolve::infeasible(problem, working, proof, rounds),
                    }
                    merged_rows = working.take_rewritten();
                }
                let mut sub_rows = Vec::new();
                if working.entries() < limit {
                    if !Presolve::meter_pace(&working, &mut before, pace) {
                        return Presolve::stopped(working.entries());
                    }
                    let sub_queue = Presolve::merge_queues(
                        &Presolve::merge_queues(&coeff_queue, &coeff_rows),
                        &merged_rows,
                    );
                    let status = substitute::Substitute::run(&mut working, &sub_queue, limit, pace);
                    before = working.entries();
                    if status != job::Verdict::Go {
                        return Presolve::stopped(working.entries());
                    }
                    sub_rows = working.take_rewritten();
                }
                prev_sub_rewrote = !sub_rows.is_empty();

                next_queue = Presolve::merge_queues(&next_queue, &upgraded_rows);
                next_queue = Presolve::merge_queues(&next_queue, &gcd_rows);
                next_queue = Presolve::merge_queues(&next_queue, &coeff_rows);
                next_queue = Presolve::merge_queues(&next_queue, &clique_rows);
                next_queue = Presolve::merge_queues(&next_queue, &clique_narrowed_rows);
                next_queue = Presolve::merge_queues(&next_queue, &merged_rows);
                next_queue = Presolve::merge_queues(&next_queue, &sub_rows);

                if !narrowed.is_empty()
                    || !upgraded.is_empty()
                    || !gcd_rows.is_empty()
                    || !coeff_rows.is_empty()
                    || !clique_rows.is_empty()
                    || !merged_rows.is_empty()
                    || !sub_rows.is_empty()
                {
                    probe_dirty = true;
                }

                let run_probe = (next_queue.is_empty() || (rounds >= 2 && probe_rounds == 0))
                    && probe_dirty
                    && probe_rounds < working_probe::MAX_PROBE_ROUNDS
                    && total_probe_entries < max_total_probe_budget
                    && working.entries() < limit;
                if run_probe {
                    if !Presolve::meter_pace(&working, &mut before, pace) {
                        return Presolve::stopped(working.entries());
                    }
                    probe_dirty = false;
                    probe_rounds = probe_rounds.saturating_add(1);
                    let remaining_probe_entries =
                        max_total_probe_budget.saturating_sub(total_probe_entries);
                    let probe_limit =
                        limit.min(working.entries().saturating_add(remaining_probe_entries));
                    let probe_before = working.entries();
                    let int_policy = if int_probe_rounds < working_probe::MAX_INT_PROBE_ROUNDS
                        && int_probe_eligible
                    {
                        int_probe_rounds = int_probe_rounds.saturating_add(1);
                        working_probe::IntProbePolicy::Run
                    } else {
                        working_probe::IntProbePolicy::Skip
                    };
                    let probed_outcome = match probe::Probe::run_with_policy(
                        &mut working,
                        nonzeros,
                        probe_limit,
                        (&cliques, &mut implications),
                        int_policy,
                        pace,
                    ) {
                        Ok(outcome) => outcome,
                        Err(proof) => {
                            return Presolve::infeasible(problem, working, proof, rounds);
                        }
                    };
                    total_probe_entries = total_probe_entries
                        .saturating_add(working.entries().saturating_sub(probe_before));
                    before = working.entries();
                    match probed_outcome {
                        probe::ProbeResult::Stopped => {
                            return Presolve::stopped(working.entries());
                        }
                        probe::ProbeResult::Done {
                            narrowed: probed_narrowed,
                            learned_cols,
                            int_yield,
                        } => {
                            if int_policy == working_probe::IntProbePolicy::Run {
                                int_probe_eligible =
                                    int_yield == working_probe::IntProbeYield::Tightened;
                            }
                            let probed_rewritten = working.take_rewritten();
                            if !probed_narrowed.is_empty() {
                                let probed_rows = working.rows_of(&probed_narrowed);
                                next_queue = Presolve::merge_queues(&next_queue, &probed_rows);
                            }
                            if !learned_cols.is_empty() {
                                let learned_rows = working.rows_of(&learned_cols);
                                next_queue = Presolve::merge_queues(&next_queue, &learned_rows);
                            }
                            if !probed_rewritten.is_empty() {
                                next_queue = Presolve::merge_queues(&next_queue, &probed_rewritten);
                            }
                        }
                    }
                }
                if !implications.is_empty() {
                    prev_implications = Some(implications);
                }
            }
            queue = next_queue;
            rounds = rounds.saturating_add(1);
            if !Presolve::meter_pace(&working, &mut before, pace) {
                return Presolve::stopped(working.entries());
            }
        }
        working.charge(nonzeros);
        let found = empty::Empty::run(&view::Primal::new(&working));
        if let Err(proof) = Presolve::apply(&mut working, &found) {
            return Presolve::infeasible(problem, working, proof, rounds);
        }
        working.close();
        // Narrowed boxes alone, with nothing removed, fixed, strengthened, or adopted from a free
        // side, leave the problem as it is.
        let adopted = working.adopted();
        if !Presolve::removes(working.records()) && adopted == 0 {
            return Presolve::unchanged(working.entries());
        }

        let Some((reduced, map, written)) = emit::Emit::run(problem, &working) else {
            return Presolve::unchanged(working.entries());
        };
        let counts = Presolve::counts(problem, &reduced, &map, &working, rounds, written, 0);
        let strengthened = counts
            .scaled
            .saturating_add(counts.coefficients)
            .saturating_add(counts.parallel_rows)
            .saturating_add(counts.implied_integers)
            .saturating_add(counts.substituted)
            .saturating_add(counts.probed_fixed)
            .saturating_add(counts.probed_tightened)
            .saturating_add(counts.equivalences)
            .saturating_add(counts.clique_removed)
            .saturating_add(counts.sides_dropped);
        if !caps.enough(counts.nonzeros, nonzeros) && adopted == 0 && strengthened == 0 {
            return Presolve::unchanged(counts.entries);
        }
        let postsolve = postsolve::Postsolve::new(map, working.into_records());

        // A family whose columns presolve kept always fits the reduced problem.
        match outcome::Reduced::new(reduced, postsolve, counts, problem.families()) {
            Some(reduced) => outcome::Outcome::Reduced(reduced),
            None => Presolve::unchanged(counts.entries),
        }
    }

    pub(crate) fn meter_pace(
        working: &working::Working,
        before: &mut u64,
        pace: &mut job::Pace,
    ) -> bool {
        let delta = working.entries().saturating_sub(*before);
        *before = working.entries();
        pace.meter(tally::Tally::read(delta));

        pace.did() == job::Verdict::Go
    }

    pub(crate) fn unchanged(entries: u64) -> outcome::Outcome {
        outcome::Outcome::Unchanged(outcome::Counts {
            entries,
            ..outcome::Counts::default()
        })
    }

    // Whether a record removed a row or a column, strengthened a row, or fixed a column: narrowed
    // boxes alone are no reduction.
    pub(crate) fn removes(records: &[record::Record]) -> bool {
        records.iter().any(|listed| match listed {
            record::Record::RowRemoved { .. }
            | record::Record::CliqueSubsumedRemoved { .. }
            | record::Record::CliqueRowRemoved { .. }
            | record::Record::SideDropped { .. }
            | record::Record::CliqueSideDropped { .. }
            | record::Record::RowScaled { .. }
            | record::Record::CoefficientTightened { .. }
            | record::Record::CliqueCoefficientTightened { .. }
            | record::Record::ProbedCoefficientTightened { .. }
            | record::Record::RowMerged { .. }
            | record::Record::ImpliedInteger { .. }
            | record::Record::Substituted { .. }
            | record::Record::BoundSubstituted { .. }
            | record::Record::ProbedTightened { .. }
            | record::Record::ProbedSubstituted { .. }
            | record::Record::Fixed { .. }
            | record::Record::Merged { .. }
            | record::Record::Joined { .. } => true,
            record::Record::Tightened { .. } | record::Record::CliqueTightened { .. } => false,
        })
    }

    // Each transaction applied in order; the columns whose box narrowed, in order of the first
    // narrowing, or the contradiction one proved.
    pub(crate) fn apply(
        working: &mut working::Working,
        found: &[transaction::Transaction],
    ) -> Result<Vec<u32>, outcome::Contradiction> {
        let mut narrowed = Vec::new();
        for listed in found {
            narrowed.extend(working.apply(listed)?);
        }

        Ok(narrowed)
    }

    pub(crate) fn apply_within(
        working: &mut working::Working,
        found: &[transaction::Transaction],
        limit: u64,
        before: &mut u64,
        pace: &mut job::Pace,
    ) -> Result<ApplyWithin, outcome::Contradiction> {
        for listed in found {
            if !Presolve::meter_pace(working, before, pace) {
                return Ok(ApplyWithin::PaceStopped);
            }
            if working.entries() >= limit {
                return Ok(ApplyWithin::LimitReached);
            }
            let _ = working.apply(listed)?;
        }

        Ok(ApplyWithin::Done)
    }

    pub(crate) fn counts(
        problem: &problem::MipProblem,
        reduced: &problem::MipProblem,
        map: &postsolve::map::Map,
        working: &working::Working,
        rounds: u32,
        written: u64,
        scans: u64,
    ) -> outcome::Counts {
        // The nonzeros removed from the rows the passes read: a row set aside loses a term
        // only where a column of it was fixed from other rows, which is no row's reduction.
        let terms =
            |listed: &crate::model::row::Row| u64::try_from(listed.terms().len()).unwrap_or(0);
        let mut kept = reduced.rows().iter();
        let (before, after) = problem.rows().iter().zip(working.rows()).fold(
            (0_u64, 0_u64),
            |(before, after), ((_, listed), standing)| {
                let left = match standing.liveness() {
                    liveness::Liveness::Live => kept.next().map_or(0, |(_, kept)| terms(kept)),
                    liveness::Liveness::Removed => 0,
                };
                match standing.guard() {
                    guard::Guard::Aside => (before, after),
                    guard::Guard::Open | guard::Guard::Kept | guard::Guard::Ranked => (
                        before.saturating_add(terms(listed)),
                        after.saturating_add(left),
                    ),
                }
            },
        );
        let count = |wanted: fn(&postsolve::Fate) -> bool| {
            u64::try_from(map.columns().iter().filter(|listed| wanted(listed)).count()).unwrap_or(0)
        };
        let removed = map
            .columns()
            .iter()
            .filter(|listed| !matches!(listed, postsolve::Fate::Kept(_)))
            .count();
        let fixed = reduced
            .columns()
            .iter()
            .filter(|(_, listed)| {
                listed
                    .finite()
                    .is_some_and(|finite| finite.lower() == finite.upper())
            })
            .count();
        let strengthened = Presolve::strengthened_counts(working.records());

        outcome::Counts {
            rows: u64::try_from(problem.rows().len().saturating_sub(reduced.rows().len()))
                .unwrap_or(0),
            columns: u64::try_from(removed).unwrap_or(0),
            nonzeros: before.saturating_sub(after),
            fixed: u64::try_from(fixed).unwrap_or(0),
            tightened: Presolve::tightened(working.records()),
            dropped: working.dropped(),
            rounds,
            entries: working.entries().saturating_add(written),
            scans,
            screened: 0,
            hashed: 0,
            adopted: working.adopted(),
            scaled: strengthened.scaled,
            coefficients: strengthened.coefficients,
            parallel_rows: strengthened.parallel_rows,
            implied_integers: strengthened.implied_integers,
            substituted: strengthened.substituted,
            probed_fixed: strengthened.probed_fixed,
            probed_tightened: strengthened.probed_tightened,
            equivalences: strengthened.equivalences,
            clique_removed: strengthened.clique_removed,
            sides_dropped: strengthened.sides_dropped,
            merged: count(|listed| matches!(listed, postsolve::Fate::Merged { .. })),
            dominated: count(|listed| {
                matches!(
                    listed,
                    postsolve::Fate::Fixed {
                        fixing: record::Fixing::Dominated,
                        ..
                    }
                )
            }),
            dual_fixed: u64::try_from(
                working
                    .records()
                    .iter()
                    .filter(|listed| {
                        matches!(
                            listed,
                            record::Record::Fixed {
                                fixing: record::Fixing::Dual,
                                ..
                            }
                        )
                    })
                    .count(),
            )
            .unwrap_or(0),
        }
    }

    // Every level row holds its objective's terms, as it is built.
    pub(crate) fn consistent(problem: &problem::MipProblem) -> bool {
        problem.objectives().levels().all(|(_, listed)| {
            listed.row().is_none_or(|row| {
                let terms = problem.rows().get(row).map(|held| held.terms());
                let objective = problem
                    .objectives()
                    .objective(listed.objective())
                    .map(|objective| objective.terms());
                terms.is_some() && terms == objective
            })
        })
    }

    // Whether an objective term or a tie entry names each column.
    pub(crate) fn costs(problem: &problem::MipProblem) -> Vec<cost::Cost> {
        let mut costs = vec![cost::Cost::Free; problem.columns().len()];
        let named = problem
            .objectives()
            .objectives()
            .iter()
            .flat_map(|objective| objective.terms().iter().map(|(column, _)| *column))
            .chain(problem.tie().entries().iter().map(|entry| entry.column()));
        for column in named {
            if let Some(listed) = costs.get_mut(column.slot()) {
                *listed = cost::Cost::Named;
            }
        }

        costs
    }

    // A presolve the limit stopped, with the entries it read.
    fn stopped(entries: u64) -> outcome::Outcome {
        outcome::Outcome::Stopped(outcome::Counts {
            entries,
            ..outcome::Counts::default()
        })
    }

    fn merge_queues(first: &[u32], second: &[u32]) -> Vec<u32> {
        let mut merged = Vec::with_capacity(first.len().saturating_add(second.len()));
        merged.extend_from_slice(first);
        merged.extend_from_slice(second);
        merged.sort_unstable();
        merged.dedup();

        merged
    }

    fn build_clique_context(
        working: &mut working::Working,
        prev_implications: Option<&clique::ImplicationGraph>,
        before: &mut u64,
        pace: &mut job::Pace,
    ) -> Option<(clique::CliqueTable, clique::ImplicationGraph)> {
        let scope = working.column_scope();
        let (live_rows, live_nonzeros) = working
            .rows()
            .iter()
            .filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() != guard::Guard::Aside
            })
            .fold((0_usize, 0_u64), |(rows, nz), listed| {
                (rows.saturating_add(1), nz.saturating_add(listed.entries()))
            });
        if scope.live() > clique::MAX_PROBLEM_COLS
            || live_rows > clique::MAX_PROBLEM_ROWS
            || live_nonzeros > clique::MAX_PROBLEM_NONZEROS
        {
            return Some((
                clique::CliqueTable::default(),
                clique::ImplicationGraph::default(),
            ));
        }

        let (cliques, clique_scan) = clique::CliqueTable::extract_scoped(
            scope,
            (0_u32..).zip(working.rows()).filter_map(|(slot, listed)| {
                (listed.liveness() == liveness::Liveness::Live
                    && listed.guard() != guard::Guard::Aside)
                    .then_some((
                        slot,
                        clique::RowSlice {
                            terms: listed.terms(),
                            lower: listed.lower(),
                            upper: listed.upper(),
                        },
                    ))
            }),
            working.column_view(),
        );
        working.charge(clique_scan);
        if !Presolve::meter_pace(working, before, pace) {
            return None;
        }
        let mut implications = clique::ImplicationGraph::new_scoped(scope);
        let impl_scan = implications.populate_from_rows(
            (0_u32..).zip(working.rows()).filter_map(|(slot, listed)| {
                (listed.liveness() == liveness::Liveness::Live
                    && listed.guard() != guard::Guard::Aside)
                    .then_some((
                        slot,
                        clique::RowSlice {
                            terms: listed.terms(),
                            lower: listed.lower(),
                            upper: listed.upper(),
                        },
                    ))
            }),
            &cliques,
            working.column_view(),
        );
        if let Some(prev) = prev_implications {
            implications.merge_probed_from(prev, working.column_view(), |slot| {
                working.is_substituted(slot)
            });
        }
        working.charge(impl_scan);
        if !Presolve::meter_pace(working, before, pace) {
            return None;
        }

        Some((cliques, implications))
    }

    fn infeasible(
        problem: &problem::MipProblem,
        working: working::Working,
        proof: outcome::Contradiction,
        rounds: u32,
    ) -> outcome::Outcome {
        let strengthened = Presolve::strengthened_counts(working.records());
        let counts = outcome::Counts {
            tightened: Presolve::tightened(working.records()),
            dropped: working.dropped(),
            rounds,
            entries: working.entries(),
            scaled: strengthened.scaled,
            coefficients: strengthened.coefficients,
            parallel_rows: strengthened.parallel_rows,
            implied_integers: strengthened.implied_integers,
            substituted: strengthened.substituted,
            probed_fixed: strengthened.probed_fixed,
            probed_tightened: strengthened.probed_tightened,
            equivalences: strengthened.equivalences,
            clique_removed: strengthened.clique_removed,
            sides_dropped: strengthened.sides_dropped,
            ..outcome::Counts::default()
        };
        let records = working.into_records();
        let chain = replay::Replay::chain(problem, &records, proof);

        outcome::Outcome::Infeasible(outcome::Infeasible::new(records, chain, proof, counts))
    }

    fn tightened(records: &[record::Record]) -> u64 {
        let count = records
            .iter()
            .filter(|listed| {
                matches!(
                    listed,
                    record::Record::Tightened { .. }
                        | record::Record::CliqueTightened { .. }
                        | record::Record::ProbedTightened { .. }
                )
            })
            .count();

        u64::try_from(count).unwrap_or(0)
    }

    fn strengthened_counts(records: &[record::Record]) -> StrengthenedCounts {
        let mut counts = StrengthenedCounts::default();
        for listed in records {
            match listed {
                record::Record::RowScaled { .. } => counts.scaled = counts.scaled.saturating_add(1),
                record::Record::SideDropped { .. } | record::Record::CliqueSideDropped { .. } => {
                    counts.sides_dropped = counts.sides_dropped.saturating_add(1)
                }
                record::Record::CliqueSubsumedRemoved { .. }
                | record::Record::CliqueRowRemoved { .. } => {
                    counts.clique_removed = counts.clique_removed.saturating_add(1)
                }
                record::Record::CoefficientTightened { .. }
                | record::Record::CliqueCoefficientTightened { .. }
                | record::Record::ProbedCoefficientTightened { .. } => {
                    counts.coefficients = counts.coefficients.saturating_add(1)
                }
                record::Record::RowMerged { .. } => {
                    counts.parallel_rows = counts.parallel_rows.saturating_add(1)
                }
                record::Record::ImpliedInteger { .. } => {
                    counts.implied_integers = counts.implied_integers.saturating_add(1)
                }
                record::Record::Substituted { .. } | record::Record::BoundSubstituted { .. } => {
                    counts.substituted = counts.substituted.saturating_add(1)
                }
                record::Record::ProbedSubstituted { .. } => {
                    counts.equivalences = counts.equivalences.saturating_add(1)
                }
                record::Record::Fixed {
                    fixing: record::Fixing::Probed,
                    ..
                } => counts.probed_fixed = counts.probed_fixed.saturating_add(1),
                record::Record::ProbedTightened { .. } => {
                    counts.probed_tightened = counts.probed_tightened.saturating_add(1)
                }
                _ => {}
            }
        }

        counts
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApplyWithin {
    Done,
    LimitReached,
    PaceStopped,
}

#[derive(Clone, Copy, Debug, Default)]
struct StrengthenedCounts {
    scaled: u64,
    coefficients: u64,
    parallel_rows: u64,
    implied_integers: u64,
    substituted: u64,
    probed_fixed: u64,
    probed_tightened: u64,
    equivalences: u64,
    clique_removed: u64,
    sides_dropped: u64,
}

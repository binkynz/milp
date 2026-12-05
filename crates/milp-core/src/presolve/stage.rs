//! Column-reduction presolve stage (lock-based dual fixing, dominance, and parallel column merge).
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Gerald Gamrath, Thorsten Koch, Alexander Martin, Matthias Miltenberger, Dieter Weninger (2015). Progress in presolving for mixed integer programming. Mathematical Programming Computation 7(4):367-398.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use crate::control::{job, tally};
use crate::model::{problem, row};
use crate::presolve::pass::{
    activity, clean, dominated, dual_fix, parallel, parallel_row, substitute,
};
use crate::presolve::protected::guard;
use crate::presolve::working::row::{liveness, open, span};
use crate::presolve::{
    self, budget, clique, emit, outcome, postsolve, protected, record, screen, settings,
    transaction, view, working,
};
use crate::space::{acceptor, hold};

/// Column-reduction stage combining optional lock-based dual fixing, dominated-column fixing, and
/// parallel-column merging.
///
/// Reads objective costs and the tie order to preserve at least one optimal point for every level
/// under every hold and tie order, rather than preserving all feasible points. Runs only when
/// `acceptance` is [`acceptor::Acceptance::Every`]; otherwise returns
/// [`outcome::Outcome::Unchanged`]. On unboxed problems, an initial primal clean-up and activity
/// bound pass adopts implied bounds before the column passes run, while keeping dominated and
/// parallel column candidates restricted to finite-bounded columns.
#[derive(Clone, Copy, Debug)]
pub struct Stage {
    settings: settings::Columns,
    dual_fix: settings::DualFix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageMode {
    Full,
    CliqueCheckOnly,
    ContractCheckOnly,
}

impl Stage {
    const MAX_SAFETY_ROUNDS: u32 = 64;

    /// Creates a column-reduction stage with `settings` and lock-based dual fixing disabled.
    pub fn new(settings: settings::Columns) -> Stage {
        Stage {
            settings,
            dual_fix: settings::DualFix::Off,
        }
    }

    /// Configures whether multi-round exact lock-based dual fixing runs before dominated and
    /// parallel column passes.
    pub fn dual_fix(self, dual_fix: settings::DualFix) -> Stage {
        Stage { dual_fix, ..self }
    }

    /// Runs the column-reduction stage on `problem` without an external comparison cap or pace.
    pub fn run(
        &self,
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
        acceptance: acceptor::Acceptance,
    ) -> outcome::Outcome {
        self.within(problem, lowering, acceptance, None, None)
    }

    /// Runs the column-reduction stage on `problem`, bounding total comparisons by `room` and
    /// metering reads against `pace` when provided.
    ///
    /// If either `room` or `pace` cuts the stage short, returns [`outcome::Outcome::Stopped`] and
    /// discards all partial reductions.
    pub fn within(
        &self,
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
        acceptance: acceptor::Acceptance,
        room: Option<u64>,
        pace: Option<&mut job::Pace>,
    ) -> outcome::Outcome {
        let mut idle = job::Pace::idle();
        let pace = pace.unwrap_or(&mut idle);
        let none = outcome::Outcome::Unchanged(outcome::Counts::default());
        if self.settings == settings::Columns::Off
            || acceptance != acceptor::Acceptance::Every
            || !presolve::Presolve::consistent(problem)
        {
            return none;
        }
        let protected = protected::Protected::of(problem, lowering);
        // A first reading of the rows, before any copy of them, finds most problems on which
        // neither pass could take anything; it is charged whatever it finds.
        let (verdict, screened, scans, hashed) =
            screen::Screen::run(problem, &protected, self.dual_fix, room, pace);
        let counts = outcome::Counts {
            entries: screened,
            scans,
            screened,
            hashed,
            ..outcome::Counts::default()
        };
        let mode = match verdict {
            screen::Verdict::Nothing => return outcome::Outcome::Unchanged(counts),
            screen::Verdict::Stopped => return outcome::Outcome::Stopped(counts),
            screen::Verdict::Maybe => StageMode::Full,
            screen::Verdict::CliqueCheckOnly => StageMode::CliqueCheckOnly,
            screen::Verdict::ContractCheckOnly => StageMode::ContractCheckOnly,
        };
        if mode == StageMode::CliqueCheckOnly
            && !clique::CliquePass::any_subsumable_in_problem(problem, &protected)
        {
            return outcome::Outcome::Unchanged(counts);
        }

        self.passes_with_mode(
            problem,
            protected,
            (screened, scans, hashed),
            (room, pace),
            mode,
        )
    }

    // The passes over the problem from its protection, charged with what came before them.
    #[cfg(test)]
    pub(crate) fn passes(
        &self,
        problem: &problem::MipProblem,
        protected: protected::Protected,
        (screened, scans, hashed): (u64, u64, u64),
        (room, pace): (Option<u64>, &mut job::Pace),
    ) -> outcome::Outcome {
        self.passes_with_mode(
            problem,
            protected,
            (screened, scans, hashed),
            (room, pace),
            StageMode::Full,
        )
    }

    fn passes_with_mode(
        &self,
        problem: &problem::MipProblem,
        protected: protected::Protected,
        (screened, mut scans, hashed): (u64, u64, u64),
        (room, pace): (Option<u64>, &mut job::Pace),
        mode: StageMode,
    ) -> outcome::Outcome {
        let none = outcome::Outcome::Unchanged(outcome::Counts {
            entries: screened,
            scans,
            screened,
            hashed,
            ..outcome::Counts::default()
        });
        let costs = presolve::Presolve::costs(problem);
        // The working copy's own reading, which every outcome from here counts, is stepped as it
        // is read, so a limit can stop it part-way: then nothing is kept, and what it read counts.
        let mut working = match working::Working::new(problem, protected, costs, pace) {
            Ok(working) => working,
            Err(read) => {
                return outcome::Outcome::Stopped(outcome::Counts {
                    entries: screened.saturating_add(read),
                    scans,
                    screened,
                    hashed,
                    ..outcome::Counts::default()
                });
            }
        };
        working.charge(screened);
        let nonzeros = working.live_nonzeros();
        let Some(limit) = self.settings.scans(nonzeros) else {
            return none;
        };
        if mode == StageMode::Full && (!problem.boxed() || self.dual_fix == settings::DualFix::On) {
            let mut dirty_rows: Vec<u32> = (0_u32..).take(problem.rows().len()).collect();
            let mut act_ctrl =
                budget::YieldController::new(budget::PassKind::PrimalFixpoint, nonzeros);
            for _ in 0..Stage::MAX_SAFETY_ROUNDS {
                if dirty_rows.is_empty() || !act_ctrl.status().allows_more() {
                    break;
                }
                let before = working.entries();
                let found = clean::Clean::run(&view::Primal::new(&working), &dirty_rows);
                if presolve::Presolve::apply(&mut working, &found).is_err() {
                    return Stage::unchanged(&working, (screened, scans, hashed));
                }
                let delta = working.entries().saturating_sub(before);
                if pace.step(tally::Tally::read(delta), delta.max(1)) != job::Verdict::Go {
                    return outcome::Outcome::Stopped(outcome::Counts {
                        entries: working.entries(),
                        scans,
                        screened,
                        hashed,
                        ..outcome::Counts::default()
                    });
                }
                let clean_rows = working.take_rewritten();
                let before_act = working.entries();
                let found = activity::Activity::run(&view::Primal::new(&working), &dirty_rows);
                let Ok(narrowed) = presolve::Presolve::apply(&mut working, &found) else {
                    return Stage::unchanged(&working, (screened, scans, hashed));
                };
                let delta_act = working.entries().saturating_sub(before_act);
                act_ctrl.record_item(delta.saturating_add(delta_act).max(1));
                act_ctrl.record_yield(
                    budget::ReductionYield::Bound,
                    u64::try_from(clean_rows.len().saturating_add(narrowed.len())).unwrap_or(0),
                );
                if pace.step(tally::Tally::read(delta_act), delta_act.max(1)) != job::Verdict::Go {
                    return outcome::Outcome::Stopped(outcome::Counts {
                        entries: working.entries(),
                        scans,
                        screened,
                        hashed,
                        ..outcome::Counts::default()
                    });
                }
                if clean_rows.is_empty() && narrowed.is_empty() {
                    break;
                }
                let mut next_rows = working.rows_of(&narrowed);
                next_rows.extend_from_slice(&clean_rows);
                next_rows.sort_unstable();
                next_rows.dedup();
                dirty_rows = next_rows;
            }
        }
        let mut dual_rounds = 0_u32;
        if mode == StageMode::Full && self.dual_fix == settings::DualFix::On {
            let dual_limit = limit.max(u64::try_from(working.boxes().len()).unwrap_or(u64::MAX));
            let mut dual_ctrl =
                budget::YieldController::new(budget::PassKind::ColumnStage, nonzeros);
            for _ in 0..Stage::MAX_SAFETY_ROUNDS {
                if !dual_ctrl.status().allows_more() {
                    break;
                }
                if room.is_some_and(|room| scans >= room) {
                    return outcome::Outcome::Stopped(outcome::Counts {
                        entries: working.entries(),
                        scans,
                        screened,
                        hashed,
                        ..outcome::Counts::default()
                    });
                }
                let view = match view::ranked::Ranked::new(&working, problem, pace) {
                    Ok(view) => view,
                    Err(read) => {
                        return outcome::Outcome::Stopped(outcome::Counts {
                            entries: working.entries().saturating_add(read),
                            scans,
                            screened,
                            hashed,
                            ..outcome::Counts::default()
                        });
                    }
                };
                let viewed = view.entries();
                let left = room.map(|room| room.saturating_sub(scans));
                let cap = left.map_or(dual_limit, |left| left.min(dual_limit));
                let (found, read, compared) = dual_fix::DualFix::run(&view, cap, pace);
                drop(view);
                let read = read.saturating_add(viewed);
                working.charge(read);
                scans = scans.saturating_add(compared);
                dual_ctrl.record_item(read.saturating_add(compared).max(1));
                if left.is_some_and(|left| left < dual_limit && compared >= left)
                    || pace.did() != job::Verdict::Go
                {
                    return outcome::Outcome::Stopped(outcome::Counts {
                        entries: working.entries(),
                        scans,
                        screened,
                        hashed,
                        ..outcome::Counts::default()
                    });
                }
                if found.is_empty() {
                    break;
                }
                let fixed = match presolve::Presolve::apply(&mut working, &found) {
                    Ok(fixed) => fixed,
                    Err(_) => return Stage::unchanged(&working, (screened, scans, hashed)),
                };
                if working.refused() > 0 || fixed.is_empty() {
                    return Stage::unchanged(&working, (screened, scans, hashed));
                }
                dual_ctrl.record_yield(
                    budget::ReductionYield::Fix,
                    u64::try_from(fixed.len()).unwrap_or(0),
                );
                dual_rounds = dual_rounds.saturating_add(1);
                let (redundant, scanned, stopped) = Stage::redundant(&working, &fixed, pace);
                working.charge(scanned);
                if stopped || pace.did() != job::Verdict::Go {
                    return outcome::Outcome::Stopped(outcome::Counts {
                        entries: working.entries(),
                        scans,
                        screened,
                        hashed,
                        ..outcome::Counts::default()
                    });
                }
                if !redundant.is_empty() {
                    if presolve::Presolve::apply(&mut working, &redundant).is_err() {
                        return Stage::unchanged(&working, (screened, scans, hashed));
                    }
                    let _ = working.take_rewritten();
                }
                let mut act_dirty = working.rows_of(&fixed);
                let mut post_ctrl =
                    budget::YieldController::new(budget::PassKind::PrimalFixpoint, nonzeros);
                for _ in 0..Stage::MAX_SAFETY_ROUNDS {
                    if act_dirty.is_empty() || !post_ctrl.status().allows_more() {
                        break;
                    }
                    let before = working.entries();
                    let act_found =
                        activity::Activity::run(&view::Primal::new(&working), &act_dirty);
                    let Ok(act_narrowed) = presolve::Presolve::apply(&mut working, &act_found)
                    else {
                        return Stage::unchanged(&working, (screened, scans, hashed));
                    };
                    let delta = working.entries().saturating_sub(before);
                    post_ctrl.record_item(delta.max(1));
                    post_ctrl.record_yield(
                        budget::ReductionYield::Bound,
                        u64::try_from(act_narrowed.len()).unwrap_or(0),
                    );
                    if pace.step(tally::Tally::read(delta), delta.max(1)) != job::Verdict::Go {
                        return outcome::Outcome::Stopped(outcome::Counts {
                            entries: working.entries(),
                            scans,
                            screened,
                            hashed,
                            ..outcome::Counts::default()
                        });
                    }
                    if act_narrowed.is_empty() {
                        break;
                    }
                    act_dirty = working.rows_of(&act_narrowed);
                }
            }
        }
        if mode != StageMode::ContractCheckOnly && self.dual_fix == settings::DualFix::On {
            let scope = working.column_scope();
            let (cliques, clique_scan) = clique::CliqueTable::extract_scoped_auxiliary(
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
            if pace.step(tally::Tally::read(clique_scan), clique_scan.max(1)) != job::Verdict::Go {
                return outcome::Outcome::Stopped(outcome::Counts {
                    entries: working.entries(),
                    scans,
                    screened,
                    hashed,
                    ..outcome::Counts::default()
                });
            }
            if !cliques.cliques().is_empty() {
                let clique_limit = working.entries().saturating_add(limit);
                match clique::CliquePass::remove_subsumed_auxiliary(
                    &mut working,
                    &cliques,
                    clique_limit,
                    pace,
                ) {
                    Ok(Some(())) => {
                        let _ = working.take_rewritten();
                    }
                    Ok(None) => {
                        return outcome::Outcome::Stopped(outcome::Counts {
                            entries: working.entries(),
                            scans,
                            screened,
                            hashed,
                            ..outcome::Counts::default()
                        });
                    }
                    Err(_) => return Stage::unchanged(&working, (screened, scans, hashed)),
                }
            }
            if mode == StageMode::CliqueCheckOnly && working.records().is_empty() {
                return Stage::unchanged(&working, (screened, scans, hashed));
            }
        }
        if self.dual_fix == settings::DualFix::On || mode == StageMode::ContractCheckOnly {
            match Stage::contract_for_columns(&mut working, limit, pace) {
                ContractOutcome::Done => {}
                ContractOutcome::Stopped => {
                    return outcome::Outcome::Stopped(outcome::Counts {
                        entries: working.entries(),
                        scans,
                        screened,
                        hashed,
                        ..outcome::Counts::default()
                    });
                }
                ContractOutcome::Contradiction => {
                    return Stage::unchanged(&working, (screened, scans, hashed));
                }
            }
            if mode == StageMode::ContractCheckOnly && working.records().is_empty() {
                return Stage::unchanged(&working, (screened, scans, hashed));
            }
        }
        for pass in [Pass::Dominated, Pass::Parallel, Pass::Again] {
            // The second dominated pass finds only what a merged run's summed box allows, so it
            // runs only after a merge.
            let merged = working
                .records()
                .iter()
                .any(|listed| matches!(listed, record::Record::Merged { .. }));
            if matches!(pass, Pass::Again) && !merged {
                continue;
            }
            // The view's reading is stepped as it is read, as the pass then steps its own; a stop
            // there keeps nothing, and what the view read counts.
            let view = match view::ranked::Ranked::new(&working, problem, pace) {
                Ok(view) => view,
                Err(read) => {
                    return outcome::Outcome::Stopped(outcome::Counts {
                        entries: working.entries().saturating_add(read),
                        scans,
                        screened,
                        hashed,
                        ..outcome::Counts::default()
                    });
                }
            };
            let viewed = view.entries();
            let left = room.map(|room| room.saturating_sub(scans));
            let cap = left.map_or(limit, |left| left.min(limit));
            let (found, read, compared) = match pass {
                Pass::Dominated | Pass::Again => dominated::Dominated::run(&view, cap, pace),
                Pass::Parallel => parallel::Parallel::run(&view, cap, pace),
            };
            let read = read.saturating_add(viewed);
            working.charge(read);
            scans = scans.saturating_add(compared);
            if left.is_some_and(|left| left < limit && compared >= left)
                || pace.did() != job::Verdict::Go
            {
                return outcome::Outcome::Stopped(outcome::Counts {
                    entries: working.entries(),
                    scans,
                    screened,
                    hashed,
                    ..outcome::Counts::default()
                });
            }
            if presolve::Presolve::apply(&mut working, &found).is_err() {
                return Stage::unchanged(&working, (screened, scans, hashed));
            }
        }
        let Some(emptied) = Stage::emptied(&working) else {
            return Stage::unchanged(&working, (screened, scans, hashed));
        };
        let found: Vec<transaction::Transaction> = emptied
            .into_iter()
            .map(|listed| {
                transaction::Transaction::new(
                    Vec::new(),
                    vec![transaction::Change::Remove(listed)],
                    1,
                )
            })
            .collect();
        if working.refused() > 0 || presolve::Presolve::apply(&mut working, &found).is_err() {
            return Stage::unchanged(&working, (screened, scans, hashed));
        }
        // Only a column held or merged by the passes makes a reduction: closing then also
        // removes the columns the problem already held at one value, as any reduction does.
        let held = working.records().iter().any(|listed| {
            matches!(
                listed,
                record::Record::Fixed {
                    fixing: record::Fixing::Dual | record::Fixing::Dominated,
                    ..
                } | record::Record::Merged { .. }
            )
        });
        if !held {
            return Stage::unchanged(&working, (screened, scans, hashed));
        }
        working.close();

        let Some((reduced, map, written)) = emit::Emit::run(problem, &working) else {
            return Stage::unchanged(&working, (screened, scans, hashed));
        };
        let counts = outcome::Counts {
            screened,
            hashed,
            ..presolve::Presolve::counts(
                problem,
                &reduced,
                &map,
                &working,
                dual_rounds,
                written,
                scans,
            )
        };
        let unchanged = Stage::unchanged(&working, (screened, scans, hashed));
        let postsolve = postsolve::Postsolve::new(map, working.into_records());

        // A family whose columns presolve kept always fits the reduced problem.
        match outcome::Reduced::new(reduced, postsolve, counts, problem.families()) {
            Some(reduced) => outcome::Outcome::Reduced(reduced),
            None => unchanged,
        }
    }

    fn unchanged(
        working: &working::Working,
        (screened, scans, hashed): (u64, u64, u64),
    ) -> outcome::Outcome {
        outcome::Outcome::Unchanged(outcome::Counts {
            entries: working.entries(),
            scans,
            screened,
            hashed,
            ..outcome::Counts::default()
        })
    }

    // The removable rows whose every column is at one value with at least one held there by the
    // passes, in row order; none when such a row's constant breaks it.
    fn emptied(working: &working::Working) -> Option<Vec<row::Id>> {
        let held: Vec<u32> = working
            .records()
            .iter()
            .filter_map(|listed| match listed {
                record::Record::Fixed { column, .. } | record::Record::Merged { column, .. } => {
                    Some(column.get())
                }
                record::Record::Tightened { .. }
                | record::Record::CliqueTightened { .. }
                | record::Record::ProbedTightened { .. }
                | record::Record::RowRemoved { .. }
                | record::Record::SideDropped { .. }
                | record::Record::CliqueSubsumedRemoved { .. }
                | record::Record::CliqueRowRemoved { .. }
                | record::Record::CliqueSideDropped { .. }
                | record::Record::RowScaled { .. }
                | record::Record::CoefficientTightened { .. }
                | record::Record::CliqueCoefficientTightened { .. }
                | record::Record::ProbedCoefficientTightened { .. }
                | record::Record::RowMerged { .. }
                | record::Record::ImpliedInteger { .. }
                | record::Record::Substituted { .. }
                | record::Record::BoundSubstituted { .. }
                | record::Record::ProbedSubstituted { .. }
                | record::Record::Joined { .. } => None,
            })
            .collect();
        let boxes = working.boxes();
        let opens = working.opens();
        let mut found = Vec::new();
        for slot in working.rows_of(&held) {
            let Some(listed) = working.rows().get(usize::try_from(slot).ok()?) else {
                continue;
            };
            let fixed = listed.terms().iter().all(|(column, _)| {
                usize::try_from(*column)
                    .ok()
                    .filter(|at| !open::Open::at(opens, *at).any())
                    .and_then(|at| boxes.get(at))
                    .is_some_and(|held| held.lower() == held.upper())
            });
            if listed.liveness() != liveness::Liveness::Live
                || listed.guard() != guard::Guard::Open
                || !fixed
            {
                continue;
            }
            match span::Span::over(listed.terms(), boxes, opens) {
                Some(span) if span.within(listed.lower(), listed.upper()) => {
                    found.push(row::Id::new(slot));
                }
                Some(_) | None => return None,
            }
        }

        Some(found)
    }

    // Live `Guard::Open` rows touching `fixed` whose exact activity span over the current boxes
    // stays within both sides (or one slack side of a strict `Between` row), so removing/dropping
    // them clears spurious locks for the next round.
    fn redundant(
        working: &working::Working,
        fixed: &[u32],
        pace: &mut job::Pace,
    ) -> (Vec<transaction::Transaction>, u64, bool) {
        let boxes = working.boxes();
        let opens = working.opens();
        let mut found = Vec::new();
        let mut read = 0_u64;
        for slot in working.rows_of(fixed) {
            let Some(listed) = usize::try_from(slot)
                .ok()
                .and_then(|at| working.rows().get(at))
            else {
                continue;
            };
            if listed.liveness() != liveness::Liveness::Live || listed.guard() != guard::Guard::Open
            {
                continue;
            }
            let entries = listed.entries();
            read = read.saturating_add(entries);
            if pace.step(tally::Tally::read(entries), entries.max(1)) != job::Verdict::Go {
                return (Vec::new(), read, true);
            }
            if let Some(span) = span::Span::over(listed.terms(), boxes, opens) {
                let row_id = row::Id::new(slot);
                if span.within(listed.lower(), listed.upper()) {
                    found.push(transaction::Transaction::new(
                        Vec::new(),
                        vec![transaction::Change::Remove(row_id)],
                        0,
                    ));
                } else if let (Some(lo), Some(hi)) = (listed.lower(), listed.upper())
                    && lo < hi
                {
                    if span.open().0 == 0 && span.least() >= lo {
                        found.push(transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::DropSide {
                                row: row_id,
                                side: record::Side::Lower,
                            }],
                            0,
                        ));
                    } else if span.open().1 == 0 && span.most() <= hi {
                        found.push(transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::DropSide {
                                row: row_id,
                                side: record::Side::Upper,
                            }],
                            0,
                        ));
                    }
                }
            }
        }

        (found, read, false)
    }

    // Bounded pre-Parallel row contraction: merges parallel open rows, eliminates unit-pivot
    // 2-variable equalities (`live.len() == 2`), and runs Clean/Activity over rewritten rows
    // before `Dominated -> Parallel -> Dominated(Again)` runs.
    fn contract_for_columns(
        working: &mut working::Working,
        limit: u64,
        pace: &mut job::Pace,
    ) -> ContractOutcome {
        let contract_limit = working.entries().saturating_add(limit);
        let nonzeros = working.live_nonzeros();
        let aux_nonzeros = (nonzeros / 32).min(16_384);
        let aux_loop_spec = budget::EffortSpec {
            min_floor: 2_048,
            nnz_multiplier: 1,
            hard_multiplier: 1,
            min_samples: 4,
            min_yield_milli: 2,
        };
        let aux_pass_spec = budget::EffortSpec {
            min_samples: 128,
            ..aux_loop_spec
        };
        let mut ctrl = budget::YieldController::with_spec(
            budget::PassKind::ColumnStage,
            aux_nonzeros,
            aux_loop_spec,
        );
        let mut dirty_rows: Vec<u32> = (0_u32..).take(working.rows().len()).collect();
        let mut run_parallel_rows = true;

        for _ in 0..Stage::MAX_SAFETY_ROUNDS {
            if working.entries() >= contract_limit
                || dirty_rows.is_empty()
                || !ctrl.status().allows_more()
            {
                break;
            }
            let round_before = working.entries();
            let mut merged_rows = Vec::new();
            if run_parallel_rows {
                let (found, scanned, status) = parallel_row::ParallelRow::run_within_spec(
                    &view::Primal::new(working),
                    aux_nonzeros,
                    aux_pass_spec,
                    pace,
                );
                working.charge(scanned);
                let mut before = working.entries();
                if status != job::Verdict::Go {
                    return ContractOutcome::Stopped;
                }
                match presolve::Presolve::apply_within(
                    working,
                    &found,
                    contract_limit,
                    &mut before,
                    pace,
                ) {
                    Ok(presolve::ApplyWithin::Done | presolve::ApplyWithin::LimitReached) => {}
                    Ok(presolve::ApplyWithin::PaceStopped) => return ContractOutcome::Stopped,
                    Err(_) => return ContractOutcome::Contradiction,
                }
                if !presolve::Presolve::meter_pace(working, &mut before, pace) {
                    return ContractOutcome::Stopped;
                }
                merged_rows = working.take_rewritten();
            }
            if working.entries() >= contract_limit {
                break;
            }
            let sub_queue = if merged_rows.is_empty() {
                dirty_rows.clone()
            } else {
                let mut combined = Vec::with_capacity(dirty_rows.len() + merged_rows.len());
                combined.extend_from_slice(&dirty_rows);
                combined.extend_from_slice(&merged_rows);
                combined.sort_unstable();
                combined.dedup();
                combined
            };
            if substitute::Substitute::run_unit_eq2_within_spec(
                working,
                &sub_queue,
                contract_limit,
                (aux_nonzeros, aux_pass_spec),
                pace,
            ) != job::Verdict::Go
            {
                return ContractOutcome::Stopped;
            }
            let sub_rows = working.take_rewritten();
            ctrl.record_item(working.entries().saturating_sub(round_before).max(1));
            ctrl.record_yield(
                budget::ReductionYield::RowElim,
                u64::try_from(merged_rows.len().saturating_add(sub_rows.len())).unwrap_or(0),
            );
            if merged_rows.is_empty() && sub_rows.is_empty() {
                break;
            }
            let mut act_queue = Vec::with_capacity(merged_rows.len() + sub_rows.len());
            act_queue.extend_from_slice(&merged_rows);
            act_queue.extend_from_slice(&sub_rows);
            act_queue.sort_unstable();
            act_queue.dedup();
            if act_queue.is_empty() || working.entries() >= contract_limit {
                break;
            }
            let mut before = working.entries();
            let clean_found = clean::Clean::run(&view::Primal::new(working), &act_queue);
            if presolve::Presolve::apply(working, &clean_found).is_err() {
                return ContractOutcome::Contradiction;
            }
            if !presolve::Presolve::meter_pace(working, &mut before, pace) {
                return ContractOutcome::Stopped;
            }
            let clean_rows = working.take_rewritten();
            let act_found = activity::Activity::run(&view::Primal::new(working), &act_queue);
            let Ok(narrowed) = presolve::Presolve::apply(working, &act_found) else {
                return ContractOutcome::Contradiction;
            };
            if !presolve::Presolve::meter_pace(working, &mut before, pace) {
                return ContractOutcome::Stopped;
            }
            ctrl.record_yield(
                budget::ReductionYield::Bound,
                u64::try_from(clean_rows.len().saturating_add(narrowed.len())).unwrap_or(0),
            );
            let mut next_dirty = working.rows_of(&narrowed);
            next_dirty.extend_from_slice(&merged_rows);
            next_dirty.extend_from_slice(&sub_rows);
            next_dirty.extend_from_slice(&clean_rows);
            next_dirty.sort_unstable();
            next_dirty.dedup();
            dirty_rows = next_dirty;
            run_parallel_rows = !dirty_rows.is_empty();
        }

        ContractOutcome::Done
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContractOutcome {
    Done,
    Stopped,
    Contradiction,
}

#[derive(Clone, Copy, Debug)]
enum Pass {
    Dominated,
    Parallel,
    Again,
}

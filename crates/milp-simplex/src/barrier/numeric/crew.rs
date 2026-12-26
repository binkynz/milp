//! Factorization of runs of panels side by side, then of the panels above them in turn.
//!
//! The updates of a panel add up in the order the panels below it were queued. A run logs the
//! panels it queues past its end and what each of its own took, and the logs are read back in
//! panel order. So neither the factor nor the clock can tell how the panels were divided, nor who
//! came first, even where the factorization stops part-way.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use milp_core::{clock, exec, util};

use crate::barrier::{board, kernel, numeric, symbolic, weighted};
use crate::session;

const SITE: &&str = &"barrier::numeric::crew";

/// Workers that share the factorizations over one pattern.
#[derive(Clone, Debug)]
pub(in crate::barrier) struct Crew {
    hands: board::Hands,
    plan: numeric::plan::Plan,
    // One for each run, from the first shared factorization on.
    sections: Vec<Section>,
}

/// The matrix to factor, held together with the workers.
#[derive(Clone, Copy)]
pub(in crate::barrier) struct Shared<'a> {
    pub(in crate::barrier) symbolic: &'a Arc<symbolic::Symbolic>,
    pub(in crate::barrier) matrix: &'a Arc<weighted::Weighted>,
    pub(in crate::barrier) weights: (&'a Arc<Vec<f64>>, f64),
}

impl<'a> Shared<'a> {
    fn input(self) -> numeric::Input<'a> {
        numeric::Input {
            symbolic: self.symbolic,
            matrix: self.matrix,
            weights: (self.weights.0, self.weights.1),
        }
    }
}

/// A run of panels with its part of the factor and its log.
#[derive(Clone, Debug)]
struct Section {
    panels: Range<usize>,
    store: numeric::Store,
    done: Vec<numeric::Done>,
    fault: Option<session::InvariantError>,
}

/// One shared factorization.
struct Job {
    symbolic: Arc<symbolic::Symbolic>,
    matrix: Arc<weighted::Weighted>,
    weights: (Arc<Vec<f64>>, f64),
    // The caller's as the factorization starts. A run that expires it alone does so in turn too.
    clock: clock::DetClock,
    sections: Vec<Mutex<Section>>,
    order: Vec<usize>,
    next: AtomicUsize,
    // First run that ends the factorization. Nobody reads the ones after it.
    last: AtomicUsize,
}

impl Crew {
    /// A crew of `hands`, or `None` if sharing a factorization does not shorten it.
    pub(in crate::barrier) fn new(
        symbolic: &symbolic::Symbolic,
        hands: &board::Hands,
    ) -> Result<Option<Crew>, session::InvariantError> {
        if hands.most() == exec::WorkerCount::ONE {
            return Ok(None);
        }
        let plan = numeric::plan::Plan::new(symbolic, hands.most())?;

        Ok(plan.map(|plan| Crew {
            hands: hands.clone(),
            plan,
            sections: Vec::new(),
        }))
    }

    /// Does what [`numeric::Factor::refactor`] does, and also goes through the panels in turn if
    /// nobody is there to share them.
    pub(in crate::barrier) fn refactor(
        &mut self,
        factor: &mut numeric::Factor,
        shared: Shared<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<numeric::Ended, session::InvariantError> {
        let input = shared.input();
        if !self.hands.any() {
            return factor.refactor(input.symbolic, input.matrix, input.weights, clock);
        }
        self.share(shared, clock)?;

        factor.start();
        let mut panel = 0;
        for section in &self.sections {
            for panel in panel..section.panels.start {
                let done = factor.whole.factor(input, panel)?;
                if let Some(ended) = factor.book(done, clock) {
                    return Ok(ended);
                }
            }
            for &done in &section.done {
                if let Some(ended) = factor.book(done, clock) {
                    return Ok(ended);
                }
            }
            section.settled()?;
            factor.whole.absorb(input.symbolic, &section.store)?;
            panel = section.panels.end;
        }
        for panel in panel..input.symbolic.panels().len().saturating_sub(1) {
            let done = factor.whole.factor(input, panel)?;
            if let Some(ended) = factor.book(done, clock) {
                return Ok(ended);
            }
        }
        Ok(numeric::Ended::Factored)
    }

    // Factors the runs. A shared task outlives any borrow, so they move into it and out again.
    fn share(
        &mut self,
        shared: Shared<'_>,
        clock: &clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let mut sections = std::mem::take(&mut self.sections);
        if sections.is_empty() {
            for run in &self.plan.runs {
                sections.push(Section::new(shared.symbolic, run.clone())?);
            }
        }
        let job = Arc::new(Job {
            symbolic: Arc::clone(shared.symbolic),
            matrix: Arc::clone(shared.matrix),
            weights: (Arc::clone(shared.weights.0), shared.weights.1),
            clock: clock.clone(),
            sections: sections.into_iter().map(Mutex::new).collect(),
            order: self.plan.order.clone(),
            next: AtomicUsize::new(0),
            last: AtomicUsize::new(usize::MAX),
        });
        let own = Arc::clone(&job);
        self.hands.run(move || own.work())?;

        let job = Arc::into_inner(job).ok_or(session::InvariantError { at: SITE })?;
        self.sections = job
            .sections
            .into_iter()
            .map(|section| section.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect();
        Ok(())
    }
}

impl Job {
    // Takes one run after the other until none is left.
    fn work(&self) {
        while let Some(&run) = self.order.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            if let Some(section) = self.sections.get(run) {
                util::lock_unpoisoned(section).factor(self, run);
            }
        }
    }
}

impl Section {
    fn new(
        symbolic: &symbolic::Symbolic,
        panels: Range<usize>,
    ) -> Result<Section, session::InvariantError> {
        let column = kernel::at(symbolic.panels(), panels.start, SITE)?;
        let end = kernel::at(symbolic.panels(), panels.end, SITE)?;
        let (entry, _) = symbolic.bounds(column)?;
        let (_, last) = symbolic.bounds(end - 1)?;

        Ok(Section {
            store: numeric::Store {
                panel: panels.start,
                column,
                entry,
                value: vec![0.0; last - entry],
                pivot: vec![1.0; end - column],
                queue: numeric::Queue::new(panels.len()),
                block: numeric::Block::new(symbolic.dimension()),
                own: Vec::with_capacity(symbolic::PANEL_WIDTH),
            },
            done: Vec::with_capacity(panels.len()),
            fault: None,
            panels,
        })
    }

    // Factors the panels up to the first that ends the factorization.
    fn factor(&mut self, job: &Job, run: usize) {
        let input = numeric::Input {
            symbolic: &job.symbolic,
            matrix: &job.matrix,
            weights: (&job.weights.0, job.weights.1),
        };
        let mut clock = job.clock.clone();
        self.store.queue.clear();
        self.done.clear();
        self.fault = None;
        for panel in self.panels.clone() {
            if job.last.load(Ordering::Relaxed) < run {
                return;
            }
            let ended = match self.store.factor(input, panel) {
                Ok(done) => {
                    self.done.push(done);
                    done.charge(&mut clock).is_some()
                }
                Err(fault) => {
                    self.fault = Some(fault);
                    true
                }
            };
            if ended {
                job.last.fetch_min(run, Ordering::Relaxed);
                return;
            }
        }
    }

    // Whether all panels are factored.
    fn settled(&self) -> Result<(), session::InvariantError> {
        match self.fault {
            Some(fault) => Err(fault),
            None if self.done.len() == self.panels.len() => Ok(()),
            None => Err(session::InvariantError { at: SITE }),
        }
    }
}

impl numeric::Store {
    // Takes over a finished run that lies within this one.
    fn absorb(
        &mut self,
        symbolic: &symbolic::Symbolic,
        run: &numeric::Store,
    ) -> Result<(), session::InvariantError> {
        copy(&mut self.value, run.entry - self.entry, &run.value)?;
        copy(&mut self.pivot, run.column - self.column, &run.pivot)?;
        for &(panel, used) in &run.queue.left {
            self.enlist(symbolic, panel, used)?;
        }
        Ok(())
    }
}

fn copy(into: &mut [f64], begin: usize, from: &[f64]) -> Result<(), session::InvariantError> {
    into.get_mut(begin..begin + from.len())
        .ok_or(session::InvariantError { at: SITE })?
        .copy_from_slice(from);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, exec};

    use crate::barrier::numeric::{self, crew, plan};
    use crate::barrier::{board, fixture, form, graph, problem, symbolic, weighted};
    use crate::session;

    struct System {
        symbolic: Arc<symbolic::Symbolic>,
        matrix: Arc<weighted::Weighted>,
        weights: Arc<Vec<f64>>,
        shift: f64,
    }

    // All that a factorization leaves behind, floats by their bits.
    #[derive(Debug, PartialEq, Eq)]
    struct Trace {
        ended: Result<numeric::Ended, session::InvariantError>,
        dependent: u32,
        spent: u64,
        stats: clock::UnweightedStats,
        // Of a finished factorization.
        value: Vec<u64>,
        pivot: Vec<u64>,
    }

    impl System {
        fn new(form: &form::Form, kept: &[bool], shift: f64) -> System {
            let mut clock = fixture::clock();
            let graph = graph::Graph::normal(&form.by_row, &form.by_column, kept, &mut clock)
                .unwrap()
                .unwrap();
            let order = fixture::order(&graph, &mut clock);
            let symbolic = fixture::symbolic(&graph, &order, &mut clock);
            // Spread as they are near an optimal vertex.
            let weights = (0..kept.len()).map(|at| 10.0_f64.powi((at % 13) as i32 - 6));

            System {
                matrix: Arc::new(
                    weighted::Weighted::new(&form.by_column, kept, &symbolic).unwrap(),
                ),
                symbolic: Arc::new(symbolic),
                weights: Arc::new(weights.collect()),
                shift,
            }
        }

        // Factors with `crew`, or in turn without one, up to `stop` sub-ticks.
        fn trace(&self, crew: Option<&mut crew::Crew>, stop: u64) -> Trace {
            let mut factor = numeric::Factor::new(&self.symbolic);
            let mut clock = fixture::clock();
            clock.record(clock::CounterFamily::Scan, 3);
            let mut frame = clock.push_stop_frame_sub_ticks(stop);
            let clock = frame.clock_mut();
            let shared = crew::Shared {
                symbolic: &self.symbolic,
                matrix: &self.matrix,
                weights: (&self.weights, self.shift),
            };
            let ended = match crew {
                Some(crew) => crew.refactor(&mut factor, shared, clock),
                None => {
                    let weights = (self.weights.as_slice(), self.shift);
                    factor.refactor(&self.symbolic, &self.matrix, weights, clock)
                }
            };
            let bits = |values: &[f64]| -> Vec<u64> {
                let whole = ended == Ok(numeric::Ended::Factored);
                let values = values.iter().filter(|_| whole);
                values.map(|value| value.to_bits()).collect()
            };

            Trace {
                value: bits(&factor.whole.value),
                pivot: bits(&factor.whole.pivot),
                dependent: factor.dependent(),
                spent: clock.spent_sub_ticks(),
                stats: clock.stats(),
                ended,
            }
        }

        // Crews that cut the tree finely to coarsely, whether that pays or not.
        fn crews(&self, hands: &board::Hands) -> Vec<crew::Crew> {
            let tree = plan::Tree::new(&self.symbolic).unwrap();
            let total = self.symbolic.work().iter().sum::<u64>();

            [0, 60, total / 64, total / 8, total / 2, total]
                .into_iter()
                .map(|grain| crew::Crew {
                    hands: hands.clone(),
                    plan: tree.cut(grain, hands.most()).unwrap(),
                    sections: Vec::new(),
                })
                .collect()
        }

        // Checks that no crew leaves another trace than going through the panels in turn.
        fn check(&self, stop: u64) -> Trace {
            let alone = self.trace(None, stop);
            let same = |hands: &board::Hands| {
                for mut crew in self.crews(hands) {
                    // The second time in the buffers of the first.
                    for _ in 0..2 {
                        let shared = self.trace(Some(&mut crew), stop);
                        assert!(shared == alone, "{hands:?}, {:?}", crew.plan);
                    }
                }
            };
            for execution in executions() {
                same(&board::Hands::Epochs(execution));
            }
            for count in [0, 1, 3, 7] {
                let workers = exec::WorkerCount::new(count + 1).unwrap();
                let ((), panicked) = fixture::beside(usize::from(count), |board| {
                    same(&board::Hands::Waiting(Arc::clone(board), workers));
                });
                assert_eq!(panicked, 0);
            }
            alone
        }
    }

    fn executions() -> Vec<exec::Execution> {
        let workers = |count| exec::WorkerCount::new(count).unwrap();
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers(3))).unwrap();
        let mut executions = vec![exec::Execution::Inline];
        for count in [1, 2, 4, 8] {
            executions.push(exec::Execution::Dedicated(workers(count)));
            executions.push(exec::Execution::Pool {
                pool: pool.clone(),
                workers: workers(count),
            });
        }
        executions
    }

    fn form(program: &fixture::Program) -> form::Form {
        let problem = problem::Problem::read(&program.model, program.objective).unwrap();

        form::Form::new(&problem, form::Pose::Primal).unwrap()
    }

    // Columns within `width` rows, so that the tree branches, and `dense` ones across all rows.
    fn banded(rows: usize, width: usize, dense: usize) -> form::Form {
        let planted = fixture::Planted {
            rows,
            columns: 2 * rows,
            dense,
            seed: 5,
        };
        form(&planted.banded(width))
    }

    fn all(form: &form::Form) -> Vec<bool> {
        vec![true; form.by_column.count() as usize]
    }

    #[test]
    fn trees_of_any_shape_factor_to_the_same_bits() {
        for (rows, width) in [
            (1, 1),
            (2, 1),
            (70, 70),
            (60, 1),
            (90, 3),
            (400, 6),
            (900, 14),
        ] {
            let form = banded(rows, width, 0);
            let system = System::new(&form, &all(&form), 1e-9);
            let trace = system.check(u64::MAX);

            assert_eq!(
                trace.ended,
                Ok(numeric::Ended::Factored),
                "{rows} by {width}"
            );
            assert_eq!(trace.pivot.len(), system.symbolic.dimension());
        }
    }

    #[test]
    fn a_matrix_without_rows_factors_to_nothing() {
        let form = form(&fixture::program(&[(Some(1), Some(4))], &[], &[2], 2));
        let trace = System::new(&form, &all(&form), 0.0).check(u64::MAX);

        assert_eq!(trace.ended, Ok(numeric::Ended::Factored));
        assert_eq!((trace.value.len(), trace.pivot.len()), (0, 0));
    }

    #[test]
    fn dependent_and_coupled_pivots_are_the_same() {
        let form = banded(300, 5, 3);
        let count = form.by_column.count();
        let kept: Vec<bool> = (0..count)
            .map(|column| form.by_column.length(column).unwrap() <= 20)
            .collect();
        assert!(kept.contains(&false));
        let mut system = System::new(&form, &kept, 0.0);
        let coupled = system.check(u64::MAX);
        assert_eq!(coupled.ended, Ok(numeric::Ended::Factored));

        // Without their weights, most columns leave the rows they alone cover empty.
        let weights = system.weights.iter().zip(&kept).enumerate();
        system.weights = Arc::new(
            weights
                .map(|(at, (weight, kept))| if *kept && at % 7 < 5 { 0.0 } else { *weight })
                .collect(),
        );
        let dependent = system.check(u64::MAX);
        assert_eq!(dependent.ended, Ok(numeric::Ended::Factored));
        assert!(dependent.dependent > 0, "{}", dependent.dependent);
    }

    #[test]
    fn a_frame_expires_at_the_same_panel() {
        let form = banded(250, 4, 0);
        let system = System::new(&form, &all(&form), 1e-9);
        let whole = system.trace(None, u64::MAX).spent;
        for part in 0..12 {
            let trace = system.check(whole * part / 12);
            assert_eq!(trace.ended, Ok(numeric::Ended::Expired), "{part}");
        }
    }

    #[test]
    fn an_overflow_ends_at_the_same_panel_wherever_it_is() {
        let form = banded(250, 4, 0);
        let mut system = System::new(&form, &all(&form), 1e-9);
        for at in [0, 101, 260, 499] {
            let sound = Arc::clone(&system.weights);
            *Arc::make_mut(&mut system.weights).get_mut(at).unwrap() = f64::INFINITY;
            let trace = system.check(u64::MAX);
            assert_eq!(trace.ended, Ok(numeric::Ended::Overflow), "{at}");
            system.weights = sound;
        }
    }

    #[test]
    fn a_fault_in_a_run_reaches_the_caller() {
        let form = banded(250, 4, 0);
        let mut system = System::new(&form, &all(&form), 1e-9);
        Arc::make_mut(&mut system.weights).truncate(300);
        let trace = system.check(u64::MAX);

        assert!(trace.ended.is_err());
    }

    // One worker needs the others to have come, or it does all by itself.
    #[test]
    fn workers_at_the_board_share_a_factorization() {
        let form = banded(400, 6, 0);
        let system = System::new(&form, &all(&form), 1e-9);
        let alone = system.trace(None, u64::MAX);
        for count in [0, 1, 3] {
            let ((), panicked) = fixture::beside(count, |board| {
                let workers = exec::WorkerCount::new(4).unwrap();
                let hands = board::Hands::Waiting(Arc::clone(board), workers);
                let mut crews = system.crews(&hands);
                let trace = system.trace(crews.last_mut(), u64::MAX);

                assert!(trace == alone);
                assert_eq!(crews.last().unwrap().sections.is_empty(), count == 0);
            });
            assert_eq!(panicked, 0);
        }
    }

    // The workers of an epoch must not wait for another one.
    #[test]
    fn a_crew_inside_an_epoch_works_alone() {
        let form = banded(400, 6, 0);
        let system = Arc::new(System::new(&form, &all(&form), 1e-9));
        let alone = system.trace(None, u64::MAX);
        for execution in executions() {
            let inner = (Arc::clone(&system), execution.clone());
            let task = move |_: clock::WorkerId| {
                let (system, execution) = &inner;
                let mut crews = system.crews(&board::Hands::Epochs(execution.clone()));
                let trace = system.trace(crews.last_mut(), u64::MAX);
                (trace, crews.last().unwrap().sections.is_empty())
            };
            let traces = execution.execute_epoch(exec::SolveId::new(7), None, task);
            for (trace, idle) in traces.unwrap() {
                assert!(trace == alone, "{execution:?}");
                assert!(idle, "{execution:?}");
            }
        }
    }
}

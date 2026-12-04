//! Build the caller's lowering, its copy and the search's presolve over the column stage's problem each once, and charge each build's reading to one reader, because every build of one lowering is the same and a build costs wall time that no work unit counts.

use std::cell::{Cell, OnceCell};
use std::rc::Rc;
use std::sync::Arc;

use milp_core::control::{self, job, work};
use milp_core::invariant;
use milp_core::model::problem;
use milp_core::presolve::{self, outcome, postsolve, settings};
use milp_core::space::{hold, method};

use crate::formation;

pub(crate) struct Ready<'b, L> {
    pub(crate) lowered: &'b Arc<L>,
    pub(crate) problem: Arc<problem::MipProblem>,
    pub(crate) stage: Arc<postsolve::Postsolve>,
    pub(crate) outer: Arc<postsolve::Postsolve>,
    pub(crate) read: method::Read,
}

pub(crate) struct Cache<'p, L> {
    input: CacheInput<'p, L>,
    cells: CacheCells<L>,
    job: Option<JobPace>,
}

impl<'p, L> Clone for Cache<'p, L> {
    fn clone(&self) -> Cache<'p, L> {
        Cache {
            input: self.input.clone(),
            cells: self.cells.clone(),
            job: self.job.clone(),
        }
    }
}

impl<'p, L: method::Emitted> Cache<'p, L> {
    pub(crate) fn new(
        lower: formation::Lower<'p, L>,
        stage: &formation::Stage<L>,
        presolve: settings::Settings,
        job: Option<(job::Job, work::Grain)>,
    ) -> Cache<'p, L> {
        Cache {
            input: CacheInput {
                seed: stage.seed().cloned(),
                lower,
                copy: stage.problem().cloned(),
                stage: stage.stage().map(|(problem, postsolve)| StagedPair {
                    problem: Arc::clone(problem),
                    postsolve: Arc::clone(postsolve),
                }),
                presolve,
            },
            cells: CacheCells {
                formed: Rc::new(OnceCell::new()),
                counted: Rc::new(Cell::new(false)),
                reduced: Rc::new(OnceCell::new()),
            },
            job: job.map(|(job, grain)| JobPace { job, grain }),
        }
    }

    // Whether the already-available lowering (`Stage::new`, `Stage::unstaged`, or an already
    // built `relaxation`) carries any lazy families, without forcing a deferred build.
    pub(crate) fn has_families(&self) -> bool {
        self.input
            .seed
            .as_ref()
            .is_some_and(|seed| !seed.problem().families().is_empty())
            || self.cells.formed.get().is_some_and(|formed| {
                formed
                    .as_ref()
                    .is_ok_and(|pair| !pair.problem.families().is_empty())
            })
    }

    // The lowering and the copy of its problem, built here on the first read, which charges no
    // one.
    pub(crate) fn relaxation(
        &self,
    ) -> Result<(&Arc<L>, &Arc<problem::MipProblem>), formation::Error> {
        let formed = self.cells.formed.get_or_init(|| {
            let lowered = match &self.input.seed {
                Some(seed) => Arc::clone(seed),
                None => (self.input.lower)()?,
            };
            // A copy, not the lowering's own problem: contiguous row allocation speeds subsequent
            // scans across members and post-member passes.
            let problem = match &self.input.copy {
                Some(copy) => Arc::clone(copy),
                None => Arc::new(lowered.problem().clone()),
            };
            Ok(FormedPair { lowered, problem })
        });

        match formed {
            Ok(pair) => Ok((&pair.lowered, &pair.problem)),
            Err(error) => Err(*error),
        }
    }

    // The problem the column stage left with its way back to the lowering's problem; the
    // lowering's own under the identity where the stage left it as it was.
    pub(crate) fn staged(
        &self,
    ) -> Result<(Arc<problem::MipProblem>, Arc<postsolve::Postsolve>), formation::Error> {
        let (_, problem) = self.relaxation()?;

        Ok(match &self.input.stage {
            Some(staged) => (Arc::clone(&staged.problem), Arc::clone(&staged.postsolve)),
            None => (
                Arc::clone(problem),
                Arc::new(postsolve::Postsolve::identity()),
            ),
        })
    }

    // The stage's problem under the identity, with the entries building the lowering read when
    // this reader is the first to form.
    pub(crate) fn own(&self) -> Result<Ready<'_, L>, formation::Error> {
        let (lowered, _, read) = self.formed()?;
        let (problem, stage) = self.staged()?;

        Ok(Ready {
            lowered,
            problem,
            stage,
            outer: Arc::new(postsolve::Postsolve::identity()),
            read: method::Read {
                entries: read,
                removed: 0,
            },
        })
    }

    // The lowering with the problem the search forms over and the ways back to the stage's
    // problem and from it to the lowering's; the entries building the lowering and presolving the
    // stage's problem read, each only for the reader that built it.
    pub(crate) fn reduced<D: hold::HoldLowering>(
        &self,
        domain: impl FnOnce(&Arc<L>, Arc<postsolve::Postsolve>) -> Result<D, invariant::Error>,
    ) -> Result<Ready<'_, L>, formation::Error> {
        if self.input.presolve.mode == settings::Mode::Off {
            return self.own();
        }
        let (lowered, _, read) = self.formed()?;
        let (staged, stage) = self.staged()?;
        let building = self.cells.reduced.get().is_none();
        let lowering = domain(lowered, Arc::clone(&stage))?;
        let reduced = self.cells.reduced.get_or_init(|| {
            let mut pace = self.job.as_ref().map(|pace| {
                job::Pace::new(Some(&pace.job), control::Point::PresolveRule, pace.grain)
            });
            let ran = presolve::Presolve::new(self.input.presolve).within(
                &staged,
                &lowering,
                pace.as_mut(),
            );
            let entries = ran.entries();
            match ran {
                outcome::Outcome::Reduced(reduced) => Reduced {
                    pair: Some(StagedPair {
                        problem: Arc::clone(reduced.problem()),
                        postsolve: Arc::clone(reduced.postsolve()),
                    }),
                    entries,
                    removed: reduced.counts().nonzeros,
                },
                outcome::Outcome::Unchanged(_) | outcome::Outcome::Stopped(_) => Reduced {
                    pair: Some(StagedPair {
                        problem: Arc::clone(&staged),
                        postsolve: Arc::new(postsolve::Postsolve::identity()),
                    }),
                    entries,
                    removed: 0,
                },
                outcome::Outcome::Infeasible(_) => Reduced {
                    pair: None,
                    entries,
                    removed: 0,
                },
            }
        });
        let Some(pair) = &reduced.pair else {
            return Err(formation::Error::Unreachable);
        };
        let entries = match building {
            true => read.saturating_add(reduced.entries),
            false => read,
        };

        Ok(Ready {
            lowered,
            problem: Arc::clone(&pair.problem),
            stage,
            outer: Arc::clone(&pair.postsolve),
            read: method::Read {
                entries,
                removed: reduced.removed,
            },
        })
    }

    // The search's problem and the two ways back as the last formation over them left them, read
    // without building or charging anything.
    #[cfg(feature = "testing")]
    pub(crate) fn layers(
        &self,
    ) -> Option<(
        Arc<problem::MipProblem>,
        Arc<postsolve::Postsolve>,
        Arc<postsolve::Postsolve>,
    )> {
        let pair = self.cells.formed.get()?.as_ref().ok()?;
        let (staged, stage) = match &self.input.stage {
            Some(staged) => (Arc::clone(&staged.problem), Arc::clone(&staged.postsolve)),
            None => (
                Arc::clone(&pair.problem),
                Arc::new(postsolve::Postsolve::identity()),
            ),
        };
        if self.input.presolve.mode == settings::Mode::Off {
            return Some((staged, stage, Arc::new(postsolve::Postsolve::identity())));
        }
        let reduced = self.cells.reduced.get()?.pair.as_ref()?;

        Some((
            Arc::clone(&reduced.problem),
            stage,
            Arc::clone(&reduced.postsolve),
        ))
    }

    fn formed(&self) -> Result<(&Arc<L>, &Arc<problem::MipProblem>, u64), formation::Error> {
        let (lowered, problem) = self.relaxation()?;
        let read = match self.cells.counted.replace(true) {
            false => lowered.read(),
            true => 0,
        };

        Ok((lowered, problem, read))
    }
}

struct FormedPair<L> {
    lowered: Arc<L>,
    problem: Arc<problem::MipProblem>,
}

#[derive(Clone)]
struct StagedPair {
    problem: Arc<problem::MipProblem>,
    postsolve: Arc<postsolve::Postsolve>,
}

struct Reduced {
    pair: Option<StagedPair>,
    entries: u64,
    removed: u64,
}

#[derive(Clone)]
struct JobPace {
    job: job::Job,
    grain: work::Grain,
}

struct CacheInput<'p, L> {
    seed: Option<Arc<L>>,
    lower: formation::Lower<'p, L>,
    copy: Option<Arc<problem::MipProblem>>,
    stage: Option<StagedPair>,
    presolve: settings::Settings,
}

impl<'p, L> Clone for CacheInput<'p, L> {
    fn clone(&self) -> CacheInput<'p, L> {
        CacheInput {
            seed: self.seed.clone(),
            lower: Rc::clone(&self.lower),
            copy: self.copy.clone(),
            stage: self.stage.clone(),
            presolve: self.presolve,
        }
    }
}

struct CacheCells<L> {
    formed: Rc<OnceCell<Result<FormedPair<L>, formation::Error>>>,
    counted: Rc<Cell<bool>>,
    reduced: Rc<OnceCell<Reduced>>,
}

impl<L> Clone for CacheCells<L> {
    fn clone(&self) -> CacheCells<L> {
        CacheCells {
            formed: Rc::clone(&self.formed),
            counted: Rc::clone(&self.counted),
            reduced: Rc::clone(&self.reduced),
        }
    }
}

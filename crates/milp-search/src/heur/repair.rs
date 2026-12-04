//! Resumable guide-driven breakout repair heuristic.
//!
//! # References
//!
//! - J. E. Beasley (1990). A Lagrangian heuristic for set-covering problems. Naval Research Logistics 37(1):151-164.
//! - A. Caprara, M. Fischetti, P. Toth (1999). A heuristic method for the set covering problem. Operations Research 47(5):730-743.
//! - P. Morris (1993). The breakout method for escaping from local minima. In Proc. AAAI-93, AAAI Press, pp. 40-45.

use std::sync::Arc;

use milp_core::control::{tally, work};
use milp_core::model::{level, problem};
use milp_core::space::hold;

use crate::heur::breakout::frame;
use crate::heur::{self, breakout, candidate, guide, improvement};

/// Resumable primal repair heuristic driven by a [`guide::Guide`] over a level's rows and caps.
///
/// Builds its reusable [`frame::Frame`] on the first call, initializes a [`breakout::Breakout`]
/// run from the guide's opened indicators, and advances by one grain per call. Intermediate
/// feasible points found before close-down finishes are queued and retrieved via [`Repair::take`].
#[derive(Clone, Debug)]
pub struct Repair {
    spec: RepairSpec,
    state: RepairState,
}

#[derive(Clone, Debug)]
struct RepairSpec {
    problem: Arc<problem::MipProblem>,
    limits: hold::Caps,
    level: level::Id,
    grain: work::Units,
    weights: work::Weights,
}

#[derive(Clone, Debug, Default)]
struct RepairState {
    frame: Option<Arc<frame::Frame>>,
    running: Option<Box<breakout::Breakout>>,
    found: Vec<candidate::Candidate>,
}

impl Repair {
    // The rounds are capped at this many readings of the problem's entries, and this many more.
    const ROUNDS: u64 = 8;
    const OFFSET: u64 = 1_000_000;

    /// Creates a guide-driven repair heuristic for `problem` on `level` under `limits`, stepping
    /// in units of `grain` priced by `weights`.
    pub fn new(
        problem: Arc<problem::MipProblem>,
        limits: hold::Caps,
        level: level::Id,
        grain: work::Units,
        weights: work::Weights,
    ) -> Repair {
        Repair {
            spec: RepairSpec {
                problem,
                limits,
                level,
                grain,
                weights,
            },
            state: RepairState::default(),
        }
    }

    /// Drains any intermediate feasible candidates discovered before close-down finished.
    pub fn take(&mut self) -> Vec<candidate::Candidate> {
        std::mem::take(&mut self.state.found)
    }

    // Entries read at the passes' weight, charged as entries at the repair's, and as set-up too
    // when `setup` says so.
    fn charge(&self, meter: &mut work::Meter, entries: u64, setup: bool) {
        let read = entries.saturating_mul(u64::from(self.spec.weights.polish_per_64))
            / u64::from(self.spec.weights.repair_per_64.max(1));
        let units = self.spec.weights.repair(read);
        let tally = match setup {
            true => tally::Tally::repair(read).add(tally::Tally::charged(units)),
            false => tally::Tally::repair(read),
        };
        meter.charge(units, tally);
    }

    // The frame every run of the level reads, and the entries building it read.
    fn frame(&self) -> (Arc<frame::Frame>, u64) {
        let (rows, columns) = (self.spec.limits.rows(), self.spec.limits.columns());
        let openers = crate::heur::coverdrop::CoverDrop::openers(&self.spec.problem, columns);
        let layout = Arc::new(improvement::Layout::new(
            Arc::clone(&self.spec.problem),
            rows,
            columns,
        ));
        let frame = Arc::new(frame::Frame::new(layout, openers));
        let read = frame.read();

        (frame, read)
    }

    // The run's repair over the frame from the guide's start, and the entries its start read.
    fn begin(
        &self,
        frame: Arc<frame::Frame>,
        guide: &guide::Guide,
    ) -> (Option<breakout::Breakout>, u64) {
        let entries = u64::try_from(
            self.spec
                .problem
                .rows()
                .iter()
                .map(|(_, row)| row.terms().len())
                .sum::<usize>(),
        )
        .unwrap_or(u64::MAX);
        let cap = entries
            .saturating_mul(Repair::ROUNDS)
            .saturating_add(Repair::OFFSET);
        let repair = start::Start::new(&frame, guide).point().and_then(|start| {
            breakout::Breakout::new(frame, self.spec.level, &start, cap, Some(guide.point()))
        });
        let touched = repair.as_ref().map_or(0, breakout::Breakout::touched);

        (repair, touched)
    }
}

impl heur::Heuristic for Repair {
    fn id(&self) -> heur::Id {
        heur::Id::new(0)
    }

    // Driven by its method between evaluations, never by the manager.
    fn when(&self) -> heur::Timing {
        heur::Timing::Polish
    }

    // It runs towards a level's first point; nothing reads this on its own route, where its
    // method drives it.
    fn purpose(&self) -> heur::Purpose {
        heur::Purpose::Start
    }

    fn advance(
        &mut self,
        view: &heur::View<'_>,
        meter: &mut work::Meter,
    ) -> heur::Step<Vec<candidate::Candidate>> {
        // The frame, on the level's first call, and each run's start, on the run's first, are
        // actions of their own, so no other action reads much more than a grain.
        if self.state.running.is_none() {
            let Some(guide) = view.guide() else {
                return heur::Step::Failed(heur::Failure::Unmet);
            };
            let Some(frame) = self.state.frame.as_ref().map(Arc::clone) else {
                let (frame, read) = self.frame();
                self.state.frame = Some(frame);
                self.charge(meter, read, true);
                return heur::Step::Yield;
            };
            let (repair, read) = self.begin(frame, guide);
            self.charge(meter, read, false);
            return match repair {
                Some(repair) => {
                    self.state.running = Some(Box::new(repair));
                    heur::Step::Yield
                }
                None => heur::Step::Failed(heur::Failure::Unmet),
            };
        }
        let bought = self.spec.grain.get().saturating_mul(64)
            / u64::from(self.spec.weights.polish_per_64.max(1));
        let Some(repair) = self.state.running.as_mut() else {
            return heur::Step::Failed(heur::Failure::Unmet);
        };
        let before = repair.touched();
        let ended = repair.advance(before.saturating_add(bought.max(1)));
        let read = repair.touched().saturating_sub(before);
        self.charge(meter, read, false);

        match ended {
            breakout::Ended::Paused => heur::Step::Yield,
            breakout::Ended::Found(found) => {
                self.state.found.push(found);
                heur::Step::Yield
            }
            breakout::Ended::Built(built) => {
                self.state.running = None;
                heur::Step::Done(vec![built])
            }
            breakout::Ended::Exhausted => {
                self.state.running = None;
                heur::Step::Failed(heur::Failure::Broken)
            }
        }
    }
}

pub(crate) mod start {
    use milp_core::space::point;
    use milp_simplex::bound;

    use crate::heur::breakout::frame;
    use crate::heur::guide;

    // The start: every column at the bottom of its box, then each indicator the guide's solution
    // opened, and each opening column its point puts above a small threshold, at one or more, and each
    // bound change in force applied; the repair puts it into its boxes.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Start<'s> {
        frame: &'s frame::Frame,
        guide: &'s guide::Guide,
    }

    impl<'s> Start<'s> {
        // An opening column the guide's point puts above this is one its subproblems opened.
        pub(crate) const THRESHOLD: f64 = 0.05;

        pub(crate) fn new(frame: &'s frame::Frame, guide: &'s guide::Guide) -> Start<'s> {
            Start { frame, guide }
        }

        // None when a value leaves i64.
        pub(crate) fn point(&self) -> Option<point::Point> {
            let lowest = self.frame.lowest()?;
            let mut values = lowest.values().to_vec();
            let opened = self
                .guide
                .standings()
                .iter()
                .filter(|(_, standing)| standing.opened() == guide::Openness::Open)
                .map(|(column, _)| *column)
                .chain(
                    self.frame
                        .openers()
                        .openers()
                        .iter()
                        .map(|opener| opener.column())
                        .filter(|column| {
                            self.guide
                                .point()
                                .value(*column)
                                .is_some_and(|value| value > Start::THRESHOLD)
                        }),
                );
            for column in opened {
                if let Some(value) = values.get_mut(column.slot()) {
                    *value = (*value).max(1);
                }
            }
            for change in self.guide.forced() {
                if let Some(value) = values.get_mut(change.column().slot()) {
                    *value = match change.side() {
                        bound::Side::Lower => (*value).max(change.value()),
                        bound::Side::Upper => (*value).min(change.value()),
                    };
                }
            }

            Some(point::Point::new(values))
        }
    }
}

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::level;
use milp_core::space::{hold, method, point};
use milp_core::testing::mixed;
use milp_search::state;
use milp_search::tree::{self, constants, holdout, settings};

use super::{domain, oracle};

// What a solve of a mixed program came to: its point's value at every level, none when no point
// meets the rows, the routes its nodes were reached by, the entries its trail recorded and the
// caps that lowered a bound or a range, and the working slices that paid setup with the largest
// such payment.
#[derive(Clone, Debug)]
pub struct Solved {
    pub values: Option<Vec<i128>>,
    pub routes: BTreeMap<String, u64>,
    pub trailed: u64,
    pub capped: u64,
    pub instalments: u64,
    pub largest: u64,
}

// The core solve of a mixed program through the shared state, level by level, each held at its
// value before the next, under the plunging and the held-out family's settings given, the grain
// and how the setup is taken.
#[derive(Clone, Debug)]
pub struct Run {
    mixed: mixed::Mixed,
    plunging: settings::Plunging,
    holdout: holdout::Settings,
    grain: work::Units,
    opening: settings::Opening,
    free: Vec<(usize, milp_simplex::bound::Side)>,
}

impl Run {
    pub fn new(
        mixed: mixed::Mixed,
        plunging: settings::Plunging,
        holdout: holdout::Settings,
    ) -> Run {
        Run {
            mixed,
            plunging,
            holdout,
            grain: work::Units::new(10_000),
            opening: settings::Opening::Whole,
            free: Vec::new(),
        }
    }

    // The same run over the program with these sides freed, each stated by a row of its own, so
    // the points and the answer are the program's.
    pub fn freed(self, free: Vec<(usize, milp_simplex::bound::Side)>) -> Run {
        Run { free, ..self }
    }

    // The same run in grains of this size, its setup taken as the opening says.
    pub fn opened(self, grain: work::Units, opening: settings::Opening) -> Run {
        Run {
            grain,
            opening,
            ..self
        }
    }

    pub fn solve(&self) -> Solved {
        let problem = Arc::new(match self.free.is_empty() {
            true => self.mixed.problem().unwrap(),
            false => self.mixed.freed(&self.free).unwrap(),
        });
        let oracle = match self.free.is_empty() {
            true => oracle::Oracle::new(self.mixed.clone()),
            false => oracle::Oracle::over(self.mixed.clone(), &problem),
        };
        let given = oracle.clone();
        let counted = oracle.clone();
        let form = move || {
            Ok(method::Formed::Ready(
                Arc::clone(&problem),
                given.clone(),
                method::Read::default(),
            ))
        };
        let slice = work::Units::new(100_000);
        let mut core = tree::Search::new(
            form,
            constants::Constants::new(
                families::Families::of(families::Mode::On),
                milp_core::cut::gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings {
                    lp: settings::Lp {
                        holdout: self.holdout,
                        ..settings::Lp::default()
                    },
                    frontier: settings::Frontier {
                        plunging: self.plunging,
                        ..settings::Frontier::default()
                    },
                    level: settings::Level {
                        opening: self.opening,
                        ..settings::Level::default()
                    },
                    ..settings::Settings::default()
                },
                work::Weights::default(),
                work::Grain::new(slice, self.grain),
                net::SafetyNet::Off,
            ),
        );
        let levels = self.mixed.objectives.len();
        let last = levels.saturating_sub(1);
        let mut shared = state::MipState::new(
            domain::Domain::new(oracle),
            level::View::new(level::Id::new(0), Run::position(0, last)),
            (),
        );

        let mut found = true;
        let (mut instalments, mut largest) = (0, 0);
        for place in 0..levels {
            let (paid, most) = Run::level(&mut core, &mut shared);
            instalments += paid;
            largest = largest.max(most);
            let Some(value) = shared.value() else {
                found = false;
                break;
            };
            if place < last {
                shared.hold(hold::Hold::new(level::Id::new(place as u32), value));
                shared.switch(level::View::new(
                    level::Id::new(place as u32 + 1),
                    Run::position(place + 1, last),
                ));
            }
        }

        let values = found
            .then(|| shared.incumbent())
            .flatten()
            .map(|incumbent| {
                let point: &point::Point = incumbent.witness();
                assert!(self.mixed.meets(point), "{point:?} meets {:?}", self.mixed);
                assert!(self.mixed.ruled(point), "{point:?} keeps {:?}", self.mixed);
                self.mixed.values(point.values())
            });
        Solved {
            values,
            routes: shared.domain().routes().clone(),
            trailed: shared.domain().trailed(),
            capped: counted.capped(),
            instalments,
            largest,
        }
    }

    fn position(place: usize, last: usize) -> level::Position {
        match place == last {
            true => level::Position::Last,
            false => level::Position::Earlier,
        }
    }

    // Runs the level to its end; returns the working slices that paid setup and the most one paid.
    fn level(
        core: &mut impl milp_core::space::method::Method<Witness = point::Point>,
        shared: &mut state::MipState<domain::Domain>,
    ) -> (u64, u64) {
        let (mut instalments, mut largest) = (0, 0);
        for _ in 0..100_000 {
            match core.advance(shared, work::Units::new(100_000)).unwrap() {
                method::Progress::Working { setup, .. } => {
                    instalments += u64::from(setup.get() > 0);
                    largest = largest.max(setup.get());
                }
                method::Progress::Finished { .. } => return (instalments, largest),
                method::Progress::Stopped { .. } => panic!("stopped with no safety net"),
            }
        }
        panic!("the level did not finish");
    }
}

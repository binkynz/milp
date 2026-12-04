use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::cut::families;
use milp_core::model::{level, value};
use milp_core::space::shared::Shared as _;
use milp_core::space::{change, fixing, hold, method, point, record, solution};
use milp_core::testing::mixed;
use milp_search::conflict;
use milp_search::state;
use milp_search::tree::propagate;
use milp_search::tree::{self, constants, settings};
use milp_simplex::bound;

use super::{domain, oracle};

// What a solve of a mixed program came to: its point's value at every level, none when no point
// meets the rows, the closings by site, the solve's tally, and the shared fixings in force when
// each level ended, with the limits held then.
#[derive(Clone, Debug)]
pub struct Solved {
    pub values: Option<Vec<i128>>,
    pub closed: BTreeMap<record::Site, u64>,
    pub tally: tally::Tally,
    pub fixings: Vec<(Vec<(usize, i128)>, Vec<fixing::Fixing>)>,
}

// The core solve of a mixed program through the shared state, level by level, each held at its
// value plus the tolerance given before the next, under the plunging, the cut mode, the learning
// and the store's propagators given; from a start point when one is given, and with a column
// fixed at the first level, where its cutoff holds, when one is given. With no grain every
// node's row sweep stops before its first row, so the store is what deduces at the nodes.
#[derive(Clone, Debug)]
pub struct Run {
    mixed: mixed::Mixed,
    plunging: settings::Plunging,
    cuts: families::Mode,
    learning: conflict::Settings,
    propagating: propagate::Settings,
    start: Option<Vec<i64>>,
    fixed: Option<(usize, i64)>,
    tolerance: i128,
    grain: work::Units,
}

impl Run {
    pub fn new(mixed: mixed::Mixed, propagating: propagate::Settings) -> Run {
        Run {
            mixed,
            plunging: settings::Plunging::Rule,
            cuts: families::Mode::On,
            learning: conflict::Settings::default(),
            propagating,
            start: None,
            fixed: None,
            tolerance: 0,
            grain: work::Units::new(10_000),
        }
    }

    pub fn plunging(self, plunging: settings::Plunging) -> Run {
        Run { plunging, ..self }
    }

    pub fn cuts(self, cuts: families::Mode) -> Run {
        Run { cuts, ..self }
    }

    // Everything the search learns from closed nodes on, or off.
    pub fn learning(self, switch: conflict::Switch) -> Run {
        Run {
            learning: conflict::Settings {
                proofs: switch,
                objective: switch,
                children: conflict::Children::Read,
                levels: conflict::Levels::Every,
                ..conflict::Settings::default()
            },
            ..self
        }
    }

    pub fn started(self, start: Vec<i64>) -> Run {
        Run {
            start: Some(start),
            ..self
        }
    }

    // An upper bound on a column, fixed in the shared state at the first level's cutoff.
    pub fn fixing(self, column: usize, upper: i64) -> Run {
        Run {
            fixed: Some((column, upper)),
            ..self
        }
    }

    pub fn tolerance(self, tolerance: i128) -> Run {
        Run { tolerance, ..self }
    }

    pub fn grain(self, grain: work::Units) -> Run {
        Run { grain, ..self }
    }

    pub fn solve(&self) -> Solved {
        let problem = Arc::new(self.mixed.problem().unwrap());
        let oracle = oracle::Oracle::new(self.mixed.clone());
        let given = oracle.clone();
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
                families::Families::of(self.cuts),
                milp_core::cut::gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings {
                    frontier: settings::Frontier {
                        plunging: self.plunging,
                        ..settings::Frontier::default()
                    },
                    propagation: settings::Propagation {
                        conflict: self.learning,
                        store: self.propagating,
                        ..settings::Propagation::default()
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
        let first = level::Id::new(0);
        let mut shared = state::MipState::new(
            domain::Domain::new(oracle.clone()),
            level::View::new(first, Run::position(0, last)),
            (),
        );
        if let Some(start) = &self.start {
            let point = point::Point::new(start.clone());
            let rank = oracle.ranked(&point, first);
            let _ = shared.offer(solution::Solution::new(
                point.clone(),
                rank.clone(),
                proof::Accepted::new(point, rank),
            ));
        }
        if let Some((column, upper)) = self.fixed {
            let at_cutoff = shared.at_cutoff();
            shared.fix(
                change::Change::new(
                    milp_core::model::column::Id::new(column as u32),
                    bound::Side::Upper,
                    upper,
                ),
                at_cutoff,
            );
        }

        let mut held: Vec<(usize, i128)> = Vec::new();
        let mut fixings = Vec::new();
        let mut found = true;
        for place in 0..levels {
            Run::level(&mut core, &mut shared);
            fixings.push((held.clone(), shared.fixings().fixings().to_vec()));
            let Some(value) = shared.value().and_then(value::Value::integral) else {
                found = false;
                break;
            };
            if place < last {
                let limit = value + self.tolerance;
                shared.hold(hold::Hold::new(
                    level::Id::new(place as u32),
                    value::Value::from(limit),
                ));
                held.push((place, limit));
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
                self.mixed.values(point.values())
            });
        Solved {
            values,
            closed: shared.domain().closed().clone(),
            tally: shared.domain().tally(),
            fixings,
        }
    }

    fn position(place: usize, last: usize) -> level::Position {
        match place == last {
            true => level::Position::Last,
            false => level::Position::Earlier,
        }
    }

    fn level(
        core: &mut impl milp_core::space::method::Method<Witness = point::Point>,
        shared: &mut state::MipState<domain::Domain>,
    ) {
        for _ in 0..100_000 {
            match core.advance(shared, work::Units::new(100_000)).unwrap() {
                method::Progress::Working { .. } => {}
                method::Progress::Finished { .. } => return,
                method::Progress::Stopped { .. } => panic!("stopped with no safety net"),
            }
        }
        panic!("the level did not finish");
    }
}

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::cut::{families, record};
use milp_core::model::{level, value};
use milp_core::space::record as core_record;
use milp_core::space::shared::Shared as _;
use milp_core::space::{change, hold, method, point, solution};
use milp_core::testing::mixed;
use milp_search::conflict;
use milp_search::state;
use milp_search::tree::{self, constants, settings};
use milp_simplex::bound;

use crate::{domain, learnt, oracle};

// What a solve of a mixed program came to: its point's value at every level, none when no point
// meets the rows, every row its conflict section committed, what each hold left in the section,
// the closings by site, the solve's tally, and the nonzeros the objective's reading had read by
// each level's end.
#[derive(Clone, Debug)]
pub struct Solved {
    pub values: Option<Vec<i128>>,
    pub point: Option<Vec<i64>>,
    pub learnt: Vec<learnt::Learnt>,
    pub holds: Vec<Vec<record::Conflict>>,
    pub closed: BTreeMap<core_record::Site, u64>,
    pub tally: tally::Tally,
    pub objective: Vec<u64>,
}

// The core solve of a mixed program through the shared state, level by level, each held at its
// value before the next, under the plunging, the cut mode and the learning given; from a start
// point when one is given, and with a column fixed at the first level, where its cutoff holds,
// when one is given.
#[derive(Clone, Debug)]
pub struct Run {
    mixed: mixed::Mixed,
    plunging: settings::Plunging,
    cuts: families::Mode,
    learning: conflict::Settings,
    start: Option<Vec<i64>>,
    fixed: Option<(usize, i64)>,
}

impl Run {
    pub fn new(mixed: mixed::Mixed, plunging: settings::Plunging, cuts: families::Mode) -> Run {
        Run {
            mixed,
            plunging,
            cuts,
            learning: conflict::Settings {
                proofs: conflict::Switch::On,
                objective: conflict::Switch::On,
                children: conflict::Children::Read,
                levels: conflict::Levels::Every,
                ..conflict::Settings::default()
            },
            start: None,
            fixed: None,
        }
    }

    pub fn learning(self, learning: conflict::Settings) -> Run {
        Run { learning, ..self }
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
                        ..settings::Propagation::default()
                    },
                    ..settings::Settings::default()
                },
                work::Weights::default(),
                work::Grain::new(slice, work::Units::new(10_000)),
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

        record::Record::start();
        let mut learnt = Vec::new();
        let mut held: Vec<(usize, i128)> = Vec::new();
        let mut found = true;
        let mut objective = Vec::new();
        for place in 0..levels {
            let cap = shared.value().and_then(value::Value::integral);
            Run::level(&mut core, &mut shared);
            let value = shared.value().and_then(value::Value::integral);
            objective.push(shared.domain().tally().objective_read());
            learnt.extend(
                record::Record::conflicts()
                    .into_iter()
                    .map(|conflict| learnt::Learnt {
                        conflict,
                        place,
                        held: held.clone(),
                        cap,
                        value,
                    }),
            );
            let Some(value) = value else {
                found = false;
                break;
            };
            if place < last {
                shared.hold(hold::Hold::new(
                    level::Id::new(place as u32),
                    value::Value::from(value),
                ));
                held.push((place, value));
                shared.switch(level::View::new(
                    level::Id::new(place as u32 + 1),
                    Run::position(place + 1, last),
                ));
            }
        }
        let holds = record::Record::holds();
        let _ = record::Record::take();

        let point = found
            .then(|| shared.incumbent())
            .flatten()
            .map(|incumbent| {
                let point: &point::Point = incumbent.witness();
                assert!(self.mixed.meets(point), "{point:?} meets {:?}", self.mixed);
                point.values().to_vec()
            });
        Solved {
            values: point.as_ref().map(|point| self.mixed.values(point)),
            point,
            learnt,
            holds,
            closed: shared.domain().closed().clone(),
            tally: shared.domain().tally(),
            objective,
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

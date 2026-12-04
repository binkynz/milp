use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::{families, record};
use milp_core::model::{level, value};
use milp_core::space::record as core_record;
use milp_core::space::{hold, method, point, solution};
use milp_search::conflict;
use milp_search::state;
use milp_search::tree::lowered;
use milp_search::tree::{self, constants, settings};

use crate::{capping, learnt, ranking, run, shadowed, tiered, uncapped};

// The core solve of a two-level pure integer program whose level rows are problem rows: from the
// point of the greatest first-level value as its incumbent, so the first level opens capped,
// that level to its end and held at its value, then the second, which opens capped at the
// incumbent's value there. What it came to, as a mixed program's solve gives it.
#[derive(Clone, Debug)]
pub struct Stepped {
    tiered: tiered::Tiered,
    plunging: settings::Plunging,
    cuts: families::Mode,
    learning: conflict::Settings,
}

impl Stepped {
    pub fn new(
        tiered: tiered::Tiered,
        plunging: settings::Plunging,
        cuts: families::Mode,
        learning: conflict::Settings,
    ) -> Stepped {
        Stepped {
            tiered,
            plunging,
            cuts,
            learning,
        }
    }

    // With the cap lowering the level's row, as its hold does.
    pub fn solve(&self) -> run::Solved {
        self.solved(capping::Capping::new(self.tiered.clone()))
    }

    // With a cap that lowers nothing.
    pub fn uncapped(&self) -> run::Solved {
        self.solved(uncapped::Uncapped::new(capping::Capping::new(
            self.tiered.clone(),
        )))
    }

    fn solved<O>(&self, oracle: O) -> run::Solved
    where
        O: lowered::Lowered<Witness = point::Point> + ranking::Ranking + 'static,
    {
        let problem = Arc::new(self.tiered.problem());
        let worst = capping::Capping::new(self.tiered.clone()).worst();
        let form = {
            let oracle = oracle.clone();
            move || {
                Ok(method::Formed::Ready(
                    Arc::clone(&problem),
                    oracle.clone(),
                    method::Read::default(),
                ))
            }
        };
        let slice = work::Units::new(u64::MAX / 4);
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
                work::Grain::new(slice, work::Units::new(2_000)),
                net::SafetyNet::Off,
            ),
        );
        let first = level::Id::new(0);
        let mut shared = state::MipState::new(
            shadowed::Domain::new(oracle.clone()),
            level::View::new(first, level::Position::Earlier),
            (),
        );
        let none = run::Solved {
            values: None,
            point: None,
            learnt: Vec::new(),
            holds: Vec::new(),
            closed: BTreeMap::new(),
            tally: Default::default(),
            objective: Vec::new(),
        };
        let Some(worst) = worst else {
            return none;
        };
        let rank = solution::Rank::new(Vec::<i128>::new(), Vec::new());
        let _ = shared.offer(solution::Solution::new(
            worst.clone(),
            rank.clone(),
            proof::Accepted::new(worst, rank),
        ));

        record::Record::start();
        let cap = shared.value().and_then(value::Value::integral);
        Stepped::level(&mut core, &mut shared, slice);
        let value = shared.value().and_then(value::Value::integral).unwrap();
        let mut learnt: Vec<learnt::Learnt> = record::Record::conflicts()
            .into_iter()
            .map(|conflict| learnt::Learnt {
                conflict,
                place: 0,
                held: Vec::new(),
                cap,
                value: Some(value),
            })
            .collect();
        shared.hold(hold::Hold::new(first, value::Value::from(value)));
        shared.switch(level::View::new(level::Id::new(1), level::Position::Last));
        let cap = shared.value().and_then(value::Value::integral);
        Stepped::level(&mut core, &mut shared, slice);
        let second = shared.value().and_then(value::Value::integral);
        learnt.extend(
            record::Record::conflicts()
                .into_iter()
                .map(|conflict| learnt::Learnt {
                    conflict,
                    place: 1,
                    held: vec![(0, value)],
                    cap,
                    value: second,
                }),
        );
        let holds = record::Record::holds();
        let _ = record::Record::take();

        let point: Vec<i64> = shared.incumbent().unwrap().witness().values().to_vec();
        let mut closed = BTreeMap::new();
        for event in &shared.domain().events {
            if let core_record::Event::Pruned(prune) = event {
                *closed.entry(prune.site).or_insert(0) += 1;
            }
        }
        run::Solved {
            values: Some(vec![value, second.unwrap()]),
            point: Some(point),
            learnt,
            holds,
            closed,
            tally: shared.domain().tally,
            objective: Vec::new(),
        }
    }

    fn level<O: ranking::Ranking>(
        core: &mut impl method::Method<Witness = point::Point>,
        shared: &mut state::MipState<shadowed::Domain<O>>,
        slice: work::Units,
    ) {
        match core.advance(shared, slice).unwrap() {
            method::Progress::Finished { spent, .. } => shared.charge(spent),
            other => panic!("{other:?} in one slice no budget ends"),
        }
    }
}

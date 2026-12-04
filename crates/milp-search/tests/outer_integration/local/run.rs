use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::{families, gomory};
use milp_core::model::{level, value};
use milp_core::space::method::Method as _;
use milp_core::space::{method, record};
use milp_search::state;
use milp_search::tree::{self, constants};

use super::{domain, instance, oracle};

// The core solve on one instance under the given cut settings, the standard families on unless
// given, in one slice no budget ends: the incumbent's value, the proven bound, every bound
// proved on the way, every event, the cuts appended and the work spent.
#[derive(Clone, Debug)]
pub struct Solved {
    pub value: Option<i128>,
    pub bound: Option<proof::Proven>,
    pub proved: Vec<(proof::Proven, Option<i128>)>,
    pub events: Vec<record::Event>,
    pub appended: u64,
    pub spent: work::Units,
}

impl Solved {
    // Whether every bound proved on the way holds at the best point: until the incumbent is the
    // best point, no bound passes its value and no problem with a point is proven to have none.
    // Past it, a bound proves only that nothing beats the incumbent.
    pub fn sound(&self, best: Option<i128>) -> bool {
        self.proved.iter().all(|(proved, found)| {
            *found == best && best.is_some()
                || match (proved, best) {
                    (proof::Proven::Bound(bound), Some(value)) => {
                        *bound <= value::Value::from(value)
                    }
                    (proof::Proven::Bound(_), None) => true,
                    (proof::Proven::Infeasible, best) => best.is_none(),
                }
        })
    }

    // Whether the bound proves the answer: at or past its value, or no point at all.
    pub fn closed(&self) -> bool {
        match (self.bound, self.value) {
            (Some(proof::Proven::Bound(bound)), Some(value)) => bound >= value::Value::from(value),
            (Some(proof::Proven::Infeasible), None) => true,
            _ => false,
        }
    }

    pub fn run(instance: &instance::Instance, cuts: milp_core::cut::settings::Settings) -> Solved {
        Solved::run_with(
            instance,
            (
                families::Families::of(families::Mode::On),
                gomory::settings::Settings::default(),
            ),
            cuts,
        )
    }

    // The same under the families and tableau settings given.
    pub fn run_with(
        instance: &instance::Instance,
        (families, tableau): (families::Families, gomory::settings::Settings),
        cuts: milp_core::cut::settings::Settings,
    ) -> Solved {
        let problem = Arc::new(instance.problem());
        let oracle = oracle::Oracle::new(instance.clone());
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
                families,
                tableau,
                cuts,
                milp_search::tree::settings::Settings::default(),
                work::Weights::default(),
                work::Grain::new(slice, work::Units::new(2_000)),
                net::SafetyNet::Off,
            ),
        );
        let mut shared = state::MipState::new(
            domain::Domain::new(oracle),
            level::View::new(level::Id::new(0), level::Position::Last),
            (),
        );

        match core.advance(&mut shared, slice).unwrap() {
            method::Progress::Finished { spent, .. } => {
                shared.charge(spent);
                let events = shared.domain().events.clone();
                let appended = events
                    .iter()
                    .map(|event| match event {
                        record::Event::Cut(cuts) => cuts.total(),
                        _ => 0,
                    })
                    .sum();
                Solved {
                    value: shared.value().and_then(value::Value::integral),
                    bound: shared.bound(),
                    proved: shared.domain().proved.clone(),
                    events,
                    appended,
                    spent,
                }
            }
            other => panic!("{other:?} in one slice no budget ends"),
        }
    }
}

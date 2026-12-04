use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::cut::families;
use milp_core::model::{level, value};
use milp_core::space::method::Method as _;
use milp_core::space::{method, record};
use milp_search::state;
use milp_search::tree::{self, constants, settings};

use super::{domain, instance, oracle, watch};

// The core solve on one instance with the standard root cut families, in one slice no budget
// ends, watched, with the shadow on or off: the incumbent's value, the proven bound, every
// event, the sum of every tally, the work spent, every proof the shadow read and the nodes at
// which its kept rows would have acted.
#[derive(Clone, Debug)]
pub struct Solved {
    pub value: Option<i128>,
    pub bound: Option<proof::Proven>,
    pub events: Vec<record::Event>,
    pub tally: tally::Tally,
    pub spent: work::Units,
    pub proved: Vec<watch::Proved>,
    pub stored: u64,
}

impl Solved {
    pub fn run(instance: &instance::Instance, shadowing: settings::Shadowing) -> Solved {
        let watch = watch::Watch::default();
        let (value, bound, record, spent) =
            tracing::subscriber::with_default(watch.clone(), || Solved::solve(instance, shadowing));

        Solved {
            value,
            bound,
            events: record.events,
            tally: record.tally,
            spent,
            proved: watch.proved(),
            stored: watch.stored(),
        }
    }

    fn solve(
        instance: &instance::Instance,
        shadowing: settings::Shadowing,
    ) -> (
        Option<i128>,
        Option<proof::Proven>,
        domain::Domain<oracle::Oracle>,
        work::Units,
    ) {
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
                families::Families::of(families::Mode::On),
                milp_core::cut::gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings {
                    propagation: settings::Propagation {
                        shadowing,
                        ..settings::Propagation::default()
                    },
                    ..settings::Settings::default()
                },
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
                (
                    shared.value().and_then(value::Value::integral),
                    shared.bound(),
                    shared.domain().clone(),
                    spent,
                )
            }
            other => panic!("{other:?} in one slice no budget ends"),
        }
    }
}

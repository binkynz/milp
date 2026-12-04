use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::{level, value};
use milp_core::space::method;
use milp_core::space::method::Method as _;
use milp_search::state;
use milp_search::tree::{self, constants, settings};

use super::{domain, instance, oracle};

// The core solve on one instance through the shared state, slice after slice until it finishes;
// what it ends with is the incumbent's value, or none with the level proved infeasible.
#[derive(Clone, Debug)]
pub struct Run {
    instance: instance::Instance,
    oracle: oracle::Oracle,
    removed: u64,
}

impl Run {
    pub fn new(instance: instance::Instance, oracle: oracle::Oracle) -> Run {
        Run {
            instance,
            oracle,
            removed: 0,
        }
    }

    // The same solve, with the caller saying it removed this many nonzeros before handing the
    // problem on.
    pub fn removing(self, removed: u64) -> Run {
        Run { removed, ..self }
    }

    pub fn solve(&self) -> (Option<i128>, Option<proof::Proven>) {
        let (value, bound, _) = self.worked();
        (value, bound)
    }

    // The solve as `solve` runs it, with the work its slices spent.
    pub fn worked(&self) -> (Option<i128>, Option<proof::Proven>, work::Units) {
        let problem = Arc::new(self.instance.problem());
        let oracle = self.oracle.clone();
        let removed = self.removed;
        let form = move || {
            Ok(method::Formed::Ready(
                Arc::clone(&problem),
                oracle.clone(),
                method::Read {
                    entries: 0,
                    removed,
                },
            ))
        };
        let slice = work::Units::new(100_000);
        let mut core = tree::Search::new(
            form,
            constants::Constants::new(
                families::Families::of(families::Mode::On),
                milp_core::cut::gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings::default(),
                work::Weights::default(),
                work::Grain::new(slice, work::Units::new(10_000)),
                net::SafetyNet::Off,
            ),
        );
        let mut shared = state::MipState::new(
            domain::Domain::new(self.oracle.clone()),
            level::View::new(level::Id::new(0), level::Position::Last),
            (),
        );

        let mut work = work::Units::new(0);
        for _ in 0..100_000 {
            match core.advance(&mut shared, slice).unwrap() {
                method::Progress::Working { spent, .. } => work = work.add(spent),
                method::Progress::Finished { spent, .. } => {
                    return (
                        shared.value().and_then(value::Value::integral),
                        shared.bound(),
                        work.add(spent),
                    );
                }
                method::Progress::Stopped { .. } => panic!("stopped with no safety net"),
            }
        }
        panic!("the search did not finish");
    }
}

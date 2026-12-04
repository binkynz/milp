use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::level;
use milp_core::space::method::Method as _;
use milp_core::space::{method, solution};
use milp_search::state;
use milp_search::tree::{self, constants, settings};

use super::{domain, instance, oracle};

// The core solve on one instance through the shared state, with the given root cut families,
// slice after slice until it finishes; what it ends with is the incumbent's rank, or none when no point meets
// the rows, and the level's proven bound.
#[derive(Clone, Debug)]
pub struct Run {
    instance: instance::Instance,
    oracle: oracle::Oracle,
    cuts: families::Families,
}

impl Run {
    pub fn new(
        instance: instance::Instance,
        oracle: oracle::Oracle,
        cuts: families::Families,
    ) -> Run {
        Run {
            instance,
            oracle,
            cuts,
        }
    }

    pub fn solve(&self) -> (Option<solution::Rank>, Option<proof::Proven>) {
        let problem = Arc::new(self.instance.problem());
        let oracle = self.oracle.clone();
        let form = move || {
            Ok(method::Formed::Ready(
                Arc::clone(&problem),
                oracle.clone(),
                method::Read::default(),
            ))
        };
        let slice = work::Units::new(100_000);
        let mut core = tree::Search::new(
            form,
            constants::Constants::new(
                self.cuts,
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

        for _ in 0..100_000 {
            match core.advance(&mut shared, slice).unwrap() {
                method::Progress::Working { .. } => {}
                method::Progress::Finished { .. } => {
                    let rank = shared.incumbent().map(|incumbent| incumbent.rank().clone());
                    return (rank, shared.bound());
                }
                method::Progress::Stopped { .. } => panic!("stopped with no safety net"),
            }
        }
        panic!("the search did not finish");
    }
}

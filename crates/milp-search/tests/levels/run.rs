use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::level;
use milp_core::space::{hold, method, point, solution};
use milp_search::state;
use milp_search::tree::{self, constants, settings};

use crate::{domain, instance, oracle};

// The core solve on one instance through the shared state, from the point of the greatest
// first-level value as its incumbent, its first level to the end, that level held at its value,
// then its second level: the point it ends with, none when no point meets the rows, and the
// second level's proven bound.
#[derive(Clone, Debug)]
pub struct Run {
    instance: instance::Instance,
    oracle: oracle::Oracle,
    cuts: families::Families,
    tableau: milp_core::cut::gomory::settings::Settings,
    pool: milp_core::cut::settings::Settings,
}

impl Run {
    pub fn new(
        instance: instance::Instance,
        oracle: oracle::Oracle,
        cuts: families::Families,
        pool: milp_core::cut::settings::Settings,
    ) -> Run {
        Run {
            instance,
            oracle,
            cuts,
            tableau: milp_core::cut::gomory::settings::Settings::default(),
            pool,
        }
    }

    // The same run under the tableau settings given.
    pub fn with_tableau(self, tableau: milp_core::cut::gomory::settings::Settings) -> Run {
        Run { tableau, ..self }
    }

    pub fn solve(&self) -> (Option<point::Point>, Option<proof::Proven>) {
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
                self.tableau,
                self.pool,
                settings::Settings::default(),
                work::Weights::default(),
                work::Grain::new(slice, work::Units::new(10_000)),
                net::SafetyNet::Off,
            ),
        );
        let first = level::Id::new(0);
        let mut shared = state::MipState::new(
            domain::Domain::new(self.oracle.clone()),
            level::View::new(first, level::Position::Earlier),
            (),
        );
        if let Some(point) = self.oracle.worst() {
            let rank = solution::Rank::new(Vec::<i128>::new(), Vec::new());
            let _ = shared.offer(solution::Solution::new(
                point.clone(),
                rank.clone(),
                proof::Accepted::new(point, rank),
            ));
        }

        Run::level(&mut core, &mut shared);
        let Some(value) = shared.value() else {
            return (None, shared.bound());
        };
        shared.hold(hold::Hold::new(first, value));
        shared.switch(level::View::new(level::Id::new(1), level::Position::Last));
        Run::level(&mut core, &mut shared);

        let point = shared
            .incumbent()
            .map(|incumbent| incumbent.witness().clone());
        (point, shared.bound())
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

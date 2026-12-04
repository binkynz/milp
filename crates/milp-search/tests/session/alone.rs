use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::problem;
use milp_core::space::method;
use milp_search::formation;
use milp_search::ledger::kept;
use milp_search::member::Member as _;
use milp_search::member::search;
use milp_search::tree::{constants, settings};

use crate::{fixture, oracle, recorder};

pub type Search =
    search::Search<'static, formation::Layered<oracle::Oracle>, kept::Kept<recorder::Recorder>>;

// The search alone on a program's first level, formed through the pipeline as a portfolio forms
// it, under these families, search settings and grain, with the state it reports to.
pub struct Alone {
    pub search: Search,
    pub shared: fixture::State,
}

impl Alone {
    pub fn new(
        problem: &Arc<problem::MipProblem>,
        families: families::Families,
        settings: settings::Settings,
        grain: work::Units,
    ) -> Alone {
        let calibrated = milp_search::settings::Settings::default();
        let constants = constants::Constants::new(
            families,
            milp_core::cut::gomory::settings::Settings::default(),
            milp_core::cut::settings::Settings::default(),
            settings,
            work::Weights::default(),
            work::Grain::new(grain, grain),
            net::SafetyNet::Off,
        );
        let pipeline = fixture::pipeline(problem, calibrated.presolve);

        Alone {
            search: search::Search::new(pipeline.search(), constants, None, None),
            shared: fixture::state(problem),
        }
    }

    pub fn advance(&mut self, slice: u64) -> method::Progress {
        self.search
            .advance(&mut self.shared, work::Units::new(slice))
            .unwrap()
    }
}

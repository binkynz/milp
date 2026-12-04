use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::cut::{families, gomory};
use milp_core::model::{level, value};
use milp_core::space::method::Method as _;
use milp_core::space::{method, record};
use milp_search::state;
use milp_search::tree::{self, constants, settings};

use super::{domain, instance, oracle, watch};

// The core solve on one instance under the given root cut families and tableau settings, in one
// slice no budget ends, watched: the incumbent's value, the proven bound, every event, the sum
// of every tally, the work spent and each progress check.
#[derive(Clone, Debug)]
pub struct Solved {
    pub value: Option<i128>,
    pub bound: Option<proof::Proven>,
    pub events: Vec<record::Event>,
    pub tally: tally::Tally,
    pub spent: work::Units,
    pub tried: Vec<watch::Tried>,
}

impl Solved {
    pub fn kept(&self) -> bool {
        self.events
            .iter()
            .any(|event| matches!(event, record::Event::Cut(cuts) if cuts.gomory() > 0))
    }

    pub fn run(
        instance: &instance::Instance,
        cuts: families::Families,
        gomory: gomory::settings::Settings,
    ) -> Solved {
        let watch = watch::Watch::default();
        let (value, bound, record, spent) =
            tracing::subscriber::with_default(watch.clone(), || {
                Solved::solve(instance, cuts, gomory)
            });

        Solved {
            value,
            bound,
            events: record.events,
            tally: record.tally,
            spent,
            tried: watch.tried(),
        }
    }

    fn solve(
        instance: &instance::Instance,
        cuts: families::Families,
        gomory: gomory::settings::Settings,
    ) -> (
        Option<i128>,
        Option<proof::Proven>,
        domain::Domain,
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
                cuts,
                gomory,
                milp_core::cut::settings::Settings::default(),
                settings::Settings::default(),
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

use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::cut::{families, gomory};
use milp_core::model::{level, value};
use milp_core::space::method::Method as _;
use milp_core::space::{method, point};
use milp_search::state;
use milp_search::tree::{self, constants, settings};

use super::{domain, instance, oracle};

// The core solve on one instance with the standard root cuts, one action a slice: at every
// slice's end what the slice reported, the root point the search lends and whether the level was
// still undecided, and the answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Lent {
    pub slices: Vec<(String, Option<point::Relaxed>, bool)>,
    pub value: Option<i128>,
}

impl Lent {
    pub fn run(instance: &instance::Instance, lend: settings::Lend) -> Lent {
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
        let slice = work::Units::new(1);
        let mut core = tree::Search::new(
            form,
            constants::Constants::new(
                families::Families::of(families::Mode::On),
                gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings {
                    level: settings::Level {
                        lend,
                        ..settings::Level::default()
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
            domain::Domain::new(oracle),
            level::View::new(first, level::Position::Last),
            (),
        );

        let mut slices = Vec::new();
        for _ in 0..100_000 {
            let progress = core.advance(&mut shared, slice).unwrap();
            let undecided = milp_core::space::shared::Shared::open(&shared);
            slices.push((
                format!("{progress:?}"),
                core.root_point(first, undecided),
                undecided,
            ));
            match progress {
                method::Progress::Working { .. } => {}
                method::Progress::Finished { .. } => {
                    return Lent {
                        slices,
                        value: shared.value().and_then(value::Value::integral),
                    };
                }
                method::Progress::Stopped { .. } => panic!("stopped with no safety net"),
            }
        }
        panic!("the level did not finish");
    }
}

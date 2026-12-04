use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::{level, value};
use milp_core::space::{hold, method, point, solution};
use milp_search::state;
use milp_search::tree::{self, constants, settings};

use super::{capping, domain, emptied, tiered, watch};

// The core solve of a two-level instance with the shadow on, watched: from the point of the
// greatest first-level value as its incumbent, so the first level opens capped, its first level
// to the end, that level held at its value, then its second level, which opens capped at the
// incumbent's value there. Every proof and emptied line the shadow read, and the value the first
// level was held at, none when no point meets the rows.
#[derive(Clone, Debug)]
pub struct Stepped {
    pub held: Option<i128>,
    pub proved: Vec<watch::Proved>,
    pub emptied: Vec<emptied::Emptied>,
}

impl Stepped {
    pub fn run(tiered: &tiered::Tiered, cuts: families::Mode) -> Stepped {
        let watch = watch::Watch::default();
        let held =
            tracing::subscriber::with_default(watch.clone(), || Stepped::solve(tiered, cuts));

        Stepped {
            held,
            proved: watch.proved(),
            emptied: watch.emptied(),
        }
    }

    fn solve(tiered: &tiered::Tiered, cuts: families::Mode) -> Option<i128> {
        let problem = Arc::new(tiered.problem());
        let oracle = capping::Capping::new(tiered.clone());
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
                families::Families::of(cuts),
                milp_core::cut::gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings {
                    diving: settings::Diving {
                        budget: work::Units::new(0),
                        ..settings::Diving::default()
                    },
                    propagation: settings::Propagation {
                        shadowing: settings::Shadowing::On,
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
            domain::Domain::new(oracle.clone()),
            level::View::new(first, level::Position::Earlier),
            (),
        );
        let worst = oracle.worst()?;
        let rank = solution::Rank::new(Vec::<i128>::new(), Vec::new());
        let _ = shared.offer(solution::Solution::new(
            worst.clone(),
            rank.clone(),
            proof::Accepted::new(worst, rank),
        ));

        Stepped::level(&mut core, &mut shared, slice);
        let value = shared.value()?.integral()?;
        shared.hold(hold::Hold::new(first, value::Value::from(value)));
        shared.switch(level::View::new(level::Id::new(1), level::Position::Last));
        Stepped::level(&mut core, &mut shared, slice);

        Some(value)
    }

    fn level(
        core: &mut impl method::Method<Witness = point::Point>,
        shared: &mut state::MipState<domain::Domain<capping::Capping>>,
        slice: work::Units,
    ) {
        match core.advance(shared, slice).unwrap() {
            method::Progress::Finished { spent, .. } => shared.charge(spent),
            other => panic!("{other:?} in one slice no budget ends"),
        }
    }
}

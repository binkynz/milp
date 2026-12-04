// A family's row the engine refuses because no point of the node's boxes meets it: the program
// min −100·x + s − 3·y with x fixed at one by its box, s in [0, 4] and s + y ≤ 6, and a charge
// of five on x that s must pay. The family rejects the node's point and states s ≥ 5·x, which no
// point of those boxes meets, so no point the problem accepts lies in the node: the node is
// pruned and the level ends proved infeasible, where the node once stood refused at a fixed box
// and the search ended in an invariant error with nothing claimed.

use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, priority, problem};
use milp_core::space::method::Method as _;
use milp_core::space::{lazy, method};
use milp_core::testing::charge;
use milp_search::state;
use milp_search::tree::{self, constants, settings};
use milp_simplex::{column, row};

use crate::unentered::plain;

fn problem() -> problem::MipProblem {
    let mut built = builder::Builder::new();
    let [x, s, y] = [0, 1, 2].map(core_column::Id::new);
    built
        .column(
            column::Bounds::new(1, 1).unwrap(),
            core_column::Integrality::Integer,
        )
        .unwrap();
    for upper in [4, 10] {
        built
            .column(
                column::Bounds::new(0, upper).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
    }
    built
        .row(
            vec![(s, 1), (y, 1)],
            row::Range::AtMost(6),
            core_row::Origin::Model(core_row::Tag::new(0)),
        )
        .unwrap();
    let objective = built.objective(vec![(x, -100), (s, 1), (y, -3)]).unwrap();
    built
        .level(level::Level::new(
            objective,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    built
        .priorities(vec![Some(priority::Class::new(0)); 3], None)
        .unwrap();
    let family: Arc<dyn lazy::LazyFamily + Send + Sync> =
        Arc::new(charge::Charge::new(lazy::Id::new(0), vec![x], s, vec![0, 5]).unwrap());

    built
        .build()
        .with_families(lazy::Families::new(vec![family]))
        .unwrap()
}

#[test]
fn a_family_row_no_point_of_the_node_s_boxes_meets_prunes_the_node() {
    let problem = Arc::new(problem());
    let form = move || {
        Ok(method::Formed::Ready(
            Arc::clone(&problem),
            plain::Plain::default(),
            method::Read::default(),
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
        plain::Plain::default(),
        level::View::new(level::Id::new(0), level::Position::Last),
        (),
    );

    for _ in 0..10_000 {
        match core.advance(&mut shared, slice) {
            Ok(method::Progress::Working { .. }) => {}
            Ok(method::Progress::Finished { .. }) => {
                assert_eq!(shared.value(), None);
                assert_eq!(shared.bound(), Some(proof::Proven::Infeasible));
                return;
            }
            other => panic!("{other:?}"),
        }
    }
    panic!("the search did not finish");
}

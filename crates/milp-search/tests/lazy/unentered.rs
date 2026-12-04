// A family whose row no engine row can hold, at a node whose integer column is fixed while the
// family's owned column is continuous: the node's point is rejected, its completion meets no
// row, and nothing enters the engine. The box still holds a point the family allows, so the
// node may not close as a refused one: the node ends in an invariant error, which leaves the
// level at its bound with nothing claimed, where closing it would have claimed the other
// branch's value of −18 against the true −98.

pub(crate) mod plain;
mod unrepresentable;

use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, priority, problem, value};
use milp_core::space::method::Method as _;
use milp_core::space::{lazy, method};
use milp_search::state;
use milp_search::tree::{self, constants, settings};
use milp_simplex::{column, row};

fn problem(stating: bool) -> problem::MipProblem {
    let mut built = builder::Builder::new();
    let [x, s, y] = [0, 1, 2].map(core_column::Id::new);
    built
        .column(
            column::Bounds::new(0, 1).unwrap(),
            core_column::Integrality::Integer,
        )
        .unwrap();
    for upper in [plain::Plain::WIDE, 10] {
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
        Arc::new(unrepresentable::Unrepresentable::new(x, s, stating));

    built
        .build()
        .with_families(lazy::Families::new(vec![family]))
        .unwrap()
}

#[test]
fn a_rejection_no_row_enters_at_a_fixed_box_claims_nothing() {
    // The least value the family allows: x at one, s at its charge of five, y at one.
    let best = [[1, 5, 1], [1, 0, 6], [0, 0, 6]]
        .map(|values| plain::Plain::value(&milp_core::space::point::Point::new(values.to_vec())));
    assert_eq!(best, [Some(-98), Some(-118), Some(-18)]);

    unclaimed(problem(true));
}

// A family that rejects a node's own point with no row is as one whose rows do not enter.
#[test]
fn a_rejection_with_no_row_claims_nothing() {
    unclaimed(problem(false));
}

// The core solve ends, at its bound or in an error, with no incumbent and no bound above the
// least value the family allows.
fn unclaimed(problem: problem::MipProblem) {
    let problem = Arc::new(problem);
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
            Ok(method::Progress::Finished { .. }) | Err(_) => {
                assert_eq!(shared.value(), None);
                assert!(
                    shared.bound() <= Some(proof::Proven::Bound(value::Value::from(-98))),
                    "{:?}",
                    shared.bound()
                );
                return;
            }
            Ok(stopped) => panic!("{stopped:?}"),
        }
    }
    panic!("the search did not finish");
}

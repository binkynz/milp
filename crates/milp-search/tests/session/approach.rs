use milp_core::lp::column as lp_column;
use milp_core::lp::{self, change};
use milp_core::model::column;
use milp_core::space::record;
use milp_search::node::{self, bound, warm};
use milp_search::tree::approach;
use milp_simplex::{bound as engine_bound, outcome};

use crate::{formed, hand};

fn solved(lp: &mut lp::NodeLp) {
    let solved = formed::Formed::solve(lp);
    assert!(matches!(solved, outcome::Outcome::Optimal(_)), "{solved:?}");
}

// The root of the two-row program solved, its state held, and a branching on its first integer
// column: the up child plunged into and solved, the down child left as the sibling.
struct Plunged {
    lp: lp::NodeLp,
    root: lp::Mark,
    hold: milp_simplex::hot::Hold,
    column: lp_column::Id,
    down: node::Node,
}

impl Plunged {
    fn new() -> Plunged {
        let mut formed = formed::Formed::new(hand::Hand::two_rows());
        formed.activate();
        let mut lp = formed.lp;
        let root = lp.mark();
        solved(&mut lp);

        let basis = warm::Warm::new(
            lp.keep(milp_simplex::basis::Weights::Keep),
            warm::Id::new(0, 0),
        );
        let (_, engine) = lp.parts();
        let hold = engine.hold();
        let column = lp
            .formulation()
            .map()
            .columns()
            .find(|(_, integrality)| *integrality == column::Integrality::Integer)
            .map(|(id, _)| id)
            .unwrap();
        let parent = node::Node::root(bound::Bound::Unknown, 0);
        let ancestors = parent.lineage().fork();
        let up = parent.child(
            change::Change::new(column, engine_bound::Side::Lower, 1),
            &basis,
            &ancestors,
            bound::Bound::Unknown,
            1,
            None,
        );
        let down = parent.child(
            change::Change::new(column, engine_bound::Side::Upper, 0),
            &basis,
            &ancestors,
            bound::Bound::Unknown,
            2,
            None,
        );

        let plunged = approach::Approach::Plunge
            .arrive(&mut lp, root, &up)
            .unwrap();
        assert_eq!(plunged, (record::Route::Plunge, lp::Arrival::Ready));
        solved(&mut lp);

        Plunged {
            lp,
            root,
            hold,
            column,
            down,
        }
    }

    fn upper(&self) -> i64 {
        self.lp
            .engine()
            .bounds(engine_bound::Target::Column(self.column.column()))
            .unwrap()
            .upper()
    }

    fn refactors(&self) -> u64 {
        self.lp.engine().counters().rebuilds.refactors
    }
}

#[test]
fn a_sibling_resumes_its_parents_held_state_without_refactorising() {
    let mut plunged = Plunged::new();
    let refactors = plunged.refactors();
    let sibling = approach::Approach::Sibling {
        parent: plunged.root,
        hold: plunged.hold,
    };

    let arrived = sibling
        .arrive(&mut plunged.lp, plunged.root, &plunged.down)
        .unwrap();

    assert_eq!(arrived, (record::Route::Resume, lp::Arrival::Ready));
    assert_eq!(plunged.refactors(), refactors);
    assert_eq!(plunged.upper(), 0);
}

#[test]
fn a_sibling_whose_hold_was_overwritten_jumps_instead() {
    let mut plunged = Plunged::new();
    let (_, engine) = plunged.lp.parts();
    let _ = engine.hold();
    let sibling = approach::Approach::Sibling {
        parent: plunged.root,
        hold: plunged.hold,
    };

    let arrived = sibling
        .arrive(&mut plunged.lp, plunged.root, &plunged.down)
        .unwrap();

    assert_eq!(arrived, (record::Route::Fallback, lp::Arrival::Ready));
    assert_eq!(plunged.upper(), 0);
}

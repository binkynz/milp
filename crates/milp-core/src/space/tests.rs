//! Unit tests for scopes, ranks, and lazy families.

use std::sync::Arc;

use milp_exact::Rational;

use super::hold::{Hold, HoldId, HoldRule};
use super::lazy::{Families, Family, Locks, Verdict};
use super::node::Ancestry;
use super::validity::{HoldValidity, Premise};
use super::{Error, LevelId, Rank};
use crate::clock::Ops;
use crate::coord::{CutId, FamilyId, NodeId, ObjectiveId, OrigCol, OrigRow};
use crate::domain::{Interval, ObjSense, VarKind};
use crate::index::IndexVec;
use crate::problem::{self, Builder, Column, Constraint, ConstraintKind, Level, Objective};
use crate::row_origin::RowRef;
use crate::units::Ppm;

fn rational(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

fn point(values: &[i64]) -> IndexVec<OrigCol, Rational> {
    IndexVec::try_from_iter(values.iter().copied().map(Rational::from)).unwrap()
}

fn node(id: u64) -> NodeId {
    NodeId::new(id)
}

fn hold(level: u32, limit: i64) -> Hold {
    Hold {
        level: LevelId::new(level),
        limit: Rational::from(limit),
    }
}

/// Two free columns and objectives `min x + 1`, `max y`, `min y`.
fn builder() -> Builder {
    let mut builder = Builder::new("ranked");
    for _ in 0..2 {
        builder
            .add_col(Column {
                name: "x".to_owned(),
                kind: VarKind::Continuous,
                bounds: Interval::unbounded(),
            })
            .unwrap();
    }
    for (sense, offset, col) in [
        (ObjSense::Minimize, 1, 0),
        (ObjSense::Maximize, 0, 1),
        (ObjSense::Minimize, 0, 1),
    ] {
        builder
            .add_objective(Objective {
                name: "f".to_owned(),
                sense,
                offset: Rational::from(offset),
                terms: vec![(OrigCol::new(col), 1)],
            })
            .unwrap();
    }
    builder
}

#[test]
fn ranks_compare_levels_in_order_of_priority() {
    let mut builder = builder();
    for (priority, weight, objective) in [(1, 1, 2), (7, 2, 0), (7, 3, 1)] {
        builder.add_level(Level {
            priority,
            weight: Rational::from(weight),
            objective: ObjectiveId::new(objective),
        });
    }
    let problem = builder.build().unwrap();
    let rank = |values: &[i64]| Rank::of(&problem, &point(values)).unwrap();

    // The first level is 2(x + 1) - 3y and the second is y.
    let expected = [Rational::from(-4), Rational::from(4)];
    assert_eq!(rank(&[3, 4]).levels().as_slice(), expected);
    assert!(rank(&[3, 4]) < rank(&[4, 4]));
    assert!(
        rank(&[0, 2]) < rank(&[3, 4]),
        "ties fall through to level 1"
    );
}

#[test]
fn the_first_objective_ranks_without_a_hierarchy() {
    let problem = builder().build().unwrap();
    let rank = Rank::of(&problem, &point(&[3, 4])).unwrap();
    assert_eq!(rank.levels().as_slice(), [Rational::from(4)]);
    assert!(matches!(
        Rank::of(&problem, &point(&[])),
        Err(Error::Problem(problem::Error::InvalidColIndex { .. }))
    ));

    let empty = Builder::new("empty").build().unwrap();
    assert!(Rank::of(&empty, &point(&[])).unwrap().levels().is_empty());
}

#[test]
fn hold_rules_give_exact_limits() {
    let optimum = rational(-7, 3);
    let limit = |rule: HoldRule| rule.limit(&optimum);
    assert_eq!(limit(HoldRule::Exact), Ok(optimum.clone()));
    assert_eq!(
        limit(HoldRule::Absolute(rational(1, 3))),
        Ok(Rational::from(-2))
    );
    assert_eq!(
        limit(HoldRule::Relative(Ppm::new(100_000))),
        Ok(rational(-21, 10))
    );
    assert_eq!(
        limit(HoldRule::Absolute(Rational::from(-1))),
        Err(Error::NegativeTolerance)
    );
}

#[test]
fn ancestry_queries_match_a_linear_walk() {
    // A binary heap below the root, and one long path below its last node.
    let mut ancestry = Ancestry::new();
    let mut parents = vec![0_u64];
    for child in 1..200_u64 {
        let parent = if child < 32 {
            (child - 1) / 2
        } else {
            child - 1
        };
        ancestry.split(node(parent), node(child)).unwrap();
        parents.push(parent);
    }
    let path = |mut id: u64| {
        let mut path = vec![id];
        while id != 0 {
            id = *parents.get(usize::try_from(id).unwrap()).unwrap();
            path.push(id);
        }
        path
    };
    for below in 0..200 {
        let path = path(below);
        for above in 0..200 {
            let expected = path.contains(&above);
            assert_eq!(ancestry.is_ancestor(node(above), node(below)), Ok(expected));
        }
    }
    assert_eq!(ancestry.parent(node(0)), Ok(None));
    assert_eq!(ancestry.parent(node(5)), Ok(Some(node(2))));
    assert_eq!(ancestry.deeper(node(1), node(3)), Ok(Some(node(3))));
    assert_eq!(ancestry.deeper(node(3), node(1)), Ok(Some(node(3))));
    assert_eq!(ancestry.deeper(node(1), node(2)), Ok(None));
}

#[test]
fn withdrawn_subtrees_stay_withdrawn() {
    let mut ancestry = Ancestry::new();
    for (parent, child) in [(0, 1), (0, 2), (1, 3)] {
        ancestry.split(node(parent), node(child)).unwrap();
    }
    ancestry.withdraw(node(1)).unwrap();
    ancestry.withdraw(node(1)).unwrap();

    for id in [1, 3] {
        let node = node(id);
        assert_eq!(
            ancestry.check_live(node),
            Err(Error::WithdrawnNode { node })
        );
        assert_eq!(
            ancestry.split(NodeId::ROOT, node),
            Err(Error::DuplicateNode { node })
        );
    }
    assert_eq!(ancestry.check_live(node(2)), Ok(()));
    assert_eq!(
        ancestry.split(node(3), node(4)),
        Err(Error::WithdrawnNode { node: node(3) })
    );
    assert_eq!(ancestry.withdraw(NodeId::ROOT), Err(Error::RootNode));
    assert_eq!(
        ancestry.withdraw(node(9)),
        Err(Error::UnknownNode { node: node(9) })
    );
}

#[test]
fn guards_expire_with_their_premises() {
    let mut machine = HoldValidity::new();
    let first = machine.hold(hold(0, 5)).unwrap();
    let second = machine.hold(hold(2, 8)).unwrap();
    machine.split(NodeId::ROOT, node(1)).unwrap();
    machine.split(NodeId::ROOT, node(2)).unwrap();

    let model = machine.mint(Premise::Model).unwrap();
    let on_first = machine.mint(Premise::Hold(first)).unwrap();
    let on_second = machine.mint(Premise::Hold(second)).unwrap();
    let left = machine.mint(Premise::Node(node(1))).unwrap();
    let right = machine.mint(Premise::Node(node(2))).unwrap();
    assert!(model.is_global());

    let local = machine.join(&on_first, &left).unwrap();
    assert_eq!((local.hold(), local.node()), (Some(first), node(1)));
    assert!(machine.is_valid_at(&local, node(1)));
    assert!(!machine.is_valid_at(&local, node(2)));
    assert!(!machine.is_valid_at(&local, NodeId::ROOT));
    assert_eq!(
        machine.join(&left, &right),
        Err(Error::UnrelatedNodes {
            first: node(1),
            second: node(2)
        })
    );

    machine.release(second).unwrap();
    assert!(!machine.is_valid(&on_second) && machine.is_valid(&local));
    assert_eq!(
        machine.join(&on_second, &model),
        Err(Error::ReleasedHold { hold: second })
    );
    let third = machine.hold(hold(2, 8)).unwrap();
    assert_ne!(third, second, "an equal hold does not revive old guards");
    assert!(!machine.is_valid(&on_second));

    machine.invalidate(node(1)).unwrap();
    assert!(!machine.is_valid(&local) && machine.is_valid(&on_first));
    machine.release(first).unwrap();
    assert_eq!(machine.holds().count(), 0);
    assert!(machine.is_valid(&model));
}

#[test]
fn symmetry_is_never_forgotten() {
    let mut machine = HoldValidity::new();
    let id = machine.hold(hold(0, 0)).unwrap();
    let symmetry = machine.mint(Premise::Symmetry).unwrap();
    let held = machine.mint(Premise::Hold(id)).unwrap();
    assert!(!symmetry.is_global());
    let both = machine.join(&held, &symmetry).unwrap();
    assert!(both.is_symmetry_dependent() && both.hold() == Some(id));
}

#[test]
fn holds_follow_the_level_order_and_only_tighten() {
    let mut machine = HoldValidity::new();
    let id = machine.hold(hold(1, 5)).unwrap();
    let guard = machine.mint(Premise::Hold(id)).unwrap();
    let before = machine.clone();
    for level in [0, 1] {
        assert_eq!(
            machine.hold(hold(level, 0)),
            Err(Error::LevelOrder {
                level: LevelId::new(level),
                held: LevelId::new(1)
            })
        );
    }
    assert_eq!(
        machine.tighten(id, Rational::from(6)),
        Err(Error::LoosenedHold { hold: id })
    );
    let unknown = HoldId::new(1);
    assert_eq!(
        machine.release(unknown),
        Err(Error::UnknownHold { hold: unknown })
    );
    assert_eq!(machine, before, "refused transitions change nothing");

    machine.tighten(id, Rational::from(4)).unwrap();
    assert!(machine.is_valid(&guard));
    assert_eq!(machine.holds().next(), Some((id, &hold(1, 4))));
}

/// `x0 + x1 <= limit`, generated when violated; `reply` replaces the row to break the contract.
#[derive(Debug)]
struct Budget {
    id: FamilyId,
    support: [OrigCol; 2],
    limit: i64,
    reply: Option<Vec<Constraint>>,
}

fn budget_row(family: u32, limit: i64) -> Constraint {
    Constraint {
        name: "budget".to_owned(),
        origin: RowRef::Lazy {
            family: FamilyId::new(family),
            id: CutId::new(0),
        },
        kind: ConstraintKind::Le(limit),
        terms: vec![(OrigCol::new(0), 1), (OrigCol::new(1), 1)],
    }
}

impl Family for Budget {
    fn id(&self) -> FamilyId {
        self.id
    }

    fn support(&self) -> &[OrigCol] {
        &self.support
    }

    fn check(&self, point: &IndexVec<OrigCol, Rational>, ops: &mut Ops) -> Verdict {
        *ops = ops.saturating_add(Ops::new(2));
        let row = budget_row(self.id.get(), self.limit);
        if row.is_satisfied(point).unwrap() {
            return Verdict::Satisfied;
        }
        Verdict::Violated(self.reply.clone().unwrap_or_else(|| vec![row]))
    }

    fn locks(&self, col: OrigCol) -> Option<Locks> {
        // The family cannot tell for column 1.
        (col.get() == 0).then_some(Locks {
            down_count: 0,
            up_count: 1,
        })
    }
}

fn budget(id: u32, limit: i64, reply: Option<Vec<Constraint>>) -> Arc<dyn Family> {
    Arc::new(Budget {
        id: FamilyId::new(id),
        support: [OrigCol::new(0), OrigCol::new(1)],
        limit,
        reply,
    })
}

#[test]
fn families_collect_violated_rows_in_identifier_order() {
    let families = Families::new([budget(4, 2, None), budget(1, 3, None)]).unwrap();
    let mut ops = Ops::new(0);
    let rows = families.check(&point(&[2, 2]), &mut ops).unwrap();
    assert_eq!(rows, [budget_row(1, 3), budget_row(4, 2)]);
    assert_eq!(ops, Ops::new(4));
    assert_eq!(families.check(&point(&[1, 1]), &mut ops), Ok(Vec::new()));
    assert_eq!(families.len(), 2);

    assert_eq!(
        Families::new([budget(4, 2, None), budget(4, 3, None)]).unwrap_err(),
        Error::DuplicateFamily {
            family: FamilyId::new(4)
        }
    );
}

#[test]
fn families_that_break_their_contract_are_reported() {
    let foreign_column = Constraint {
        terms: vec![(OrigCol::new(2), 1)],
        ..budget_row(0, 0)
    };
    let foreign_origin = Constraint {
        origin: RowRef::Original(OrigRow::new(0)),
        ..budget_row(0, 0)
    };
    let satisfied = budget_row(0, 100);
    for reply in [
        vec![],
        vec![foreign_column],
        vec![foreign_origin],
        vec![budget_row(1, 0)],
        vec![budget_row(0, 0), satisfied],
    ] {
        let families = Families::new([budget(0, 0, Some(reply))]).unwrap();
        assert_eq!(
            families.check(&point(&[2, 2, 2]), &mut Ops::new(0)),
            Err(Error::InvalidLazyRow {
                family: FamilyId::new(0)
            })
        );
    }
}

#[test]
fn locks_add_up_and_unknown_locks_block_everything() {
    let families = Families::new([budget(0, 0, None), budget(1, 0, None)]).unwrap();
    let up_twice = Locks {
        down_count: 0,
        up_count: 2,
    };
    assert_eq!(families.locks(OrigCol::new(0)), Some(up_twice));
    assert_eq!(families.locks(OrigCol::new(1)), None);
    assert_eq!(families.locks(OrigCol::new(2)), Some(Locks::default()));

    let is_unlocked =
        |col, step: i64| families.is_unlocked_along(&[(OrigCol::new(col), Rational::from(step))]);
    assert!(is_unlocked(0, -1) && is_unlocked(2, 1));
    assert!(!is_unlocked(0, 1) && !is_unlocked(1, -1));
}

#[test]
fn cloned_machine_rejects_guards_from_source() {
    let source = HoldValidity::new();
    let guard = source.mint(Premise::Model).unwrap();
    assert_eq!(guard.machine(), source.id());
    assert!(source.is_valid(&guard));

    let clone = source.clone();
    assert_ne!(clone.id(), source.id());
    assert_eq!(clone, source);
    assert!(!clone.is_valid(&guard));
    assert_eq!(
        clone.check(&guard),
        Err(Error::ForeignGuard {
            guard: source.id(),
            machine: clone.id(),
        })
    );
    let own = clone.mint(Premise::Model).unwrap();
    assert_eq!(
        clone.join(&guard, &own),
        Err(Error::ForeignGuard {
            guard: source.id(),
            machine: clone.id(),
        })
    );
}

#[test]
fn unsorted_or_duplicate_family_support_is_rejected() {
    let id = FamilyId::new(7);
    for support in [
        [OrigCol::new(1), OrigCol::new(0)],
        [OrigCol::new(2), OrigCol::new(2)],
    ] {
        let family: Arc<dyn Family> = Arc::new(Budget {
            id,
            support,
            limit: 0,
            reply: None,
        });
        assert_eq!(
            Families::new([family]).unwrap_err(),
            Error::UnsortedFamilySupport { family: id }
        );
    }
}

use milp_core::lp::domain;
use milp_core::model::{level, problem, value};
use milp_search::tree::fixing;
use milp_simplex::{bound, outcome, solve};

use crate::{formed, hand};

// The reduced costs at the root of `problem`, whose bound is `root`, and the cutoff of each
// incumbent value in turn.
fn read(
    problem: problem::MipProblem,
    root: i128,
    position: level::Position,
    values: &[i128],
) -> (fixing::ReducedCost, Vec<i64>) {
    let mut formed = formed::Formed::new(problem);
    formed.activate();
    let lp = &mut formed.lp;
    let objective = lp
        .formulation()
        .objective(level::Id::new(0))
        .cloned()
        .unwrap();
    let domain =
        domain::Domain::read(lp.engine(), lp.formulation().map(), lp.trail().steering()).unwrap();
    let (formulation, engine) = lp.parts();
    let solved = engine
        .solve(solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(1_000),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        })
        .unwrap();
    let outcome::Outcome::Optimal(view) = solved else {
        panic!("{solved:?}");
    };
    let safe = view.safe().unwrap().unwrap();
    assert_eq!(objective.bound(&safe), Some(value::Value::from(root)));
    let costs = fixing::ReducedCost::read(&view, &safe, formulation, &domain).unwrap();
    let cutoffs = values
        .iter()
        .map(|value| {
            objective
                .cutoff(value::Value::from(*value), position)
                .unwrap()
        })
        .collect();

    (costs, cutoffs)
}

// The columns fixed under the cutoff of each incumbent value in turn, by column slot, from a root
// whose bound is `root`.
fn fixed(
    problem: problem::MipProblem,
    root: i128,
    position: level::Position,
    values: &[i128],
) -> Vec<Vec<(usize, bound::Side, i64)>> {
    let (mut costs, cutoffs) = read(problem, root, position, values);

    cutoffs
        .into_iter()
        .map(|cutoff| {
            costs
                .fixings(cutoff)
                .into_iter()
                .map(|change| {
                    (
                        change.column().problem().slot(),
                        change.side(),
                        change.value(),
                    )
                })
                .collect()
        })
        .collect()
}

fn last(values: &[i128]) -> Vec<Vec<(usize, bound::Side, i64)>> {
    fixed(hand::Hand::two_rows(), 10, level::Position::Last, values)
}

#[test]
fn a_column_whose_reduced_cost_passes_the_cutoff_is_fixed_out() {
    let tight = vec![(3, bound::Side::Upper, 0), (4, bound::Side::Upper, 0)];

    assert_eq!(last(&[10]), vec![tight]);
    assert_eq!(last(&[11]), vec![vec![(3, bound::Side::Upper, 0)]]);
    assert_eq!(last(&[12]), vec![Vec::new()]);
}

#[test]
fn a_better_cutoff_gives_only_the_fixings_not_taken_yet() {
    assert_eq!(
        last(&[11, 10]),
        vec![
            vec![(3, bound::Side::Upper, 0)],
            vec![(4, bound::Side::Upper, 0)]
        ]
    );
    assert_eq!(last(&[10, 10]).last(), Some(&Vec::new()));
}

// Before the last level the cutoff is one grid step below the incumbent, so the same fixings come
// from an incumbent one higher.
#[test]
fn an_earlier_level_fixes_under_the_incumbent_less_a_grid_step() {
    let earlier =
        |values: &[i128]| fixed(hand::Hand::two_rows(), 10, level::Position::Earlier, values);

    assert_eq!(earlier(&[11]), last(&[10]));
    assert_eq!(earlier(&[12]), last(&[11]));
    assert_eq!(earlier(&[10]), vec![Vec::new()]);
}

// The cheap column at its cap of 2 prices -4 a unit below it: under a cutoff from 7 to 10 it can
// give up no unit, from 11 to 14 one, and from 15 both, which fixes nothing.
#[test]
fn a_column_at_its_upper_bound_with_a_negative_reduced_cost_is_fixed_from_below() {
    let last = |value| fixed(hand::Hand::capped(), 7, level::Position::Last, &[value]);
    let earlier = |value| fixed(hand::Hand::capped(), 7, level::Position::Earlier, &[value]);
    let lower = |value| vec![vec![(2, bound::Side::Lower, value)]];

    assert_eq!(last(7), lower(2));
    assert_eq!(last(10), lower(2));
    assert_eq!(last(11), lower(1));
    assert_eq!(last(14), lower(1));
    assert_eq!(last(15), vec![Vec::new()]);

    assert_eq!(earlier(7), vec![Vec::new()]);
    assert_eq!(earlier(8), lower(2));
    assert_eq!(earlier(11), lower(2));
    assert_eq!(earlier(12), lower(1));
    assert_eq!(earlier(15), lower(1));
    assert_eq!(earlier(16), vec![Vec::new()]);
}

#[test]
fn a_negative_reduced_cost_gives_only_the_fixings_not_taken_yet() {
    assert_eq!(
        fixed(
            hand::Hand::capped(),
            7,
            level::Position::Last,
            &[14, 10, 10]
        ),
        vec![
            vec![(2, bound::Side::Lower, 1)],
            vec![(2, bound::Side::Lower, 2)],
            Vec::new()
        ]
    );
}

// A cutoff below the costs' bound leaves no gap, so a reading returns before its walk and walks
// no cost; one with a gap walks every cost, whether or not it fixes one.
#[test]
fn a_cutoff_below_the_bound_walks_no_cost() {
    let (mut costs, cutoffs) = read(
        hand::Hand::two_rows(),
        10,
        level::Position::Last,
        &[5, 10, 12],
    );
    let [below, at, above] = cutoffs[..] else {
        panic!("{cutoffs:?}");
    };

    assert_eq!(costs.walked(below), 0);
    assert!(costs.walked(at) > 0);
    assert_eq!(costs.walked(at), costs.walked(above));
    assert_eq!(costs.fixings(below), Vec::new());
}

use std::sync::Arc;

use milp_core::cut::pool;
use milp_core::lp::{self, domain};
use milp_core::model::value;
use milp_core::space::record;
use milp_search::branch::pseudocost;
use milp_search::ledger::kept;
use milp_search::lex;
use milp_search::node::{self, bound};
use milp_search::state;
use milp_search::tree::visit;
use milp_search::tree::{self, context, process, settings, settle};

use crate::{arms, fixture, formed, hand, oracle, recorder};

type State = state::MipState<kept::Kept<recorder::Recorder>>;

// Takes the node through its LP and branching, action after action, to what it comes to.
fn settled(
    (node, domain): (node::Node, domain::Domain),
    lp: &mut lp::NodeLp,
    pool: &mut pool::CutPool,
    tree: &mut tree::Tree,
    shared: &mut State,
    pseudocosts: &mut pseudocost::Pseudocosts,
    context: context::Context<'_, oracle::Oracle>,
) -> visit::Visited {
    let mut process = process::Process::new(
        node,
        domain,
        lp,
        shared,
        context.settings(),
        record::Stretch::idle(),
    )
    .unwrap();
    loop {
        let (advanced, _) = process.advance(process::Step {
            lp,
            pool,
            tree,
            shared,
            pseudocosts,
            context,
            closing: None,
        });
        match advanced.unwrap() {
            process::Advanced::Continuing(next) | process::Advanced::Yielded(next) => {
                process = next;
            }
            process::Advanced::Settled(visited) => return visited,
        }
    }
}

// The columns the incumbent takes, by slot.
fn taken(shared: &State) -> Option<Vec<usize>> {
    shared.incumbent().map(|incumbent| {
        incumbent
            .witness()
            .values()
            .iter()
            .enumerate()
            .filter(|(slot, value)| *slot >= 2 && **value > 0)
            .map(|(slot, _)| slot)
            .collect()
    })
}

// An integral point the acceptor takes, but whose exact bound sits below its value, is offered
// and cannot close its node: the node branches on an unfixed integer column, both children
// narrower than the parent. The root's real bound meets its value, so a lower one is handed to
// the rule, and the search carries on from that state until no node is left: it closes on the
// cheapest point, the one the root offered, which a session proves.
#[test]
fn an_integral_point_above_its_bound_is_offered_and_branched() {
    let mut formed = formed::Formed::new(hand::Hand::two_rows());
    let (vertex, domain, value) = formed.root();
    assert!(vertex.integral(formed.lp.formulation().map()));
    assert_eq!(value, 10.0);

    let basis = formed.lp.keep(milp_simplex::basis::Weights::Keep);
    let mut tree = formed.tree(bound::Bound::Unknown);
    let start = tree.take(None).unwrap().into_node();
    let mut shared = formed.state();
    let mut pseudocosts = pseudocost::Pseudocosts::default();
    let lp = &mut formed.lp;
    let objective = lp
        .formulation()
        .objective(milp_core::model::level::Id::new(0))
        .cloned()
        .unwrap();
    let optimum = settle::Optimum::new(
        bound::Bound::At(value::Value::from(9)),
        value,
        vertex,
        None,
        basis,
    );
    let constants = formed::Formed::constants(settings::Settings::default());
    let context = constants.context(&formed.oracle);
    let mut settle = settle::Settle::new(lp, &mut tree, &mut shared, context);
    let settle::Decided::Open {
        node,
        domain: narrowed,
        optimum,
        pending: settle::Pending::Chosen(choice),
    } = settle
        .decide(
            start,
            optimum,
            domain.clone(),
            &objective,
            settle::Rounds::first(),
        )
        .0
        .unwrap()
    else {
        panic!("an integral point's branching is chosen");
    };
    let decided = settle.apply(node, narrowed, &optimum, choice);

    let settle::Applied::Settled(visit::Visited::Branched(fork)) = decided.unwrap().0 else {
        panic!("branched");
    };
    assert_eq!(taken(&shared), Some(vec![2, 5]));
    let [up, down] = tree.children(&fork);
    let (raise, lower) = (
        up.own().next().unwrap().change(),
        down.own().next().unwrap().change(),
    );
    assert_eq!(raise.column(), lower.column());
    assert_eq!(raise.value(), lower.value() + 1);
    let interval = domain.of(lower.column()).unwrap();
    assert!(interval.lower() <= lower.value() && lower.value() < interval.upper());

    tree.push(up);
    tree.push(down);
    let mut pool = pool::CutPool::new();
    let store = milp_core::lp::structure::store::Store::default();
    let mut nodes = 0;
    while let Some(next) = tree.take(None) {
        nodes += 1;
        let (prepared, _) =
            milp_search::tree::visit::Visit::new(milp_search::tree::visit::Request {
                lp,
                pool: &mut pool,
                store: &store,
                tree: &mut tree,
                shared: &mut shared,
                context,
                closing: None,
            })
            .run(next);
        let visited = match prepared.unwrap() {
            visit::Prepared::Settled(visited) => visited,
            visit::Prepared::Ready { node, domain } => settled(
                (node, domain),
                lp,
                &mut pool,
                &mut tree,
                &mut shared,
                &mut pseudocosts,
                context,
            ),
        };
        match visited {
            visit::Visited::Pruned => {}
            visit::Visited::Branched(fork) => {
                for child in tree.children(&fork) {
                    tree.push(child);
                }
            }
            other => panic!("{other:?}"),
        }
    }

    assert!(nodes >= 2, "{nodes}");
    assert!(tree.exhausted());
    assert_eq!(taken(&shared), Some(vec![2, 5]));
    assert_eq!(shared.value(), Some(value::Value::from(10)));
    let program = fixture::Program {
        name: "two rows".to_owned(),
        problem: Arc::clone(&formed.problem),
    };
    let budget = milp_core::control::budget::Budget::CALIBRATED.units().get();
    let (ended, _) = fixture::solve(&[program], &arms::calibrated(), budget);
    let lex::End::Solved { records, .. } = ended else {
        panic!("{ended:?}");
    };
    assert_eq!(
        records
            .iter()
            .map(|record| (record.settled(), record.value()))
            .collect::<Vec<_>>(),
        vec![(true, Some(value::Value::from(10)))]
    );
}

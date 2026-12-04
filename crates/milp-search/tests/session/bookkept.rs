use milp_core::control::tally;
use milp_core::cut::pool;
use milp_core::model::value;
use milp_core::space::record;
use milp_search::branch::pseudocost;
use milp_search::node::{self, bound};
use milp_search::tree::visit;
use milp_search::tree::{process, settings, settle};

use crate::{formed, hand};

// The two-row program's search from a root whose bound is handed in below its value, so it
// branches, each node visited and taken through its LP and branching to what it comes to, until
// no node is left: the counts the state recorded, and the rows and columns of its formulation.
fn searched() -> (tally::Tally, u64) {
    let mut formed = formed::Formed::new(hand::Hand::two_rows());
    let (vertex, domain, value) = formed.root();
    let basis = formed.lp.keep(milp_simplex::basis::Weights::Keep);
    let mut tree = formed.tree(bound::Bound::Unknown);
    let start = tree.take(None).unwrap().into_node();
    let mut shared = formed.state();
    let mut pseudocosts = pseudocost::Pseudocosts::default();
    let lp = &mut formed.lp;
    let entries =
        lp.formulation().rows().len() as u64 + 2 * lp.formulation().map().columns().count() as u64;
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
        .decide(start, optimum, domain, &objective, settle::Rounds::first())
        .0
        .unwrap()
    else {
        panic!("an integral point's branching is chosen");
    };
    let (settle::Applied::Settled(visit::Visited::Branched(fork)), _) =
        settle.apply(node, narrowed, &optimum, choice).unwrap()
    else {
        panic!("branched");
    };
    for child in tree.children(&fork) {
        tree.push(child);
    }
    let mut pool = pool::CutPool::new();
    let store = milp_core::lp::structure::store::Store::default();
    while let Some(next) = tree.take(None) {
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
        let (node, domain): (node::Node, _) = match prepared.unwrap() {
            visit::Prepared::Settled(_) => continue,
            visit::Prepared::Ready { node, domain } => (node, domain),
        };
        let mut process = process::Process::new(
            node,
            domain,
            lp,
            &shared,
            context.settings(),
            record::Stretch::idle(),
        )
        .unwrap();
        let visited = loop {
            let (advanced, _) = process.advance(process::Step {
                lp,
                pool: &mut pool,
                tree: &mut tree,
                shared: &mut shared,
                pseudocosts: &mut pseudocosts,
                context,
                closing: None,
            });
            match advanced.unwrap() {
                process::Advanced::Continuing(next) | process::Advanced::Yielded(next) => {
                    process = next;
                }
                process::Advanced::Settled(visited) => break visited,
            }
        };
        if let visit::Visited::Branched(fork) = visited {
            for child in tree.children(&fork) {
                tree.push(child);
            }
        }
    }
    assert!(tree.exhausted());

    (shared.domain().ledger().tally(), entries)
}

// A node's bookkeeping is counted the same on every run of the same search, and each count is
// its loop's trip count: the decide step keeps the formulation's rows and twice its columns at
// each node it decides, and the visit's entries are those its propagation, its learned rows and
// its objective read, among those counts.
#[test]
fn a_node_s_bookkeeping_counts_are_deterministic_trip_counts() {
    let (first, entries) = searched();
    let (again, _) = searched();

    assert_eq!(format!("{first:?}"), format!("{again:?}"));
    assert!(first.nodes() >= 2, "{first:?}");
    assert!(first.kept() > 0, "{first:?}");
    assert_eq!(first.kept() % entries, 0, "{first:?}");
    assert!(first.kept() / entries <= first.nodes() * 2, "{first:?}");
    let visited = first.priced_apart().visited();
    assert!(visited > 0, "{first:?}");
    assert!(
        visited
            <= first
                .propagated()
                .saturating_add(first.conflicted())
                .saturating_add(first.objective_read()),
        "{first:?}"
    );
}

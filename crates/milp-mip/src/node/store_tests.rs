//! Unit tests for memory-aware node store and priority queues.

use milp_core::clock;
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::config;
use crate::config::types;
use crate::node::store;

#[test]
fn global_lower_bound_conserves_across_frontier_and_paused_tasks() {
    let mem = config::MemoryConfig::default();
    let mut s = store::NodeStore::new();

    let n1 = store::NodeRecord::new(
        store::NodeId::new(clock::WorkerId::new(0), 1),
        Some(number::Rational::from(10)),
        10.0,
        1,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let n2 = store::NodeRecord::new(
        store::NodeId::new(clock::WorkerId::new(1), 1),
        Some(number::Rational::from(6)),
        6.0,
        2,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    s.push_frontier(n1, &mem);
    s.push_frontier(n2, &mem);
    assert_eq!(s.global_lower_bound(), Some(number::Rational::from(6)));

    // Pop the lb=6 node onto worker 1 and pause it: global_lb MUST remain 6, NOT jump to 10!
    let popped = s.pop_next(&mem).unwrap();
    assert_eq!(popped.bound.lower, Some(number::Rational::from(6)));
    s.record_paused(store::PausedTask::new(
        clock::WorkerId::new(1),
        popped.id,
        popped.bound.lower.clone(),
        popped.tree.depth,
        0,
        store::PausedTaskKind::NodeLp,
    ));
    assert_eq!(s.global_lower_bound(), Some(number::Rational::from(6)));
    assert_eq!(s.paused_len(), 1);

    // Once the paused task is taken and completed, global_lb advances to 10.
    let resumed = s.take_paused(clock::WorkerId::new(1)).unwrap();
    assert_eq!(resumed.node_id, popped.id);
    assert_eq!(s.global_lower_bound(), Some(number::Rational::from(10)));
}

#[test]
fn memory_pressure_switches_to_soft_dfs_and_restart_conserves_bound() {
    let mut mem = config::MemoryConfig {
        limit: types::TreeMemoryLimit::new(1_024).unwrap(),
        soft_per_mille: types::PerMille::new(250).unwrap(),
        switch_policy: types::DfsSwitchPolicy::Hysteretic,
        ..config::MemoryConfig::default()
    };
    let _ = &mut mem;

    let mut s = store::NodeStore::new();
    for seq in 1..=5_u32 {
        let n = store::NodeRecord::new(
            store::NodeId::new(clock::WorkerId::MAIN, u64::from(seq)),
            Some(number::Rational::from(i128::from(seq))),
            f64::from(seq),
            seq,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );
        s.push_frontier(n, &mem);
    }

    assert_eq!(s.selection_order(), store::SelectionOrder::SoftDfs);
    assert!(s.plunge_switches() >= 1);

    // RestartRoot subsumes all nodes into a single root carrying conserved lb=1.
    let subsumed = s.apply_restart(
        types::RestartScope::RestartRoot,
        &mem,
        Some(&number::Rational::from(100)),
    );
    assert_eq!(subsumed, 5);
    assert_eq!(s.frontier_len(), 1);
    assert_eq!(s.global_lower_bound(), Some(number::Rational::from(1)));
}

#[test]
fn unproven_root_and_negative_bounds_conserve_global_lb() {
    let mem = config::MemoryConfig::default();
    let mut s = store::NodeStore::new();

    // Open node with unknown dual bound (`None`) prevents false global LB promotion and pruning.
    let unproven = store::NodeRecord::new(
        store::NodeId::ROOT,
        None,
        0.0,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    s.push_frontier(unproven, &mem);
    assert_eq!(s.global_lower_bound(), None);

    let neg_inc = number::Rational::from(-10);
    assert_eq!(s.conserve_global_lower_bound(Some(&neg_inc)), None);
    assert_eq!(s.global_lower_bound(), None);
    let pruned = s.prune_above_collecting(&neg_inc, store::CutPruneMode::AtOrAbove);
    assert!(pruned.is_empty());
    assert_eq!(s.frontier_len(), 1);

    // Popping and replacing with a negative proven child keeps negative LB without clamping to 0.
    let popped = s.pop_next(&mem).unwrap();
    assert_eq!(popped.bound.lower, None);
    let neg_child = store::NodeRecord::new(
        store::NodeId::new(clock::WorkerId::MAIN, 1),
        Some(number::Rational::from(-7)),
        -7.0,
        1,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    s.push_frontier(neg_child, &mem);
    // Still None while popped unproven node remains active.
    assert_eq!(s.global_lower_bound(), None);
    let _ = s.complete_active(popped.id);
    assert_eq!(
        s.conserve_global_lower_bound(Some(&number::Rational::from(-3))),
        Some(number::Rational::from(-7))
    );
    assert_eq!(s.global_lower_bound(), Some(number::Rational::from(-7)));
}

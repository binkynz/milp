use std::sync::Arc;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_exact::number;

use crate::kernel::{model, propagation, structure, trail};

#[test]
fn rounding_direction_and_indicator_cardinality_propagation_work_uniformly() {
    let mut mb = builder::Builder::new();
    let ci = mb.add_integer(-10, 10).unwrap();
    let cc = mb
        .add_column(column::Column::bounded(-10, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let sw = mb.add_binary().unwrap();
    let b0 = mb.add_binary().unwrap();
    let b1 = mb.add_binary().unwrap();
    let payload = mb.add_integer(0, 10).unwrap();

    mb.add_linear_domain(
        vec![(ci, 2)],
        domain::Range::AtMost(5),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(cc, 2)],
        domain::Range::AtMost(5),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    // When payload == 0 (invalid if >= 3), ActiveOn::One indicator must force sw == 0.
    mb.add_indicator_domain(
        sw,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(payload, 1)],
        domain::Range::AtLeast(6),
        constraint::Origin::Model(constraint::Tag::new(2)),
    )
    .unwrap();
    mb.add_cardinality(
        vec![b0, b1],
        constraint::CardinalitySense::AtMost,
        1,
        constraint::Origin::Model(constraint::Tag::new(3)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(ci, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    // The size-only estimates match the counted construction sweeps exactly for linear,
    // indicator, and cardinality rows alike.
    assert_eq!(
        propagation::Propagation::setup_ops_for(&km),
        prop.setup_ops()
    );
    assert_eq!(
        propagation::Propagation::idle_setup_ops_for(&km),
        propagation::Propagation::new_idle(Arc::clone(&km)).setup_ops()
    );

    let level0 = objective::LevelId::new(0);
    let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
    assert!(matches!(
        out,
        propagation::PropagateOutcome::Consistent { .. }
    ));
    // Integer rounds inward (`ci <= 2`), continuous rounds outward (`cc <= 3`).
    assert_eq!(tr.box_of(ci).unwrap().upper, domain::Endpoint::Finite(2));
    assert_eq!(tr.box_of(cc).unwrap().upper, domain::Endpoint::Finite(3));

    // Fix payload <= 5 -> falsifies payload >= 6 -> forces sw == 0 via contrapositive indicator.
    let _ = tr.push_decision(trail::Literal::upper(payload, 5)).unwrap();
    let _ = tr
        .propagate(trail::Literal::lower(b0, 1), trail::TrailReason::Decision)
        .unwrap();
    let out2 = prop.propagate(&mut tr, &st, level0, None, &mut clk);
    assert!(matches!(
        out2,
        propagation::PropagateOutcome::Consistent { .. }
    ));
    assert_eq!(tr.box_of(sw).unwrap().fixed_value(), Some(0));
    // Cardinality b0 + b1 <= 1 with b0 == 1 fixes b1 == 0!
    assert_eq!(tr.box_of(b1).unwrap().fixed_value(), Some(0));

    // Rollback clears propagated indicator/cardinality deductions cleanly.
    tr.undo_decision().unwrap();
    assert_eq!(tr.box_of(sw).unwrap().fixed_value(), None);
    assert_eq!(tr.box_of(b1).unwrap().fixed_value(), None);
}

/// Falsifies the members of an exactly-one clique of `n` binaries in `order`; returns the
/// work of all but the last, the last member's box, and the outcome of falsifying all.
fn falsify_exactly_one_members(
    n: usize,
    order: &[usize],
) -> (u64, trail::ColBox, propagation::PropagateOutcome) {
    let mut mb = builder::Builder::new();
    let cols: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
    mb.add_linear_domain(
        cols.iter().map(|&c| (c, 1_i64)).collect(),
        domain::Range::Equal(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    assert!(
        st.cliques
            .records()
            .iter()
            .any(|r| r.sense == structure::CliqueSense::ExactlyOne && r.members.len() == n)
    );
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    let level0 = objective::LevelId::new(0);
    assert!(matches!(
        prop.propagate(&mut tr, &st, level0, None, &mut clk),
        propagation::PropagateOutcome::Consistent { .. }
    ));
    let (last, prefix) = order.split_last().unwrap();
    let t0 = clk.spent_sub_ticks();
    for &pos in prefix {
        let col = *cols.get(pos).unwrap();
        if tr.box_of(col).unwrap().fixed_value().is_some() {
            continue;
        }
        let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
        assert!(matches!(
            prop.propagate(&mut tr, &st, level0, None, &mut clk),
            propagation::PropagateOutcome::Consistent { .. }
        ));
    }
    let spent = clk.spent_sub_ticks().saturating_sub(t0);
    let last_col = *cols.get(*last).unwrap();
    let last_box = tr.box_of(last_col).unwrap();
    // Falsifying every member must conflict.
    let mut tr2 = trail::Trail::from_model(&km);
    let mut prop2 = propagation::Propagation::new(Arc::clone(&km));
    let _ = prop2.propagate(&mut tr2, &st, level0, None, &mut clk);
    for &pos in order {
        let _ = tr2
            .push_decision(trail::Literal::upper(*cols.get(pos).unwrap(), 0))
            .unwrap();
    }
    let out = prop2.propagate(&mut tr2, &st, level0, None, &mut clk);
    (spent, last_box, out)
}

#[test]
fn exactly_one_clique_falsifications_cost_constant_work_per_member() {
    // Per-member falsification work must not grow with the clique size, in any order.
    let mut per_member_costs = Vec::new();
    for n in [8_usize, 32, 128, 512, 2_048] {
        let ascending: Vec<usize> = (0..n).collect();
        let descending: Vec<usize> = (0..n).rev().collect();
        let strided: Vec<usize> = (0..n).map(|i| i.saturating_mul(7) % n).collect();
        for order in [ascending, descending, strided] {
            let (spent, last_box, out) = falsify_exactly_one_members(n, &order);
            assert_eq!(last_box.fixed_value(), Some(1), "n = {n}");
            assert!(
                matches!(out, propagation::PropagateOutcome::Conflict { .. }),
                "n = {n}"
            );
            per_member_costs.push((n, spent / u64::try_from(n).unwrap()));
        }
    }
    let smallest = per_member_costs.iter().map(|&(_, c)| c).min().unwrap();
    for &(n, cost) in &per_member_costs {
        assert!(
            cost <= smallest.saturating_mul(4),
            "per-member work must not grow with the clique size: n = {n}, {cost} vs {smallest}"
        );
    }
}

#[test]
fn exactly_one_clique_watches_stay_sound_across_rollbacks() {
    // After rollbacks move the watches, the last open member must still be forced.
    let n = 64_usize;
    let mut mb = builder::Builder::new();
    let cols: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
    mb.add_linear_domain(
        cols.iter().map(|&c| (c, 1_i64)).collect(),
        domain::Range::Equal(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    let level0 = objective::LevelId::new(0);
    let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
    for keep in [n - 1, 0, n / 2, 1] {
        let mark = tr.mark();
        let prop_mark = prop.mark();
        for (pos, &col) in cols.iter().enumerate() {
            if pos == keep || tr.box_of(col).unwrap().fixed_value().is_some() {
                continue;
            }
            let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
            assert!(matches!(
                prop.propagate(&mut tr, &st, level0, None, &mut clk),
                propagation::PropagateOutcome::Consistent { .. }
            ));
        }
        let kept = *cols.get(keep).unwrap();
        assert_eq!(
            tr.box_of(kept).unwrap().fixed_value(),
            Some(1),
            "keep {keep}"
        );
        tr.rollback_to(mark);
        prop.rollback_to(prop_mark);
        assert_eq!(tr.box_of(kept).unwrap().fixed_value(), None);
    }
}

/// Full-scan clique and implication fixpoint on `tr`; `false` on a conflict.
fn reference_structure_fixpoint(st: &structure::Structure, tr: &mut trail::Trail) -> bool {
    let level0 = objective::LevelId::new(0);
    loop {
        let before = tr.len();
        for rec in st.cliques.records() {
            if !structure::is_valid_at(rec.validity, level0, None) {
                continue;
            }
            let boxes = tr.boxes();
            let state = |m: &structure::BinaryLiteral| {
                let l = m.to_trail_literal();
                let b = boxes.get(l.column.slot()).copied();
                (
                    b.is_some_and(|b| l.holds_in(b)),
                    b.is_some_and(|b| l.falsified_by(b)),
                )
            };
            let trues = rec.members.iter().filter(|m| state(m).0).count();
            let open: Vec<_> = rec
                .members
                .iter()
                .filter(|m| state(m) == (false, false))
                .copied()
                .collect();
            let exactly_one = rec.sense == structure::CliqueSense::ExactlyOne;
            if trues > 1 || (exactly_one && trues == 0 && open.is_empty()) {
                return false;
            }
            let forced: Vec<_> = if trues == 1 {
                open.iter()
                    .map(|m| m.negated().to_trail_literal())
                    .collect()
            } else if exactly_one && open.len() == 1 {
                open.iter().map(|m| m.to_trail_literal()).collect()
            } else {
                Vec::new()
            };
            for lit in forced {
                if tr.propagate(lit, trail::TrailReason::Decision)
                    == Ok(trail::TightenOutcome::Conflict)
                {
                    return false;
                }
            }
        }
        for edge in st.implications.edges() {
            let trig = tr
                .box_of(edge.trigger.column)
                .is_some_and(|b| edge.trigger.holds_in(b));
            if trig
                && structure::is_valid_at(edge.validity, level0, None)
                && tr.propagate(edge.implied, trail::TrailReason::Decision)
                    == Ok(trail::TightenOutcome::Conflict)
            {
                return false;
            }
        }
        if tr.len() == before {
            return true;
        }
    }
}

#[test]
fn clique_propagation_matches_a_reference_fixpoint_on_random_walks() {
    // Structure comes from the clique rows, propagation runs on a row-free copy, so only
    // clique and implication propagation act; random walks with rollbacks must match.
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |bound: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
    };
    let level0 = objective::LevelId::new(0);
    let mut exactly_one_seen = 0_usize;
    for (n, cliques, max_len) in [(6_usize, 3_usize, 4_usize), (24, 8, 10), (96, 24, 40)] {
        for _ in 0..12 {
            let mut with_rows = builder::Builder::new();
            let mut bare = builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| with_rows.add_binary().unwrap()).collect();
            for _ in 0..n {
                let _ = bare.add_binary().unwrap();
            }
            for k in 0..u32::try_from(cliques).unwrap() {
                let len = 2 + next(max_len - 1);
                let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
                members.sort_unstable();
                members.dedup();
                if members.len() < 2 {
                    continue;
                }
                let negated = usize::from(next(4) == 0);
                let terms = members
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| (*cols.get(c).unwrap(), if i < negated { -1_i64 } else { 1 }))
                    .collect();
                let rhs = 1 - i64::try_from(negated).unwrap();
                let range = if next(3) == 0 {
                    domain::Range::AtMost(rhs)
                } else {
                    domain::Range::Equal(rhs)
                };
                with_rows
                    .add_linear_domain(
                        terms,
                        range,
                        constraint::Origin::Model(constraint::Tag::new(k)),
                    )
                    .unwrap();
            }
            let km_rows = model::Model::from_problem(&with_rows.build().unwrap()).unwrap();
            let km = Arc::new(model::Model::from_problem(&bare.build().unwrap()).unwrap());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::extract_from_model(&km_rows, &mut clk);
            exactly_one_seen = exactly_one_seen.saturating_add(
                st.cliques
                    .records()
                    .iter()
                    .filter(|r| r.sense == structure::CliqueSense::ExactlyOne)
                    .count(),
            );
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let mut reference = trail::Trail::from_model(&km);
            let root_ok = reference_structure_fixpoint(&st, &mut reference);
            let root = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            assert_eq!(
                root_ok,
                matches!(root, propagation::PropagateOutcome::Consistent { .. })
            );
            if !root_ok {
                continue;
            }
            assert_eq!(tr.boxes(), reference.boxes());
            let mut decisions: Vec<(trail::TrailMark, propagation::Checkpoint, trail::Literal)> =
                Vec::new();
            for _ in 0..4 * n {
                let free: Vec<_> = cols
                    .iter()
                    .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                    .copied()
                    .collect();
                if free.is_empty() || next(5) == 0 {
                    let keep = next(decisions.len().saturating_add(1));
                    if let Some(&(mark, prop_mark, _)) = decisions.get(keep) {
                        tr.rollback_to(mark);
                        prop.rollback_to(prop_mark);
                        decisions.truncate(keep);
                    }
                    continue;
                }
                let col = *free.get(next(free.len())).unwrap();
                let lit = if next(2) == 0 {
                    trail::Literal::upper(col, 0)
                } else {
                    trail::Literal::lower(col, 1)
                };
                let (mark, prop_mark) = (tr.mark(), prop.mark());
                let _ = tr.push_decision(lit).unwrap();
                let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                let mut reference = trail::Trail::from_model(&km);
                let ok = decisions.iter().map(|d| d.2).chain([lit]).all(|d| {
                    reference.propagate(d, trail::TrailReason::Decision)
                        != Ok(trail::TightenOutcome::Conflict)
                }) && reference_structure_fixpoint(&st, &mut reference);
                assert_eq!(
                    ok,
                    matches!(out, propagation::PropagateOutcome::Consistent { .. }),
                    "n = {n}"
                );
                if ok {
                    assert_eq!(tr.boxes(), reference.boxes(), "n = {n}");
                    decisions.push((mark, prop_mark, lit));
                } else {
                    tr.rollback_to(mark);
                    prop.rollback_to(prop_mark);
                }
            }
        }
    }
    assert!(exactly_one_seen > 0);
}

#[test]
fn implied_bounds_past_the_bound_limit_leave_a_free_side_open() {
    // `x >= 2^46 * y` implies `x >= 2^46 * lo(y)`, which leaves the representable range once
    // `lo(y) > 2^7`.
    for (y_lower, implied) in [(1, Some(1_i64 << 46)), (1 << 7, Some(1 << 53))]
        .into_iter()
        .chain([(1 << 8, None), (1 << 10, None)])
    {
        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let y = mb.add_integer(y_lower, 1 << 20).unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (y, -domain::COEFFICIENT_LIMIT)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));

        let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        let lower = tr.box_of(x).unwrap().lower;
        assert_eq!(
            lower,
            domain::Endpoint::Finite(implied.unwrap_or(0)),
            "lo(y) = {y_lower}"
        );
    }
}

#[test]
fn continuous_fbbt_cycle_converges_without_trail_explosion() {
    let mut mb = builder::Builder::new();
    let hi_bound = 1_000_000_000_i64;
    let c0 = mb
        .add_column(column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap())
        .unwrap();
    let c1 = mb
        .add_column(column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap())
        .unwrap();
    let tag = constraint::Tag::new(0);
    // Slow contraction cycle: c0 <= c1 - 1 and c1 <= c0 (takes 10^9 unit decrements without
    // relative progress hysteresis).
    mb.add_linear_domain(
        vec![(c0, 1), (c1, -1)],
        domain::Range::AtMost(-1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(c1, 1), (c0, -1)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(c0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(Arc::clone(&km));

    let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(matches!(
        out,
        propagation::PropagateOutcome::Consistent { .. }
    ));
    assert!(tr.len() < 16, "unexpected trail growth: {}", tr.len());
}

#[test]
fn idle_worker_mark_and_rollback_restores_boxes_and_clears_queues() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let tag = constraint::Tag::new(0);
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x1, 1), (x2, 1)],
        domain::Range::Equal(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2), (x2, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let tr_root = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr_root);
    let baseline_act = prop.activities.linear_act.clone();
    let baseline_boxes = prop.sync.boxes_cache.clone();

    let mut tr = trail::Trail::from_model(&km);
    let tr_mark = tr.mark();
    let prop_mark = prop.mark();

    // Node 1: fixes x0 = 1 -> propagates x1 = 0 -> propagates x2 = 1.
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    let out1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(matches!(
        out1,
        propagation::PropagateOutcome::Consistent { .. }
    ));
    assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));

    tr.rollback_to(tr_mark);
    prop.rollback_to(prop_mark);
    assert_eq!(prop.activities.linear_act, baseline_act);
    assert_eq!(prop.sync.boxes_cache, baseline_boxes);
    assert!(prop.queues.linear_queue.is_empty());

    // Node 2: longer trail of decisions + rollback.
    let tr_mark2 = tr.mark();
    let prop_mark2 = prop.mark();
    let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
    let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    let out2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(matches!(
        out2,
        propagation::PropagateOutcome::Consistent { .. }
    ));
    tr.rollback_to(tr_mark2);
    prop.rollback_to(prop_mark2);
    assert_eq!(prop.activities.linear_act, baseline_act);
    assert_eq!(prop.sync.boxes_cache, baseline_boxes);
    assert!(prop.queues.linear_queue.is_empty());
}

#[test]
fn rollback_to_preserves_mid_trail_synced_len_for_sibling_branches() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    let tag = constraint::Tag::new(0);
    // x0 + x1 <= 1 and x2 + x3 == 1: parent x0 = 1 leaves x2 and x3 open for child branches.
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x2, 1), (x3, 1)],
        domain::Range::Equal(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);

    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr);

    let parent_dec = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
    assert_eq!(parent_dec, trail::TightenOutcome::Tightened);
    let _ = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(!prop.has_pending_work());

    let parent_tr_mark = tr.mark();
    let parent_prop_mark = prop.mark();
    let parent_synced_len = prop.sync.synced_trail_len;
    let parent_boxes = tr.boxes().to_vec();

    // Branch child 1 on x2 = 1 -> x3 = 0, then roll back to parent checkpoint.
    let c1_dec = tr.push_decision(trail::Literal::lower(x2, 1)).unwrap();
    assert_eq!(c1_dec, trail::TightenOutcome::Tightened);
    let out_c1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(matches!(
        out_c1,
        propagation::PropagateOutcome::Consistent { .. }
    ));

    tr.rollback_to(parent_tr_mark);
    prop.rollback_to(parent_prop_mark);
    assert_eq!(prop.sync.synced_trail_len, parent_synced_len);
    assert_eq!(prop.sync.boxes_cache, parent_boxes);
    assert!(!prop.has_pending_work());

    // Sibling branch x3 = 1 -> x2 = 0 from parent checkpoint matches fresh propagation exactly.
    let c2_dec = tr.push_decision(trail::Literal::lower(x3, 1)).unwrap();
    assert_eq!(c2_dec, trail::TightenOutcome::Tightened);
    let out_c2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);

    let mut fresh_tr = trail::Trail::from_model(&km);
    let mut fresh_prop = propagation::Propagation::new_idle(Arc::clone(&km));
    fresh_prop.sync_root_boxes_idle(&fresh_tr);
    assert_eq!(
        fresh_tr
            .push_decision(trail::Literal::lower(x0, 1))
            .unwrap(),
        trail::TightenOutcome::Tightened
    );
    let _ = fresh_prop.propagate(
        &mut fresh_tr,
        &st,
        objective::LevelId::new(0),
        None,
        &mut clk,
    );
    assert_eq!(
        fresh_tr
            .push_decision(trail::Literal::lower(x3, 1))
            .unwrap(),
        trail::TightenOutcome::Tightened
    );
    let out_fresh = fresh_prop.propagate(
        &mut fresh_tr,
        &st,
        objective::LevelId::new(0),
        None,
        &mut clk,
    );
    assert_eq!(out_c2, out_fresh);
    assert_eq!(tr.boxes(), fresh_tr.boxes());
}

#[test]
fn objective_cutoff_propagates_integer_continuous_ties_and_vub_conflicts() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 5).unwrap();
    let y_cont = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let b_vub = mb.add_binary().unwrap();
    let flow = mb.add_integer(0, 10).unwrap();
    // VUB: flow <= 5 * b_vub and demand flow >= 2 (active when b_vub == 1, impossible when b_vub == 0).
    mb.add_linear_domain(
        vec![(flow, 1), (b_vub, -5)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(flow, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    // Minimize 2*x0 + y_cont + 10*b_vub + 1 (offset 1).
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 2), (y_cont, 1), (b_vub, 10)],
        1_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::extract_from_model(&km, &mut clk);

    // Cutoff = 11/2 (5.5), prune_ties = true:
    // int_rhs = ceil(5.5) - 1 - offset(1) = 6 - 1 - 1 = 4; cont_rhs = 6 - 1 = 5.
    // b_vub >= 1 would cost 10 > 4 -> b_vub <= 0!
    // x0: 2*x0 <= 4 -> x0 <= 2!
    // y_cont: y_cont <= 5 (outer continuous bound for < 4.5)!
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr);
    let mark = tr.mark();
    let prop_mark = prop.mark();

    let inc = number::Rational::new(11, 2).unwrap();
    let out = prop.propagate_objective_cutoff(0, &inc, true, &mut tr, &mut clk);
    assert!(matches!(
        out,
        propagation::PropagateOutcome::Consistent { applied } if applied >= 3
    ));
    assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(0));
    assert_eq!(tr.box_of(x0).unwrap().upper, domain::Endpoint::Finite(2));
    assert_eq!(
        tr.box_of(y_cont).unwrap().upper,
        domain::Endpoint::Finite(5)
    );
    // Follow-up FBBT sees b_vub == 0 -> flow <= 0 vs flow >= 2 -> conflict!
    let follow = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(matches!(
        follow,
        propagation::PropagateOutcome::Conflict { .. }
    ));

    // Rollback and test strict vs non-strict tie handling on exact integer boundary:
    // Cutoff = 11 (offset 1 -> linear cutoff 10 with ties allowed vs 9 with strict prune_ties).
    tr.rollback_to(mark);
    prop.rollback_to(prop_mark);
    let inc11 = number::Rational::from(11_i128);
    let out_tie = prop.propagate_objective_cutoff(0, &inc11, false, &mut tr, &mut clk);
    assert!(matches!(
        out_tie,
        propagation::PropagateOutcome::Consistent { .. }
    ));
    // With ties allowed: 10*b_vub <= 10 -> b_vub <= 1 remains open!
    assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(1));

    // With strict prune_ties = true at inc = 11: 10*b_vub <= 9 -> b_vub <= 0!
    let out_strict = prop.propagate_objective_cutoff(0, &inc11, true, &mut tr, &mut clk);
    assert!(matches!(
        out_strict,
        propagation::PropagateOutcome::Consistent { applied } if applied >= 1
    ));
    assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(0));
}

#[test]
fn objective_cutoff_respects_continuous_strict_outward_bound_and_detects_direct_conflict() {
    let mut mb = builder::Builder::new();
    let x_int = mb.add_integer(1, 5).unwrap();
    let y_cont = mb
        .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
        .unwrap();
    // Minimize 2*x_int + y_cont (min_act = 2).
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x_int, 2), (y_cont, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr);

    // Incumbent = 3, prune_ties = true: 2*x_int + y_cont < 3 with x_int >= 1 -> y_cont < 1.
    // Continuous integer outer bound for y_cont < 1 MUST remain >= 1 (y_cont <= 1, NOT 0)!
    let inc3 = number::Rational::from(3_i128);
    let out = prop.propagate_objective_cutoff(0, &inc3, true, &mut tr, &mut clk);
    assert!(matches!(
        out,
        propagation::PropagateOutcome::Consistent { .. }
    ));
    assert_eq!(tr.box_of(x_int).unwrap().upper, domain::Endpoint::Finite(1));
    assert_eq!(
        tr.box_of(y_cont).unwrap().upper,
        domain::Endpoint::Finite(1)
    );

    // Incumbent = 2, prune_ties = true: min_act = 2 >= 2 -> immediate conflict!
    let inc2 = number::Rational::from(2_i128);
    let conf = prop.propagate_objective_cutoff(0, &inc2, true, &mut tr, &mut clk);
    assert!(matches!(
        conf,
        propagation::PropagateOutcome::Conflict {
            constraint: None,
            ..
        }
    ));
}

#[test]
fn objective_cutoff_incremental_cache_skips_wide_cutoffs_and_clean_rounds_in_constant_work() {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..16).map(|_| mb.add_binary().unwrap()).collect();
    let obj_terms: Vec<_> = vars.iter().map(|&v| (v, 1_i64)).collect();
    mb.add_level(
        objective::Sense::Minimize,
        obj_terms,
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr);

    // Wide cutoff (100 >> max_spread = 1) builds cache once, then exits O(1) without scanning terms.
    let wide_inc = number::Rational::from(100_i128);
    let t0 = clk.spent_sub_ticks();
    let out1 = prop.propagate_objective_cutoff(0, &wide_inc, false, &mut tr, &mut clk);
    let first_cost = clk.spent_sub_ticks() - t0;
    assert!(matches!(
        out1,
        propagation::PropagateOutcome::Consistent { applied: 0 }
    ));
    assert!(prop.is_objective_cutoff_clean(0, &wide_inc, false));

    // Repeated call at the same clean cutoff consumes zero additional work.
    let t1 = clk.spent_sub_ticks();
    let out2 = prop.propagate_objective_cutoff(0, &wide_inc, false, &mut tr, &mut clk);
    assert!(matches!(
        out2,
        propagation::PropagateOutcome::Consistent { applied: 0 }
    ));
    assert_eq!(clk.spent_sub_ticks() - t1, 0);

    // Tighter wide cutoff (50) with cached table only pays O(1) (1 op), far less than initial build.
    let wide_inc2 = number::Rational::from(50_i128);
    let t2 = clk.spent_sub_ticks();
    let out3 = prop.propagate_objective_cutoff(0, &wide_inc2, false, &mut tr, &mut clk);
    let third_cost = clk.spent_sub_ticks() - t2;
    assert!(matches!(
        out3,
        propagation::PropagateOutcome::Consistent { applied: 0 }
    ));
    assert!(third_cost < first_cost);
}

/// Greatest bound-propagation fixpoint of `rows` from `tr`, recomputing every activity
/// from scratch on each sweep; `false` on an empty box or an infeasible row.
fn reference_linear_fixpoint(
    rows: &[(Vec<(column::Id, i64)>, domain::Range)],
    tr: &mut trail::Trail,
) -> bool {
    let ends = |tr: &trail::Trail, c: column::Id, k: i64| {
        let b = tr.box_of(c).unwrap();
        let (l, u) = (b.lower.finite().unwrap(), b.upper.finite().unwrap());
        let (x, y) = (i128::from(k) * i128::from(l), i128::from(k) * i128::from(u));
        (x.min(y), x.max(y))
    };
    loop {
        let before = tr.len();
        for (terms, range) in rows {
            let (row_lo, row_hi) = range.bounds();
            // Activities are recomputed from scratch after every tightening.
            'row: loop {
                let (total_min, total_max) = terms
                    .iter()
                    .map(|&(c, k)| ends(tr, c, k))
                    .fold((0_i128, 0_i128), |acc, e| (acc.0 + e.0, acc.1 + e.1));
                for &(col, a) in terms {
                    let (own_min, own_max) = ends(tr, col, a);
                    let a128 = i128::from(a);
                    // a * x lies in [row_lo - rest_max, row_hi - rest_min].
                    let lo_ax = row_lo.map(|l| i128::from(l) - (total_max - own_max));
                    let hi_ax = row_hi.map(|u| i128::from(u) - (total_min - own_min));
                    let ceil =
                        |v: i128, d: i128| v.div_euclid(d) + i128::from(v.rem_euclid(d) != 0);
                    let (lo_x, hi_x) = if a > 0 {
                        (
                            lo_ax.map(|v| ceil(v, a128)),
                            hi_ax.map(|v| v.div_euclid(a128)),
                        )
                    } else {
                        (
                            hi_ax.map(|v| ceil(-v, -a128)),
                            lo_ax.map(|v| (-v).div_euclid(-a128)),
                        )
                    };
                    let b = tr.box_of(col).unwrap();
                    let (l, u) = (b.lower.finite().unwrap(), b.upper.finite().unwrap());
                    let lit = match (lo_x, hi_x) {
                        (Some(v), _) if v > i128::from(l) => {
                            trail::Literal::lower(col, i64::try_from(v).unwrap())
                        }
                        (_, Some(v)) if v < i128::from(u) => {
                            trail::Literal::upper(col, i64::try_from(v).unwrap())
                        }
                        _ => continue,
                    };
                    if tr.propagate(lit, trail::TrailReason::Decision)
                        == Ok(trail::TightenOutcome::Conflict)
                    {
                        return false;
                    }
                    continue 'row;
                }
                break;
            }
        }
        if tr.len() == before {
            return true;
        }
    }
}

#[test]
fn linear_propagation_matches_a_full_scan_fixpoint_on_random_walks() {
    // Mixed-coefficient integer rows; random bound decisions with rollbacks must reach the
    // same boxes (and the same conflicts) as a from-scratch full-scan fixpoint.
    let mut rng = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |bound: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
    };
    let level0 = objective::LevelId::new(0);
    let st = structure::Structure::default();
    let mut tightened_by_rows = 0_usize;
    for (n, nrows, max_len) in [(8_usize, 4_usize, 6_usize), (32, 12, 24), (128, 24, 128)] {
        for _ in 0..10 {
            let mut b = builder::Builder::new();
            let cols: Vec<_> = (0..n)
                .map(|_| {
                    let ub = [1_i64, 3, 7].get(next(3)).copied().unwrap();
                    b.add_integer(0, ub).unwrap()
                })
                .collect();
            let mut rows = Vec::new();
            for k in 0..u32::try_from(nrows).unwrap() {
                let len = 2 + next(max_len - 1);
                let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
                members.sort_unstable();
                members.dedup();
                let terms: Vec<(column::Id, i64)> = members
                    .iter()
                    .map(|&c| {
                        let mag = 1 + i64::try_from(next(9)).unwrap();
                        let sign = if next(4) == 0 { -1 } else { 1 };
                        (*cols.get(c).unwrap(), sign * mag)
                    })
                    .collect();
                let span: i64 = terms.iter().map(|t| t.1.abs()).sum();
                let rhs = i64::try_from(next(usize::try_from(span).unwrap())).unwrap();
                let range = match next(4) {
                    0 => domain::Range::AtLeast(rhs / 2),
                    1 => domain::Range::Equal(rhs / 3),
                    2 => domain::Range::between(-rhs / 4, rhs).unwrap(),
                    _ => domain::Range::AtMost(rhs),
                };
                // The builder rejects rows no point in the bounds can satisfy.
                if b.add_linear_domain(
                    terms.clone(),
                    range,
                    constraint::Origin::Model(constraint::Tag::new(k)),
                )
                .is_ok()
                {
                    rows.push((terms, range));
                }
            }
            let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let mut reference = trail::Trail::from_model(&km);
            let root_ok = reference_linear_fixpoint(&rows, &mut reference);
            let root = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            assert_eq!(
                root_ok,
                matches!(root, propagation::PropagateOutcome::Consistent { .. })
            );
            if !root_ok {
                continue;
            }
            assert_eq!(tr.boxes(), reference.boxes(), "n = {n} root");
            let mut decisions: Vec<(trail::TrailMark, propagation::Checkpoint, trail::Literal)> =
                Vec::new();
            for _ in 0..3 * n {
                let free: Vec<_> = cols
                    .iter()
                    .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                    .copied()
                    .collect();
                if free.is_empty() || next(5) == 0 {
                    let keep = next(decisions.len().saturating_add(1));
                    if let Some(&(mark, prop_mark, _)) = decisions.get(keep) {
                        tr.rollback_to(mark);
                        prop.rollback_to(prop_mark);
                        decisions.truncate(keep);
                    }
                    continue;
                }
                let col = *free.get(next(free.len())).unwrap();
                let cbox = tr.box_of(col).unwrap();
                let (lo, hi) = (cbox.lower.finite().unwrap(), cbox.upper.finite().unwrap());
                let cut = lo + i64::try_from(next(usize::try_from(hi - lo).unwrap())).unwrap();
                let lit = if next(2) == 0 {
                    trail::Literal::upper(col, cut)
                } else {
                    trail::Literal::lower(col, cut + 1)
                };
                let (mark, prop_mark) = (tr.mark(), prop.mark());
                let _ = tr.push_decision(lit).unwrap();
                let len_before = tr.len();
                let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                let mut reference = trail::Trail::from_model(&km);
                let ok = decisions.iter().map(|d| d.2).chain([lit]).all(|d| {
                    reference.propagate(d, trail::TrailReason::Decision)
                        != Ok(trail::TightenOutcome::Conflict)
                }) && reference_linear_fixpoint(&rows, &mut reference);
                assert_eq!(
                    ok,
                    matches!(out, propagation::PropagateOutcome::Consistent { .. }),
                    "n = {n}"
                );
                if ok {
                    assert_eq!(tr.boxes(), reference.boxes(), "n = {n}");
                    tightened_by_rows =
                        tightened_by_rows.saturating_add(tr.len().saturating_sub(len_before));
                    decisions.push((mark, prop_mark, lit));
                } else {
                    tr.rollback_to(mark);
                    prop.rollback_to(prop_mark);
                }
            }
        }
    }
    assert!(
        tightened_by_rows > 0,
        "the walks must exercise row propagation"
    );
}

/// Random mixed-sign integer rows over `n` columns with bounds `0..=7`.
fn random_rows_model(
    n: usize,
    nrows: usize,
    next: &mut impl FnMut(usize) -> usize,
) -> model::Model {
    let mut b = builder::Builder::new();
    let cols: Vec<_> = (0..n).map(|_| b.add_integer(0, 7).unwrap()).collect();
    for k in 0..u32::try_from(nrows).unwrap() {
        let len = 2 + next(12);
        let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
        members.sort_unstable();
        members.dedup();
        let terms: Vec<(column::Id, i64)> = members
            .iter()
            .map(|&c| {
                let sign = if next(4) == 0 { -1 } else { 1 };
                (
                    *cols.get(c).unwrap(),
                    sign * (1 + i64::try_from(next(5)).unwrap()),
                )
            })
            .collect();
        let span: i64 = terms.iter().map(|t| 7 * t.1.abs()).sum();
        let rhs = i64::try_from(next(usize::try_from(span).unwrap())).unwrap() / 2;
        let _ = b.add_linear_domain(
            terms,
            domain::Range::AtMost(rhs),
            constraint::Origin::Model(constraint::Tag::new(k)),
        );
    }
    model::Model::from_problem(&b.build().unwrap()).unwrap()
}

#[test]
fn incremental_backtrack_sync_matches_the_dense_sweep_on_random_walks() {
    // Two propagators follow the same random walk of decisions, propagations, trail-only
    // backtracks (synced through the shrink path) and checkpoint rollbacks; one is forced
    // onto the full column sweep. Boxes, activities and queues must agree after every step,
    // and the cache must equal the trail's boxes.
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |bound: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
    };
    let level0 = objective::LevelId::new(0);
    let st = structure::Structure::default();
    let mut shrinks = 0_usize;
    for n in [8_usize, 128, 2048] {
        for _ in 0..4 {
            let km = Arc::new(random_rows_model(n, n / 2 + 2, &mut next));
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let (mut tr_inc, mut tr_dense) =
                (trail::Trail::from_model(&km), trail::Trail::from_model(&km));
            let mut inc = propagation::Propagation::new(Arc::clone(&km));
            let mut dense = propagation::Propagation::new(Arc::clone(&km));
            let _ = inc.propagate(&mut tr_inc, &st, level0, None, &mut clk);
            let _ = dense.propagate(&mut tr_dense, &st, level0, None, &mut clk);
            let mut marks: Vec<(
                trail::TrailMark,
                propagation::Checkpoint,
                propagation::Checkpoint,
            )> = Vec::new();
            for step in 0..200 {
                match next(6) {
                    0 | 1 if !marks.is_empty() => {
                        // Trail-only backtrack, then a sync through the shrink path.
                        let keep = next(marks.len());
                        let (mark, _, _) = *marks.get(keep).unwrap();
                        tr_inc.rollback_to(mark);
                        tr_dense.rollback_to(mark);
                        marks.truncate(keep);
                        dense.sync.log_base_len = usize::MAX;
                        shrinks += usize::from(tr_inc.len() < inc.sync.synced_trail_len);
                        inc.sync_from_trail(&tr_inc);
                        dense.sync_from_trail(&tr_dense);
                    }
                    2 if !marks.is_empty() => {
                        let keep = next(marks.len());
                        let (mark, inc_mark, dense_mark) = *marks.get(keep).unwrap();
                        tr_inc.rollback_to(mark);
                        tr_dense.rollback_to(mark);
                        inc.rollback_to(inc_mark);
                        dense.rollback_to(dense_mark);
                        marks.truncate(keep);
                    }
                    _ => {
                        let col = column::Id::new(u32::try_from(next(n)).unwrap());
                        let Some(cbox) = tr_inc.box_of(col) else {
                            continue;
                        };
                        let (lo, hi) = (cbox.lower.finite().unwrap(), cbox.upper.finite().unwrap());
                        if lo == hi {
                            continue;
                        }
                        let cut =
                            lo + i64::try_from(next(usize::try_from(hi - lo).unwrap())).unwrap();
                        let lit = if next(2) == 0 {
                            trail::Literal::upper(col, cut)
                        } else {
                            trail::Literal::lower(col, cut + 1)
                        };
                        marks.push((tr_inc.mark(), inc.mark(), dense.mark()));
                        let _ = tr_inc.push_decision(lit);
                        let _ = tr_dense.push_decision(lit);
                        let a = inc.propagate(&mut tr_inc, &st, level0, None, &mut clk);
                        let b = dense.propagate(&mut tr_dense, &st, level0, None, &mut clk);
                        assert_eq!(
                            matches!(a, propagation::PropagateOutcome::Consistent { .. }),
                            matches!(b, propagation::PropagateOutcome::Consistent { .. }),
                            "n={n} step={step}"
                        );
                    }
                }
                assert_eq!(tr_inc.boxes(), tr_dense.boxes(), "n={n} step={step}");
                assert_eq!(
                    inc.sync.boxes_cache, dense.sync.boxes_cache,
                    "n={n} step={step}"
                );
                assert_eq!(
                    inc.activities.linear_act, dense.activities.linear_act,
                    "n={n} step={step}"
                );
                assert_eq!(
                    inc.queues.linear_queue, dense.queues.linear_queue,
                    "n={n} step={step}"
                );
                assert_reach_covers_every_term(&inc, &tr_inc, step);
                if tr_inc.len() == inc.sync.synced_trail_len {
                    assert_eq!(
                        inc.sync.boxes_cache.as_slice(),
                        tr_inc.boxes(),
                        "n={n} step={step}"
                    );
                }
            }
        }
    }
    assert!(shrinks > 0, "the walks must exercise the shrink path");
}

/// Asserts each row's cached reach covers the reach of every term under the cached boxes.
fn assert_reach_covers_every_term(prop: &propagation::Propagation, tr: &trail::Trail, step: usize) {
    if tr.len() != prop.sync.synced_trail_len {
        return;
    }
    for (slot, row) in prop.activities.linear_reach.iter().enumerate() {
        let terms = prop.model.linear_terms(slot);
        let (_, exact) =
            super::activity::RowActivity::compute_with_reach(terms, &prop.sync.boxes_cache);
        let boxes = &prop.sync.boxes_cache;
        assert!(row.max(boxes) >= exact.max(boxes), "row {slot} step {step}");
    }
}

/// `chains` implication chains `x_0 <= x_1 <= .. <= x_{len-1}` over binaries.
fn chain_model(chains: usize, len: usize) -> (Arc<model::Model>, Vec<Vec<column::Id>>) {
    let mut b = builder::Builder::new();
    let cols: Vec<Vec<column::Id>> = (0..chains)
        .map(|_| (0..len).map(|_| b.add_binary().unwrap()).collect())
        .collect();
    let mut tag = 0_u32;
    for chain in &cols {
        for pair in chain.windows(2) {
            let (&lo, &hi) = (pair.first().unwrap(), pair.last().unwrap());
            b.add_linear_domain(
                vec![(lo, 1), (hi, -1)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .unwrap();
            tag += 1;
        }
    }
    let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
    (km, cols)
}

/// Asserts `prop` is synced to `tr` with the trail's boxes and a fresh replay's activities.
fn assert_matches_fresh(prop: &propagation::Propagation, tr: &trail::Trail, what: &str) {
    let mut fresh = propagation::Propagation::new_idle(Arc::clone(&prop.model));
    fresh.sync_from_trail(tr);
    assert_eq!(prop.sync.synced_trail_len, tr.len(), "{what}");
    assert_eq!(prop.sync.boxes_cache.as_slice(), tr.boxes(), "{what}");
    assert_eq!(prop.sync.boxes_cache, fresh.sync.boxes_cache, "{what}");
    assert_eq!(
        prop.activities.linear_act, fresh.activities.linear_act,
        "{what}"
    );
}

/// Pushes `lits` as decisions on `tr`, each propagated by a throwaway propagator.
fn grow_elsewhere(km: &Arc<model::Model>, tr: &mut trail::Trail, lits: &[trail::Literal]) {
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::default();
    let mut helper = propagation::Propagation::new_idle(Arc::clone(km));
    for &lit in lits {
        let _ = tr.push_decision(lit).unwrap();
        let out = helper.propagate(tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
    }
}

#[test]
fn diverged_history_resyncs_on_a_depth_ladder() {
    // Chain heads at one, then chain tails at zero, at depths K = 1, 2, 3: every history
    // change the cache did not see (a trail that shrank and regrew, a lagging checkpoint,
    // a fresh propagator over local boxes, a diverged clone) must resync to the trail.
    let len = 4;
    let level0 = objective::LevelId::new(0);
    let st = structure::Structure::default();
    for k in 1..=3_usize {
        let (km, cols) = chain_model(k, len);
        let heads: Vec<_> = cols
            .iter()
            .map(|c| trail::Literal::lower(*c.first().unwrap(), 1))
            .collect();
        let tails: Vec<_> = cols
            .iter()
            .map(|c| trail::Literal::upper(*c.last().unwrap(), 0))
            .collect();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut propagate_all = |prop: &mut propagation::Propagation,
                                 tr: &mut trail::Trail,
                                 lits: &[trail::Literal]| {
            for &lit in lits {
                let _ = tr.push_decision(lit).unwrap();
                let out = prop.propagate(tr, &st, level0, None, &mut clk);
                assert!(matches!(
                    out,
                    propagation::PropagateOutcome::Consistent { .. }
                ));
            }
        };

        // Shrink then regrow past the synced length before any sync.
        let mut tr = trail::Trail::from_model(&km);
        let root = tr.mark();
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        propagate_all(&mut prop, &mut tr, &heads);
        assert_eq!(prop.sync.synced_trail_len, k * len);
        tr.rollback_to(root);
        grow_elsewhere(&km, &mut tr, &tails);
        assert!(tr.len() >= prop.sync.synced_trail_len);
        prop.sync_from_trail(&tr);
        assert_matches_fresh(&prop, &tr, &format!("regrown k={k}"));

        // A checkpoint taken while the cache lags the trail, then rolled back to.
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_from_trail(&tr);
        for &lit in &heads {
            let _ = tr.push_decision(lit).unwrap();
        }
        let (tr_mark, cp) = (tr.mark(), prop.mark());
        let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert_eq!(tr.len(), k * len);
        tr.rollback_to(tr_mark);
        prop.rollback_to(cp);
        prop.sync_from_trail(&tr);
        assert_matches_fresh(&prop, &tr, &format!("lagging k={k}"));

        // A fresh propagator rolled back to its origin over a trail with local boxes.
        let mut tr = trail::Trail::from_model(&km);
        grow_elsewhere(&km, &mut tr, &heads);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.rollback_to(prop.mark());
        prop.sync_from_trail(&tr);
        assert_matches_fresh(&prop, &tr, &format!("fresh k={k}"));

        // A clone that diverged below the synced length, then back to the source.
        let mut clone = tr.clone();
        clone.rollback_to(root);
        grow_elsewhere(&km, &mut clone, &tails);
        assert!(clone.len() >= prop.sync.synced_trail_len);
        prop.sync_from_trail(&clone);
        assert_matches_fresh(&prop, &clone, &format!("clone k={k}"));
        prop.sync_from_trail(&tr);
        assert_matches_fresh(&prop, &tr, &format!("source k={k}"));
    }
}

#[test]
fn backtrack_sync_costs_its_changes_not_the_column_count() {
    // One decision on a short chain, undone by a trail-only backtrack: the shrink sync's
    // scan work is the same whatever the number of unrelated columns.
    let mut scans = Vec::new();
    for n in [1_000_usize, 8_000, 64_000] {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
        let (x, y) = (*cols.first().unwrap(), *cols.get(1).unwrap());
        b.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::default();
        let level0 = objective::LevelId::new(0);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        let mark = tr.mark();
        let _ = tr.push_decision(trail::Literal::lower(x, 1));
        let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert_eq!(tr.box_of(y).and_then(|b| b.fixed_value()), Some(0));
        tr.rollback_to(mark);
        prop.work.pending_scan_ops = 0;
        prop.sync_from_trail(&tr);
        assert_eq!(prop.sync.boxes_cache.as_slice(), tr.boxes());
        scans.push(prop.work.pending_scan_ops);
    }
    assert!(scans.windows(2).all(|w| w.first() == w.last()), "{scans:?}");
}

#[test]
fn slack_rows_cost_constant_work_per_decision_across_row_lengths() {
    // `sum_i i * x_i <= len / 2` over binaries: the root fixes every `x_i` with `i > len / 2`,
    // after which fixing an open column to zero leaves the slack at least every remaining
    // spread, so the row must not be rescanned whatever its length.
    let mut per_decision = Vec::new();
    for len in [16_usize, 64, 256, 1_024, 4_096] {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..len).map(|_| b.add_binary().unwrap()).collect();
        let cap = i64::try_from(len / 2).unwrap();
        b.add_linear_domain(
            cols.iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(i).unwrap() + 1))
                .collect(),
            domain::Range::AtMost(cap),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
        let st = structure::Structure::default();
        let level0 = objective::LevelId::new(0);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        let open: Vec<_> = cols
            .iter()
            .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
            .copied()
            .collect();
        assert_eq!(open.len(), len / 2);
        let t0 = clk.spent_sub_ticks();
        for &col in open.iter().rev() {
            let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
            assert!(matches!(
                prop.propagate(&mut tr, &st, level0, None, &mut clk),
                propagation::PropagateOutcome::Consistent { applied: 0 }
            ));
        }
        let spent = clk.spent_sub_ticks().saturating_sub(t0);
        per_decision.push(spent / u64::try_from(open.len()).unwrap());
    }
    let (first, rest) = per_decision.split_first().unwrap();
    assert!(rest.iter().all(|c| c <= first), "{per_decision:?}");
}

#[test]
fn rollback_to_preserves_clean_objective_cache_when_no_box_state_changed() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 2).unwrap();
    let x1 = mb.add_integer(0, 2).unwrap();
    let x2 = mb.add_integer(0, 2).unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr);

    // Push a trail tightening and run `propagate_objective_cutoff` so `linear_queue` holds
    // pending work while `objective_cache` becomes clean.
    assert_eq!(
        tr.push_decision(trail::Literal::upper(x0, 1)).unwrap(),
        trail::TightenOutcome::Tightened
    );
    let inc = number::Rational::from(100_i128);
    assert!(matches!(
        prop.propagate_objective_cutoff(0, &inc, false, &mut tr, &mut clk),
        propagation::PropagateOutcome::Consistent { applied: 0 }
    ));
    assert!(prop.has_pending_work());
    assert!(prop.is_objective_cutoff_clean(0, &inc, false));

    // No-op `rollback_to(mark)` clears dirty queues without invalidating `objective_cache`.
    let mark_after = prop.mark();
    let tr_mark = tr.mark();
    prop.rollback_to(mark_after);
    assert!(!prop.has_pending_work());
    assert!(prop.is_objective_cutoff_clean(0, &inc, false));

    // Real state rollback (undoing a later tightening) invalidates `objective_cache`.
    assert_eq!(
        tr.push_decision(trail::Literal::upper(x1, 1)).unwrap(),
        trail::TightenOutcome::Tightened
    );
    prop.sync_from_trail(&tr);
    assert!(!prop.is_objective_cutoff_clean(0, &inc, false));
    tr.rollback_to(tr_mark);
    prop.rollback_to(mark_after);
    assert!(!prop.has_pending_work());
    assert!(!prop.is_objective_cutoff_clean(0, &inc, false));
}

#[test]
fn bit_queue_matches_btreeset_across_word_and_summary_boundaries() {
    use std::collections::BTreeSet;

    for &cap in &[0_usize, 1, 64, 65, 4096, 4097, 8192] {
        let mut q = super::state::BitQueue::new_empty(cap);
        let mut ref_set = BTreeSet::new();
        assert!(q.is_empty());
        assert_eq!(q.len(), 0);
        assert_eq!(q.pop_first(), None);

        if cap > 0 {
            q.fill_prefix(cap);
            ref_set.extend(0..cap);
            assert_eq!(q.len(), ref_set.len());
            // Pop a prefix, then clear and verify empty.
            for _ in 0..cap.min(70) {
                assert_eq!(q.pop_first(), ref_set.pop_first());
                assert_eq!(q.len(), ref_set.len());
            }
            q.clear();
            ref_set.clear();
            assert!(q.is_empty());
            assert_eq!(q.pop_first(), None);
        }

        // Deterministic pseudo-random insert/pop/clear across boundary indices and growth.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::try_from(cap).unwrap_or(0);
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state
        };
        let probes = [
            0_usize,
            1,
            63,
            64,
            65,
            4095,
            4096,
            4097,
            8192,
            cap.saturating_add(129),
        ];
        for step in 0..400_usize {
            let r = next_u64();
            if r % 19 == 0 {
                q.clear();
                ref_set.clear();
            } else if r % 3 == 0 {
                assert_eq!(q.pop_first(), ref_set.pop_first(), "cap={cap} step={step}");
            } else if r % 7 == 0 {
                let queued = ref_set.iter().nth(ref_set.len() / 2).copied();
                let slot = queued.unwrap_or(cap);
                q.remove(slot);
                q.remove(slot);
                ref_set.remove(&slot);
            } else {
                let r_usize = usize::try_from(r).unwrap_or(usize::MAX);
                let slot = if r % 5 == 0 {
                    probes.get(r_usize % probes.len()).copied().unwrap_or(0)
                } else {
                    r_usize % (cap.max(64).saturating_add(200))
                };
                q.insert(slot);
                ref_set.insert(slot);
            }
            assert_eq!(q.len(), ref_set.len(), "cap={cap} step={step}");
            assert_eq!(q.is_empty(), ref_set.is_empty(), "cap={cap} step={step}");
        }
        while !ref_set.is_empty() {
            assert_eq!(q.pop_first(), ref_set.pop_first());
        }
        assert_eq!(q.pop_first(), None);
        assert!(q.is_empty());
    }
}

#[test]
fn objective_cutoff_cache_col_to_term_lut_tracks_coalesced_and_absent_columns() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x2, 5), (x0, 2), (x0, 1), (x3, 4), (x3, -4)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr);

    let cutoff = number::Rational::from(10_i128);
    assert!(matches!(
        prop.propagate_objective_cutoff(0, &cutoff, false, &mut tr, &mut clk),
        propagation::PropagateOutcome::Consistent { applied: 0 }
    ));
    let cache = prop
        .activities
        .objective_cache
        .as_ref()
        .expect("cache built");
    assert_eq!(cache.terms.len(), 2);
    assert_eq!(cache.col_to_term.len(), km.num_cols());
    assert_eq!(cache.col_to_term.get(x0.slot()).copied(), Some(0));
    assert_eq!(cache.col_to_term.get(x1.slot()).copied(), Some(u32::MAX));
    assert_eq!(cache.col_to_term.get(x2.slot()).copied(), Some(1));
    assert_eq!(cache.col_to_term.get(x3.slot()).copied(), Some(u32::MAX));
    assert!(prop.is_objective_cutoff_clean(0, &cutoff, false));

    // Tightening absent column x1 keeps cache clean; tightening x0 marks dirty and updates min.
    assert_eq!(
        tr.push_decision(trail::Literal::lower(x1, 1)).unwrap(),
        trail::TightenOutcome::Tightened
    );
    prop.sync_from_trail(&tr);
    assert!(prop.is_objective_cutoff_clean(0, &cutoff, false));

    assert_eq!(
        tr.push_decision(trail::Literal::lower(x0, 1)).unwrap(),
        trail::TightenOutcome::Tightened
    );
    prop.sync_from_trail(&tr);
    assert!(!prop.is_objective_cutoff_clean(0, &cutoff, false));
    let updated = prop
        .activities
        .objective_cache
        .as_ref()
        .expect("cache present");
    assert_eq!(updated.act.min_finite, 3);
}

#[test]
fn objective_cutoff_active_spreads_skips_narrow_terms_and_updates_on_rollback() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 100), (x1, 10), (x2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = Arc::new(model::Model::from_problem(&prob).unwrap());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
    prop.sync_root_boxes_idle(&tr);

    // Cutoff 50 fixes x0=0 (spread 100 > 50) while x1 (10) and x2 (1) stay untouched.
    let cutoff50 = number::Rational::from(50_i128);
    assert!(matches!(
        prop.propagate_objective_cutoff(0, &cutoff50, false, &mut tr, &mut clk),
        propagation::PropagateOutcome::Consistent { applied: 1 }
    ));
    assert_eq!(tr.box_of(x0).unwrap().upper.finite(), Some(0));
    assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(1));
    assert_eq!(tr.box_of(x2).unwrap().upper.finite(), Some(1));
    let prop_after_x0 = prop.mark();
    let tr_after_x0 = tr.mark();

    // Tightening cutoff to 5 leaves spread-0 fixed x0 omitted and propagates x1=0 (10 > 5).
    let cutoff5 = number::Rational::from(5_i128);
    assert!(matches!(
        prop.propagate_objective_cutoff(0, &cutoff5, false, &mut tr, &mut clk),
        propagation::PropagateOutcome::Consistent { applied: 1 }
    ));
    assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(0));
    assert_eq!(tr.box_of(x2).unwrap().upper.finite(), Some(1));

    // Rollback restores x1's active spread without leaving stale entries in active_spreads.
    tr.rollback_to(tr_after_x0);
    prop.rollback_to(prop_after_x0);
    assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(1));
    assert!(matches!(
        prop.propagate_objective_cutoff(0, &cutoff5, false, &mut tr, &mut clk),
        propagation::PropagateOutcome::Consistent { applied: 1 }
    ));
    assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(0));
}

#[test]
fn sync_from_trail_detects_free_to_finite_lower_tightening_conflict() {
    let mut b = builder::Builder::new();
    let x = b
        .sided(
            column::Column::sided(
                column::Side::Free,
                column::Side::Finite(10),
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let y = b.add_integer(6, 6).unwrap();
    let r0 = b
        .add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
    let st = structure::Structure::new();
    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    let mut tr1 = trail::Trail::from_model(&km);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    // Sync `prop` against a trail that tightens `x >= 2`, then diverge a fresh trail to `x >= 5`.
    let mut tr2 = tr1.clone();
    assert_eq!(
        tr1.push_decision(trail::Literal::lower(x, 2)).unwrap(),
        trail::TightenOutcome::Tightened
    );
    prop.sync_from_trail(&tr1);
    assert_eq!(
        tr2.push_decision(trail::Literal::lower(x, 5)).unwrap(),
        trail::TightenOutcome::Tightened
    );
    // `5 + 6 = 11 > 10` must enqueue `r0` and report conflict even though `old.lower == Free`.
    let outcome = prop.propagate(&mut tr2, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(matches!(
        outcome,
        propagation::PropagateOutcome::Conflict {
            constraint: Some(id),
            ..
        } if id == r0
    ));
}

#[test]
fn sync_from_trail_mixed_widen_and_tighten_still_enqueues_tightened_side() {
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 30).unwrap();
    let r0 = b
        .add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(25),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
    let st = structure::Structure::new();
    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    let mut tr1 = trail::Trail::from_model(&km);
    let mut tr2 = tr1.clone();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    // tr1 tightens x in [10, 30]; tr2 diverges to [5, 20] (widens lower, tightens upper).
    tr1.push_decision(trail::Literal::lower(x, 10)).unwrap();
    prop.sync_from_trail(&tr1);
    // Clear queues from initial sync.
    let _ = prop.propagate(&mut tr1, &st, objective::LevelId::new(0), None, &mut clk);

    tr2.push_decision(trail::Literal::lower(x, 5)).unwrap();
    tr2.push_decision(trail::Literal::upper(x, 20)).unwrap();
    let outcome = prop.propagate(&mut tr2, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(matches!(
        outcome,
        propagation::PropagateOutcome::Conflict {
            constraint: Some(id),
            ..
        } if id == r0
    ));
}

#[test]
fn cloned_settled_propagation_and_trail_are_send_sync_and_match_fresh_decisions() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<propagation::Propagation>();
    assert_send_sync::<trail::Trail>();

    let mut b = builder::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    let z = b.add_integer(0, 5).unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(1), origin)
        .unwrap();
    b.add_linear_domain(
        vec![(x, 2), (y, 2), (z, 1)],
        domain::Range::AtMost(5),
        origin,
    )
    .unwrap();
    b.add_linear_domain(vec![(z, 1)], domain::Range::AtLeast(2), origin)
        .unwrap();
    let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
    let st = structure::Structure::new();
    let lvl = objective::LevelId::new(0);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km));
    let mut fresh_trail = trail::Trail::from_model(&km);
    let root_out = fresh_prop.propagate(&mut fresh_trail, &st, lvl, None, &mut clk);
    assert!(matches!(
        root_out,
        propagation::PropagateOutcome::Consistent { .. }
    ));

    let mut cloned_prop = fresh_prop.clone();
    let mut cloned_trail = fresh_trail.clone();
    assert!(fresh_prop.clone_ops() >= 1);
    assert!(fresh_trail.clone_ops() >= 1);
    assert_eq!(cloned_trail, fresh_trail);

    // Apply matching decisions, check identical outcomes, then roll back identically.
    let fm = fresh_trail.mark();
    let fp = fresh_prop.mark();
    let cm = cloned_trail.mark();
    let cp = cloned_prop.mark();

    let _ = fresh_trail.push_decision(trail::Literal::upper(x, 0));
    let _ = cloned_trail.push_decision(trail::Literal::upper(x, 0));
    let fo = fresh_prop.propagate(&mut fresh_trail, &st, lvl, None, &mut clk);
    let co = cloned_prop.propagate(&mut cloned_trail, &st, lvl, None, &mut clk);
    assert_eq!(fo, co);
    assert_eq!(fresh_trail, cloned_trail);

    fresh_trail.rollback_to(fm);
    fresh_prop.rollback_to(fp);
    cloned_trail.rollback_to(cm);
    cloned_prop.rollback_to(cp);
    assert_eq!(fresh_trail, cloned_trail);

    // Diverging conflict decision produces identical Conflict witness on both.
    let _ = fresh_trail.push_decision(trail::Literal::lower(x, 1));
    let _ = fresh_trail.push_decision(trail::Literal::lower(y, 1));
    let _ = cloned_trail.push_decision(trail::Literal::lower(x, 1));
    let _ = cloned_trail.push_decision(trail::Literal::lower(y, 1));
    let fc = fresh_prop.propagate(&mut fresh_trail, &st, lvl, None, &mut clk);
    let cc = cloned_prop.propagate(&mut cloned_trail, &st, lvl, None, &mut clk);
    assert!(matches!(fc, propagation::PropagateOutcome::Conflict { .. }));
    assert_eq!(fc, cc);
}

#[test]
fn propagate_returns_invariant_instead_of_conflict_on_trail_column_error() {
    let mut mb = builder::Builder::new();
    let x = mb.add_binary().unwrap();
    let y = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 1), (y, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());

    let mut short_mb = builder::Builder::new();
    let sx = short_mb.add_binary().unwrap();
    short_mb
        .add_level(
            objective::Sense::Minimize,
            vec![(sx, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let short_km = model::Model::from_problem(&short_mb.build().unwrap()).unwrap();
    let mut short_trail = trail::Trail::from_model(&short_km);
    let _ = short_trail
        .push_decision(trail::Literal::upper(sx, 0))
        .unwrap();

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::default();
    let mut prop = propagation::Propagation::new(km);
    let out = prop.propagate(
        &mut short_trail,
        &st,
        objective::LevelId::new(0),
        None,
        &mut clk,
    );
    assert!(
        matches!(out, propagation::PropagateOutcome::Invariant(_)),
        "expected Invariant on out-of-range trail column, got {out:?}"
    );
}

#[test]
fn apply_literal_returns_invariant_on_out_of_range_column() {
    let mut mb = builder::Builder::new();
    let x = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(km);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let invalid = trail::Literal::lower(column::Id::new(99), 1);
    let res = prop.apply_literal(&mut tr, invalid, trail::TrailReason::Decision, &mut clk);
    assert!(res.is_err(), "expected Err(invariant::Error), got {res:?}");
}

#[test]
fn linear_row_mid_scan_enables_opposite_bound_unbounded_and_finite() {
    // Case 1: unbounded lower bounds drop free_min from 2 -> 0 mid-scan, enabling hi=29.
    let mut mb1 = builder::Builder::new();
    let u0 = mb1
        .add_column(
            column::Column::sided(
                column::Side::Free,
                column::Side::Finite(5),
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let u1 = mb1
        .add_column(
            column::Column::sided(
                column::Side::Free,
                column::Side::Finite(5),
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let u2 = mb1.add_integer(9, 10).unwrap();
    mb1.add_linear_domain(
        vec![(u0, 2), (u1, 2), (u2, 1)],
        domain::Range::Equal(29),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb1.add_level(
        objective::Sense::Minimize,
        vec![(u2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km1 = Arc::new(model::Model::from_problem(&mb1.build().unwrap()).unwrap());
    let mut tr1 = trail::Trail::from_model(&km1);
    let mut prop1 = propagation::Propagation::new(km1);
    let mut clk1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::default();
    let out1 = prop1.propagate(&mut tr1, &st, objective::LevelId::new(0), None, &mut clk1);
    assert_eq!(
        out1,
        propagation::PropagateOutcome::Consistent { applied: 3 }
    );
    assert_eq!(tr1.box_of(u0).unwrap().lower, domain::Endpoint::Finite(5));
    assert_eq!(tr1.box_of(u1).unwrap().lower, domain::Endpoint::Finite(5));
    assert_eq!(tr1.box_of(u2).unwrap().upper, domain::Endpoint::Finite(9));
    assert_eq!(
        prop1
            .activities
            .linear_reach
            .first()
            .map(|row| row.max(&prop1.sync.boxes_cache)),
        Some(0)
    );

    // Case 2: all-finite bounds shrink slack below max_sp mid-scan, enabling hi=29.
    let mut mb2 = builder::Builder::new();
    let f0 = mb2.add_integer(0, 5).unwrap();
    let f1 = mb2.add_integer(0, 5).unwrap();
    let f2 = mb2.add_integer(9, 10).unwrap();
    mb2.add_linear_domain(
        vec![(f0, 2), (f1, 2), (f2, 1)],
        domain::Range::Equal(29),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb2.add_level(
        objective::Sense::Minimize,
        vec![(f2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km2 = Arc::new(model::Model::from_problem(&mb2.build().unwrap()).unwrap());
    let mut tr2 = trail::Trail::from_model(&km2);
    let mut prop2 = propagation::Propagation::new(km2);
    let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let out2 = prop2.propagate(&mut tr2, &st, objective::LevelId::new(0), None, &mut clk2);
    assert_eq!(
        out2,
        propagation::PropagateOutcome::Consistent { applied: 3 }
    );
    assert_eq!(tr2.box_of(f2).unwrap().upper, domain::Endpoint::Finite(9));
    assert_eq!(
        prop2
            .activities
            .linear_reach
            .first()
            .map(|row| row.max(&prop2.sync.boxes_cache)),
        Some(0)
    );

    // Case 3: symmetric hi -> lo direction on an all-finite equality row.
    let mut mb3 = builder::Builder::new();
    let s0 = mb3.add_integer(0, 5).unwrap();
    let s1 = mb3.add_integer(0, 5).unwrap();
    let s2 = mb3.add_integer(0, 1).unwrap();
    mb3.add_linear_domain(
        vec![(s0, 2), (s1, 2), (s2, 1)],
        domain::Range::Equal(1),
        constraint::Origin::Model(constraint::Tag::new(2)),
    )
    .unwrap();
    mb3.add_level(
        objective::Sense::Minimize,
        vec![(s2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km3 = Arc::new(model::Model::from_problem(&mb3.build().unwrap()).unwrap());
    let mut tr3 = trail::Trail::from_model(&km3);
    let mut prop3 = propagation::Propagation::new(km3);
    let mut clk3 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let out3 = prop3.propagate(&mut tr3, &st, objective::LevelId::new(0), None, &mut clk3);
    assert_eq!(
        out3,
        propagation::PropagateOutcome::Consistent { applied: 3 }
    );
    assert_eq!(tr3.box_of(s0).unwrap().upper, domain::Endpoint::Finite(0));
    assert_eq!(tr3.box_of(s1).unwrap().upper, domain::Endpoint::Finite(0));
    assert_eq!(tr3.box_of(s2).unwrap().lower, domain::Endpoint::Finite(1));
    assert_eq!(
        prop3
            .activities
            .linear_reach
            .first()
            .map(|row| row.max(&prop3.sync.boxes_cache)),
        Some(0)
    );
}

#[test]
fn linear_row_mid_scan_conflict_on_fixed_column() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 5).unwrap();
    let x1 = mb.add_integer(0, 5).unwrap();
    let x2 = mb.add_integer(9, 9).unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 1)],
        domain::Range::Equal(28),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
    let row_id = km.linear_rows().first().unwrap().id;
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(km);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::default();
    let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert_eq!(
        out,
        propagation::PropagateOutcome::Conflict {
            constraint: Some(row_id),
            witness: Some(propagation::ConflictWitness::Constraint { id: row_id }),
        }
    );
}

#[test]
fn adjust_term_delta_matches_overflow_recompute_at_i128_max() {
    let mut act = super::activity::RowActivity::default();
    let terms: [(i64, domain::Endpoint, domain::Endpoint); 5] = [
        (
            i64::MIN,
            domain::Endpoint::Finite(i64::MIN),
            domain::Endpoint::Finite(i64::MIN),
        ),
        (1, domain::Endpoint::Finite(-2), domain::Endpoint::Free),
        (
            i64::MAX,
            domain::Endpoint::Finite(i64::MAX),
            domain::Endpoint::Finite(i64::MAX),
        ),
        (
            i64::MAX,
            domain::Endpoint::Finite(2),
            domain::Endpoint::Finite(2),
        ),
        (1, domain::Endpoint::Finite(2), domain::Endpoint::Free),
    ];
    for (coeff, lo, hi) in terms {
        let cbox = trail::ColBox {
            lower: lo,
            upper: hi,
            integrality: column::Integrality::Integer,
        };
        act.add_term(coeff, cbox);
    }
    assert_eq!(act.overflow_terms, 0);
    assert_eq!(act.min_finite, i128::MAX);

    let old_box = trail::ColBox {
        lower: domain::Endpoint::Finite(-2),
        upper: domain::Endpoint::Free,
        integrality: column::Integrality::Integer,
    };
    let new_box = trail::ColBox {
        lower: domain::Endpoint::Finite(-2),
        upper: domain::Endpoint::Finite(9),
        integrality: column::Integrality::Integer,
    };
    let delta = super::activity::ColumnDelta::new(old_box, new_box);
    assert!(
        !act.try_adjust_term_delta(1, &delta),
        "unchanged lower endpoint -2 at min_finite == i128::MAX must trigger overflow fallback"
    );
}

#[test]
fn row_reach_is_the_exact_slack_threshold_of_bound_derivation() {
    // On a single-term gate, `slack < reach` must hold exactly when the derivation accepts a
    // tighter bound, on either side, for both integralities and both coefficient signs.
    let mut accepted = 0_usize;
    for integrality in [
        column::Integrality::Integer,
        column::Integrality::Continuous,
    ] {
        for coeff in [-7_i64, -1, 1, 3, 1_000] {
            for (lower, width) in [
                (0_i64, 0_i64),
                (0, 1),
                (-3, 2),
                (5, 1_023),
                (5, 1_024),
                (-9, 1_025),
                (0, 5_000),
            ] {
                let cbox = trail::ColBox {
                    lower: domain::Endpoint::Finite(lower),
                    upper: domain::Endpoint::Finite(lower + width),
                    integrality,
                };
                let term = model::CsrTerm {
                    column: column::Id::new(0),
                    coeff,
                };
                let (act, row) = super::activity::RowActivity::compute_with_reach(&[term], &[cbox]);
                let reach = i64::try_from(row.max(&[cbox])).unwrap();
                let slacks = [0, 1, reach / 2, reach - 1, reach, reach + 1, 2 * reach + 1];
                for slack in slacks.into_iter().filter(|&s| s >= 0) {
                    let hi = i64::try_from(act.min_finite).unwrap() + slack;
                    let lo = i64::try_from(act.max_finite).unwrap() - slack;
                    for (lo, hi) in [(None, Some(hi)), (Some(lo), None)] {
                        let lit =
                            super::bounds::derive_bound_literal_checked(term, cbox, act, lo, hi);
                        assert_eq!(
                            lit.is_some(),
                            slack < reach,
                            "{integrality:?} coeff={coeff} width={width} slack={slack}"
                        );
                        assert_eq!(
                            super::activity::ScanGate::new(act, lo, hi).admits(i128::from(reach)),
                            slack < reach,
                            "gate: {integrality:?} coeff={coeff} width={width} slack={slack}"
                        );
                        accepted = accepted.saturating_add(usize::from(lit.is_some()));
                    }
                }
            }
        }
    }
    assert!(accepted > 0);
}

#[test]
fn scan_gate_admits_every_term_a_free_activity_end_can_tighten() {
    // With free terms on a side, only the lone unbounded term can gain a bound from it.
    let cbox = |lower, upper| trail::ColBox {
        lower,
        upper,
        integrality: column::Integrality::Integer,
    };
    let finite = domain::Endpoint::Finite;
    let free = domain::Endpoint::Free;
    let bounded = cbox(finite(0), finite(9));
    let above = cbox(finite(0), free);
    let below = cbox(free, finite(4));
    let open = cbox(free, free);
    let sides = [(None, Some(3)), (Some(-3), None), (Some(-2), Some(5))];
    let mut derived = 0_usize;
    for row_boxes in [
        [bounded, bounded],
        [bounded, above],
        [bounded, below],
        [above, below],
        [above, above],
        [bounded, open],
        [above, open],
    ] {
        for signs in [[1_i64, 1], [1, -2], [-3, 1], [-1, -1]] {
            let terms = signs
                .iter()
                .zip(0_u32..)
                .map(|(&coeff, slot)| model::CsrTerm {
                    column: column::Id::new(slot),
                    coeff,
                })
                .collect::<Vec<_>>();
            let act = super::activity::RowActivity::compute(&terms, &row_boxes);
            for (lo, hi) in sides {
                let gate = super::activity::ScanGate::new(act, lo, hi);
                for (&term, &cbox) in terms.iter().zip(&row_boxes) {
                    let reach = super::activity::BoxReach::new(cbox).of_term(term.coeff);
                    if super::bounds::derive_bound_literal_checked(term, cbox, act, lo, hi)
                        .is_some()
                    {
                        derived += 1;
                        assert!(
                            gate.admits(reach),
                            "{row_boxes:?} {signs:?} ({lo:?}, {hi:?})"
                        );
                    }
                }
            }
        }
    }
    assert!(derived > 0);
}

/// Binary knapsack `sum weights * x <= cap`, propagated to its root fixpoint.
fn settled_knapsack(
    weights: &[i64],
    cap: i64,
) -> (Vec<column::Id>, trail::Trail, propagation::Propagation) {
    let mut b = builder::Builder::new();
    let cols: Vec<_> = weights.iter().map(|_| b.add_binary().unwrap()).collect();
    b.add_linear_domain(
        cols.iter().copied().zip(weights.iter().copied()).collect(),
        domain::Range::AtMost(cap),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
    let mut tr = trail::Trail::from_model(&km);
    let mut prop = propagation::Propagation::new(km);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::default();
    let _ = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    (cols, tr, prop)
}

/// Sub-ticks and literals applied by propagating the decision `lit`.
fn decide(
    prop: &mut propagation::Propagation,
    tr: &mut trail::Trail,
    lit: trail::Literal,
) -> (u64, usize) {
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let st = structure::Structure::default();
    let _ = tr.push_decision(lit).unwrap();
    let out = prop.propagate(tr, &st, objective::LevelId::new(0), None, &mut clk);
    let propagation::PropagateOutcome::Consistent { applied } = out else {
        panic!("{out:?}");
    };
    (clk.spent_sub_ticks(), applied)
}

#[test]
fn fixing_the_widest_term_of_a_row_does_not_rescan_it() {
    // Setting the weight-50 column leaves slack 10, below its own old spread but above every
    // other weight, so nothing can tighten and the cost must not grow with the row.
    let cost = |len: usize| {
        let mut weights = vec![1_i64; len];
        weights.push(50);
        let (cols, mut tr, mut prop) = settled_knapsack(&weights, 60);
        let widest = *cols.last().unwrap();
        let (mark, prop_mark) = (tr.mark(), prop.mark());
        let first = decide(&mut prop, &mut tr, trail::Literal::lower(widest, 1));
        // The bound must come back with the column on rollback.
        tr.rollback_to(mark);
        prop.rollback_to(prop_mark);
        let row = prop.activities.linear_reach.first().unwrap();
        assert_eq!(row.max(&prop.sync.boxes_cache), 50);
        first
    };
    let (short, applied) = cost(100);
    assert_eq!(applied, 0);
    assert_eq!(cost(4_000), (short, 0));
}

#[test]
fn a_scan_drops_its_own_requeue_once_the_row_is_settled() {
    // Slack 4 fixes the weight-5 column and then admits both weight-2 columns.
    let (cols, mut tr, mut prop) = settled_knapsack(&[6, 5, 2, 2], 10);
    let (first, second) = (*cols.first().unwrap(), *cols.get(1).unwrap());
    let _ = tr.push_decision(trail::Literal::lower(first, 1)).unwrap();
    prop.sync_from_trail(&tr);
    assert_eq!(prop.queues.linear_queue.pop_first(), Some(0));
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let step = prop.propagate_linear_row(0, &mut tr, &mut clk);
    assert!(matches!(step, super::bounds::StepOutcome::Ok(1)));
    assert_eq!(
        tr.box_of(second).unwrap().upper,
        domain::Endpoint::Finite(0)
    );
    assert!(prop.queues.linear_queue.is_empty());
}

#[test]
fn a_scan_keeps_its_requeue_while_the_opposite_side_can_tighten() {
    // Tightening one side of an equality can open the other for a term the scan has already
    // passed: a dropped row must be at its fixpoint, and some rows must stay queued.
    let mut rng = 0x5851_f42d_4c95_7f2d_u64;
    let mut next = |bound: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        i64::try_from(rng % bound).unwrap()
    };
    let mut kept = 0_usize;
    for _ in 0..2_000 {
        let mut b = builder::Builder::new();
        let terms: Vec<_> = (0..4)
            .map(|_| {
                let col = b.add_integer(0, 1 + next(9)).unwrap();
                (
                    col,
                    if next(2) == 0 {
                        1 + next(6)
                    } else {
                        -1 - next(6)
                    },
                )
            })
            .collect();
        let range = domain::Range::Equal(next(30) - 10);
        let origin = constraint::Origin::Model(constraint::Tag::new(0));
        if b.add_linear_domain(terms.clone(), range, origin).is_err() {
            continue;
        }
        let Ok(problem) = b.build() else { continue };
        let km = Arc::new(model::Model::from_problem(&problem).unwrap());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let _ = prop.queues.linear_queue.pop_first();
        let step = prop.propagate_linear_row(0, &mut tr, &mut clk);
        if !matches!(step, super::bounds::StepOutcome::Ok(_)) {
            continue;
        }
        if prop.queues.linear_queue.is_empty() {
            let mut settled = tr.clone();
            let ok = reference_linear_fixpoint(&[(terms, range)], &mut settled);
            assert!(ok);
            assert_eq!(settled.boxes(), tr.boxes(), "a dropped row still tightens");
        } else {
            kept = kept.saturating_add(1);
        }
    }
    assert!(kept > 0, "some ranged rows must need a second scan");
}

#[test]
fn queued_columns_without_implications_or_cliques_cost_one_scan_op() {
    let (cols, mut tr, mut prop) = settled_knapsack(&vec![1; 64], 64);
    for &col in &cols {
        let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
    }
    prop.sync_from_trail(&tr);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    prop.record_pending_work(&mut clk);
    assert_eq!(prop.queues.col_struct_queue.len(), 64);
    let st = structure::Structure::default();
    let _ = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
    assert!(prop.queues.col_struct_queue.is_empty());
    let stats = clk.stats();
    assert_eq!(stats.get(clock::CounterFamily::Scan), 64);
}

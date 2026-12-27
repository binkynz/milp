use milp_core::problem::{column, constraint};
use milp_core::space::{node, validity};
use milp_core::{clock, domain};
use milp_exact::number;
use milp_model::kernel::{cut, cut_proof};
use milp_model::policy;

use crate::{control as scheduler, settings};

fn gomory_cuts(count: u64) -> Vec<cut::Cut> {
    (0..count).map(|i| gomory_cut(i, 1)).collect()
}

fn gomory_cut(first_col: u64, len: u64) -> cut::Cut {
    cut_of(cut::SeparatorSlot::Gomory, first_col, len)
}

fn slot_cut(slot: cut::SeparatorSlot) -> cut::Cut {
    cut_of(slot, 0, 1)
}

fn cut_of(slot: cut::SeparatorSlot, first_col: u64, len: u64) -> cut::Cut {
    let proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(
            validity::Validity::below(node::NodeId::new(0, 0)),
            false,
        ),
        cut_proof::CombinedProof::new(
            vec![(
                cut_proof::RowPremise::problem(constraint::Id::new(0), domain::Side::Upper, 1, 1),
                1,
            )],
            Vec::new(),
            1,
            cut_proof::RoundMode::Exact,
        ),
    );
    let terms = (first_col..first_col.saturating_add(len))
        .map(|c| (column::Id::new(u32::try_from(c).expect("col")), 1))
        .collect();
    cut::Cut::new(slot, terms, 0, proof).expect("cut")
}

// One round applying cuts of the given lengths and moving the bound from 1_000 to `bound`.
fn round_with_lengths(
    mode: scheduler::ContextMode,
    lengths: &[u64],
    bound: i64,
) -> scheduler::CutLoopDecision {
    let mut pol = policy::CutsPolicy::default();
    pol.node_rounds = policy::BoundCount::const_new(4);
    let mut ctrl = scheduler::CutLoopController::new(
        pol,
        mode,
        1_000,
        1_000,
        clock::DetClock::work_units_to_sub_ticks(4_096),
        Some(number::Rational::from(1_000_i64)),
    );
    let cuts: Vec<cut::Cut> = lengths.iter().map(|&len| gomory_cut(0, len)).collect();
    let generated = slot_map(&[(cut::SeparatorSlot::Gomory, cuts.len())]);
    let work = slot_map(&[(cut::SeparatorSlot::Gomory, 1)]);
    ctrl.observe_round_families(&generated, &cuts, &work);
    ctrl.record_round_with_roi_work(
        cuts.len(),
        1,
        (1, 1),
        Some(&number::Rational::from(bound)),
        None,
        false,
    )
}

#[test]
fn tailing_root_round_stops_only_when_its_cuts_are_dense() {
    let root = scheduler::ContextMode::Root;
    let stops = |mode, lengths: &[u64], bound| {
        matches!(
            round_with_lengths(mode, lengths, bound),
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        )
    };
    for count in [1_usize, 10, 40] {
        assert!(stops(root, &vec![100; count], 1_000), "{count}");
        assert!(!stops(root, &vec![99; count], 1_000), "{count}");
        // A dense round that still moves the bound keeps the loop running.
        assert!(!stops(root, &vec![100; count], 1_100), "{count}");
        assert!(
            !stops(
                scheduler::ContextMode::TreeNode { depth: 1 },
                &vec![100; count],
                1_000
            ),
            "{count}"
        );
    }
    // One very long cut lifts the mean, but not the share of long cuts.
    let mut lengths = vec![1; 9];
    lengths.push(5_000);
    assert!(!stops(root, &lengths, 1_000));
    let mut lengths = vec![200; 9];
    lengths.push(1);
    assert!(stops(root, &lengths, 1_000));
    assert!(!stops(root, &[], 1_000));
}

fn slot_map<T: Copy>(
    entries: &[(cut::SeparatorSlot, T)],
) -> [Option<T>; cut::SeparatorSlot::ALL.len()] {
    let mut out = [None; cut::SeparatorSlot::ALL.len()];
    for &(slot, val) in entries {
        if let Some(cell) = out.get_mut(slot.bit() as usize) {
            *cell = Some(val);
        }
    }
    out
}

fn yield_round(
    ctrl: &mut scheduler::CutLoopController,
    count: u64,
    spent: u64,
    bound: i64,
) -> scheduler::CutLoopDecision {
    let generated = slot_map(&[(
        cut::SeparatorSlot::Gomory,
        usize::try_from(count).expect("count"),
    )]);
    let work = slot_map(&[(cut::SeparatorSlot::Gomory, spent)]);
    ctrl.observe_round_families(&generated, &gomory_cuts(count), &work);
    ctrl.record_round_with_roi_work(
        usize::try_from(count).expect("count"),
        1,
        (spent, spent),
        Some(&number::Rational::from(bound)),
        None,
        false,
    )
}

#[test]
fn productive_family_is_funded_at_its_measured_cut_cost_until_it_tails_off_or_dries_up() {
    let pol = policy::CutsPolicy::default();
    let gomory = settings::FamilyMask::new(0).with(cut::SeparatorSlot::Gomory);
    let seed = clock::DetClock::work_units_to_sub_ticks(4_096);
    for cost_wu in [256_u64, 16_384, 1_048_576] {
        for count in 1_u64..=3 {
            let cost = clock::DetClock::work_units_to_sub_ticks(cost_wu);
            let new_ctrl = || {
                let mut ctrl = scheduler::CutLoopController::new(
                    pol,
                    scheduler::ContextMode::Root,
                    40,
                    80_000,
                    seed,
                    Some(number::Rational::from(1_000_i64)),
                )
                .with_max_rounds(16);
                ctrl.anchor_total_work(cost.saturating_mul(16));
                ctrl
            };
            let mut ctrl = new_ctrl();
            assert_eq!(ctrl.funding_floor(cut::SeparatorSlot::Gomory), 0);
            let dec = yield_round(&mut ctrl, count, cost.saturating_mul(count), 1_100);
            assert!(matches!(dec, scheduler::CutLoopDecision::Continue { .. }));
            let floor = ctrl.funding_floor(cut::SeparatorSlot::Gomory);
            assert_eq!(
                floor,
                cost.min(ctrl.ledger.remaining_total_work),
                "{cost_wu}/{count}"
            );
            let budget = ctrl.next_round_budget();
            assert!(budget.work_remaining >= floor);
            let alloc = ctrl.allocate_family_budgets(gomory, budget.work_remaining);
            assert!(
                alloc
                    .get(cut::SeparatorSlot::Gomory.bit() as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0)
                    >= floor
            );

            // A funded round that yields nothing spends the grace.
            let none = slot_map(&[(cut::SeparatorSlot::Gomory, 0_usize)]);
            let empty_work = [None; cut::SeparatorSlot::ALL.len()];
            ctrl.observe_round_families(&none, &[], &empty_work);
            assert_eq!(ctrl.funding_floor(cut::SeparatorSlot::Gomory), 0);

            // A yielding round that leaves the bound in tail-off unfunds the family too.
            let mut flat = new_ctrl();
            let _ = yield_round(&mut flat, count, cost.saturating_mul(count), 1_100);
            let _ = yield_round(&mut flat, count, cost.saturating_mul(count), 1_100);
            assert_eq!(flat.funding_floor(cut::SeparatorSlot::Gomory), 0);
        }
    }

    // Tree-node rounds are priced by the tree and never draw root funding.
    let mut node_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::TreeNode { depth: 1 },
        40,
        80_000,
        seed,
        Some(number::Rational::from(1_000_i64)),
    );
    let _ = yield_round(&mut node_ctrl, 1, seed, 1_100);
    assert_eq!(node_ctrl.funding_floor(cut::SeparatorSlot::Gomory), 0);
}

/// Runs a round applying a cut of `first`, then one applying a cut of `second` while `slot` runs
/// out of work, leaving the bound flat. Returns the second decision with the budgets of the
/// opening round and of the round after it.
fn starve_after_yield(
    mode: scheduler::ContextMode,
    slot: cut::SeparatorSlot,
    [first, second]: [cut::SeparatorSlot; 2],
    hold: policy::Switch,
) -> (scheduler::CutLoopDecision, u64, u64) {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut ctrl = scheduler::CutLoopController::new(
        policy::CutsPolicy::default(),
        mode,
        200,
        200,
        wu(100_000),
        Some(number::Rational::from(100_i64)),
    )
    .with_max_rounds(10)
    .with_budget_hold(hold);
    // Enough separation work for the taper and for the flat-round stop. Every re-solve costs one
    // root LP, so the full budget stays the same.
    let sep = wu(50_000);
    let resolve = wu(100_000);
    let opening = ctrl.next_round_budget().work_remaining;
    let mut round = |starved, applied: &[cut::Cut], bound: i64| {
        ctrl.set_starved_families(starved);
        let generated = slot_map(&[(slot, 0_usize), (cut::SeparatorSlot::Flow, 0)]);
        ctrl.observe_round_families(&generated, applied, &slot_map(&[(slot, sep)]));
        let decision = ctrl.record_round_with_roi_work(
            1,
            1,
            (sep, sep.saturating_add(resolve)),
            Some(&number::Rational::from(bound)),
            None,
            false,
        );
        (decision, ctrl.next_round_budget().work_remaining)
    };
    let none = settings::FamilyMask::new(0);
    let _ = round(none, &[slot_cut(first)], 110);
    let (decision, after) = round(none.with(slot), &[slot_cut(second)], 110);

    (decision, opening, after)
}

#[test]
fn starving_the_yielding_row_families_restores_the_root_budget_and_keeps_the_loop() {
    use cut::SeparatorSlot::{Flow, Gomory, Knapsack, Mir};
    let root = scheduler::ContextMode::Root;
    let (on, off) = (policy::Switch::On, policy::Switch::Off);
    let stops = |mode, slot, applied, hold| {
        let (decision, ..) = starve_after_yield(mode, slot, applied, hold);
        matches!(decision, scheduler::CutLoopDecision::Stop(_))
    };
    for (slot, other) in [(Mir, Knapsack), (Knapsack, Mir)] {
        let (decision, opening, after) = starve_after_yield(root, slot, [slot, Flow], on);
        assert!(
            matches!(decision, scheduler::CutLoopDecision::Continue { .. }),
            "{slot:?}"
        );
        assert_eq!(after, opening, "{slot:?}");

        assert!(stops(root, slot, [slot, Flow], off), "{slot:?}");
        // A family without a cut so far has shown nothing worth paying for.
        assert!(stops(root, slot, [Flow, Flow], on), "{slot:?}");
        // The share still buys cuts of the other row family.
        assert!(stops(root, slot, [slot, other], on), "{slot:?}");
    }
    // Tableau rows and tree nodes keep the taper.
    assert!(stops(root, Gomory, [Gomory, Flow], on));
    let node = scheduler::ContextMode::TreeNode { depth: 1 };
    let held = starve_after_yield(node, Mir, [Mir, Flow], on);
    let tapered = starve_after_yield(node, Mir, [Mir, Flow], off);
    assert_eq!(held, tapered);
}

#[test]
fn root_total_cut_work_follows_the_measured_root_lp_above_the_seed() {
    let pol = policy::CutsPolicy::default();
    for seed_wu in [1_024_u64, 65_536, 524_288] {
        let seed = clock::DetClock::work_units_to_sub_ticks(seed_wu);
        let mut prev = 0;
        for mult in [1_u64, 2, 3] {
            let mut ctrl = scheduler::CutLoopController::new(
                pol,
                scheduler::ContextMode::Root,
                40,
                80_000,
                seed,
                None,
            );
            let seeded = ctrl.ledger.remaining_total_work;
            ctrl.anchor_total_work(seed.saturating_mul(mult));
            assert!(ctrl.ledger.remaining_total_work >= seeded);
            assert!(ctrl.ledger.remaining_total_work > prev);
            assert_eq!(mult == 1, ctrl.ledger.remaining_total_work == seeded);
            prev = ctrl.ledger.remaining_total_work;
        }
    }
}

#[test]
fn smooth_roi_factor_tapers_monotonically_without_row_cliffs() {
    let at_500 = scheduler::smooth_row_roi_ppm(500);
    let at_1500 = scheduler::smooth_row_roi_ppm(1_500);
    let at_1850 = scheduler::smooth_row_roi_ppm(1_850);
    let at_1851 = scheduler::smooth_row_roi_ppm(1_851);
    let at_2500 = scheduler::smooth_row_roi_ppm(2_500);
    let at_2501 = scheduler::smooth_row_roi_ppm(2_501);
    let at_3000 = scheduler::smooth_row_roi_ppm(3_000);

    assert!(at_500 > at_1500);
    assert!(at_1500 > at_1850);
    assert!(at_1850 - at_1851 <= 500);
    assert!(at_2500 - at_2501 <= 500);
    assert!(at_1500 > at_3000);
    assert!(at_3000 >= 250_000);
}

#[test]
fn merge_workers_advances_zero_rounds_at_most_once_per_epoch() {
    let mut state = scheduler::CutSchedulerState::new(policy::CutStrategy::Balanced);
    let workers = [
        scheduler::WorkerRoundSummary {
            cuts_applied: 0,
            nnz_applied: 0,
            work_spent: 100,
            rounds_completed: 3,
        },
        scheduler::WorkerRoundSummary {
            cuts_applied: 0,
            nnz_applied: 0,
            work_spent: 200,
            rounds_completed: 5,
        },
    ];
    scheduler::CutLoopController::merge_workers(&mut state, &workers);
    assert_eq!(state.zero_rounds(), 1);
    assert_eq!(state.rounds_completed(), 1);
    assert_eq!(state.total_work_spent(), 300);
}

#[test]
fn with_max_rounds_is_independent_of_root_lp_work() {
    let pol = policy::CutsPolicy::default();
    let low_lp = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        500,
        500,
        1_000_000,
        None,
    )
    .with_max_rounds(20);
    let high_lp = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        5_000,
        5_000,
        600_000_000,
        None,
    )
    .with_max_rounds(20);
    let tree_high_lp = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::TreeNode { depth: 2 },
        5_000,
        5_000,
        600_000_000,
        None,
    )
    .with_max_rounds(7);
    let default_root = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        5_000,
        5_000,
        600_000_000,
        None,
    );

    assert_eq!(low_lp.effective_max_rounds(), 20);
    assert_eq!(high_lp.effective_max_rounds(), 20);
    assert_eq!(tree_high_lp.effective_max_rounds(), 7);
    assert_eq!(default_root.effective_max_rounds(), pol.root_rounds.get());
}

#[test]
fn seed_from_pool_history_sets_productive_and_idle_streaks() {
    let mut ctrl = scheduler::CutLoopController::new(
        policy::CutsPolicy::default(),
        scheduler::ContextMode::TreeNode { depth: 1 },
        100,
        100,
        50_000,
        None,
    );
    let mut counts = [0_u64; cut::SeparatorSlot::ALL.len()];
    let flow_idx = usize::try_from(cut::SeparatorSlot::Flow.bit()).unwrap_or(0);
    let knap_idx = usize::try_from(cut::SeparatorSlot::Knapsack.bit()).unwrap_or(0);
    if let Some(cell) = counts.get_mut(flow_idx) {
        *cell = 12;
    }
    ctrl.seed_from_pool_history(&counts);

    assert_eq!(
        ctrl.state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(flow_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .applied,
        12
    );
    assert_eq!(
        ctrl.state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(flow_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        0
    );
    assert_eq!(
        ctrl.state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(knap_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        2
    );
}

#[test]
fn loose_primal_incumbent_does_not_trigger_premature_tail_off() {
    let mut ctrl = scheduler::CutLoopController::new(
        policy::CutsPolicy::default(),
        scheduler::ContextMode::Root,
        200,
        200,
        100_000,
        Some(number::Rational::from(10_i64)),
    )
    .with_max_rounds(10);
    let inc = number::Rational::from(10_000_000_i64);
    let b1 = number::Rational::from(11_i64);
    let dec1 = ctrl.record_round(2, 10, 50_000, Some(&b1), Some(&inc), false);
    assert!(matches!(dec1, scheduler::CutLoopDecision::Continue { .. }));

    // Gain of 1 from 11 -> 12 has ~9% base relative gain even though gap to `inc` is ~1e7.
    let b2 = number::Rational::from(12_i64);
    let dec2 = ctrl.record_round(2, 10, 50_000, Some(&b2), Some(&inc), false);
    assert!(matches!(dec2, scheduler::CutLoopDecision::Continue { .. }));
}

#[test]
fn round_zero_front_loads_budget_and_survives_degenerate_lp_resolve_cost() {
    let mut pol = policy::CutsPolicy::default();
    pol.tail_off.stagnation_rounds = policy::PositiveCount::const_new(2);
    let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
    let mut ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        1_000,
        1_000,
        root_lp,
        Some(number::Rational::from(100_i64)),
    );
    let r0 = ctrl.next_round_budget();
    // Round 0 grants a positive, bounded cut and work budget within `root_lp`, `2 * cuts_cap`, and the ledger.
    let base_cuts = usize::try_from(pol.budget.cuts_cap.get()).unwrap_or(1);
    assert!(r0.cuts_remaining > 0);
    assert!(r0.cuts_remaining <= base_cuts.saturating_mul(2));
    assert!(r0.work_remaining > 0);
    assert!(r0.work_remaining <= root_lp);
    assert!(r0.work_remaining <= ctrl.ledger.remaining_total_work);

    // Moderate separation + LP resolve work fits within budget and tails off after stagnation_rounds (2)
    // when at least 16 cuts are applied, or immediately on round >= 2 when < min_applied cuts apply with zero gain.
    let mod_lp_work = clock::DetClock::work_units_to_sub_ticks(4_000);
    let sep_work = clock::DetClock::work_units_to_sub_ticks(2_000);
    let same = number::Rational::from(100_i64);
    for round in 0..1 {
        let dec = ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work.saturating_add(mod_lp_work)),
            Some(&same),
            None,
            false,
        );
        assert!(
            matches!(dec, scheduler::CutLoopDecision::Continue { .. }),
            "expected Continue on plateau round {round}, got {dec:?}"
        );
    }
    let dec_final = ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_work, sep_work.saturating_add(mod_lp_work)),
        Some(&same),
        None,
        false,
    );
    assert!(matches!(
        dec_final,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::TailOff,
            ..
        })
    ));

    // Small-yield non-improving root rounds (`cuts_applied = 4`) continue through
    // `stagnation_rounds` (2) rather than aborting immediately on round 0.
    let mut small_yield_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        1_000,
        1_000,
        root_lp,
        Some(number::Rational::from(100_i64)),
    );
    let dec_r0 = small_yield_ctrl.record_round_with_roi_work(
        4,
        20,
        (sep_work, sep_work.saturating_add(mod_lp_work)),
        Some(&same),
        None,
        false,
    );
    assert!(matches!(
        dec_r0,
        scheduler::CutLoopDecision::Continue { .. }
    ));
    let dec_r1 = small_yield_ctrl.record_round_with_roi_work(
        4,
        20,
        (sep_work, sep_work.saturating_add(mod_lp_work)),
        Some(&same),
        None,
        false,
    );
    assert!(matches!(
        dec_r1,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::TailOff,
            ..
        })
    ));

    // Large LP resolve cost (above remaining_total_work, within 4x total root LP cap)
    // on a productive improving round must NOT drain remaining_total_work.
    let mut productive_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        1_000,
        1_000,
        root_lp,
        Some(number::Rational::from(100_i64)),
    );
    let large_lp_work = clock::DetClock::work_units_to_sub_ticks(250_000);
    let improved = number::Rational::from(110_i64);
    let dec_prod = productive_ctrl.record_round_with_roi_work(
        4,
        20,
        (sep_work, sep_work.saturating_add(large_lp_work)),
        Some(&improved),
        None,
        false,
    );
    assert!(matches!(
        dec_prod,
        scheduler::CutLoopDecision::Continue { .. }
    ));
    // Productive improving rounds continue smoothly even past 4x opening root LP work.
    let improved_more = number::Rational::from(120_i64);
    let dec_lp_cap = productive_ctrl.record_round_with_roi_work(
        4,
        20,
        (sep_work, sep_work.saturating_add(large_lp_work)),
        Some(&improved_more),
        None,
        false,
    );
    assert!(matches!(
        dec_lp_cap,
        scheduler::CutLoopDecision::Continue { .. }
    ));

    // Expensive LP resolve cost on a stagnant round (within 4x total cap) stops via resolve_stall_cap.
    let mut stagnant_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        1_000,
        1_000,
        root_lp,
        Some(number::Rational::from(100_i64)),
    );
    let stall_lp_work = clock::DetClock::work_units_to_sub_ticks(280_000);
    let dec_stall = stagnant_ctrl.record_round_with_roi_work(
        4,
        20,
        (sep_work, sep_work.saturating_add(stall_lp_work)),
        Some(&same),
        None,
        false,
    );
    assert!(matches!(
        dec_stall,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::TailOff,
            ..
        })
    ));
}

#[test]
fn root_cut_work_floor_and_strict_progress_tail_off_resist_premature_stop() {
    let mut pol = policy::CutsPolicy::default();
    pol.tail_off.stagnation_rounds = policy::PositiveCount::const_new(2);
    // Small opening LPs (500 WU) scale their round separation floor proportionally to
    // `lp_anchor` (bounded between 64 WU and 10_240 WU) without inflating tiny blocks 20x.
    let tiny_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        50,
        50,
        clock::DetClock::work_units_to_sub_ticks(500),
        None,
    );
    let tiny_budget = tiny_ctrl.next_round_budget();
    assert!(
        tiny_budget.work_remaining >= super::TINY_WORK_FLOOR,
        "expected tiny round-0 budget >= TINY_WORK_FLOOR ({}), got {}",
        super::TINY_WORK_FLOOR,
        tiny_budget.work_remaining
    );
    assert!(
        tiny_budget.work_remaining <= clock::DetClock::work_units_to_sub_ticks(500 * 2),
        "expected proportional tiny round-0 budget <= 1_000 WU, got {}",
        tiny_budget.work_remaining
    );

    let real_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        50,
        50,
        clock::DetClock::work_units_to_sub_ticks(32_768),
        None,
    );
    let real_budget = real_ctrl.next_round_budget();
    assert!(
        real_budget.work_remaining >= super::ROOT_BASE_FLOOR,
        "expected real round-0 budget >= ROOT_BASE_FLOOR ({}), got {}",
        super::ROOT_BASE_FLOOR,
        real_budget.work_remaining
    );
    assert!(
        real_budget.work_remaining > tiny_budget.work_remaining,
        "expected real round-0 budget ({}) to exceed tiny round-0 budget ({})",
        real_budget.work_remaining,
        tiny_budget.work_remaining
    );
    assert!(
        real_budget.work_remaining <= clock::DetClock::work_units_to_sub_ticks(32_768),
        "expected real round-0 budget within root LP, got {}",
        real_budget.work_remaining
    );

    // Real dual-bound progress above `tail_off_rel_ppm` keeps `stagnant_rounds == 0`,
    // and large-row root rounds scale both cut and work budgets upward without exceeding root LP.
    let mut large_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        10_000,
        10_000,
        clock::DetClock::work_units_to_sub_ticks(524_288),
        Some(number::Rational::from(10_000_i64)),
    );
    let large_budget = large_ctrl.next_round_budget();
    assert!(
        large_budget.cuts_remaining > real_budget.cuts_remaining,
        "expected large-row cuts cap ({}) > small-row cuts cap ({})",
        large_budget.cuts_remaining,
        real_budget.cuts_remaining
    );
    assert!(large_budget.work_remaining > real_budget.work_remaining);
    assert!(
        large_budget.work_remaining <= clock::DetClock::work_units_to_sub_ticks(524_288 / 4),
        "expected large round-0 budget within a quarter of root LP, got {}",
        large_budget.work_remaining
    );
    let lp_step = clock::DetClock::work_units_to_sub_ticks(10_000);
    let sep_step = clock::DetClock::work_units_to_sub_ticks(2_000);
    for step in 1_i64..=3 {
        let next_b = number::Rational::from(10_000_i64 + step * 25);
        let dec = large_ctrl.record_round_with_roi_work(
            4,
            20,
            (sep_step, sep_step + lp_step),
            Some(&next_b),
            None,
            false,
        );
        assert!(matches!(dec, scheduler::CutLoopDecision::Continue { .. }));
        assert_eq!(large_ctrl.state().stagnant_rounds(), 0);
    }

    // With >= 16 cuts applied, microscopic sub-1e-9 progress counts as stagnant
    // without halving family cooldown streaks until `stagnation_rounds` (4).
    let mut micro_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        10_000,
        10_000,
        clock::DetClock::work_units_to_sub_ticks(524_288),
        Some(number::Rational::from(10_000_i64)),
    );
    let zero_gen = slot_map(&[(cut::SeparatorSlot::Cglp, 0_usize)]);
    let empty_work = [None; cut::SeparatorSlot::ALL.len()];
    micro_ctrl.observe_round_families(&zero_gen, &[], &empty_work);
    micro_ctrl.observe_round_families(&zero_gen, &[], &empty_work);
    let cglp_idx = usize::try_from(cut::SeparatorSlot::Cglp.bit()).unwrap_or(0);
    assert_eq!(
        micro_ctrl
            .state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(cglp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        2
    );

    let micro_b1 =
        number::Rational::new(10_000_000_000_001_i128, 1_000_000_000_i128).expect("micro_b1");
    let micro_dec1 = micro_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_step, sep_step + lp_step),
        Some(&micro_b1),
        None,
        false,
    );
    assert!(matches!(
        micro_dec1,
        scheduler::CutLoopDecision::Continue { .. }
    ));
    assert_eq!(micro_ctrl.state().stagnant_rounds(), 1);
    assert_eq!(
        micro_ctrl
            .state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(cglp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        2
    );

    let micro_b2 =
        number::Rational::new(10_000_000_000_002_i128, 1_000_000_000_i128).expect("micro_b2");
    let micro_dec2 = micro_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_step, sep_step + lp_step),
        Some(&micro_b2),
        None,
        false,
    );
    assert!(matches!(
        micro_dec2,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::TailOff,
            ..
        })
    ));
    assert_eq!(micro_ctrl.state().stagnant_rounds(), 2);

    // Non-improving round with `< 16` cuts continues on round 0 and stops at `stagnation_rounds` (2).
    let mut small_row_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        126,
        126,
        clock::DetClock::work_units_to_sub_ticks(64_000),
        Some(number::Rational::from(100_i64)),
    );
    let same_small = number::Rational::from(100_i64);
    assert!(matches!(
        small_row_ctrl.record_round_with_roi_work(
            7,
            28,
            (sep_step, sep_step + lp_step),
            Some(&same_small),
            None,
            false,
        ),
        scheduler::CutLoopDecision::Continue { .. }
    ));
    assert!(matches!(
        small_row_ctrl.record_round_with_roi_work(
            7,
            28,
            (sep_step, sep_step + lp_step),
            Some(&same_small),
            None,
            false,
        ),
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::TailOff,
            ..
        })
    ));

    // Normalized exploration round 0 never exceeds 100% of `round_budget` and preserves floors.
    let explore_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        10_000,
        10_000,
        clock::DetClock::work_units_to_sub_ticks(524_288),
        Some(number::Rational::from(10_000_i64)),
    );
    let round_budget = clock::DetClock::work_units_to_sub_ticks(15_000);
    let alloc = explore_ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
    let total_alloc: u64 = alloc.iter().copied().flatten().sum();
    assert!(
        total_alloc <= round_budget,
        "exploration allocation exceeded 100% of round budget: {total_alloc} > {round_budget}"
    );
    for slot in [
        cut::SeparatorSlot::Gomory,
        cut::SeparatorSlot::Knapsack,
        cut::SeparatorSlot::Mir,
        cut::SeparatorSlot::Flow,
    ] {
        let fam = alloc
            .get(slot.bit() as usize)
            .copied()
            .flatten()
            .unwrap_or(0);
        assert!(
            fam >= clock::DetClock::work_units_to_sub_ticks(1_500),
            "family {slot:?} diluted below 1.5k WU on early round: {fam}"
        );
    }

    // Hyperbolic throttling scales down `next_round_budget` smoothly once cumulative cut work > lp_ref.
    let mut throttle_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        100,
        100,
        clock::DetClock::work_units_to_sub_ticks(100_000),
        Some(number::Rational::from(100_i64)),
    );
    let before_throttle = throttle_ctrl.next_round_budget().work_remaining;
    let big_sep = clock::DetClock::work_units_to_sub_ticks(150_000);
    let next_good = number::Rational::from(110_i64);
    let dec_throttle = throttle_ctrl.record_round_with_roi_work(
        20,
        80,
        (big_sep, big_sep),
        Some(&next_good),
        None,
        false,
    );
    if let scheduler::CutLoopDecision::Continue { next_budget, .. } = dec_throttle {
        assert!(
            next_budget.work_remaining < before_throttle,
            "expected hyperbolic throttling to reduce budget once cut work > lp_ref ({} >= {})",
            next_budget.work_remaining,
            before_throttle
        );
    } else {
        panic!("expected Continue under hyperbolic throttling, got {dec_throttle:?}");
    }
}

#[test]
fn root_slow_progress_keeps_the_loop_while_noise_gain_counts_as_stagnant() {
    let pol = policy::CutsPolicy::default();
    let root_lp = clock::DetClock::work_units_to_sub_ticks(150_000);
    let mut root_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    )
    .with_max_rounds(16);
    let sep_work = clock::DetClock::work_units_to_sub_ticks(2_048);
    let mod_lp = clock::DetClock::work_units_to_sub_ticks(16_384);

    // Tail-off rounds that still make slow progress (`rel_gain = 3e-4 > 1e-4`) continue beyond
    // 3 rounds without incrementing `stagnant_rounds`, bounded by budget/stall LP.
    for step in 1_i128..=5 {
        let b = number::Rational::new(100_000 + 30 * step, 100).expect("rat");
        let dec = root_ctrl.record_round_with_roi_work(
            4,
            16,
            (sep_work, sep_work.saturating_add(mod_lp)),
            Some(&b),
            None,
            false,
        );
        assert!(
            matches!(dec, scheduler::CutLoopDecision::Continue { .. }),
            "expected Continue on slow-progress step {step}, got {dec:?}"
        );
        assert_eq!(root_ctrl.state().stagnant_rounds(), 0);
    }

    // Gains at noise level (`rel_gain = 1e-5 < 1e-4`) count as stagnant and stop on round 3.
    let mut noise_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    )
    .with_max_rounds(16);
    for step in 1_i128..=3 {
        let b = number::Rational::new(100_000 + step, 100).expect("rat");
        let dec = noise_ctrl.record_round_with_roi_work(
            4,
            16,
            (sep_work, sep_work.saturating_add(mod_lp)),
            Some(&b),
            None,
            false,
        );
        assert_eq!(i128::from(noise_ctrl.state().stagnant_rounds()), step);
        assert_eq!(
            matches!(
                dec,
                scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                    reason: scheduler::StopReason::TailOff,
                    ..
                })
            ),
            step == 3,
            "round {step} returned {dec:?}"
        );
    }

    // The same bound step is progress once it closes a visible share of a tight gap,
    // landing strictly inside `(MIN_PROGRESS_REL_GAIN, threshold)` so the tail-off
    // progress branch itself is exercised (`base_rel = 1e-5`, `gain / gap = 2e-4`).
    let mut gap_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    );
    let near_inc = number::Rational::from(1_050_i64);
    let gap_dec = gap_ctrl.record_round_with_roi_work(
        4,
        16,
        (sep_work, sep_work.saturating_add(mod_lp)),
        Some(&number::Rational::new(100_001, 100).expect("rat")),
        Some(&near_inc),
        false,
    );
    assert!(matches!(
        gap_dec,
        scheduler::CutLoopDecision::Continue { .. }
    ));
    assert_eq!(gap_ctrl.state().stagnant_rounds(), 0);

    // Slow `< tail_off_rel_ppm` gain does NOT reset `stagnant_lp_resolve_work`, so
    // expensive resolves accumulate into `resolve_stall_cap`; only a gain past tail-off resets it.
    let mut tiny_stall_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    )
    .with_max_rounds(16);
    let half_cap_lp = clock::DetClock::work_units_to_sub_ticks(80_000);
    let tiny_b1 = number::Rational::new(100_030, 100).expect("tiny_b1");
    let tiny_dec1 = tiny_stall_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_work, sep_work.saturating_add(half_cap_lp)),
        Some(&tiny_b1),
        None,
        false,
    );
    assert!(matches!(
        tiny_dec1,
        scheduler::CutLoopDecision::Continue { .. }
    ));
    let tiny_b2 = number::Rational::new(100_060, 100).expect("tiny_b2");
    let tiny_dec2 = tiny_stall_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_work, sep_work.saturating_add(half_cap_lp)),
        Some(&tiny_b2),
        None,
        false,
    );
    assert!(matches!(
        tiny_dec2,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::TailOff,
            ..
        })
    ));

    // Improving round clearing configured `tail_off_rel_ppm` (1e-3) resets stall LP counter
    // instead of prematurely hitting `resolve_stall_cap`; a sub-threshold gain triggers it.
    let mut stall_pol = pol;
    stall_pol.tail_off.rel_ppm = policy::RatioPpm::const_clamped(1_000);
    let mut stall_ctrl = scheduler::CutLoopController::new(
        stall_pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    )
    .with_max_rounds(16);
    let stall_lp = clock::DetClock::work_units_to_sub_ticks(310_000);
    let good_b = number::Rational::from(1_002_i64);
    let dec_good = stall_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_work, sep_work.saturating_add(stall_lp)),
        Some(&good_b),
        None,
        false,
    );
    assert!(matches!(
        dec_good,
        scheduler::CutLoopDecision::Continue { .. }
    ));
    let dec_stall = stall_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_work, sep_work.saturating_add(stall_lp)),
        Some(&good_b),
        None,
        false,
    );
    assert!(matches!(
        dec_stall,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::TailOff,
            ..
        })
    ));

    // Root mode honors configured `tail_off_rel_ppm` directly (no silent 1e-4 clamp):
    // a 2e-4 relative gain tails off at 1_000 ppm, yet clears the floor at 100 ppm.
    let rel_2e4 = number::Rational::new(10_002, 10).expect("rel_2e4");
    let mut strict_floor_pol = pol;
    strict_floor_pol.tail_off.rel_ppm = policy::RatioPpm::const_clamped(1_000);
    strict_floor_pol.tail_off.mode = policy::CutTailOffMode::FixedRelative;
    let mut strict_high_ctrl = scheduler::CutLoopController::new(
        strict_floor_pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    )
    .with_max_rounds(16);
    let dec_tail = strict_high_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_work, sep_work.saturating_add(stall_lp)),
        Some(&rel_2e4),
        None,
        false,
    );
    assert!(
        matches!(
            dec_tail,
            scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
                reason: scheduler::StopReason::TailOff,
                ..
            })
        ),
        "Root mode must honor 1_000 ppm tail-off floor instead of clamping to 1e-4"
    );
    let mut low_floor_pol = strict_floor_pol;
    low_floor_pol.tail_off.rel_ppm = policy::RatioPpm::const_clamped(100);
    let mut strict_low_ctrl = scheduler::CutLoopController::new(
        low_floor_pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    )
    .with_max_rounds(16);
    let dec_keep = strict_low_ctrl.record_round_with_roi_work(
        16,
        64,
        (sep_work, sep_work.saturating_add(stall_lp)),
        Some(&rel_2e4),
        None,
        false,
    );
    assert!(
        matches!(dec_keep, scheduler::CutLoopDecision::Continue { .. }),
        "2e-4 gain must clear a configured 100 ppm tail-off floor"
    );

    // Generated candidates that are all rejected (`acc_cnt == 0`) must NOT reset streak or earn credit.
    let mut reject_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        None,
    );
    let gen_rejected = slot_map(&[(cut::SeparatorSlot::Mir, 5_usize)]);
    let empty_work = [None; cut::SeparatorSlot::ALL.len()];
    for _ in 0..4 {
        reject_ctrl.observe_round_families(&gen_rejected, &[], &empty_work);
    }
    let mir_idx = usize::try_from(cut::SeparatorSlot::Mir.bit()).unwrap_or(0);
    assert_eq!(
        reject_ctrl
            .state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(mir_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .applied,
        0
    );
    assert_eq!(
        reject_ctrl
            .state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(mir_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        4
    );
    assert!(
        reject_ctrl
            .state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(mir_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .cooldown_left
            > 0
    );

    // Budget-starved families get bounded grace rounds before smoothly entering cooldown.
    let mut starve_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        None,
    );
    let gen_map = slot_map(&[
        (cut::SeparatorSlot::Mir, 2_usize),
        (cut::SeparatorSlot::Implied, 0_usize),
    ]);
    let starved_mask = settings::FamilyMask::new(1_u32 << cut::SeparatorSlot::Implied.bit());
    for _ in 0..2 {
        starve_ctrl.set_starved_families(starved_mask);
        starve_ctrl.observe_round_families(&gen_map, &[], &empty_work);
    }
    let imp_idx = usize::try_from(cut::SeparatorSlot::Implied.bit()).unwrap_or(0);
    assert_eq!(
        starve_ctrl
            .state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(imp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        1
    );
    let alloc = starve_ctrl.allocate_family_budgets(
        settings::FamilyMask::ALL,
        clock::DetClock::work_units_to_sub_ticks(20_000),
    );
    assert!(
        alloc
            .get(cut::SeparatorSlot::Implied.bit() as usize)
            .copied()
            .flatten()
            .unwrap_or(0)
            > 0
    );
    for _ in 0..4 {
        starve_ctrl.set_starved_families(starved_mask);
        starve_ctrl.observe_round_families(&gen_map, &[], &empty_work);
    }
    assert!(
        starve_ctrl
            .state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(imp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .cooldown_left
            > 0,
        "persistently starved family must still cool down once grace expires"
    );

    // TreeNode mode still honors full `tail_off_rel_ppm` (`1e-3`) immediately.
    let mut node_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::TreeNode { depth: 1 },
        200,
        200,
        root_lp,
        Some(number::Rational::from(1_000_i64)),
    )
    .with_max_rounds(16);
    let nb1 = number::Rational::new(10_001, 10).expect("nb1");
    let ndec1 = node_ctrl.record_round_with_roi_work(
        4,
        16,
        (sep_work, sep_work.saturating_add(sep_work)),
        Some(&nb1),
        None,
        false,
    );
    assert!(matches!(ndec1, scheduler::CutLoopDecision::Continue { .. }));
    assert_eq!(node_ctrl.state().stagnant_rounds(), 1);
}

#[test]
fn family_cooldown_window_wakes_on_expiry_or_progress_and_retires_at_64() {
    let pol = policy::CutsPolicy::default();
    let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
    let mut ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(100_i64)),
    )
    .with_max_rounds(100);
    let cglp_idx = usize::try_from(cut::SeparatorSlot::Cglp.bit()).unwrap_or(0);
    let round_budget = clock::DetClock::work_units_to_sub_ticks(40_000);
    let sep_work = clock::DetClock::work_units_to_sub_ticks(1_000);

    let zero_cglp = slot_map(&[
        (cut::SeparatorSlot::Mir, 2_usize),
        (cut::SeparatorSlot::Cglp, 0_usize),
    ]);
    let empty_work = [None; cut::SeparatorSlot::ALL.len()];

    // Streaks 1..3 keep Cglp funded (no permanent death at streak >= 2).
    for step in 1_u32..=3 {
        ctrl.observe_round_families(&zero_cglp, &[], &empty_work);
        assert_eq!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .zero_streak,
            step
        );
        assert_eq!(
            ctrl.state()
                .family_track(
                    cut::SeparatorSlot::ALL
                        .get(cglp_idx)
                        .copied()
                        .unwrap_or(cut::SeparatorSlot::Gomory)
                )
                .cooldown_left,
            0
        );
        let alloc = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
        assert!(
            alloc
                .get(cut::SeparatorSlot::Cglp.bit() as usize)
                .copied()
                .flatten()
                .unwrap_or(0)
                > 0,
            "Cglp must stay funded at streak {step}"
        );
    }

    // Streak 4 puts Cglp into cooldown; a later 0.5%+ bound gain wakes it early.
    ctrl.observe_round_families(&zero_cglp, &[], &empty_work);
    assert_eq!(
        ctrl.state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(cglp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        4
    );
    assert!(
        ctrl.state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(cglp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .cooldown_left
            > 0
    );
    let alloc_cool = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
    assert_eq!(
        alloc_cool
            .get(cut::SeparatorSlot::Cglp.bit() as usize)
            .copied()
            .flatten(),
        Some(0)
    );

    // Simulate next round where Cglp did not run and bound jumped by >= 5e-3 (`100 -> 101`).
    let only_mir = slot_map(&[(cut::SeparatorSlot::Mir, 2_usize)]);
    ctrl.observe_round_families(&only_mir, &[], &empty_work);
    let jump_b = number::Rational::from(101_i64);
    let _ =
        ctrl.record_round_with_roi_work(2, 10, (sep_work, sep_work), Some(&jump_b), None, false);
    assert_eq!(
        ctrl.state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(cglp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .cooldown_left,
        0
    );

    // Drive streak to 64 -> permanently retired even after a large bound jump.
    for _ in 4..64 {
        ctrl.observe_round_families(&zero_cglp, &[], &empty_work);
    }
    assert_eq!(
        ctrl.state()
            .family_track(
                cut::SeparatorSlot::ALL
                    .get(cglp_idx)
                    .copied()
                    .unwrap_or(cut::SeparatorSlot::Gomory)
            )
            .zero_streak,
        64
    );
    ctrl.observe_round_families(&only_mir, &[], &empty_work);
    let jump_b2 = number::Rational::from(110_i64);
    let _ =
        ctrl.record_round_with_roi_work(2, 10, (sep_work, sep_work), Some(&jump_b2), None, false);
    let alloc_retired = ctrl.allocate_family_budgets(settings::FamilyMask::ALL, round_budget);
    assert_eq!(
        alloc_retired
            .get(cut::SeparatorSlot::Cglp.bit() as usize)
            .copied()
            .flatten(),
        Some(0)
    );
}

#[test]
fn root_gomory_stays_enabled_beyond_three_passes_and_cut_domination_scales_at_five_eighths() {
    let mut pol = policy::CutsPolicy::default();
    pol.budget.work_cap_multiple = policy::PositiveCount::const_new(10);
    let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
    let mut ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(100_i64)),
    )
    .with_max_rounds(10);

    // `work_cap_multiple = 10` is honored directly without silent clamping.
    let mut expected_b = 100_i64;
    let sep_work = clock::DetClock::work_units_to_sub_ticks(1_000);
    let lp_work = clock::DetClock::work_units_to_sub_ticks(10_000);
    for round in 0..4 {
        assert!(ctrl.allows_gomory(), "round {round} should allow Gomory");
        let alloc = ctrl.allocate_family_budgets(
            settings::FamilyMask::ALL,
            clock::DetClock::work_units_to_sub_ticks(10_240),
        );
        assert!(
            alloc
                .get(cut::SeparatorSlot::Gomory.bit() as usize)
                .copied()
                .flatten()
                .unwrap_or(0)
                > 0
        );
        expected_b += 10;
        let b = number::Rational::from(expected_b);
        let dec = ctrl.record_round_with_roi_work(
            16,
            64,
            (sep_work, sep_work + lp_work),
            Some(&b),
            None,
            false,
        );
        assert!(matches!(dec, scheduler::CutLoopDecision::Continue { .. }));
    }

    // Beyond 3 root rounds, Gomory remains enabled and retires via normal zero-streak cooldown.
    assert!(ctrl.allows_gomory());
    let alloc_r4 = ctrl.allocate_family_budgets(
        settings::FamilyMask::ALL,
        clock::DetClock::work_units_to_sub_ticks(10_240),
    );
    assert!(
        alloc_r4
            .get(cut::SeparatorSlot::Gomory.bit() as usize)
            .copied()
            .flatten()
            .unwrap_or(0)
            > 0
    );

    // Strong bound progress (`!tail_eval.tail_off`) must NOT stop as `cut_dominated` even when
    // `total_work_spent > 5/16 * cumulative_lp_work`; once bound progress tails off, it stops.
    let mut dom_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(100_i64)),
    )
    .with_max_rounds(10);
    let dom_sep = clock::DetClock::work_units_to_sub_ticks(20_000);
    for step in 1_i64..=4 {
        let dec = dom_ctrl.record_round_with_roi_work(
            16,
            64,
            (dom_sep, dom_sep),
            Some(&number::Rational::from(100 + step * 10)),
            None,
            false,
        );
        assert!(
            matches!(dec, scheduler::CutLoopDecision::Continue { .. }),
            "strong bound progress must continue even past 5/16 LP work share on round {step}"
        );
    }
    // Slow bound progress above noise (`tail_off == true && strict_positive_gain == true`)
    // must NOT stop as `cut_dominated`; a noise-level gain (`140.030 -> 140.031`, ~7.1e-6)
    // stops just like zero gain.
    let slow_gain = number::Rational::new(140_030_i128, 1_000_i128).expect("slow gain");
    let dec_slow = dom_ctrl.record_round_with_roi_work(
        16,
        64,
        (dom_sep, dom_sep),
        Some(&slow_gain),
        None,
        false,
    );
    assert!(
        matches!(dec_slow, scheduler::CutLoopDecision::Continue { .. }),
        "slow bound progress must not trigger cut_dominated stop"
    );
    let noise_gain = number::Rational::new(140_031_i128, 1_000_i128).expect("noise gain");
    let dec_dom = dom_ctrl.record_round_with_roi_work(
        16,
        64,
        (dom_sep, dom_sep),
        Some(&noise_gain),
        None,
        false,
    );
    assert!(matches!(
        dec_dom,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::BudgetExhausted,
            ..
        })
    ));

    // Total work cap honors `work_cap_multiple = 10` directly (1_000_000 WU, un-shrunk by row ROI).
    let mut cap_ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::Root,
        200,
        200,
        root_lp,
        Some(number::Rational::from(100_i64)),
    );
    let mid_sep = clock::DetClock::work_units_to_sub_ticks(400_000);
    let dec_mid = cap_ctrl.record_round_with_roi_work(
        16,
        64,
        (mid_sep, mid_sep),
        Some(&number::Rational::from(120_i64)),
        None,
        false,
    );
    assert!(
        matches!(dec_mid, scheduler::CutLoopDecision::Continue { .. }),
        "work_cap_multiple = 10 must not be clamped at 4x LP work"
    );
    let extra_sep_950k = clock::DetClock::work_units_to_sub_ticks(550_000);
    let dec_950k = cap_ctrl.record_round_with_roi_work(
        16,
        64,
        (extra_sep_950k, extra_sep_950k),
        Some(&number::Rational::from(140_i64)),
        None,
        false,
    );
    assert!(
        matches!(dec_950k, scheduler::CutLoopDecision::Continue { .. }),
        "root round reaching 950_000 WU must continue on the un-shrunk 1_000_000 WU ledger"
    );
    let extra_sep = clock::DetClock::work_units_to_sub_ticks(150_000);
    let dec_cap = cap_ctrl.record_round_with_roi_work(
        16,
        64,
        (extra_sep, extra_sep),
        Some(&number::Rational::from(160_i64)),
        None,
        false,
    );
    assert!(matches!(
        dec_cap,
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::BudgetExhausted,
            ..
        })
    ));
}

#[test]
fn zero_gain_root_round_stops_once_cut_work_passes_twice_its_lp_rate() {
    let pol = policy::CutsPolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let bound = |v: i64| number::Rational::from(v);

    // Two rounds of `resolve` LP work on a 100_000 WU root put the limit at 5/16 of the total.
    let second_round = |sep: u64, second_bound: i64| {
        let mut ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            200,
            200,
            wu(100_000),
            Some(bound(100)),
        )
        .with_max_rounds(10);
        let resolve = wu(30_000);
        let first = ctrl.record_round_with_roi_work(
            16,
            64,
            (sep, sep + resolve),
            Some(&bound(110)),
            None,
            false,
        );
        assert!(matches!(first, scheduler::CutLoopDecision::Continue { .. }));
        ctrl.record_round_with_roi_work(
            16,
            64,
            (sep, sep + resolve),
            Some(&bound(second_bound)),
            None,
            false,
        )
    };

    // Moderate separation work continues on zero gain; excessive separation work stops on
    // zero gain, while a moving bound keeps the loop alive at that same spend.
    let low_sep = wu(20_000);
    let high_sep = wu(30_000);
    assert!(matches!(
        second_round(low_sep, 110),
        scheduler::CutLoopDecision::Continue { .. }
    ));
    assert!(matches!(
        second_round(high_sep, 110),
        scheduler::CutLoopDecision::Stop(scheduler::BranchTransition {
            reason: scheduler::StopReason::BudgetExhausted,
            ..
        })
    ));
    // A moving bound keeps the loop alive at the same spend.
    assert!(matches!(
        second_round(high_sep, 120),
        scheduler::CutLoopDecision::Continue { .. }
    ));
}

#[test]
fn root_total_cut_work_ignores_row_roi_while_tree_nodes_scale_smoothly() {
    let pol = policy::CutsPolicy::default();
    let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
    let work_at = |rows: usize| {
        scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            rows,
            rows,
            root_lp,
            None,
        )
        .ledger
        .remaining_total_work
    };

    let w_200 = work_at(200);
    let w_1000 = work_at(1_000);
    let w_2000 = work_at(2_000);
    let w_5000 = work_at(5_000);
    let w_10000 = work_at(10_000);

    // Root total cut work is un-shrunk by row ROI and follows `root_lp * work_cap_multiple`.
    let expected_root = root_lp.saturating_mul(u64::from(pol.budget.work_cap_multiple.get()));
    for w in [w_200, w_1000, w_2000, w_5000, w_10000] {
        assert_eq!(w, expected_root);
        assert!(w >= super::TINY_WORK_FLOOR);
    }

    // Tree-node total cut work continues to taper smoothly with row ROI.
    let node_work_at = |rows: usize| {
        scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::TreeNode { depth: 1 },
            rows,
            rows,
            root_lp,
            None,
        )
        .ledger
        .remaining_total_work
    };
    assert!(node_work_at(200) > node_work_at(1_000));
    assert!(node_work_at(1_000) > node_work_at(5_000));
    let n_1999 = node_work_at(1_999);
    let n_2001 = node_work_at(2_001);
    assert!(
        n_1999.saturating_sub(n_2001) <= n_1999 / 500,
        "unexpected cliff around 2_000 rows: {n_1999} vs {n_2001}"
    );
}

#[test]
fn compute_total_cut_work_handles_floor_below_tiny_floor_without_panicking() {
    let mut pol = policy::CutsPolicy::default();
    pol.budget.work_cap_floor = policy::DetBudget::from_sub_ticks(super::TINY_WORK_FLOOR / 2);
    let floor_work = pol.budget.work_cap_floor.sub_ticks();
    assert!(floor_work > 0 && floor_work < super::TINY_WORK_FLOOR);

    let root_work =
        super::record::compute_total_cut_work(pol, scheduler::ContextMode::Root, 0, 1_000_000);
    assert_eq!(root_work, super::TINY_WORK_FLOOR);

    let node_work = super::record::compute_total_cut_work(
        pol,
        scheduler::ContextMode::TreeNode { depth: 1 },
        0,
        1_000_000,
    );
    assert!(node_work >= super::TINY_WORK_FLOOR);
}

#[test]
fn root_cuts_cap_scales_proportionally_with_row_count_without_changing_tree_nodes() {
    let pol = policy::CutsPolicy::default();
    let root_lp = clock::DetClock::work_units_to_sub_ticks(100_000);
    let base_cuts = usize::try_from(pol.budget.cuts_cap.get()).unwrap_or(1);
    let max_root_cuts = base_cuts.saturating_mul(2);
    let rows_ladder = [40_usize, 1_000, 4_096, 5_120, 6_400, 8_192, 20_000];
    let mut prev_root_cuts = 0_usize;
    let mut small_root_cuts = None;
    for rows in rows_ladder {
        let root_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            rows,
            rows,
            root_lp,
            None,
        );
        let root_cuts = root_ctrl.next_round_budget().cuts_remaining;
        let baseline = *small_root_cuts.get_or_insert(root_cuts);
        assert!(
            root_cuts > 0,
            "root cuts cap must be positive at rows={rows}"
        );
        assert!(
            root_cuts <= max_root_cuts,
            "root cuts cap must stay <= 2 * cuts_cap ({max_root_cuts}) at rows={rows}: got {root_cuts}"
        );
        if matches!(rows, 1_000 | 4_096) {
            assert_eq!(
                root_cuts, baseline,
                "small/medium row count {rows} should preserve baseline cuts cap"
            );
        }
        assert!(
            root_cuts >= prev_root_cuts,
            "root cuts cap must be non-decreasing at rows={rows}: {root_cuts} < {prev_root_cuts}"
        );
        prev_root_cuts = root_cuts;
        let node_ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::TreeNode { depth: 4 },
            rows,
            rows,
            root_lp,
            None,
        );
        assert!(
            node_ctrl.next_round_budget().cuts_remaining <= baseline,
            "tree-node cuts cap must not inherit root proportional scaling at rows={rows}"
        );
    }
    assert!(
        prev_root_cuts > small_root_cuts.unwrap_or(0),
        "expected root cuts cap to scale up between small and large row counts"
    );
}

#[test]
fn adaptive_tree_node_eligibility_replaces_depth_cliff_with_bound_distance_and_density_guard() {
    use crate::control::tree_policy;

    let pol = policy::CutsPolicy::default();
    assert!(scheduler::CutLoopController::is_eligible(
        pol,
        scheduler::ContextMode::TreeNode { depth: 20 }
    ));
    assert!(scheduler::CutLoopController::is_eligible(
        pol,
        scheduler::ContextMode::TreeNode { depth: 100 }
    ));

    let best = number::Rational::from(100_i64);
    let inc = number::Rational::from(120_i64);
    let deep_dec = scheduler::CutLoopController::evaluate_node_eligibility(
        pol,
        20,
        Some(&best),
        Some(&best),
        Some(&inc),
        0,
        0,
    );
    assert!(deep_dec.is_eligible());

    let far = number::Rational::from(115_i64);
    let shallow_far_dec = scheduler::CutLoopController::evaluate_node_eligibility(
        pol,
        2,
        Some(&far),
        Some(&best),
        Some(&inc),
        0,
        0,
    );
    assert!(!shallow_far_dec.is_eligible());
    assert_eq!(
        shallow_far_dec.eligibility,
        tree_policy::NodeCutEligibility::FarFromGlobalBound
    );

    let mut ctrl = scheduler::CutLoopController::new(
        pol,
        scheduler::ContextMode::TreeNode { depth: 20 },
        100,
        100,
        clock::DetClock::work_units_to_sub_ticks(16_384),
        Some(best),
    )
    .with_lp_baseline(100, 400);
    let base_dc = ctrl.density_control();
    let mut prev_eff = base_dc.min_efficacy();
    let mut prev_cos = base_dc.max_cosine_scale();
    for factor in [12_usize, 15, 20, 25] {
        ctrl.set_density_baseline(100, 400, 100 * factor / 10, 400 * factor / 10);
        let dc = ctrl.density_control();
        assert!(dc.min_efficacy() >= prev_eff);
        assert!(dc.max_cosine_scale() <= prev_cos);
        prev_eff = dc.min_efficacy();
        prev_cos = dc.max_cosine_scale();
    }
    assert!(prev_eff > base_dc.min_efficacy());
    assert!(prev_cos < base_dc.max_cosine_scale());

    let ranked_ctrl =
        ctrl.with_family_order(&[cut::SeparatorSlot::Implied, cut::SeparatorSlot::Mir]);
    let ord = ranked_ctrl.separation_order();
    assert_eq!(ord.first().copied(), Some(cut::SeparatorSlot::Implied));
    assert_eq!(ord.get(1).copied(), Some(cut::SeparatorSlot::Mir));
}

#[test]
fn root_zero_gain_resolve_cap_is_the_same_in_every_stagnant_round() {
    let pol = policy::CutsPolicy::default();
    assert_eq!(pol.tail_off.stagnation_rounds.get(), 3);
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let same = number::Rational::from(100_i64);
    let sep = wu(100);

    // `true` when the last of `resolves` zero-gain rounds stops the loop on tail-off; every
    // earlier round must continue.
    let last_stops = |root_lp: u64, resolves: &[u64]| {
        let mut ctrl = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            100,
            200,
            root_lp,
            Some(same.clone()),
        )
        .with_max_rounds(8);
        let mut stopped = false;
        for &lp in resolves {
            assert!(!stopped, "stopped before the last of {resolves:?}");
            stopped = match ctrl.record_round_with_roi_work(
                16,
                64,
                (sep, sep + lp),
                Some(&same),
                None,
                false,
            ) {
                scheduler::CutLoopDecision::Continue { .. } => false,
                scheduler::CutLoopDecision::Stop(stop) => {
                    assert_eq!(stop.reason, scheduler::StopReason::TailOff);
                    true
                }
            };
        }
        stopped
    };

    // Small and large root LPs share one cap: re-solves totalling one root LP stop the loop,
    // whether they are spent in the first stagnant round or across two.
    for root_lp in [wu(6_310), wu(524_288)] {
        let half = root_lp / 2;
        assert!(!last_stops(root_lp, &[root_lp - 1]));
        assert!(last_stops(root_lp, &[root_lp]));
        assert!(!last_stops(root_lp, &[half, root_lp - half - 1]));
        assert!(last_stops(root_lp, &[half, root_lp - half]));
    }
}

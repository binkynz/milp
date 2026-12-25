//! Sparse `O(deg)` rapid clique, partitioning, and covering DFS heuristic.
//!
//! Operates directly over binary covering/packing/partitioning rows, structural
//! cliques, and cardinalities of any length without dimension or row-count
//! cutoffs, using an incremental `ClauseTracker` with `BinaryHeap` minimum-open
//! selection, undo trails, and a `TrailSyncCursor` strictly metered by
//! [`clock::DetClock`]. Follow Marchand, Martin, Weismantel, and Wolsey (2002),
//! *Cutting Planes in Integer and Mixed Integer Programming*, Discrete Applied
//! Mathematics 123:397-446, for clique/cover structure reduction.

mod build;
mod clauses;
mod dfs;
mod tracker;

use std::sync::Arc;

use milp_core::{clock, problem};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use crate as heur;
use crate::{interval_sweep, row_eval, verify};

pub(crate) struct RapidCliqueSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

const DEFAULT_MAX_RESTARTS: usize = 2;

pub(crate) fn run_rapid_clique_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: RapidCliqueSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let rule = Some(heur::RuleFamily::RapidClique);
    let target = verify::completion_stage::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        rule,
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let mut tracker = {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let Some(t) = tracker::ClauseTracker::build(km, st, &mut frame) else {
            let _ = frame.finish();
            return Ok(verify::completion_stage::RuleOutcome::None);
        };
        let _ = frame.finish();
        t
    };

    if tracker.graph.clauses.is_empty() {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let (base_prop, base_trail) = if let Some(pair) =
        verify::completion_stage::setup::try_clone_root_propagation(
            opts.root_prop,
            km,
            opts.local_boxes,
            opts.active_slot,
            clock,
        ) {
        pair
    } else {
        if !verify::completion_stage::setup::setup_fits_frame(
            clock,
            verify::completion_stage::setup::propagation_setup_ops(
                km,
                opts.shared_model,
                opts.local_boxes,
            ),
        ) {
            return Ok(verify::completion_stage::RuleOutcome::None);
        }
        let Some(mut fresh_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, opts.local_boxes)?
        else {
            return Ok(verify::completion_stage::RuleOutcome::None);
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());

        match fresh_prop.propagate(&mut fresh_trail, st, level_id, None, clock) {
            propagation::PropagateOutcome::Consistent { .. } => {}
            propagation::PropagateOutcome::Conflict { .. }
            | propagation::PropagateOutcome::BudgetExpired { .. } => {
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
        }
        (fresh_prop, fresh_trail)
    };

    let mut prop = base_prop;
    let base_prop_mark = prop.mark();
    let mut best: Option<heur::PrimalCandidate> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    let passes = DEFAULT_MAX_RESTARTS;

    for restart in 0..passes {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut cur_trail = base_trail.clone();
        prop.rollback_to(base_prop_mark);
        prop.record_pending_work(clock);
        tracker.reset_states_from_trail(&cur_trail, clock);

        let mut best_partial: Option<dfs::PartialSnapshot> = None;
        let mut leaf_cand: Option<heur::PrimalCandidate> = None;
        let dfs_cap_sub = u64::try_from(km.total_nnz().max(1))
            .unwrap_or(1)
            .saturating_mul(4_096)
            .max(4_194_304);
        let per_pass_cap_sub = if passes > 1 {
            (dfs_cap_sub / u64::try_from(passes).unwrap_or(1)).max(2_097_152)
        } else {
            dfs_cap_sub
        };
        let backtracks_left = usize::MAX;
        let mut state = dfs::DfsState {
            tracker: &mut tracker,
            cur_trail: &mut cur_trail,
            prop: &mut prop,
            backtracks_left,
            best_partial: &mut best_partial,
            leaf_cand: &mut leaf_cand,
        };
        let dfs_ctx = dfs::DfsContext {
            km,
            st,
            level_id,
            active_slot: opts.active_slot,
            obj_coeffs: &obj_coeffs,
            rule,
            restart,
            cancel,
        };
        let solved = {
            let mut dfs_frame = clock.push_frame_sub_ticks(per_pass_cap_sub);
            let ok = dfs::dfs_clauses(&dfs_ctx, &mut state, dfs_frame.clock_mut());
            let _ = dfs_frame.finish();
            // A search cut short leaves its deepest partial assignment to complete instead.
            matches!(ok?, clock::Budgeted::Complete(true))
        };

        let cand_outcome = if let Some(cand) = leaf_cand {
            verify::completion_stage::RuleOutcome::Candidate(cand)
        } else {
            let eval_boxes = if solved {
                let boxes = cur_trail.boxes().to_vec();
                clock.record_scan(boxes.len());
                boxes
            } else if let Some(snap) = best_partial {
                snap.boxes
            } else {
                continue;
            };

            let (vals, _) = seed_and_sweep_boxes(km, st, &eval_boxes, &obj_coeffs, cancel, clock);
            verify::completion_stage::skeleton::complete_or_defer_i64(
                km, &vals, lp_policy, target, cancel, clock,
            )?
        };

        match cand_outcome {
            verify::completion_stage::RuleOutcome::Candidate(cand) => {
                let better = best
                    .as_ref()
                    .is_none_or(|prev| cand.objective < prev.objective);
                if better {
                    best = Some(cand);
                }
            }
            verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::completion_stage::skeleton::push_unique_skeleton(
                        &mut skeletons,
                        skel,
                        clock,
                    );
                }
            }
            verify::completion_stage::RuleOutcome::None => {}
        }
        if solved && obj_coeffs.iter().all(|&c| c == 0) && (best.is_some() || !skeletons.is_empty())
        {
            break;
        }
    }

    if let Some(cand) = best {
        Ok(verify::completion_stage::RuleOutcome::Candidate(cand))
    } else if !skeletons.is_empty() {
        Ok(verify::completion_stage::RuleOutcome::PendingSkeletons(
            skeletons,
        ))
    } else {
        Ok(verify::completion_stage::RuleOutcome::None)
    }
}

pub(super) fn seed_and_sweep_boxes(
    km: &model::Model,
    st: &structure::Structure,
    boxes: &[trail::ColBox],
    obj_coeffs: &[i64],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> (Vec<i64>, bool) {
    let ncols = km.num_cols();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut vals = vec![0_i64; ncols];
    for (idx, spec) in km.columns().iter().enumerate() {
        let Some(cbox) = boxes.get(idx) else {
            continue;
        };
        let obj_c = obj_coeffs.get(idx).copied().unwrap_or(0);
        if let Some(target) = vals.get_mut(idx) {
            *target = verify::initial_integer_seed_in_box(cbox, obj_c, st.locks.get(spec.id));
        }
    }

    let mut all_linear_sat = false;
    if !clock.is_frame_expired() && !clock::CancelToken::any_cancelled(cancel) {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        if let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
        {
            if !inc.is_all_satisfied() {
                let _ = interval_sweep::sweep_in_place(
                    km, boxes, &mut vals, &mut inc, obj_coeffs, 2, &mut frame,
                );
            }
            all_linear_sat = inc.is_all_satisfied();
        }
        let _ = frame.finish();
    }

    (vals, all_linear_sat)
}

#[cfg(test)]
mod tests {
    fn run_rapid_clique(
        km: &milp_model::kernel::model::Model,
        st_opt: Option<&milp_model::kernel::structure::Structure>,
        lp_policy: &milp_model::policy::LpBridgePolicy,
        cancel: Option<&milp_core::clock::CancelToken>,
        clock: &mut milp_core::clock::DetClock,
    ) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
        let opts = super::RapidCliqueSuiteOpts {
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
        };
        match super::run_rapid_clique_in_suite(km, st_opt, lp_policy, opts, cancel, clock)? {
            crate::verify::completion_stage::RuleOutcome::Candidate(cand) => Ok(Some(cand)),
            crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
            | crate::verify::completion_stage::RuleOutcome::None => Ok(None),
        }
    }
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, propagation, structure, trail};
    use milp_model::policy;

    fn build_sparse_partition_model(triples: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let ncols = triples * 3;
        let mut cols = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            cols.push(b.add_binary().expect("bin"));
        }
        let mut obj_terms = Vec::with_capacity(ncols);
        for (i, &c) in cols.iter().enumerate() {
            obj_terms.push((c, i64::try_from((i % 3) + 1).unwrap_or(1)));
        }
        for t in 0..triples {
            let base = t * 3;
            let (Some(&a), Some(&c1), Some(&c2)) =
                (cols.get(base), cols.get(base + 1), cols.get(base + 2))
            else {
                continue;
            };
            b.add_linear(
                [(a, 1_i64), (c1, 1_i64), (c2, 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(t).unwrap_or(0),
                )),
            )
            .expect("eq");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    /// A monotone descent must refresh only the new entries, so the total refresh work of a
    /// depth-`n` descent stays linear in `n` across a size ladder (not quadratic).
    #[test]
    fn partial_snapshot_refresh_is_exact_and_linear_in_descent_depth() {
        for triples in [4_usize, 32, 256] {
            let km = build_sparse_partition_model(triples);
            let cols: Vec<_> = km.columns().iter().map(|c| c.id).collect();
            let mut cur = trail::Trail::from_model(&km);
            let mut snap = super::dfs::PartialSnapshot::capture(&cur);
            let mut descent_ops = 0_u64;
            for &col in &cols {
                let lit = trail::Literal::upper(col, 0);
                assert!(cur.push_decision(lit).is_ok());
                descent_ops += snap.refresh(&cur);
                assert_eq!(snap.boxes.as_slice(), cur.boxes());
            }
            // One fresh entry per decision: refresh work equals the descent depth.
            assert_eq!(descent_ops, milp_core::util::sat_u64(cols.len()));
        }
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    fn naive_nogood_lits(forbidden: &[(usize, i64)]) -> Vec<(usize, i64)> {
        let mut out: Vec<(usize, i64)> = Vec::new();
        for &(col, bad_val) in forbidden {
            if out.iter().any(|&(c, _)| c == col) {
                continue;
            }
            out.push((col, 1 - bad_val));
        }
        out
    }

    fn last_nogood_lits(tracker: &super::tracker::ClauseTracker) -> Vec<(usize, i64)> {
        let set = &tracker.nogoods.nogoods;
        set.lits_of(set.clauses.last().expect("nogood"))
            .iter()
            .map(|l| (l.col, l.true_val))
            .collect()
    }

    #[test]
    fn add_nogood_stamped_dedup_matches_first_occurrence_scan() {
        for k in [1_usize, 2, 3] {
            let km = build_sparse_partition_model(4 * k);
            let ncols = km.num_cols();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
            let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
            let mut tracker =
                super::tracker::ClauseTracker::build(&km, &st, &mut frame).expect("tracker");
            let mut rng = 0x5eed_u64.wrapping_add(u64::try_from(k).unwrap_or(0));
            for round in 0..(20 * k) {
                let len = 1 + usize::try_from(lcg_next(&mut rng) % 12).unwrap_or(0);
                let span = u64::try_from(ncols.min(2 + round % 5)).unwrap_or(1).max(1);
                let forbidden: Vec<(usize, i64)> = (0..len)
                    .map(|_| {
                        let col = usize::try_from(lcg_next(&mut rng) % span).unwrap_or(0);
                        let val = i64::try_from(lcg_next(&mut rng) % 2).unwrap_or(0);
                        (col, val)
                    })
                    .collect();
                let before = tracker.nogoods.nogoods.len();
                tracker.add_nogood(&forbidden, &mut frame);
                assert_eq!(tracker.nogoods.nogoods.len(), before + 1);
                let got = last_nogood_lits(&tracker);
                assert_eq!(got, naive_nogood_lits(&forbidden), "k={k} round={round}");
            }
            let before = tracker.nogoods.nogoods.len();
            tracker.add_nogood(&[(0, 1), (ncols, 0)], &mut frame);
            assert_eq!(tracker.nogoods.nogoods.len(), before);
            tracker.add_nogood(&[(0, 0), (1, 1)], &mut frame);
            let got = last_nogood_lits(&tracker);
            assert_eq!(got, vec![(0, 1), (1, 0)]);
            let _ = frame.finish();
        }
    }

    #[test]
    fn partial_snapshot_refresh_matches_full_copy_across_dive_ladder() {
        for k in [1_usize, 2, 3] {
            let km = build_sparse_partition_model(8 * k);
            let ids: Vec<_> = km.columns().iter().map(|c| c.id).collect();
            let mut cur = trail::Trail::from_model(&km);
            let mut snap = super::dfs::PartialSnapshot::capture(&cur);
            assert_eq!(snap.boxes.as_slice(), cur.boxes());
            let mut marks: Vec<trail::TrailMark> = Vec::new();
            let mut rng = 0x00c0_ffee_u64.wrapping_add(u64::try_from(k).unwrap_or(0));
            for step in 0..(60 * k) {
                let roll = lcg_next(&mut rng) % 4;
                if roll == 0 && !marks.is_empty() {
                    let depth = usize::try_from(lcg_next(&mut rng)).unwrap_or(0) % marks.len();
                    marks.truncate(depth + 1);
                    if let Some(mark) = marks.pop() {
                        cur.rollback_to(mark);
                        snap.note_rollback(cur.entries().len());
                    }
                } else {
                    let pick = usize::try_from(lcg_next(&mut rng)).unwrap_or(0) % ids.len();
                    let Some(&column) = ids.get(pick) else {
                        continue;
                    };
                    let mark = cur.mark();
                    let lit = if lcg_next(&mut rng).is_multiple_of(2) {
                        trail::Literal::new(column, domain::Side::Lower, 1)
                    } else {
                        trail::Literal::new(column, domain::Side::Upper, 0)
                    };
                    if cur.push_decision(lit) == Ok(trail::TightenOutcome::Tightened) {
                        marks.push(mark);
                    } else {
                        cur.rollback_to(mark);
                        snap.note_rollback(cur.entries().len());
                    }
                }
                let fixed_here = cur.entries().len();
                if fixed_here > snap.fixed || step % 7 == 0 {
                    snap.refresh(&cur);
                    assert_eq!(snap.fixed, fixed_here);
                    assert_eq!(snap.boxes.as_slice(), cur.boxes(), "k={k} step={step}");
                }
            }
        }
    }

    #[test]
    fn rapid_clique_solves_large_partitions_and_scales_linearly() {
        let lp_pol = policy::LpBridgePolicy::default();

        let mut work = Vec::new();
        for &n_vars in &[99_usize, 999_usize, 9_999_usize] {
            let km = build_sparse_partition_model(n_vars / 3);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000_000));
            let cand = run_rapid_clique(&km, None, &lp_pol, None, frame.clock_mut()).expect("ok");
            let spent = frame.finish();
            assert!(
                cand.is_some(),
                "expected feasible partition solution for {n_vars}"
            );
            work.push(spent.max(1));
        }

        let w100 = work.first().copied().unwrap_or(1);
        let w10k = work.get(2).copied().unwrap_or(1);
        assert!(
            w10k <= w100.saturating_mul(250),
            "rapid_clique work should scale linearly: w100={w100}, w10k={w10k}"
        );
    }

    #[test]
    fn rapid_clique_aborts_promptly_on_tight_budget() {
        let km = build_sparse_partition_model(1_000);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(4));
        let res = run_rapid_clique(&km, Some(&st), &lp_pol, None, frame.clock_mut()).expect("ok");
        let spent = frame.finish();
        assert!(res.is_none());
        assert!(spent <= 5_000, "tight budget overspent: {spent}");
    }

    #[test]
    fn rapid_clique_tracks_general_at_most_and_equal_k_cardinalities() {
        for k in [1_u32, 2_u32, 3_u32] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
            let (Some(&x0), Some(&x1), Some(&x2), Some(&x3), Some(&x4), Some(&x5)) = (
                vars.first(),
                vars.get(1),
                vars.get(2),
                vars.get(3),
                vars.get(4),
                vars.get(5),
            ) else {
                continue;
            };
            b.add_cardinality(
                [x0, x1, x2, x3],
                problem::constraint::CardinalitySense::Equal,
                k,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("eq_k");
            b.add_cardinality(
                [x2, x3, x4, x5],
                problem::constraint::CardinalitySense::AtMost,
                k,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("atmost_k");
            b.add_level(
                problem::objective::Sense::Minimize,
                vec![(x0, 5), (x1, 4), (x2, -3), (x3, -2), (x4, -6), (x5, -5)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
            let cand = run_rapid_clique(
                &km,
                None,
                &policy::LpBridgePolicy::default(),
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(cand.is_some(), "expected feasible candidate for K={k}");
        }
    }

    fn build_zero_obj_coupled_cover_model(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_mode: usize,
    ) -> model::Model {
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for g in 0..groups {
            let mut covered = Vec::new();
            for p in 0..items {
                let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
                let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
                let skip = if g < k_cap {
                    p % k_cap != g && (p == miss_a || p == miss_b)
                } else {
                    p == miss_a || p == miss_b
                };
                if !skip {
                    covered.push(p);
                }
            }
            group_covers.push(covered);
        }

        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 1;
        let total = n_base + x_specs.len();
        let mut order: Vec<usize> = (0..total).collect();
        match perm_mode {
            1 => order.reverse(),
            2 => order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003),
            _ => {}
        }

        let mut b = problem::builder::Builder::new();
        let mut logical_to_col = vec![problem::column::Id::new(0); total];
        for &log_idx in &order {
            let cid = if log_idx == groups {
                b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .expect("tmax")
            } else {
                b.add_binary().expect("bin")
            };
            if let Some(slot) = logical_to_col.get_mut(log_idx) {
                *slot = cid;
            }
        }

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| logical_to_col.get(g).copied())
            .collect();
        let t_max = logical_to_col.get(groups).copied().expect("tmax");
        let tag = problem::constraint::Tag::new(0);

        b.add_linear(
            u_cols.iter().map(|&u| (u, 1_i64)),
            problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
            problem::constraint::Origin::Model(tag),
        )
        .expect("u_cap");

        let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
            vec![vec![(t_max, -1_i64)]; groups];
        let mut cost_terms = Vec::new();

        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
            let u_g = u_cols.get(g).copied().expect("u_g");
            b.add_linear(
                [(x_col, 1_i64), (u_g, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub");
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1_i64));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
            cost_terms.push((x_col, i64::try_from(((g * 3 + p) % 6) + 1).unwrap_or(1)));
        }

        if perm_mode == 1 {
            item_rows.reverse();
            epi_rows.reverse();
        }
        for er in epi_rows {
            b.add_linear(
                er,
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("epi");
        }
        for ir in item_rows {
            b.add_linear(
                ir,
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("item");
        }

        // Level 0 objective is zero across all unfixed columns (post-presolve regime).
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            1_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");
        b.add_level(
            problem::objective::Sense::Minimize,
            cost_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l1");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn rapid_clique_solves_zero_obj_coupled_vub_card_across_permutations_and_k() {
        for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            for perm_mode in [0_usize, 1, 2] {
                let km = build_zero_obj_coupled_cover_model(items, groups, k_cap, perm_mode);
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
                let cand = run_rapid_clique(
                    &km,
                    None,
                    &policy::LpBridgePolicy::default(),
                    None,
                    frame.clock_mut(),
                )
                .expect("ok");
                let _ = frame.finish();
                assert!(
                    cand.is_some(),
                    "rapid_clique failed for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
                );
            }
        }
    }

    #[test]
    fn incremental_unit_nogood_queue_finds_unit_and_clears_across_rollback() {
        for &count in &[4_usize, 32, 256] {
            let mut b = problem::builder::Builder::new();
            let x = b.add_binary().expect("x");
            let y = b.add_binary().expect("y");
            b.add_linear(
                [(x, 1_i64), (y, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("lin");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000));
            let mut tracker =
                super::tracker::ClauseTracker::build(&km, &st, &mut frame).expect("tracker built");

            for _ in 0..count {
                tracker.add_nogood(&[(0, 1), (1, 1)], &mut frame);
            }
            assert_eq!(tracker.find_unit_nogood(), None);

            let mark = tracker.undo_mark();
            assert!(tracker.assign_col(0, 1));
            assert_eq!(tracker.find_unit_nogood(), Some((1, 0)));

            tracker.rollback_to_undo(mark, 0);
            assert_eq!(tracker.find_unit_nogood(), None);

            let fresh_trail = trail::Trail::from_model(&km);
            tracker.reset_states_from_trail(&fresh_trail, frame.clock_mut());
            assert_eq!(tracker.find_unit_nogood(), None);
            let _ = frame.finish();
        }
    }

    fn main_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    fn build_tracker(
        km: &model::Model,
        st: &structure::Structure,
    ) -> super::tracker::ClauseTracker {
        let mut clk = main_clock();
        let mut frame = clk.push_frame_sub_ticks(u64::MAX / 4);
        super::tracker::ClauseTracker::build(km, st, &mut frame).expect("tracker")
    }

    #[test]
    fn expired_tracker_steps_are_not_answers() {
        let km = build_sparse_partition_model(8);
        let st = structure::Structure::extract_from_model(&km, &mut main_clock());
        let mut tracker = build_tracker(&km, &st);
        let mut cur = trail::Trail::from_model(&km);
        tracker.reset_states_from_trail(&cur, &mut main_clock());
        let unknown = clock::Budgeted::Incomplete { partial: None };
        let mut clk = main_clock();

        let mut frame = clk.push_frame_sub_ticks(0);
        let mark = (cur.mark(), tracker.undo_mark());
        assert_eq!(
            tracker.assign_and_propagate(&km, 0, 1, &mut cur, &mut frame),
            Ok(unknown)
        );
        cur.rollback_to(mark.0);
        tracker.rollback_to_undo(mark.1, cur.entries().len());
        assert_eq!(
            tracker.next_open_clause(&mut frame),
            clock::Budgeted::Incomplete { partial: None }
        );
        let _ = frame.finish();

        let mut frame = clk.push_frame_sub_ticks(u64::MAX / 4);
        let open = tracker.next_open_clause(&mut frame);
        assert!(matches!(open, clock::Budgeted::Complete(Some(_))));
        assert_eq!(
            tracker.assign_and_propagate(&km, 0, 1, &mut cur, &mut frame),
            Ok(clock::Budgeted::Complete(true))
        );
        assert_eq!(
            tracker.assign_and_propagate(&km, 1, 1, &mut cur, &mut frame),
            Ok(clock::Budgeted::Complete(false))
        );
        let _ = frame.finish();
    }

    #[test]
    fn interrupted_tracker_sync_resumes_at_the_entry_it_stopped_before() {
        let km = build_sparse_partition_model(8);
        let st = structure::Structure::extract_from_model(&km, &mut main_clock());
        let base = trail::Trail::from_model(&km);
        let mut cur = trail::Trail::from_model(&km);
        for spec in km.columns().iter().step_by(3) {
            assert!(cur.push_decision(trail::Literal::upper(spec.id, 0)).is_ok());
        }
        let entries = cur.entries().len();
        let sync = |tracker: &mut super::tracker::ClauseTracker, cap: u64| {
            let mut clk = main_clock();
            let mut frame = clk.push_frame_sub_ticks(cap);
            tracker.sync_from_trail(&cur, &mut frame)
        };
        let mut stops = Vec::new();
        for cap in 0..=2_048 {
            let mut tracker = build_tracker(&km, &st);
            tracker.reset_states_from_trail(&base, &mut main_clock());
            let first = sync(&mut tracker, cap);
            assert_eq!(
                first.is_complete(),
                tracker.trail.synced_entries == entries,
                "cap={cap}"
            );
            stops.push(tracker.trail.synced_entries);
            assert_eq!(
                sync(&mut tracker, u64::MAX / 4),
                clock::Budgeted::Complete(true)
            );
            let fixed: Vec<_> = km
                .columns()
                .iter()
                .enumerate()
                .map(|(i, _)| (i % 3 == 0).then_some(0))
                .collect();
            assert_eq!(tracker.trail.lit_state, fixed, "cap={cap}");
        }
        assert!(stops.is_sorted(), "{stops:?}");
        stops.dedup();
        assert_eq!(stops, (0..=entries).collect::<Vec<_>>());
    }

    /// Fixing any literal of a disjoint partition extends to a solution, so the search never meets
    /// a conflict: a nogood learned or a backtrack spent at any cap blames the budget on a branch.
    #[test]
    fn search_cut_short_learns_no_nogood_and_spends_no_backtrack() {
        let km = build_sparse_partition_model(6);
        let st = structure::Structure::extract_from_model(&km, &mut main_clock());
        let km_arc = std::sync::Arc::new(km.clone());
        let obj_coeffs = crate::verify::objective_coeffs_i64_at(&km, 0);
        let run = |cap: u64| {
            let mut tracker = build_tracker(&km, &st);
            let mut cur = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(std::sync::Arc::clone(&km_arc));
            tracker.reset_states_from_trail(&cur, &mut main_clock());
            let ctx = super::dfs::DfsContext {
                km: &km,
                st: &st,
                level_id: problem::objective::LevelId::new(0),
                active_slot: 0,
                obj_coeffs: &obj_coeffs,
                rule: None,
                restart: 0,
                cancel: None,
            };
            let mut state = super::dfs::DfsState {
                tracker: &mut tracker,
                cur_trail: &mut cur,
                prop: &mut prop,
                backtracks_left: 100,
                best_partial: &mut None,
                leaf_cand: &mut None,
            };
            let mut clk = main_clock();
            let mut frame = clk.push_frame_sub_ticks(cap);
            let ended = super::dfs::dfs_clauses(&ctx, &mut state, frame.clock_mut()).expect("dfs");
            let spent = frame.finish();
            assert_eq!(state.backtracks_left, 100, "cap={cap}");
            assert_eq!(tracker.nogoods.nogoods.len(), 0, "cap={cap}");
            (ended, spent)
        };
        let (ended, full) = run(u64::MAX / 4);
        assert_eq!(ended, clock::Budgeted::Complete(true));
        for cap in 0..=full {
            let (ended, _) = run(cap);
            assert!(
                matches!(
                    ended,
                    clock::Budgeted::Complete(true) | clock::Budgeted::Incomplete { partial: None }
                ),
                "cap={cap}: {ended:?}"
            );
        }
        assert_eq!(run(0).0, clock::Budgeted::Incomplete { partial: None });
    }
}

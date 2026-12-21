#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Public integration tests for Primal Simplex, Column Sifting, and `Method::Auto` continuity.

use std::sync::Arc;

use milp_simplex::model::{builder, column, row, term};
use milp_simplex::{policy, session, solve};

const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(1_000));

fn request(cutoff: Option<i64>) -> solve::Request {
    solve::Request::new(BUDGET)
        .with_cutoff(cutoff)
        .with_bound(solve::Bound::Each)
}

fn contradictory() -> session::Session {
    let mut builder = builder::Builder::new();
    let [first, second, third]: [column::Id; 3] =
        std::array::from_fn(|_| builder.column(column::Bounds::new(0, 1).unwrap()).unwrap());
    builder
        .row(
            term::Terms::from_values([(first, 1), (second, 1)]).unwrap(),
            row::Range::AtLeast(2),
        )
        .unwrap();
    builder
        .row(
            term::Terms::from_values([(first, 1), (second, 1), (third, -1)]).unwrap(),
            row::Range::AtMost(0),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(term::Terms::from_values([(first, 1), (second, 1), (third, 1)]).unwrap())
        .unwrap();

    session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
}

mod primal_continuity {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use milp_core::clock;
    use milp_simplex::model::{self, builder, column, row, term};
    use milp_simplex::{bound, policy, session, solve};

    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn sparse_structured_lp(rows: u32, cols: u32, degen_k: u32, seed: u64) -> Arc<model::Model> {
        let mut b = builder::Builder::new();
        let total_cols = cols.saturating_add(degen_k);
        let mut col_ids = Vec::with_capacity(total_cols as usize);
        let mut x_ref = Vec::with_capacity(total_cols as usize);
        for j in 0..total_cols {
            let cid = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
            col_ids.push(cid);
            let val = if j < cols {
                1 + i64::try_from(splitmix64(seed ^ u64::from(j)) % 4).unwrap_or(1)
            } else {
                0
            };
            x_ref.push(val);
        }

        // Track column 0 terms so degenerate duplicates clone exact coefficients.
        let mut col0_rows = BTreeMap::new();
        for i in 0..rows {
            let mut row_map: BTreeMap<column::Id, i64> = BTreeMap::new();
            let anchor = (i.saturating_mul(7)) % cols;
            for t in 0..4_u32 {
                let col_idx = (anchor + t.saturating_mul(13) + (i / 3)) % cols;
                let h = splitmix64(seed ^ (u64::from(i) << 16) ^ u64::from(col_idx) ^ u64::from(t));
                let mag = 1 + i64::try_from(h % 3).unwrap_or(1);
                let coeff = if (h >> 8) & 1 == 0 { mag } else { -mag };
                if let Some(&cid) = col_ids.get(col_idx as usize) {
                    row_map.entry(cid).or_insert(coeff);
                    if col_idx == 0 {
                        col0_rows.entry(i).or_insert(coeff);
                    }
                }
            }
            if row_map.is_empty()
                && let Some(&cid) = col_ids.first()
            {
                row_map.insert(cid, 1);
                col0_rows.entry(i).or_insert(1);
            }
            if degen_k > 0
                && let Some(&c0_val) = col0_rows.get(&i)
            {
                for dup in 0..degen_k {
                    if let Some(&cid) = col_ids.get(cols.saturating_add(dup) as usize) {
                        row_map.insert(cid, c0_val);
                    }
                }
            }
            let rhs: i64 = row_map
                .iter()
                .map(|(cid, &c)| {
                    let slot = usize::try_from(cid.get()).unwrap_or(0);
                    c * x_ref.get(slot).copied().unwrap_or(0)
                })
                .sum();
            let range = match i % 3 {
                0 => row::Range::AtLeast(rhs),
                1 => row::Range::AtMost(rhs),
                _ => row::Range::Equal(rhs),
            };
            b.row(term::Terms::from_values(row_map).unwrap(), range)
                .unwrap();
        }

        let mut obj = Vec::with_capacity(total_cols as usize);
        let c0_cost = {
            let h = splitmix64(seed ^ 0xA5A5_5A5A);
            let mag = 1 + i64::try_from(h % 7).unwrap_or(1);
            if (h >> 12) & 1 == 0 { mag } else { -mag }
        };
        for j in 0..total_cols {
            let cid = col_ids.get(j as usize).copied().unwrap();
            let cost = if j == 0 || j >= cols {
                c0_cost
            } else {
                let h = splitmix64(seed ^ 0x5555_AAAA ^ u64::from(j));
                let mag = 1 + i64::try_from(h % 7).unwrap_or(1);
                if (h >> 12) & 1 == 0 { mag } else { -mag }
            };
            obj.push((cid, cost));
        }
        let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
        Arc::new(b.build())
    }

    fn primal_policy(
        pricing: policy::PrimalPricing,
        pert: policy::Perturbation,
    ) -> policy::SimplexPolicy {
        policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Primal,
                ..policy::DispatchPolicy::default()
            },
            pricing: policy::PricingPolicy {
                primal_pricing: pricing,
                ..policy::PricingPolicy::default()
            },
            perturbation: policy::PerturbationPolicy {
                mode: pert,
                ..policy::PerturbationPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        }
    }

    #[test]
    fn parametric_continuity_ladder_primal_matches_dual_across_shapes_degen_and_pricing() {
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200_000)))
            .with_bound(solve::Bound::Each);
        // Wide, square, tall, and large sparse geometries + pricing modes.
        let shapes = [
            (4_u32, 8_u32, 0_u32, policy::PrimalPricing::Auto),
            (64, 128, 0, policy::PrimalPricing::SteepestEdge),
            (64, 64, 0, policy::PrimalPricing::Devex),
            (64, 16, 0, policy::PrimalPricing::Auto),
            (512, 1024, 0, policy::PrimalPricing::Auto),
        ];
        for (idx, &(rows, cols, k, pricing)) in shapes.iter().enumerate() {
            let model =
                sparse_structured_lp(rows, cols, k, 0x1000 + u64::try_from(idx).unwrap_or(0));
            let mut dual_sess =
                session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let mut primal_sess = session::Session::new(
                Arc::clone(&model),
                primal_policy(pricing, policy::Perturbation::Auto),
            );

            let dual_val = match dual_sess.solve(req).unwrap() {
                solve::Outcome::Optimal(view) => {
                    assert_eq!(
                        view.vertex_confirmation(),
                        solve::solution::VertexConfirmation::Confirmed
                    );
                    view.safe().unwrap().unwrap().value().approximate()
                }
                other => panic!("dual failed on ({rows}, {cols}): {other:?}"),
            };
            let primal_val = match primal_sess.solve(req).unwrap() {
                solve::Outcome::Optimal(view) => {
                    assert_eq!(
                        view.vertex_confirmation(),
                        solve::solution::VertexConfirmation::Confirmed
                    );
                    view.safe().unwrap().unwrap().value().approximate()
                }
                other => panic!("primal failed on ({rows}, {cols}, {pricing:?}): {other:?}"),
            };
            assert!(
                (primal_val - dual_val).abs() <= 1e-8 * (1.0 + dual_val.abs()),
                "objective mismatch on ({rows}, {cols}, {pricing:?}): primal={primal_val}, dual={dual_val}"
            );
        }

        // Degeneracy multiplicity ladder k in [0, 1, 4, 16] with Perturbation::{Auto, On}.
        for k in [0_u32, 1, 4, 16] {
            for (pricing, pert) in [
                (
                    policy::PrimalPricing::SteepestEdge,
                    policy::Perturbation::Auto,
                ),
                (policy::PrimalPricing::Devex, policy::Perturbation::On),
                (policy::PrimalPricing::Auto, policy::Perturbation::Auto),
            ] {
                let model = sparse_structured_lp(32, 32, k, 0x2000 + u64::from(k));
                let mut dual_sess =
                    session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
                let mut primal_sess =
                    session::Session::new(Arc::clone(&model), primal_policy(pricing, pert));

                let solve::Outcome::Optimal(dv) = dual_sess.solve(req).unwrap() else {
                    panic!("dual failed for k={k}");
                };
                let dual_safe = dv.safe().unwrap().unwrap().value().approximate();
                let solve::Outcome::Optimal(pv) = primal_sess.solve(req).unwrap() else {
                    panic!("primal failed for k={k}, pricing={pricing:?}, pert={pert:?}");
                };
                let primal_safe = pv.safe().unwrap().unwrap().value().approximate();
                assert!(
                    (primal_safe - dual_safe).abs() <= 1e-8 * (1.0 + dual_safe.abs()),
                    "k={k}, {pricing:?}: primal={primal_safe}, dual={dual_safe}"
                );
            }
        }
    }

    #[test]
    fn primal_chunked_quantized_cap_matches_single_shot_bit_identically() {
        let model = sparse_structured_lp(32, 48, 4, 0xBEEF);
        let settings = primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto);

        let mut single = session::Session::new(Arc::clone(&model), settings);
        let single_out = single
            .solve(
                solve::Request::new(solve::Budget::new(solve::Pivots::new(200_000)))
                    .with_bound(solve::Bound::Each),
            )
            .unwrap();
        let (single_safe, single_primals, single_duals) = match single_out {
            solve::Outcome::Optimal(v) => (
                v.safe().unwrap().unwrap().value(),
                v.values()
                    .map(|(col, val)| (col, val.to_bits()))
                    .collect::<Vec<_>>(),
                (0..model.rows())
                    .map(|r| model.row_id(r).and_then(|id| v.dual(id)).map(f64::to_bits))
                    .collect::<Vec<_>>(),
            ),
            other => panic!("single solve failed: {other:?}"),
        };

        let mut chunked = session::Session::new(Arc::clone(&model), settings);
        let mut chunks = 0_u32;
        let (chunk_safe, chunk_primals, chunk_duals) = loop {
            chunks = chunks.saturating_add(1);
            assert!(chunks < 50_000, "chunk loop exceeded bound");
            match chunked
                .solve(
                    solve::Request::new(
                        solve::Budget::new(solve::Pivots::new(200_000))
                            .with_work(clock::QuantizedCap::from_ticks(1)),
                    )
                    .with_bound(solve::Bound::Each),
                )
                .unwrap()
            {
                solve::Outcome::Optimal(v) => {
                    break (
                        v.safe().unwrap().unwrap().value(),
                        v.values()
                            .map(|(col, val)| (col, val.to_bits()))
                            .collect::<Vec<_>>(),
                        (0..model.rows())
                            .map(|r| model.row_id(r).and_then(|id| v.dual(id)).map(f64::to_bits))
                            .collect::<Vec<_>>(),
                    );
                }
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                }) => continue,
                other => panic!("unexpected chunk exit: {other:?}"),
            }
        };
        assert!(
            chunks > 1,
            "expected multi-chunk splitting under 1-tick cap"
        );
        assert_eq!(chunk_safe, single_safe);
        assert_eq!(chunked.counters().pivots, single.counters().pivots);
        assert_eq!(chunk_primals, single_primals);
        assert_eq!(chunk_duals, single_duals);
    }

    #[test]
    fn primal_farkas_steered_unbounded_rays_and_cancellation() {
        // 1. Farkas infeasibility via Session::solve with Method::Primal.
        let base_contradictory = super::contradictory();
        let model_inf = Arc::new(base_contradictory.model().clone());
        let mut pr_inf = session::Session::new(
            Arc::clone(&model_inf),
            primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto),
        );
        let out_inf = pr_inf.solve(super::request(None)).unwrap();
        let solve::Outcome::Infeasible(farkas) = out_inf else {
            panic!("expected primal Infeasible");
        };
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert!(pr_inf.verify_with_clock(&farkas, &mut clk).unwrap());

        // 2. Half-steered and double-steered unbounded LPs settle on SteeredSurrogate with ray candidates.
        for both_steered in [false, true] {
            let mut b = builder::Builder::new();
            let steering = if both_steered {
                column::Steering::BOTH
            } else {
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering)
            };
            let bounds = if both_steered {
                column::Bounds::new(-1_000_000_000, 1_000_000_000).unwrap()
            } else {
                column::Bounds::new(0, 1_000_000_000).unwrap()
            };
            let x0 = b.steered(bounds, steering).unwrap();
            let x1 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
            b.row(
                term::Terms::from_values([(x0, 1), (x1, -1)]).unwrap(),
                row::Range::AtLeast(0),
            )
            .unwrap();
            let (b, _) = b
                .objective(term::Terms::from_values([(x0, -1), (x1, 1)]).unwrap())
                .unwrap();
            let m = Arc::new(b.build());
            let mut sess = session::Session::new(
                m,
                primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto),
            );
            let solve::Outcome::Optimal(view) = sess.solve(super::request(None)).unwrap() else {
                panic!("expected Optimal (steered) for both_steered={both_steered}");
            };
            assert!(
                view.ray_candidates().next().is_some()
                    || view.row_ray_candidates().next().is_some(),
                "expected outward steering ray candidate for both_steered={both_steered} (conf={:?})",
                view.vertex_confirmation()
            );
        }

        // 3. Cooperative cancellation followed by uncancelled resume solves cleanly.
        let model_res = sparse_structured_lp(24, 36, 2, 0xCAFE);
        let mut sess_cancel = session::Session::new(
            Arc::clone(&model_res),
            primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto),
        );
        let flag = clock::CancelToken::new();
        flag.cancel();
        let canceled = sess_cancel
            .solve_with_cancel(super::request(None), Some(&flag))
            .unwrap();
        assert!(matches!(
            canceled,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
                ..
            })
        ));
        let resumed = sess_cancel.solve(super::request(None)).unwrap();
        assert!(matches!(resumed, solve::Outcome::Optimal(_)));
    }

    #[test]
    fn method_auto_warm_dispatches_and_session_lifecycle_preserve_soundness() {
        let model = sparse_structured_lp(12, 16, 0, 0xFACE);
        let auto_policy = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Auto,
                warm_method: policy::WarmMethod::Strict,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(Arc::clone(&model), auto_policy);
        let opt1 = match sess.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value(),
            other => panic!("auto initial solve failed: {other:?}"),
        };
        let _ = opt1;

        // Warm objective change preserves primal feasibility -> Method::Auto selects Primal!
        let neg_obj = term::Terms::from_values((0..model.columns()).filter_map(|c| {
            model
                .column_id(c)
                .map(|id| (id, if c % 2 == 0 { -2 } else { 3 }))
        }))
        .unwrap();
        sess.replace_objective(neg_obj).unwrap();
        let opt2 = match sess.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("auto post-replace_objective failed: {other:?}"),
        };
        assert!(sess.iterate().unwrap().basis_weights().is_none());
        let mut cold_check = session::Session::new(
            Arc::new(sess.model().clone()),
            policy::SimplexPolicy::default(),
        );
        let cold_val = match cold_check.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("cold dual check failed: {other:?}"),
        };
        assert!((opt2 - cold_val).abs() <= 1e-8 * (1.0 + cold_val.abs()));

        // Hold & resume under Primal / Auto, then tighten active bound -> selects Dual!
        let mark = sess.mark();
        let hold = sess.hold();
        let col0 = model.column_id(0).unwrap();
        let cur_b = sess.bounds(bound::Target::Column(col0)).unwrap();
        if cur_b.upper() > cur_b.lower() {
            let val_x0 = match sess.iterate() {
                Some(it) => it.value(col0).unwrap_or(0.0),
                None => 0.0,
            };
            let tight_target = if val_x0 > (cur_b.lower() as f64) + 0.5 {
                (bound::Side::Upper, cur_b.lower())
            } else {
                (bound::Side::Lower, cur_b.upper())
            };
            let _ = sess.tighten(col0, tight_target.0, tight_target.1).unwrap();
            let _ = sess.solve(super::request(None)).unwrap();
            assert!(sess.iterate().unwrap().basis_weights().is_some());
        }
        sess.undo(mark).unwrap();
        sess.resume(&hold).unwrap();
        let snap = sess.basis(session::snapshot::Weights::Drop);
        sess.load(&snap).unwrap();
        sess.renew(mark, &snap).unwrap();
        let rebuilt = sess.rebuild(&[], session::snapshot::Weights::Drop).unwrap();
        let (mut rebuilt_sess, _) = rebuilt.into_parts();
        rebuilt_sess.set_method(policy::Method::Primal).unwrap();
        let opt_rebuilt = match rebuilt_sess.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("primal rebuilt solve failed: {other:?}"),
        };
        assert!((opt_rebuilt - cold_val).abs() <= 1e-8 * (1.0 + cold_val.abs()));
    }

    #[test]
    fn auto_cold_primal_repositions_free_variables_and_primal_iterate_omits_dual_weights() {
        let mut b = builder::Builder::new();
        let x0 = b
            .steered(
                column::Bounds::new(-10, 10).unwrap(),
                column::Steering::BOTH,
            )
            .unwrap();
        let xs: Vec<_> = (0..7)
            .map(|_| b.column(column::Bounds::new(0, 10).unwrap()).unwrap())
            .collect();
        for r in 0..16_usize {
            let mut row_terms = vec![(x0, if r % 2 == 0 { 1_i64 } else { -1_i64 })];
            let i0 = r % xs.len();
            let i1 = (r + 3) % xs.len();
            if let Some(&c0) = xs.get(i0) {
                row_terms.push((c0, 1));
            }
            if let Some(&c1) = xs.get(i1) {
                row_terms.push((c1, 2));
            }
            b.row(
                term::Terms::from_values(row_terms).unwrap(),
                row::Range::AtMost(10),
            )
            .unwrap();
        }
        let mut obj_terms = vec![(x0, 1_i64)];
        for &xi in &xs {
            obj_terms.push((xi, -2));
        }
        let (b, _) = b
            .objective(term::Terms::from_values(obj_terms).unwrap())
            .unwrap();
        let model = Arc::new(b.build());

        let auto_policy = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Auto,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut auto_sess = session::Session::new(Arc::clone(&model), auto_policy);
        let outcome = auto_sess.solve(super::request(None)).unwrap();
        let auto_val = match outcome {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("auto cold solve failed: {other:?}"),
        };
        assert!(auto_sess.iterate().unwrap().basis_weights().is_some());

        let primal_policy = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Primal,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut pr_sess = session::Session::new(model, primal_policy);
        let pr_out = pr_sess.solve(super::request(None)).unwrap();
        let pr_val = match pr_out {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("primal solve failed: {other:?}"),
        };
        assert!((pr_val - auto_val).abs() <= 1e-8 * (1.0 + auto_val.abs()));
        assert!(pr_sess.iterate().unwrap().basis_weights().is_none());
        let held = pr_sess.hold();
        pr_sess.resume(&held).unwrap();
    }
}

mod sifting_continuity {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use milp_core::clock;
    use milp_simplex::model::{self, builder, column, row, term};
    use milp_simplex::{bound, policy, session, solve};

    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn build_wide_sifting_lp(
        rows: u32,
        cols: u32,
        include_unbounded_mix: bool,
        dense_rows: bool,
        seed: u64,
    ) -> Arc<model::Model> {
        let mut b = builder::Builder::new();
        let mut col_ids = Vec::with_capacity(cols as usize);
        let mut x_ref = Vec::with_capacity(cols as usize);
        for j in 0..cols {
            let cid = if include_unbounded_mix && j % 7 == 0 {
                b.steered(
                    column::Bounds::new(-10_000, 10_000).unwrap(),
                    column::Steering::BOTH,
                )
                .unwrap()
            } else if include_unbounded_mix && j % 5 == 0 {
                b.steered(
                    column::Bounds::new(0, 10_000).unwrap(),
                    column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
                )
                .unwrap()
            } else {
                b.column(column::Bounds::new(0, 10).unwrap()).unwrap()
            };
            col_ids.push(cid);
            let h = splitmix64(seed ^ u64::from(j));
            x_ref.push(if j < rows.saturating_mul(2) {
                i64::try_from(h % 4).unwrap_or(1)
            } else {
                0
            });
        }

        let nnz_per_row = if dense_rows {
            (cols / 4).clamp(6, 512)
        } else {
            4.min(cols)
        };
        for i in 0..rows {
            let mut terms_map = BTreeMap::new();
            let step = (cols / nnz_per_row.max(1)).max(1);
            for t in 0..nnz_per_row {
                let col_idx = (i.saturating_mul(5) + t.saturating_mul(step) + t) % cols;
                let h = splitmix64(seed ^ (u64::from(i) << 16) ^ u64::from(col_idx));
                let mag = 1 + i64::try_from(h % 3).unwrap_or(1);
                let coeff = if (h >> 8) & 1 == 0 { mag } else { -mag };
                if let Some(&cid) = col_ids.get(col_idx as usize) {
                    terms_map.entry(cid).or_insert(coeff);
                }
            }
            if terms_map.is_empty()
                && let Some(&cid) = col_ids.first()
            {
                terms_map.insert(cid, 1);
            }
            let rhs: i64 = terms_map
                .iter()
                .map(|(cid, &c)| {
                    let s = usize::try_from(cid.get()).unwrap_or(0);
                    c * x_ref.get(s).copied().unwrap_or(0)
                })
                .sum();
            let range = match i % 3 {
                0 => row::Range::AtLeast(rhs),
                1 => row::Range::AtMost(rhs),
                _ => row::Range::Equal(rhs),
            };
            b.row(term::Terms::from_values(terms_map).unwrap(), range)
                .unwrap();
        }

        if include_unbounded_mix {
            for (j, &cid) in col_ids.iter().enumerate() {
                if j % 7 == 0 {
                    let mut p = (j + 1) % col_ids.len();
                    while (p % 7 == 0 || p % 5 == 0) && p != j {
                        p = (p + 1) % col_ids.len();
                    }
                    if let Some(&partner) = col_ids.get(p) {
                        let rhs = 2 * x_ref.get(j).copied().unwrap_or(0)
                            + x_ref.get(p).copied().unwrap_or(0);
                        let mut m = BTreeMap::new();
                        m.insert(cid, 2_i64);
                        if partner != cid {
                            m.insert(partner, 1_i64);
                        }
                        b.row(term::Terms::from_values(m).unwrap(), row::Range::Equal(rhs))
                            .unwrap();
                    }
                }
            }
        }

        let mut obj = Vec::with_capacity(cols as usize);
        for (j, &cid) in col_ids.iter().enumerate() {
            let h = splitmix64(seed ^ 0xA1B2_C3D4 ^ u64::from(j as u32));
            let mag = 1 + i64::try_from(h % 9).unwrap_or(1);
            let cost = if include_unbounded_mix && j % 5 == 0 && j % 7 != 0 {
                mag
            } else if j % 4 == 0 {
                -mag
            } else {
                mag
            };
            obj.push((cid, cost));
        }
        let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
        Arc::new(b.build())
    }

    fn sifting_policy(strategy: policy::SiftingStrategy) -> policy::SimplexPolicy {
        let mut pol = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Sifting,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        pol.sifting.strategy = strategy;
        pol
    }

    #[test]
    fn sifting_scaling_ladder_matches_dual_across_aspect_ratios_and_strategies() {
        for &(rows, cols) in &[(12_u32, 12_u32), (10, 40), (8, 128), (6, 384)] {
            for &unbounded_mix in &[false, true] {
                let model = build_wide_sifting_lp(
                    rows,
                    cols,
                    unbounded_mix,
                    cols >= 64,
                    0x51F7_0000 ^ (u64::from(rows) << 16) ^ u64::from(cols),
                );
                let mut ref_sess =
                    session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
                let ref_val = match ref_sess.solve(super::request(None)).unwrap() {
                    solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value(),
                    other => panic!("dual reference ({rows}x{cols}) failed: {other:?}"),
                };

                for &strategy in &[
                    policy::SiftingStrategy::Auto,
                    policy::SiftingStrategy::Primal,
                    policy::SiftingStrategy::Dual,
                ] {
                    let mut s_sess =
                        session::Session::new(Arc::clone(&model), sifting_policy(strategy));
                    let (s_app, pd) = match s_sess.solve(super::request(None)).unwrap() {
                        solve::Outcome::Optimal(v) => {
                            let app = v.safe().unwrap().unwrap().value().approximate();
                            let pd = v.primal_dual().unwrap();
                            if pd.is_none() {
                                assert!(
                                    v.safe_correction().unwrap().is_some()
                                        || v.safe_wide_correction().unwrap().is_some(),
                                    "missing primal_dual without correction/wide witness ({rows}x{cols}, mix={unbounded_mix}, {strategy:?})"
                                );
                            }
                            (app, pd)
                        }
                        other => panic!(
                            "sifting ({rows}x{cols}, mix={unbounded_mix}, {strategy:?}) failed: {other:?}"
                        ),
                    };
                    if let Some(ref pd) = pd {
                        assert!(s_sess.verify_primal_dual(pd).unwrap());
                    }
                    assert!(s_sess.last_solve_baseline_scale() >= 1.0);
                    let ref_app = ref_val.approximate();
                    assert!(
                        (s_app - ref_app).abs() <= 1e-8 * (1.0 + ref_app.abs()),
                        "objective mismatch ({rows}x{cols}, mix={unbounded_mix}, {strategy:?}): s={s_app} ref={ref_app}"
                    );
                }
            }
        }
    }

    #[test]
    fn sifting_infeasible_phase1_produces_verified_farkas_certificate() {
        for &cols in &[24_u32, 96, 256] {
            let mut b = builder::Builder::new();
            let xs: Vec<_> = (0..cols)
                .map(|j| {
                    if j % 9 == 0 {
                        b.steered(
                            column::Bounds::new(0, 5).unwrap(),
                            column::Steering::of(
                                column::SideRole::Owned,
                                column::SideRole::Steering,
                            ),
                        )
                        .unwrap()
                    } else {
                        b.column(column::Bounds::new(0, 3).unwrap()).unwrap()
                    }
                })
                .collect();
            let r0: Vec<_> = xs
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, 1 + ((i as i64) % 2)))
                .collect();
            b.row(term::Terms::from_values(r0).unwrap(), row::Range::AtMost(4))
                .unwrap();
            let r1: Vec<_> = xs.iter().map(|&c| (c, 1_i64)).collect();
            b.row(
                term::Terms::from_values(r1).unwrap(),
                row::Range::AtLeast(i64::from(cols) * 10),
            )
            .unwrap();
            let obj: Vec<_> = xs.iter().map(|&c| (c, 1_i64)).collect();
            let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
            let model = Arc::new(b.build());

            for &strategy in &[
                policy::SiftingStrategy::Primal,
                policy::SiftingStrategy::Dual,
                policy::SiftingStrategy::Auto,
            ] {
                let mut sess = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
                let out = sess.solve(super::request(None)).unwrap();
                let farkas = match out {
                    solve::Outcome::Infeasible(f) => f,
                    other => panic!("expected Infeasible for cols={cols}, {strategy:?}: {other:?}"),
                };
                assert!(sess.verify(&farkas).unwrap());
            }
        }
    }

    #[test]
    fn sifting_one_tick_chunk_determinism_matches_single_shot_bit_for_bit() {
        for &strategy in &[
            policy::SiftingStrategy::Primal,
            policy::SiftingStrategy::Auto,
            policy::SiftingStrategy::Dual,
        ] {
            let model = build_wide_sifting_lp(24, 640, false, true, 0xD37E_551F);
            let single_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(u32::MAX)))
                .with_bound(solve::Bound::Asked);
            let mut single = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
            let single_val = match single.solve(single_req).unwrap() {
                solve::Outcome::Optimal(v) => v.objective().unwrap(),
                other => panic!("single-shot sifting failed ({strategy:?}): {other:?}"),
            };
            let single_counters = single.counters();
            let single_primals: Vec<f64> = single
                .iterate()
                .map(|it| it.values().map(|(_, v)| v).collect())
                .unwrap_or_default();

            let mut chunked = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
            let mut rounds = 0_u32;
            let chunk_val = loop {
                rounds = rounds.saturating_add(1);
                assert!(rounds < 50_000, "1-tick chunk loop stalled ({strategy:?})");
                let req = solve::Request::new(
                    solve::Budget::new(solve::Pivots::new(u32::MAX))
                        .with_work(clock::QuantizedCap::from_ticks(1)),
                )
                .with_bound(solve::Bound::Asked);
                match chunked.solve(req).unwrap() {
                    solve::Outcome::Optimal(v) => break v.objective().unwrap(),
                    solve::Outcome::Unsolved(u) if u.cause == solve::Cause::Budget => continue,
                    other => panic!("1-tick chunk sifting exited unexpectedly: {other:?}"),
                }
            };
            assert!(rounds > 2, "expected multiple 1-tick resumes ({rounds})");
            let chunk_counters = chunked.counters();
            let chunk_primals: Vec<f64> = chunked
                .iterate()
                .map(|it| it.values().map(|(_, v)| v).collect())
                .unwrap_or_default();

            assert_eq!(chunk_val.to_bits(), single_val.to_bits());
            assert_eq!(chunk_counters.pivots, single_counters.pivots);
            assert_eq!(chunk_counters.search.flips, single_counters.search.flips);
            assert_eq!(chunk_counters.touched, single_counters.touched);
            for (c, (&a, &b)) in single_primals.iter().zip(chunk_primals.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "primal col {c} bit mismatch under 1-tick chunks ({strategy:?})"
                );
            }
        }
    }

    fn build_dual_feasible_wide_lp(rows: u32, cols: u32, seed: u64) -> Arc<model::Model> {
        let mut b = builder::Builder::new();
        let mut col_ids = Vec::with_capacity(cols as usize);
        let mut x_ref = Vec::with_capacity(cols as usize);
        for j in 0..cols {
            if j >= rows && j % 4 == 0 {
                col_ids.push(b.column(column::Bounds::new(-10, 0).unwrap()).unwrap());
                x_ref.push(-10);
            } else if j < rows {
                col_ids.push(b.column(column::Bounds::new(0, 10).unwrap()).unwrap());
                x_ref.push(5);
            } else {
                col_ids.push(b.column(column::Bounds::new(0, 10).unwrap()).unwrap());
                x_ref.push(0);
            }
        }
        let nnz_per_row = 512_u32.min(cols.max(1));
        let step = (cols / nnz_per_row.max(1)).max(1);
        for i in 0..rows {
            let mut terms_map = BTreeMap::new();
            for t in 0..nnz_per_row {
                let col_idx = (i.saturating_mul(5) + t.saturating_mul(step) + t) % cols;
                let h = splitmix64(seed ^ (u64::from(i) << 16) ^ u64::from(col_idx));
                let mag = 1 + i64::try_from(h % 3).unwrap_or(1);
                let coeff = if (h >> 8) & 1 == 0 { mag } else { -mag };
                if let Some(&cid) = col_ids.get(col_idx as usize) {
                    terms_map.entry(cid).or_insert(coeff);
                }
            }
            if let Some(&cid) = col_ids.get(i as usize) {
                terms_map.insert(cid, 500_i64);
            }
            let rhs: i64 = terms_map
                .iter()
                .map(|(cid, &c)| c * x_ref.get(cid.get() as usize).copied().unwrap_or(0))
                .sum();
            let range = if i % 2 == 0 {
                row::Range::AtLeast(rhs)
            } else {
                row::Range::Equal(rhs)
            };
            b.row(term::Terms::from_values(terms_map).unwrap(), range)
                .unwrap();
        }
        let obj: Vec<_> = col_ids
            .iter()
            .enumerate()
            .map(|(j, &cid)| {
                let cost = if j < rows as usize {
                    1_i64
                } else if j % 4 == 0 {
                    20_i64
                } else {
                    100_i64
                };
                (cid, cost)
            })
            .collect();
        let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
        Arc::new(b.build())
    }

    #[test]
    fn sifting_policy_knobs_are_live_and_continuous_auto_dispatch_routes_cleanly() {
        // 1. Wide dual-feasible dense-row LP selects Sifting under Method::Auto.
        let wide = build_dual_feasible_wide_lp(200, 12_000, 0xAAAA_5555);
        let wide_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(20_000)))
            .with_bound(solve::Bound::Each);
        let auto_pol = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Auto,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut wide_sess = session::Session::new(Arc::clone(&wide), auto_pol);
        let wide_out = wide_sess.solve(wide_req).unwrap();
        assert!(matches!(wide_out, solve::Outcome::Optimal(_)));
        assert!(wide_sess.last_solve_baseline_scale() > 1.0);

        // Warm re-solve under PreferDualOnWarm stays strictly Dual.
        let col0 = wide.column_id(0).unwrap();
        let cur = wide_sess.bounds(bound::Target::Column(col0)).unwrap();
        if cur.upper() > cur.lower() {
            let _ = wide_sess
                .tighten(col0, bound::Side::Upper, cur.upper() - 1)
                .unwrap();
            let warm_out = wide_sess.solve(wide_req).unwrap();
            assert!(matches!(warm_out, solve::Outcome::Optimal(_)));
            assert_eq!(wide_sess.last_solve_baseline_scale(), 1.0);
            assert!(wide_sess.iterate().unwrap().basis_weights().is_some());
        }

        // Raising break_even_ratio / setup_overhead smoothly disables cold Sifting selection.
        let mut strict_pol = auto_pol;
        strict_pol.sifting.break_even_ratio = 100.0;
        strict_pol.sifting.setup_overhead = 50.0;
        let mut non_sift = session::Session::new(Arc::clone(&wide), strict_pol);
        assert!(matches!(
            non_sift.solve(wide_req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(non_sift.last_solve_baseline_scale(), 1.0);

        // Exercise non-default working-set knobs cleanly (`seed_multiplier`, `purge_tenure`, `rematerialize_fraction`).
        let mut tuned_sift = sifting_policy(policy::SiftingStrategy::Primal);
        tuned_sift.sifting.seed_multiplier = 2;
        tuned_sift.sifting.purge_tenure = 2;
        tuned_sift.sifting.rematerialize_fraction = 0.20;
        let mut tuned_sess = session::Session::new(Arc::clone(&wide), tuned_sift);
        let tuned_val = match tuned_sess.solve(wide_req).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("tuned sifting failed: {other:?}"),
        };
        let dual_val = match session::Session::new(wide, policy::SimplexPolicy::default())
            .solve(wide_req)
            .unwrap()
        {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("dual check failed: {other:?}"),
        };
        assert!((tuned_val - dual_val).abs() <= 1e-8 * (1.0 + dual_val.abs()));

        // 2. Sparse network-like square-ish matrix stays on Dual under Method::Auto.
        let net_like = build_wide_sifting_lp(120, 180, false, false, 0x1234_5678);
        let mut net_sess = session::Session::new(net_like, auto_pol);
        assert!(matches!(
            net_sess.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(net_sess.last_solve_baseline_scale(), 1.0);
        assert!(net_sess.iterate().unwrap().basis_weights().is_some());

        // 3. Tall matrix under Method::Auto settles cleanly on Dual.
        let mut tall_b = builder::Builder::new();
        let t_cols: Vec<_> = (0..16_u32)
            .map(|_| tall_b.column(column::Bounds::new(0, 10).unwrap()).unwrap())
            .collect();
        for r in 0..48_u32 {
            let mut terms_map = BTreeMap::new();
            for t in 0..4_u32 {
                let c = usize::try_from((r * 3 + t) % 16).unwrap_or(0);
                if let Some(&cid) = t_cols.get(c) {
                    terms_map.insert(cid, 1 + i64::from(t % 3));
                }
            }
            tall_b
                .row(
                    term::Terms::from_values(terms_map).unwrap(),
                    row::Range::AtMost(12),
                )
                .unwrap();
        }
        let t_obj: Vec<_> = t_cols
            .iter()
            .enumerate()
            .map(|(j, &cid)| (cid, if j % 2 == 0 { -3_i64 } else { 2 }))
            .collect();
        let (tall_b, _) = tall_b
            .objective(term::Terms::from_values(t_obj).unwrap())
            .unwrap();
        let tall = Arc::new(tall_b.build());
        let mut tall_sess = session::Session::new(tall, auto_pol);
        assert!(matches!(
            tall_sess.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(tall_sess.last_solve_baseline_scale(), 1.0);
        assert!(tall_sess.iterate().unwrap().basis_weights().is_some());
    }

    #[test]
    fn sifting_direct_polish_budget_resume_determinism_at_one_tick() {
        let model = build_wide_sifting_lp(12, 160, false, true, 0xFACE_0001);
        let mut pol_direct = sifting_policy(policy::SiftingStrategy::Primal);
        pol_direct.sifting.seed_multiplier = 20;
        pol_direct.sifting.rematerialize_fraction = 0.05;

        for pol in [pol_direct, sifting_policy(policy::SiftingStrategy::Dual)] {
            let mut single = session::Session::new(Arc::clone(&model), pol);
            let single_val = match single.solve(super::request(None)).unwrap() {
                solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
                other => panic!("single polish solve failed: {other:?}"),
            };
            let single_pivots = single.counters().pivots;

            let mut chunked = session::Session::new(Arc::clone(&model), pol);
            let mut solves = 0_u32;
            let chunk_val = loop {
                solves = solves.saturating_add(1);
                assert!(solves < 20_000, "chunked polish stalled in Budget loop");
                let req = solve::Request::new(
                    solve::Budget::new(solve::Pivots::new(1_000))
                        .with_work(clock::QuantizedCap::from_ticks(1)),
                )
                .with_bound(solve::Bound::Each);
                match chunked.solve(req).unwrap() {
                    solve::Outcome::Optimal(v) => {
                        break v.safe().unwrap().unwrap().value().approximate();
                    }
                    solve::Outcome::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Budget,
                        ..
                    }) => continue,
                    other => panic!("unexpected chunked exit: {other:?}"),
                }
            };
            assert!(
                solves >= 2,
                "expected multiple 1-tick Budget yields across polish/start transitions"
            );
            assert_eq!(chunk_val.to_bits(), single_val.to_bits());
            assert_eq!(chunked.counters().pivots, single_pivots);
            let mut settle_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            chunked.settle_copies(&mut settle_clk);
            assert_eq!(
                settle_clk.view().family_count(clock::CounterFamily::Engine),
                0
            );
        }
    }

    #[test]
    fn switching_from_primal_to_warm_dual_distrusts_carried_standing() {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..8_u32)
            .map(|_| b.column(column::Bounds::new(0, 10).unwrap()).unwrap())
            .collect();
        for r in 0..16_usize {
            let mut terms = Vec::new();
            for offset in 0..3_usize {
                if let Some(&cid) = cols.get((r + offset) % cols.len()) {
                    terms.push((cid, 1 + i64::try_from(offset).unwrap_or(0)));
                }
            }
            b.row(
                term::Terms::from_values(terms).unwrap(),
                row::Range::AtMost(10),
            )
            .unwrap();
        }
        let obj: Vec<_> = cols.iter().map(|&cid| (cid, -2_i64)).collect();
        let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
        let model = Arc::new(b.build());

        let pol = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Primal,
                warm_method: policy::WarmMethod::PreferDualOnWarm,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(model, pol);
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)))
            .with_bound(solve::Bound::Each);
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert!(sess.iterate().unwrap().basis_weights().is_none());

        sess.set_method(policy::Method::Auto).unwrap();
        if let Some(&c0) = cols.first() {
            let _ = sess.tighten(c0, bound::Side::Upper, 3).unwrap();
        }
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert!(sess.iterate().unwrap().basis_weights().is_some());
    }

    #[test]
    fn chunked_quantized_continuation_bit_exact_across_dual_primal_and_sifting() {
        let model = build_wide_sifting_lp(40, 320, false, false, 0x5566_7788);
        for method in [
            policy::Method::Dual,
            policy::Method::Primal,
            policy::Method::Sifting,
        ] {
            let pol = policy::SimplexPolicy {
                dispatch: policy::DispatchPolicy {
                    method,
                    ..policy::DispatchPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            };
            let full_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(20_000)))
                .with_bound(solve::Bound::SteeringOnly);
            let mut single = session::Session::new(Arc::clone(&model), pol);
            let mut single_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let single_val = match single
                .solve_with_clock(full_req, None, &mut single_clk)
                .unwrap()
            {
                solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value(),
                other => panic!("{method:?} single solve failed: {other:?}"),
            };

            let mut chunked = session::Session::new(Arc::clone(&model), pol);
            let mut chunk_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut steps = 0_u32;
            let chunk_val = loop {
                steps = steps.saturating_add(1);
                assert!(steps < 50_000, "{method:?} chunked solve stalled");
                let step_req = solve::Request::new(
                    solve::Budget::new(solve::Pivots::new(20_000))
                        .with_work(clock::QuantizedCap::from_ticks(1)),
                )
                .with_bound(solve::Bound::SteeringOnly);
                match chunked
                    .solve_with_clock(step_req, None, &mut chunk_clk)
                    .unwrap()
                {
                    solve::Outcome::Optimal(v) => break v.safe().unwrap().unwrap().value(),
                    solve::Outcome::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Budget,
                        ..
                    }) => continue,
                    other => panic!("{method:?} chunked solve failed: {other:?}"),
                }
            };
            assert!(steps >= 2, "{method:?} expected multiple 1-tick chunks");
            assert_eq!(chunk_val, single_val, "{method:?} exact value mismatch");
            assert_eq!(
                chunked.counters().pivots,
                single.counters().pivots,
                "{method:?} pivot count mismatch"
            );
            assert_eq!(
                chunk_clk.view().spent_sub_ticks(),
                single_clk.view().spent_sub_ticks(),
                "{method:?} sub-tick work mismatch"
            );
        }
    }
}

mod adversarial_edge_cases {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_simplex::model::{builder, column, row, term};
    use milp_simplex::{policy, session, solve};

    fn policy_for(method: policy::Method) -> policy::SimplexPolicy {
        policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        }
    }

    #[test]
    fn zero_objective_feasibility_and_infeasibility_match_across_engines() {
        // Feasible empty-objective LP: x0 + x1 >= 3, x0 <= 2, x1 <= 2, x0,x1 in [0, 5].
        let mut fb = builder::Builder::new();
        let x0 = fb.column(column::Bounds::new(0, 5).unwrap()).unwrap();
        let x1 = fb.column(column::Bounds::new(0, 5).unwrap()).unwrap();
        fb.row(
            term::Terms::from_values([(x0, 1), (x1, 1)]).unwrap(),
            row::Range::AtLeast(3),
        )
        .unwrap();
        fb.row(
            term::Terms::from_values([(x0, 1)]).unwrap(),
            row::Range::AtMost(2),
        )
        .unwrap();
        fb.row(
            term::Terms::from_values([(x1, 1)]).unwrap(),
            row::Range::AtMost(2),
        )
        .unwrap();
        let (fb, _) = fb.objective(term::Terms::from_values([]).unwrap()).unwrap();
        let feas = Arc::new(fb.build());

        // Infeasible empty-objective LP: x0 + x1 >= 5, x0 <= 2, x1 <= 2.
        let mut ib = builder::Builder::new();
        let y0 = ib.column(column::Bounds::new(0, 5).unwrap()).unwrap();
        let y1 = ib.column(column::Bounds::new(0, 5).unwrap()).unwrap();
        ib.row(
            term::Terms::from_values([(y0, 1), (y1, 1)]).unwrap(),
            row::Range::AtLeast(5),
        )
        .unwrap();
        ib.row(
            term::Terms::from_values([(y0, 1)]).unwrap(),
            row::Range::AtMost(2),
        )
        .unwrap();
        ib.row(
            term::Terms::from_values([(y1, 1)]).unwrap(),
            row::Range::AtMost(2),
        )
        .unwrap();
        let (ib, _) = ib.objective(term::Terms::from_values([]).unwrap()).unwrap();
        let infeas = Arc::new(ib.build());

        for method in [
            policy::Method::Dual,
            policy::Method::Primal,
            policy::Method::Sifting,
        ] {
            let mut fs = session::Session::new(Arc::clone(&feas), policy_for(method));
            let solve::Outcome::Optimal(view) = fs.solve(super::request(None)).unwrap() else {
                panic!("{method:?}: expected Optimal on zero-objective feasible LP");
            };
            assert_eq!(view.objective().unwrap(), 0.0);
            let safe = view.safe().unwrap().unwrap();
            assert_eq!(safe.value().approximate(), 0.0);

            let mut ins = session::Session::new(Arc::clone(&infeas), policy_for(method));
            let solve::Outcome::Infeasible(farkas) = ins.solve(super::request(None)).unwrap()
            else {
                panic!("{method:?}: expected Infeasible on zero-objective infeasible LP");
            };
            assert!(ins.verify(&farkas).unwrap());
        }
    }

    #[test]
    fn all_fixed_and_empty_row_and_empty_column_models_verify_exactly() {
        // All-fixed model with an empty row (0 <= 0) and an empty column (x_empty in [3, 3]).
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(2, 2).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(-4, -4).unwrap()).unwrap();
        let x_empty = b.column(column::Bounds::new(3, 3).unwrap()).unwrap();
        // Empty feasible row: 0 in [-1, 1].
        b.row(
            term::Terms::from_values([]).unwrap(),
            row::Range::between(-1, 1).unwrap(),
        )
        .unwrap();
        // Tight equality matching fixed vars: 3*x0 + x1 == 2.
        b.row(
            term::Terms::from_values([(x0, 3), (x1, 1)]).unwrap(),
            row::Range::Equal(2),
        )
        .unwrap();
        // Ranged row: x0 - x1 in [5, 8] (activity = 6).
        b.row(
            term::Terms::from_values([(x0, 1), (x1, -1)]).unwrap(),
            row::Range::between(5, 8).unwrap(),
        )
        .unwrap();
        let (b, _) = b
            .objective(term::Terms::from_values([(x0, 5), (x1, -2), (x_empty, 7)]).unwrap())
            .unwrap();
        let model = Arc::new(b.build());
        // Exact objective = 5*2 + (-2)*(-4) + 7*3 = 10 + 8 + 21 = 39.

        for method in [
            policy::Method::Dual,
            policy::Method::Primal,
            policy::Method::Sifting,
        ] {
            let mut s = session::Session::new(Arc::clone(&model), policy_for(method));
            let solve::Outcome::Optimal(view) = s.solve(super::request(None)).unwrap() else {
                panic!("{method:?}: expected Optimal on all-fixed model");
            };
            let safe = view.safe().unwrap().unwrap();
            assert_eq!(safe.value().approximate(), 39.0);
        }

        // Empty inconsistent row (0 >= 1) is loudly refused at model build time.
        let mut eb = builder::Builder::new();
        let _z = eb.column(column::Bounds::new(0, 1).unwrap()).unwrap();
        assert!(matches!(
            eb.row(
                term::Terms::from_values([]).unwrap(),
                row::Range::AtLeast(1)
            ),
            Err(builder::Error::UnreachableRange { .. })
        ));

        // All-fixed infeasible LP (x0 = 2, x1 = 2 via tighten, x0 + x1 <= 3) certifies Farkas across all engines.
        let mut ib = builder::Builder::new();
        let fx0 = ib.column(column::Bounds::new(0, 3).unwrap()).unwrap();
        let fx1 = ib.column(column::Bounds::new(0, 3).unwrap()).unwrap();
        ib.row(
            term::Terms::from_values([(fx0, 1), (fx1, 1)]).unwrap(),
            row::Range::AtMost(3),
        )
        .unwrap();
        let (ib, _) = ib
            .objective(term::Terms::from_values([(fx0, 1)]).unwrap())
            .unwrap();
        let fixed_inf = Arc::new(ib.build());
        for method in [
            policy::Method::Dual,
            policy::Method::Primal,
            policy::Method::Sifting,
        ] {
            let mut s = session::Session::new(Arc::clone(&fixed_inf), policy_for(method));
            let _ = s.tighten(fx0, milp_simplex::bound::Side::Lower, 2).unwrap();
            let _ = s.tighten(fx0, milp_simplex::bound::Side::Upper, 2).unwrap();
            let _ = s.tighten(fx1, milp_simplex::bound::Side::Lower, 2).unwrap();
            let _ = s.tighten(fx1, milp_simplex::bound::Side::Upper, 2).unwrap();
            let solve::Outcome::Infeasible(farkas) = s.solve(super::request(None)).unwrap() else {
                panic!("{method:?}: expected Infeasible on all-fixed infeasible LP");
            };
            assert!(s.verify(&farkas).unwrap());
        }
    }

    #[test]
    fn extreme_scaling_exact_bound_and_steered_ray_sign_across_engines() {
        // Extreme coefficient and bound scaling near safe limits.
        let mut b = builder::Builder::new();
        let big = 1_i64 << 30;
        let x0 = b.column(column::Bounds::new(0, big).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(-100, 100).unwrap()).unwrap();
        b.row(
            term::Terms::from_values([(x0, 1), (x1, big)]).unwrap(),
            row::Range::Equal(big),
        )
        .unwrap();
        b.row(
            term::Terms::from_values([(x0, 1)]).unwrap(),
            row::Range::AtLeast(0),
        )
        .unwrap();
        let (b, _) = b
            .objective(term::Terms::from_values([(x0, 1), (x1, -1)]).unwrap())
            .unwrap();
        let model = Arc::new(b.build());
        // With x1 = 1 => x0 = 0 => obj = -1 (minimum since x0 = big*(1 - x1) >= 0 => x1 <= 1).

        for method in [policy::Method::Dual, policy::Method::Primal] {
            let mut s = session::Session::new(Arc::clone(&model), policy_for(method));
            let solve::Outcome::Optimal(view) = s.solve(super::request(None)).unwrap() else {
                panic!("{method:?}: expected Optimal on extreme-scaled LP");
            };
            let safe = view.safe().unwrap().unwrap().value().approximate();
            assert!(
                (safe - (-1.0)).abs() <= 1e-6,
                "{method:?}: expected safe bound -1.0, got {safe}"
            );
        }

        // Unbounded ray sign check: min -x0 - 2*x1 s.t. x0 - x1 <= 1, x0, x1 >= 0 (steered upper).
        // Improving direction must have strictly negative dot product with c = (-1, -2).
        let mut rb = builder::Builder::new();
        let steered = column::Steering::of(column::SideRole::Owned, column::SideRole::Steering);
        let u0 = rb
            .steered(column::Bounds::new(0, 1 << 40).unwrap(), steered)
            .unwrap();
        let u1 = rb
            .steered(column::Bounds::new(0, 1 << 40).unwrap(), steered)
            .unwrap();
        rb.row(
            term::Terms::from_values([(u0, 1), (u1, -1)]).unwrap(),
            row::Range::AtMost(1),
        )
        .unwrap();
        let (rb, _) = rb
            .objective(term::Terms::from_values([(u0, -1), (u1, -2)]).unwrap())
            .unwrap();
        let ray_model = Arc::new(rb.build());

        for method in [policy::Method::Dual, policy::Method::Primal] {
            let mut s = session::Session::new(Arc::clone(&ray_model), policy_for(method));
            let solve::Outcome::Optimal(view) = s.solve(super::request(None)).unwrap() else {
                panic!("{method:?}: expected steered Optimal with ray candidate");
            };
            let rays: Vec<_> = view
                .ray_candidates()
                .filter_map(|(col, _)| view.ray(col).unwrap())
                .collect();
            assert!(
                !rays.is_empty(),
                "{method:?}: expected at least one edge ray"
            );
            let improving = rays.iter().any(|ray| {
                let mut obj_delta = 0_i128;
                for &(col, val) in ray.entries() {
                    if col == u0 {
                        obj_delta -= val;
                    } else if col == u1 {
                        obj_delta -= 2 * val;
                    }
                }
                obj_delta < 0
            });
            assert!(
                improving,
                "{method:?}: expected improving ray with negative objective slope, got {rays:?}"
            );
        }
    }

    #[test]
    fn cancellation_stops_all_engines_cleanly_and_preserves_resumability() {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..12_u32)
            .map(|_| b.column(column::Bounds::new(0, 10).unwrap()).unwrap())
            .collect();
        for r in 0..12_usize {
            let mut terms = Vec::new();
            for k in 0..3_usize {
                if let Some(&cid) = cols.get((r + k) % cols.len()) {
                    terms.push((cid, 1 + i64::try_from(k).unwrap_or(0)));
                }
            }
            b.row(
                term::Terms::from_values(terms).unwrap(),
                row::Range::AtMost(15),
            )
            .unwrap();
        }
        let obj: Vec<_> = cols.iter().map(|&cid| (cid, -1_i64)).collect();
        let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
        let model = Arc::new(b.build());

        for method in [
            policy::Method::Dual,
            policy::Method::Primal,
            policy::Method::Sifting,
        ] {
            let mut s = session::Session::new(Arc::clone(&model), policy_for(method));
            let cancel = clock::CancelToken::new();
            cancel.cancel();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let out = s
                .solve_with_clock(super::request(None), Some(&cancel), &mut clk)
                .unwrap();
            assert!(
                matches!(
                    out,
                    solve::Outcome::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Cancelled,
                        bound: None,
                        ..
                    })
                ),
                "{method:?}: expected Cancelled"
            );
            let resumed = s
                .solve_with_clock(super::request(None), None, &mut clk)
                .unwrap();
            assert!(
                matches!(resumed, solve::Outcome::Optimal(_)),
                "{method:?}: expected Optimal after clearing cancel flag"
            );
        }
    }
}

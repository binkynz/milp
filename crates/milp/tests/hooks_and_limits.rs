#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::Duration;

use milp::{exact, exec, lp, model, options, solve};

fn knapsack_model() -> (model::Model, Vec<model::Var>) {
    let mut b = model::Builder::new();
    let weights = [3_i64, 4, 5, 6, 7, 8, 9, 10];
    let profits = [4_i64, 5, 7, 8, 10, 11, 13, 14];
    let vars: Vec<model::Var> = (0..weights.len())
        .map(|_| b.add_binary().unwrap())
        .collect();
    b.add_le(vars.iter().copied().zip(weights), 22).unwrap();
    b.set_objective(model::Sense::Maximize, vars.iter().copied().zip(profits))
        .unwrap();
    (b.build().unwrap(), vars)
}

#[test]
fn warm_start_strict_ignore_invalid_mixed_and_negative_upper_bound() {
    let (mdl, vars) = knapsack_model();
    let v0 = *vars.first().unwrap();
    let v1 = *vars.get(1).unwrap();

    let good = solve::WarmStart::new([(v0, 1), (v1, 1)]);
    let out = mdl
        .solve_with_warm_starts(&options::Options::default(), &[good], None)
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);

    let bad = solve::WarmStart::new(vars.iter().copied().map(|v| (v, 1)));
    assert!(matches!(
        mdl.solve_with_warm_starts(
            &options::Options::default(),
            std::slice::from_ref(&bad),
            None
        ),
        Err(solve::SolveError::InvalidWarmStart { .. })
    ));

    let lenient =
        options::Options::default().with_warm_start_policy(options::WarmStartPolicy::IgnoreInvalid);
    let out2 = mdl.solve_with_warm_starts(&lenient, &[bad], None).unwrap();
    assert_eq!(out2.status(), solve::Status::Optimal);
    assert_eq!(out2.objective(), out.objective());

    let mut mb = model::Builder::new();
    let mx = mb.add_integer(0, 3).unwrap();
    let my = mb.add_continuous(0, 5).unwrap();
    mb.add_eq([(my, 2)], 1).unwrap();
    mb.add_le([(mx, 1), (my, 1)], 4).unwrap();
    mb.set_objective(model::Sense::Maximize, [(mx, 2), (my, 2)])
        .unwrap();
    let mixed_mdl = mb.build().unwrap();

    let mixed_ws = solve::WarmStart::new([(mx, 2)]);
    let mixed_out = mixed_mdl
        .solve_with_warm_starts(&options::Options::default(), &[mixed_ws], None)
        .unwrap();
    assert_eq!(mixed_out.status(), solve::Status::Optimal);
    assert_eq!(mixed_out.objective(), Some(&exact::Rational::from(7)));

    let mut nb = model::Builder::new();
    let nx = nb.add_binary().unwrap();
    let ny = nb
        .add_var(model::Bounds::at_most(-5).unwrap(), model::VarKind::Integer)
        .unwrap();
    nb.add_ge([(ny, 1)], -10).unwrap();
    nb.add_le([(nx, 1), (ny, 1)], -4).unwrap();
    nb.set_objective(model::Sense::Maximize, [(nx, 3), (ny, 1)])
        .unwrap();
    let neg_mdl = nb.build().unwrap();
    let partial_ws = solve::WarmStart::new([(nx, 1)]);
    let neg_out = neg_mdl
        .solve_with_warm_starts(&options::Options::default(), &[partial_ws], None)
        .unwrap();
    assert_eq!(neg_out.status(), solve::Status::Optimal);
    assert_eq!(neg_out.objective(), Some(&exact::Rational::from(-2)));
}

#[test]
fn observer_receives_events_without_changing_solve_trajectory() {
    struct Collector {
        events: Vec<solve::ProgressEvent>,
    }
    impl solve::Observer for Collector {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            self.events.push(event.clone());
        }
    }

    let (mdl, _) = knapsack_model();
    let opts = options::Options::default();
    let plain = mdl.solve(&opts).unwrap();

    let mut obs = Collector { events: Vec::new() };
    let watched = mdl.solve_with_observer(&opts, &mut obs).unwrap();

    assert_eq!(watched.status(), plain.status());
    assert_eq!(watched.objective(), plain.objective());
    assert_eq!(watched.bound(), plain.bound());
    assert_eq!(watched.stats(), plain.stats());
    assert!(
        obs.events
            .iter()
            .any(|e| matches!(e, solve::ProgressEvent::LevelStarted { .. }))
    );
    assert!(
        obs.events
            .iter()
            .any(|e| matches!(e, solve::ProgressEvent::LevelFinished { .. }))
    );
}

#[test]
fn determinism_single_level_override_and_checked_option_types() {
    let (mdl, _) = knapsack_model();

    let run1 = mdl.solve(&options::Options::default()).unwrap();
    let run2 = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(run1.status(), run2.status());
    assert_eq!(run1.objective(), run2.objective());
    assert_eq!(run1.stats(), run2.stats());

    let search_only = mdl.solve(&options::Options::search_only()).unwrap();
    assert_eq!(search_only.status(), solve::Status::Optimal);
    assert_eq!(search_only.objective(), run1.objective());

    let ov_opts = options::Options::default().with_level_override(
        run1.levels().first().unwrap().level,
        options::LevelOptions::default()
            .with_cuts(options::Cuts::Off)
            .with_budget(options::Budget::Ticks(options::work_ticks!(1))),
    );
    let capped = mdl.solve(&ov_opts).unwrap();
    assert!(matches!(
        capped.stop_reason(),
        solve::StopReason::WorkLimit | solve::StopReason::Completed
    ));

    assert_eq!(
        options::WorkTicks::new(0),
        Err(options::WorkTicksError::Zero)
    );
    assert_eq!(
        options::WorkTicks::new(options::WorkTicks::MAX.get() + 1),
        Err(options::WorkTicksError::TooLarge(
            options::WorkTicks::MAX.get() + 1
        ))
    );
    assert_eq!(
        options::WorkTicks::new(10_000),
        Ok(options::work_ticks!(10_000))
    );
    assert!(options::WorkTicks::try_from(0).is_err());
    assert_eq!(options::work_ticks!(10_000).get(), 10_000);
    assert_eq!(options::work_ticks!(10_000).to_string(), "10000 ticks");

    assert!(options::TimeLimit::from_millis(0).is_err());
    assert_eq!(options::time_limit!(500 ms).as_duration().as_millis(), 500);
    assert_eq!(options::time_limit!(24 h), options::TimeLimit::MAX);
    let dur: Duration = options::time_limit!(15 s).into();
    assert_eq!(dur, Duration::from_secs(15));
    assert_eq!(
        options::TimeLimit::try_from(Duration::from_secs(15)),
        Ok(options::time_limit!(15 s))
    );
    assert_eq!(options::time_limit!(15 s).to_string(), "15 s");

    assert!(options::TreeMemoryLimit::from_mib(1).is_err());
    assert!(options::TreeMemoryLimit::try_from(1024).is_err());
    assert_eq!(
        options::tree_memory_limit!(64 MiB).as_bytes(),
        64 * 1024 * 1024
    );
    assert_eq!(options::tree_memory_limit!(64 MiB).to_string(), "64 MiB");

    assert!(options::ProofMemoryLimit::from_mib(0).is_err());
    assert_eq!(options::memory_limit!(16 MiB).as_bytes(), 16 * 1024 * 1024);
    assert_eq!(options::memory_limit!(1 GiB).to_string(), "1 GiB");

    assert!(options::ToleranceRatio::new(5, 0).is_err());
    assert!(options::ToleranceRatio::new(5, 4).is_err());
    assert_eq!(
        options::tolerance_ratio!(2 / 100),
        options::tolerance_ratio!(1 / 50)
    );
    assert_eq!(options::tolerance_ratio!(2 / 100).numerator(), 1);
    assert_eq!(options::tolerance_ratio!(2 / 100).denominator().get(), 50);
    assert_eq!(options::tolerance_ratio!(2 / 100).to_string(), "1/50");

    let tick_opts = options::Options::default()
        .with_budget(options::Budget::Ticks(options::work_ticks!(20_000)))
        .with_tree_memory(options::tree_memory_limit!(64 MiB));
    let t1 = mdl.solve(&tick_opts).unwrap();
    let t2 = mdl.solve(&tick_opts).unwrap();
    assert_eq!(t1.status(), t2.status());
    assert_eq!(t1.objective(), t2.objective());
    assert_eq!(t1.stats(), t2.stats());

    let timed = options::Options::default().with_time_limit(options::time_limit!(5 s));
    let timed_out = mdl.solve(&timed).unwrap();
    assert_eq!(timed_out.status(), solve::Status::Optimal);
}

#[test]
fn doubling_work_ticks_preserves_strict_prefix_determinism_on_multi_level_mip() {
    struct Trace {
        events: Vec<solve::ProgressEvent>,
    }
    impl solve::Observer for Trace {
        fn on_event(&mut self, event: &solve::ProgressEvent) {
            self.events.push(event.clone());
        }
    }

    let mut b = model::Builder::new();
    let n = 24_usize;
    let vars: Vec<model::Var> = (0..n).map(|_| b.add_binary().unwrap()).collect();
    let w1 = [
        7_i64, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49,
        51, 53,
    ];
    let w2 = [
        13_i64, 5, 19, 7, 23, 11, 17, 29, 3, 31, 9, 15, 21, 25, 12, 28, 8, 22, 14, 27, 6, 33, 10,
        24,
    ];
    let c0 = [
        11_i64, 14, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47, 49, 53, 55, 59, 61, 65, 67, 71, 73,
        77, 79,
    ];
    let c1 = [
        5_i64, 8, 3, 11, 6, 9, 4, 12, 7, 10, 2, 13, 6, 15, 9, 4, 11, 7, 14, 3, 8, 12, 5, 10,
    ];
    b.add_le(vars.iter().copied().zip(w1), 173).unwrap();
    b.add_le(vars.iter().copied().zip(w2), 157).unwrap();
    b.add_ge(vars.iter().copied().map(|v| (v, 1_i64)), 5)
        .unwrap();
    b.add_level(
        model::Sense::Maximize,
        vars.iter().copied().zip(c0),
        0,
        model::HoldRule::AbsoluteTolerance(4),
    )
    .unwrap();
    b.add_level(
        model::Sense::Minimize,
        vars.iter().copied().zip(c1),
        0,
        model::HoldRule::Exact,
    )
    .unwrap();
    let mdl = b.build().unwrap();

    let assert_prefix = |label: &str,
                         base_opts: options::Options,
                         limits: &[options::WorkTicks]| {
        let run_with = |budget: options::Budget| {
            let opts = base_opts.clone().with_budget(budget);
            let mut trace = Trace { events: Vec::new() };
            let out = mdl.solve_with_observer(&opts, &mut trace).unwrap();
            (out, trace.events)
        };

        let (full_out, full_events) = run_with(options::Budget::Unlimited);
        assert_eq!(full_out.status(), solve::Status::Optimal, "{label}");
        assert_eq!(full_out.levels().len(), 2);

        let complete_slice_prefix =
            |out: &solve::Outcome, evs: &[solve::ProgressEvent]| -> Vec<solve::ProgressEvent> {
                if out.stop_reason() != solve::StopReason::WorkLimit {
                    return evs.to_vec();
                }
                let stop_work = evs.iter().rev().find_map(|ev| match ev {
                    solve::ProgressEvent::Incumbent { work_units, .. }
                    | solve::ProgressEvent::Bound { work_units, .. }
                    | solve::ProgressEvent::LevelFinished { work_units, .. } => Some(*work_units),
                    solve::ProgressEvent::LevelStarted { .. } => None,
                    _ => None,
                });
                let mut prefix = evs.to_vec();
                while let Some(last) = prefix.last() {
                    let drop_last = match last {
                        solve::ProgressEvent::Incumbent { work_units, .. }
                        | solve::ProgressEvent::Bound { work_units, .. }
                        | solve::ProgressEvent::LevelFinished { work_units, .. } => {
                            Some(*work_units) == stop_work
                        }
                        solve::ProgressEvent::LevelStarted { .. } => false,
                        _ => false,
                    };
                    if drop_last {
                        prefix.pop();
                    } else {
                        break;
                    }
                }
                prefix
            };

        let mut prev_prefix: Vec<solve::ProgressEvent> = Vec::new();
        let mut prev_nodes = 0_u64;
        let mut prev_work = 0_u64;
        let mut saw_work_limit = false;
        let mut saw_optimal = false;
        let mut saw_non_trivial_prefix = false;
        for &lim in limits {
            let (out, events) = run_with(options::Budget::Ticks(lim));
            let (again_out, again_events) = run_with(options::Budget::Ticks(lim));
            assert_eq!(out.status(), again_out.status(), "{label} limit {lim}");
            assert_eq!(
                out.stop_reason(),
                again_out.stop_reason(),
                "{label} limit {lim}"
            );
            assert_eq!(out.stats(), again_out.stats(), "{label} limit {lim}");
            assert_eq!(events, again_events, "{label} limit {lim}");

            if out.stop_reason() == solve::StopReason::WorkLimit {
                saw_work_limit = true;
            }
            if out.status() == solve::Status::Optimal {
                saw_optimal = true;
                assert_eq!(out.objective(), full_out.objective(), "{label} limit {lim}");
                assert_eq!(out.levels(), full_out.levels(), "{label} limit {lim}");
                assert_eq!(out.stats(), full_out.stats(), "{label} limit {lim}");
            }

            let cur_prefix = complete_slice_prefix(&out, &events);
            if out.stop_reason() == solve::StopReason::WorkLimit && cur_prefix.len() >= 2 {
                saw_non_trivial_prefix = true;
            }
            assert!(cur_prefix.len() >= prev_prefix.len(), "{label} limit {lim}");
            assert_eq!(
                cur_prefix.get(..prev_prefix.len()),
                Some(prev_prefix.as_slice()),
                "{label} limit {lim}"
            );
            assert!(out.stats().tree.nodes >= prev_nodes, "{label} limit {lim}");
            assert!(
                out.stats().work.work_units >= prev_work,
                "{label} limit {lim}"
            );

            prev_prefix = cur_prefix;
            prev_nodes = out.stats().tree.nodes;
            prev_work = out.stats().work.work_units;
        }

        assert!(saw_work_limit, "{label}");
        assert!(saw_non_trivial_prefix, "{label}");
        assert!(saw_optimal, "{label}");
        assert_eq!(full_events.as_slice(), prev_prefix.as_slice(), "{label}");
    };

    let limits = [
        options::work_ticks!(1_024),
        options::work_ticks!(2_048),
        options::work_ticks!(4_096),
        options::work_ticks!(8_192),
        options::work_ticks!(16_384),
        options::work_ticks!(32_768),
        options::work_ticks!(65_536),
        options::work_ticks!(131_072),
        options::work_ticks!(262_144),
        options::work_ticks!(524_288),
        options::work_ticks!(1_048_576),
    ];

    assert_prefix("search_only", options::Options::search_only(), &limits);
    assert_prefix("default", options::Options::default(), &limits);
}

#[test]
fn cancel_token_halts_milp_and_lp_promptly() {
    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    b.add_ge([(x, 1), (y, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 2), (y, 3)])
        .unwrap();
    let mdl = b.build().unwrap();

    let cancel = exec::CancelToken::new();
    assert!(!cancel.is_cancelled());
    cancel.cancel();
    assert!(cancel.is_cancelled());

    let out = mdl
        .solve_with_cancel(&options::Options::default(), &cancel)
        .unwrap();
    assert_eq!(out.stop_reason(), solve::StopReason::Cancelled);
    assert_eq!(out.status(), solve::Status::Unknown);

    let mut opt_cancel = options::Options::default();
    opt_cancel.runtime.cancel = Some(cancel.clone());
    let out2 = mdl.solve(&opt_cancel).unwrap();
    assert_eq!(out2.stop_reason(), solve::StopReason::Cancelled);

    let mut lb = lp::Builder::new();
    let v = lb.add_bounded(0, 10).unwrap();
    lb.set_objective(model::Sense::Minimize, [(v, 1)]).unwrap();
    let mut lp_solver = lb.build().unwrap();
    let lp_out = lp_solver.solve_with_cancel(100, &cancel).unwrap();
    assert_eq!(lp_out.status(), lp::Status::Cancelled);
}

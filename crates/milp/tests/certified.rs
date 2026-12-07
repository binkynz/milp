#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::str::FromStr as _;

use milp::{certificate, exact, exec, lazy, model, options, solve};

#[test]
fn certified_maximize_named_vars_and_vipr_check() {
    let mut b = model::Builder::new();
    let x = b
        .add_named_var("alpha", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let y = b
        .add_named_var("beta", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    b.add_le([(x, 2), (y, 3)], 4).unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 5), (y, 7)])
        .unwrap();

    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));
    let out = b.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(7)));

    let cert = out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert.is_certified());

    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        assert_eq!(
            cert.level_status(out.levels().first().unwrap().level),
            certificate::LevelCertification::Certified
        );
        assert_eq!(cert.uncertified_reason(), None);
        assert_eq!(format!("{cert:?}"), "Certificate { certified: true }");

        let path = std::env::temp_dir().join("milp-test-certified-max.vipr");
        cert.write_vipr(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(text.contains("VER 1.0"));
        assert!(text.contains("OBJ min"));
        assert!(text.contains("RTP "));
        certificate::verify_vipr(&text).unwrap();

        // Tampering with the RTP claim must be rejected by the independent verifier.
        let tampered: String = text
            .lines()
            .map(|line| {
                if line.starts_with("RTP ") {
                    "RTP range 6 6"
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_ne!(tampered, text);
        assert!(matches!(
            certificate::verify_vipr(&tampered),
            Err(certificate::CertificateError::VerificationFailed { .. })
        ));
    }
}

#[test]
fn certified_offset_not_divisible_by_term_gcd() {
    let mut b = model::Builder::new();
    let x = b
        .add_named_var("x", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    b.set_objective_with_offset(model::Sense::Minimize, [(x, 2)], 1)
        .unwrap();

    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));
    let out = b.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(1)));
    let cert = out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert.is_certified());

    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        let path = std::env::temp_dir().join("milp-test-certified-offset-grid.vipr");
        cert.write_vipr(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        certificate::verify_vipr(&text).unwrap();
    }
}

#[test]
fn certified_mixed_continuous_fractional_optimum() {
    let mut b = model::Builder::new();
    let x = b
        .add_named_var("x", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let y = b
        .add_named_var(
            "y",
            model::Bounds::between(0, 5).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b.add_ge([(y, 2), (x, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(y, 3), (x, 4)])
        .unwrap();

    let cert_opts = options::Options::certified(options::memory_limit!(64 MiB));
    let out = b.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), exact::Rational::new(3, 2).as_ref().ok());

    let cert = out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert.is_certified());

    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        let path = std::env::temp_dir().join("milp-test-certified-mixed.vipr");
        cert.write_vipr(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        certificate::verify_vipr(&text).unwrap();
    }
}

#[test]
fn certified_multi_level_write_dir_styled_maximize_and_disambiguated_names() {
    let mut b = model::Builder::new();
    let u = b.add_binary().unwrap();
    let v = b
        .add_named_var("x0", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    b.add_le([(u, 1), (v, 1)], 1).unwrap();
    let l0 = b
        .add_level(
            model::Sense::Maximize,
            [(u, 5), (v, 4)],
            10,
            model::HoldRule::absolute(1).unwrap(),
        )
        .unwrap();
    let l1 = b
        .add_level(
            model::Sense::Minimize,
            [(u, 3), (v, 1)],
            0,
            model::HoldRule::Exact,
        )
        .unwrap();

    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));
    let out = b.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(
        out.levels().first().unwrap().objective,
        Some(exact::Rational::from(14))
    );
    assert_eq!(
        out.levels().get(1).unwrap().objective,
        Some(exact::Rational::from(1))
    );

    let cert = out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    {
        let _ = (l0, l1);
        assert!(!cert.is_certified());
    }

    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        assert_eq!(
            cert.level_status(l0),
            certificate::LevelCertification::Certified
        );
        assert_eq!(
            cert.level_status(l1),
            certificate::LevelCertification::Certified
        );
        let single_path = std::env::temp_dir().join("milp-test-multi-should-fail.vipr");
        assert!(matches!(
            cert.write_vipr(&single_path),
            Err(certificate::CertificateError::MultiLevelRequiresDirectory)
        ));

        let dir = std::env::temp_dir().join("milp-test-certified-multi-dir");
        let _ = std::fs::remove_dir_all(&dir);
        cert.write_dir(&dir).unwrap();
        let problem_txt = std::fs::read_to_string(dir.join("problem.txt")).unwrap();
        let lvl0_text = std::fs::read_to_string(dir.join("level-0.vipr")).unwrap();
        let lvl1_text = std::fs::read_to_string(dir.join("level-1.vipr")).unwrap();
        let manifest = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert!(problem_txt.contains("OBJ max"));
        assert!(problem_txt.contains("OBJ min"));
        assert!(problem_txt.contains("\n_x0\n"));
        assert!(problem_txt.contains("\nx0\n"));

        assert!(manifest.contains("VIPR-MANIFEST 1"));
        assert!(manifest.contains("LEVELS 2 COMPONENTS 1"));
        assert!(manifest.contains("LEVEL 0 CONSTANT 10 VALUE 15 COMBINE sum"));
        assert!(manifest.contains(" RTP "));
        assert!(manifest.contains("PROVES 0 COMPONENT 0 LINE "));
        assert!(manifest.contains("PROVES 1 COMPONENT 0 LINE "));
        assert!(manifest.contains("HOLD 0 COMPONENT 0 VALUE 15 TOLERANCE 1 LIMIT 14 SIDE "));
        assert!(manifest.contains(" RULE absolute 1"));

        certificate::verify_vipr(&lvl0_text).unwrap();
        certificate::verify_vipr(&lvl1_text).unwrap();
    }
}

#[test]
fn certified_rejects_lazy_families_fail_fast() {
    struct TrivialLazy(model::Var);
    impl lazy::LazyFamily for TrivialLazy {
        fn support(&self) -> &[model::Var] {
            std::slice::from_ref(&self.0)
        }
        fn check(&self, _point: &lazy::Point) -> lazy::LazyVerdict {
            lazy::LazyVerdict::Accept
        }
    }

    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
    b.add_lazy_family(TrivialLazy(x)).unwrap();
    let mdl = b.build().unwrap();
    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(16 MiB));
    assert!(matches!(
        mdl.solve_certified(&cert_opts),
        Err(solve::SolveError::LazyUnsupportedInCertified)
    ));
}

#[test]
fn unclassed_branching_mip_solves_and_certifies_cleanly() {
    let weights_a: [i64; 10] = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41];
    let weights_b: [i64; 10] = [19, 13, 29, 7, 37, 11, 41, 17, 23, 31];
    let values: [i64; 10] = [15, 22, 27, 34, 39, 46, 59, 62, 75, 83];
    let cap_a: i64 = 90;
    let cap_b: i64 = 95;

    let mut b = model::Builder::new();
    let mut vars = Vec::with_capacity(10);
    for i in 0..10 {
        vars.push(
            b.add_named_var(
                format!("x{i}"),
                model::Bounds::binary(),
                model::VarKind::Integer,
            )
            .unwrap(),
        );
    }
    let slack = b
        .add_named_var(
            "s",
            model::Bounds::between(0, 2).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let mut row_a: Vec<(model::Var, i64)> = vars.iter().copied().zip(weights_a).collect();
    row_a.push((slack, -1));
    b.add_le(row_a, cap_a).unwrap();
    b.add_le(vars.iter().copied().zip(weights_b), cap_b)
        .unwrap();
    for i in 0..5 {
        b.add_le(
            [
                (*vars.get(2 * i).unwrap(), 2),
                (*vars.get(2 * i + 1).unwrap(), 2),
                (*vars.get((2 * i + 2) % 10).unwrap(), 2),
            ],
            3,
        )
        .unwrap();
    }
    let mut obj_terms: Vec<(model::Var, i64)> = vars.iter().copied().zip(values).collect();
    obj_terms.push((slack, -10));
    b.set_objective(model::Sense::Maximize, obj_terms).unwrap();

    let mut expected: i64 = 0;
    for mask in 0_u32..(1_u32 << 10) {
        let bit = |idx: usize| i64::from((mask >> idx) & 1);
        let sa: i64 = weights_a.iter().enumerate().map(|(i, &w)| bit(i) * w).sum();
        let sb: i64 = weights_b.iter().enumerate().map(|(i, &w)| bit(i) * w).sum();
        let pairs_ok =
            (0..5).all(|i| 2 * (bit(2 * i) + bit(2 * i + 1) + bit((2 * i + 2) % 10)) <= 3);
        let need_slack = (sa - cap_a).max(0);
        if need_slack <= 2 && sb <= cap_b && pairs_ok {
            let sv: i64 = values
                .iter()
                .enumerate()
                .map(|(i, &v)| bit(i) * v)
                .sum::<i64>()
                - 10 * need_slack;
            if sv > expected {
                expected = sv;
            }
        }
    }

    let mdl = b.build().unwrap();
    let search_only = options::Options::default()
        .with_cuts(options::Cuts::Off)
        .with_heuristics(options::Heuristics::Off);
    let branched = mdl.solve(&search_only).unwrap();
    assert_eq!(branched.status(), solve::Status::Optimal);
    assert_eq!(
        branched.objective(),
        Some(&exact::Rational::from(i128::from(expected)))
    );
    assert!(branched.stats().tree.nodes > 1);

    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(
        out.objective(),
        Some(&exact::Rational::from(i128::from(expected)))
    );
    assert_eq!(
        out.bound(),
        Some(&exact::Rational::from(i128::from(expected)))
    );

    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));
    let cert_out = mdl.solve_certified(&cert_opts).unwrap();
    assert_eq!(cert_out.status(), solve::Status::Optimal);
    assert_eq!(
        cert_out.objective(),
        Some(&exact::Rational::from(i128::from(expected)))
    );
    assert!(cert_out.stats().tree.nodes > 1);
    let cert = cert_out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert.is_certified());

    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        let path = std::env::temp_dir().join("milp-test-certified-unclassed-branching.vipr");
        cert.write_vipr(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        certificate::verify_vipr(&text).unwrap();
    }
}

#[test]
fn certified_parallel_and_dominated_columns_bypass_column_stage() {
    let mut b = model::Builder::new();
    let x0 = b
        .add_named_var("x0", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x1 = b
        .add_named_var("x1", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x2 = b
        .add_named_var("x2", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    b.add_ge([(x0, 1), (x1, 1)], 1).unwrap();
    b.add_le([(x0, 1), (x1, 1), (x2, 1)], 2).unwrap();
    b.set_objective(model::Sense::Minimize, [(x0, 3), (x1, 3), (x2, 5)])
        .unwrap();

    let mdl = b.build().unwrap();
    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));
    let out = mdl.solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(3)));

    let cert = out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert.is_certified());

    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        assert_eq!(cert.uncertified_reason(), None);
        let path = std::env::temp_dir().join("milp-test-certified-parallel-stage-bypass.vipr");
        cert.write_vipr(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        certificate::verify_vipr(&text).unwrap();
    }
}

#[test]
fn certified_parallel_thread_pool_executes_and_verifies_vipr() {
    let mut b = model::Builder::new();
    let x0 = b
        .add_named_var("x0", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x1 = b
        .add_named_var("x1", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x2 = b
        .add_named_var("x2", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x3 = b
        .add_named_var("x3", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x4 = b
        .add_named_var("x4", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    b.add_le([(x0, 2), (x1, 3), (x2, 4), (x3, 5), (x4, 6)], 9)
        .unwrap();
    b.set_objective(
        model::Sense::Maximize,
        [(x0, 5), (x1, 8), (x2, 11), (x3, 13), (x4, 15)],
    )
    .unwrap();
    let mdl = b.build().unwrap();

    let workers = exec::WorkerCount::new(2).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).unwrap();
    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB))
        .with_execution(exec::Execution::pool(&pool, workers))
        .with_seed(17);

    let out = mdl.solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(24)));

    let cert = out.certificate().unwrap();
    #[cfg(not(feature = "vipr"))]
    assert!(!cert.is_certified());

    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        let path = std::env::temp_dir().join("milp-test-certified-thread-pool.vipr");
        cert.write_vipr(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        certificate::verify_vipr(&text).unwrap();
    }
}

#[test]
fn certified_relative_tolerance_uses_exact_rational_slack_and_unproven_stays_uncertified() {
    // L0 maximizes 10*x + c <= 15 (x in {0, 1}, c in [0, 5] continuous), opt = 15.
    // RelativeTolerance(1/10) has exact slack 15 * 1 / 10 = 3/2 -> L1 holds 10*x + c >= 27/2.
    // L1 minimizes 10*x + c -> exact optimum 27/2.
    let mut b = model::Builder::new();
    let x = b
        .add_named_var("x", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let c = b
        .add_named_var(
            "c",
            model::Bounds::between(0, 5).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let l0 = b
        .add_level(
            model::Sense::Maximize,
            [(x, 10), (c, 1)],
            0,
            model::HoldRule::RelativeTolerance(options::tolerance_ratio!(1 / 10)),
        )
        .unwrap();
    let l1 = b
        .add_level(
            model::Sense::Minimize,
            [(x, 10), (c, 1)],
            0,
            model::HoldRule::Exact,
        )
        .unwrap();
    let mdl = b.build().unwrap();

    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));
    let out = mdl.solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(
        out.levels().first().unwrap().bound,
        Some(exact::Rational::from(15))
    );
    let expected_hold = exact::Rational::new(27, 2).unwrap();
    assert_eq!(
        out.levels().first().unwrap().objective,
        Some(expected_hold.clone())
    );
    assert_eq!(out.levels().get(1).unwrap().objective, Some(expected_hold));

    let cert = out.certificate().unwrap();
    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        let dir = std::env::temp_dir().join("milp-test-rel-tol-exact");
        let _ = std::fs::remove_dir_all(&dir);
        cert.write_dir(&dir).unwrap();
        let manifest = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let lvl0_text = std::fs::read_to_string(dir.join("level-0.vipr")).unwrap();
        let lvl1_text = std::fs::read_to_string(dir.join("level-1.vipr")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(manifest.contains("HOLD 0 COMPONENT 0 VALUE 15 TOLERANCE 3/2 LIMIT 27/2 SIDE "));
        certificate::verify_vipr(&lvl0_text).unwrap();
        certificate::verify_vipr(&lvl1_text).unwrap();
    }
    #[cfg(not(feature = "vipr"))]
    let _ = cert;

    // Early budget stop on a nontrivial knapsack must never mark unproven levels as Certified.
    let mut kb = model::Builder::new();
    let mut kvars = Vec::new();
    for i in 0..8 {
        kvars.push(
            kb.add_named_var(
                format!("k{i}"),
                model::Bounds::binary(),
                model::VarKind::Integer,
            )
            .unwrap(),
        );
    }
    kb.add_le(
        kvars
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i64::try_from(i + 2).unwrap())),
        15,
    )
    .unwrap();
    kb.set_objective(
        model::Sense::Maximize,
        kvars
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i64::try_from(2 * i + 3).unwrap())),
    )
    .unwrap();
    let kmdl = kb.build().unwrap();
    let tight_budget = options::CertifiedOptions::new(options::memory_limit!(64 MiB))
        .with_budget(options::Budget::Units(options::work_units!(1)));
    let early_out = kmdl.solve_certified(&tight_budget).unwrap();
    assert_ne!(early_out.status(), solve::Status::Optimal);
    let early_cert = early_out.certificate().unwrap();
    assert!(!early_cert.is_certified());
    #[cfg(feature = "vipr")]
    assert_eq!(
        early_cert.uncertified_reason(),
        Some(certificate::UncertifiedReason::NotProven)
    );
    #[cfg(not(feature = "vipr"))]
    assert_eq!(
        early_cert.uncertified_reason(),
        Some(certificate::UncertifiedReason::NotRequested)
    );
    let _ = (l0, l1);
}

#[test]
fn certified_fractional_absolute_tolerance_verifies_vipr_and_manifest() {
    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB));

    // Maximize with Decimal("0.25") tolerance:
    // L0: max 10*x + c (x binary, c in [0, 5] continuous), opt = 15, hold 1/4 => >= 59/4.
    // L1: min 10*x + c => exact optimum 59/4.
    let mut b_max = model::Builder::new();
    let x = b_max
        .add_named_var("x", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let c = b_max
        .add_named_var(
            "c",
            model::Bounds::between(0, 5).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b_max
        .add_level(
            model::Sense::Maximize,
            [(x, 10), (c, 1)],
            0,
            model::HoldRule::absolute("0.25".parse::<exact::Decimal>().unwrap()).unwrap(),
        )
        .unwrap();
    b_max
        .add_level(
            model::Sense::Minimize,
            [(x, 10), (c, 1)],
            0,
            model::HoldRule::exact(),
        )
        .unwrap();
    let out_max = b_max.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out_max.status(), solve::Status::Optimal);
    assert_eq!(
        out_max.levels().first().unwrap().bound,
        Some(exact::Rational::from(15))
    );
    let expected_max = exact::Rational::new(59, 4).unwrap();
    assert_eq!(
        out_max.levels().first().unwrap().objective,
        Some(expected_max.clone())
    );
    assert_eq!(
        out_max.levels().get(1).unwrap().objective,
        Some(expected_max)
    );

    let cert_max = out_max.certificate().unwrap();
    #[cfg(feature = "vipr")]
    {
        assert!(cert_max.is_certified());
        let dir = std::env::temp_dir().join("milp-test-frac-abs-tol-max");
        let _ = std::fs::remove_dir_all(&dir);
        cert_max.write_dir(&dir).unwrap();
        let manifest = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let lvl0_text = std::fs::read_to_string(dir.join("level-0.vipr")).unwrap();
        let lvl1_text = std::fs::read_to_string(dir.join("level-1.vipr")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(manifest.contains(
            "HOLD 0 COMPONENT 0 VALUE 15 TOLERANCE 1/4 LIMIT 59/4 SIDE lower RULE absolute 1/4"
        ));
        certificate::verify_vipr(&lvl0_text).unwrap();
        certificate::verify_vipr(&lvl1_text).unwrap();
    }
    #[cfg(not(feature = "vipr"))]
    let _ = cert_max;

    // Minimize with Rational(1, 4) tolerance:
    // L0: min x + y s.t. x + y >= 2 (x binary, y in [0, 5] continuous), opt = 2, hold 1/4 => <= 9/4.
    // L1: max x + y => exact optimum 9/4.
    let mut b_min = model::Builder::new();
    let xm = b_min
        .add_named_var("xm", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let ym = b_min
        .add_named_var(
            "ym",
            model::Bounds::between(0, 5).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b_min.add_ge([(xm, 1), (ym, 1)], 2).unwrap();
    b_min
        .add_level(
            model::Sense::Minimize,
            [(xm, 1), (ym, 1)],
            0,
            model::HoldRule::absolute(exact::Rational::new(1, 4).unwrap()).unwrap(),
        )
        .unwrap();
    b_min
        .add_level(
            model::Sense::Maximize,
            [(xm, 1), (ym, 1)],
            0,
            model::HoldRule::exact(),
        )
        .unwrap();
    let out_min = b_min.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out_min.status(), solve::Status::Optimal);
    assert_eq!(
        out_min.levels().first().unwrap().bound,
        Some(exact::Rational::from(2))
    );
    let expected_min = exact::Rational::new(9, 4).unwrap();
    assert_eq!(
        out_min.levels().first().unwrap().objective,
        Some(expected_min.clone())
    );
    assert_eq!(
        out_min.levels().get(1).unwrap().objective,
        Some(expected_min)
    );

    let cert_min = out_min.certificate().unwrap();
    #[cfg(feature = "vipr")]
    {
        assert!(cert_min.is_certified());
        let dir = std::env::temp_dir().join("milp-test-frac-abs-tol-min");
        let _ = std::fs::remove_dir_all(&dir);
        cert_min.write_dir(&dir).unwrap();
        let manifest = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let lvl0_text = std::fs::read_to_string(dir.join("level-0.vipr")).unwrap();
        let lvl1_text = std::fs::read_to_string(dir.join("level-1.vipr")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(manifest.contains(
            "HOLD 0 COMPONENT 0 VALUE 2 TOLERANCE 1/4 LIMIT 9/4 SIDE upper RULE absolute 1/4"
        ));
        certificate::verify_vipr(&lvl0_text).unwrap();
        certificate::verify_vipr(&lvl1_text).unwrap();
    }
    #[cfg(not(feature = "vipr"))]
    let _ = cert_min;
}

#[test]
fn certified_rejects_column_scaled_continuous_model_and_accepts_tightened_integer() {
    let mut b_scaled = model::Builder::new();
    let x = b_scaled
        .add_named_var(
            "x",
            model::Bounds::between(
                exact::Rational::new(1, 2).unwrap(),
                exact::Rational::new(3, 2).unwrap(),
            )
            .unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b_scaled
        .set_objective(model::Sense::Minimize, [(x, 1)])
        .unwrap();
    let mdl_scaled = b_scaled.build().unwrap();
    let cert_opts = options::CertifiedOptions::default();
    assert!(matches!(
        mdl_scaled.solve_certified(&cert_opts),
        Err(solve::SolveError::IncompatibleOptions { .. })
    ));

    // Fractional bounds on Integer variable tighten cleanly with s_j = 1, so certified works.
    let mut b_int = model::Builder::new();
    let k = b_int
        .add_named_var(
            "k",
            model::Bounds::between(
                exact::Rational::new(1, 2).unwrap(),
                exact::Rational::new(7, 2).unwrap(),
            )
            .unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    b_int
        .set_objective(model::Sense::Minimize, [(k, 2)])
        .unwrap();
    let out = b_int.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(2)));
}

#[test]
fn certified_rejects_decimal_and_half_bounded_continuous_and_verifies_decimal_integer_bounds() {
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();
    let cert_opts = options::CertifiedOptions::default();

    for bounds in [
        model::Bounds::between(dec("0.5"), dec("2.5")).unwrap(),
        model::Bounds::at_least(dec("0.25")).unwrap(),
        model::Bounds::at_most(dec("1.75")).unwrap(),
        model::Bounds::fixed(dec("1.25")).unwrap(),
    ] {
        let mut b = model::Builder::new();
        let x = b.add_var(bounds, model::VarKind::Continuous).unwrap();
        b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
        let mdl = b.build().unwrap();
        assert!(matches!(
            mdl.solve_certified(&cert_opts),
            Err(solve::SolveError::IncompatibleOptions { .. })
        ));
    }

    for bounds in [
        model::Bounds::at_least(rat(1, 3)).unwrap(),
        model::Bounds::at_most(rat(5, 3)).unwrap(),
        model::Bounds::fixed(rat(2, 3)).unwrap(),
    ] {
        let mut b = model::Builder::new();
        let x = b.add_var(bounds, model::VarKind::Continuous).unwrap();
        b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
        let mdl = b.build().unwrap();
        assert!(matches!(
            mdl.solve_certified(&cert_opts),
            Err(solve::SolveError::IncompatibleOptions { .. })
        ));
    }

    // Decimal fractional bounds on Integer variable ([0.5, 2.75] -> [1, 2]) stay unscaled and certify.
    let mut b_int = model::Builder::new();
    let k = b_int
        .add_named_var(
            "k_int",
            model::Bounds::between(dec("0.5"), dec("2.75")).unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    b_int
        .set_objective(model::Sense::Maximize, [(k, 3)])
        .unwrap();
    let out = b_int.build().unwrap().solve_certified(&cert_opts).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(6)));
    let cert = out.certificate().unwrap();
    #[cfg(feature = "vipr")]
    {
        assert!(cert.is_certified());
        let dir = std::env::temp_dir().join("milp-test-decimal-int-bounds");
        let _ = std::fs::remove_dir_all(&dir);
        cert.write_dir(&dir).unwrap();
        let lvl0 = std::fs::read_to_string(dir.join("level-0.vipr")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        certificate::verify_vipr(&lvl0).unwrap();
    }
    #[cfg(not(feature = "vipr"))]
    let _ = cert;
}

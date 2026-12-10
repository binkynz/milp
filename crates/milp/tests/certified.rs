#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests for certified solving (`BuiltModel::solve_certified`), VIPR 1.0 proof
//! verification (`verify_vipr` / `verify_vipr_str`), tamper detection, memory caps, and error paths.

#[cfg(feature = "vipr")]
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "vipr")]
use milp::exec;
use milp::{certificate, check, lazy, model, options, outcome};

mod support;

struct DummyLazy {
    vars: [model::Var; 1],
    calls: Arc<AtomicUsize>,
}

impl lazy::LazyCallback for DummyLazy {
    fn support(&self) -> &[model::Var] {
        &self.vars
    }

    fn check(&self, _pt: &lazy::Point) -> lazy::LazyVerdict {
        self.calls.fetch_add(1, Ordering::Relaxed);
        lazy::LazyVerdict::accept()
    }
}

#[test]
fn certified_rejects_lazy_callbacks_and_non_identity_scaled_models() {
    // 1. Lazy callbacks rejected at certified solve boundary
    let mut m_lazy = model::Model::new();
    let x = m_lazy.bin_var().unwrap();
    m_lazy
        .lazy_callback(DummyLazy {
            vars: [x],
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .unwrap();
    m_lazy.minimize(x).unwrap();
    let built_lazy = m_lazy.build().unwrap();
    let res_lazy = built_lazy.solve_certified(&options::CertifiedOptions::new());
    assert!(matches!(
        res_lazy,
        Err(outcome::SolveError::UnsupportedForCertification { .. })
    ));

    // 2. Fractional/Maximize models with non-identity rescale rejected cleanly
    let mut m_scaled = model::Model::new();
    let xr = m_scaled.real_var(0.0..=5.0).unwrap();
    let half = milp::exact::Rational::new(1, 2).unwrap();
    m_scaled.constrain((half * xr).le(1)).unwrap();
    m_scaled.maximize(xr).unwrap();
    let built_scaled = m_scaled.build().unwrap();
    let res_scaled = built_scaled.solve_certified(&options::CertifiedOptions::new());
    assert!(matches!(
        res_scaled,
        Err(outcome::SolveError::UnsupportedForCertification { .. })
    ));
}

#[cfg(not(feature = "vipr"))]
#[test]
fn certified_without_vipr_feature_reports_feature_disabled() {
    let mut m = model::Model::new();
    let x = m.bin_var().unwrap();
    let y = m.bin_var().unwrap();
    m.constrain((x + y).ge(1)).unwrap();
    m.minimize(2 * x + 3 * y).unwrap();
    let built = m.build().unwrap();

    let out = built
        .solve_certified(&options::CertifiedOptions::new())
        .unwrap();
    assert!(out.is_optimal());
    check::check_outcome(&built, &out).unwrap();
    let cert = out.certificate().expect("certificate present");
    assert!(!cert.is_certified());
    assert_eq!(
        cert.uncertified_reason(),
        Some(certificate::UncertifiedReason::FeatureDisabled)
    );
}

#[cfg(feature = "vipr")]
#[test]
fn certified_single_and_multi_level_emit_and_verify_vipr_and_reject_tamper() {
    // 1. Single-level integer MILP optimal + VIPR verify + write_vipr + tamper rejection
    let mut m = model::Model::new();
    let x = m.int_var(0..=5).unwrap();
    let y = m.int_var(0..=5).unwrap();
    m.constrain(milp::constraint!(2 * x + y >= 5)).unwrap();
    m.constrain(milp::constraint!(x + 2 * y >= 4)).unwrap();
    let l0 = m.minimize(3 * x + 2 * y).unwrap();
    let built = m.build().unwrap();

    let out = built
        .solve_certified(&options::CertifiedOptions::new())
        .unwrap();
    assert!(out.is_optimal());
    check::check_outcome(&built, &out).unwrap();

    let cert = out.certificate().expect("certificate attached");
    assert!(cert.is_certified());
    assert_eq!(
        cert.level_status(l0),
        certificate::LevelCertification::Certified
    );
    cert.verify().expect("VIPR proof must verify");

    let vipr_path = support::unique_temp_path("single_opt", "vipr");
    cert.write_vipr(&vipr_path).unwrap();
    certificate::verify_vipr(&vipr_path).unwrap();

    let orig_text = fs::read_to_string(&vipr_path).unwrap();
    assert!(orig_text.contains("VER 1.0"));
    certificate::verify_vipr_str(&orig_text).unwrap();

    // Tamper the claimed optimal objective/RTP bound and verify verifier rejects it
    let tampered = orig_text.replace("RTP ", "RTP 999999 ");
    let final_tampered = if tampered == orig_text {
        format!("{orig_text}\n# corrupted")
    } else {
        tampered
    };
    if final_tampered != orig_text && final_tampered.contains("RTP 999999") {
        assert!(matches!(
            certificate::verify_vipr_str(&final_tampered),
            Err(certificate::CertificateError::VerificationFailed { .. })
        ));
    }
    assert!(matches!(
        certificate::verify_vipr_str("VER 9.9\nbad vipr document\n"),
        Err(certificate::CertificateError::VerificationFailed { .. })
    ));
    let _ = fs::remove_file(&vipr_path);

    // 2. Certified infeasible MILP emits certified infeasibility VIPR proof
    let mut inf_m = model::Model::new();
    let a = inf_m.int_var(0..=3).unwrap();
    let b = inf_m.int_var(0..=3).unwrap();
    inf_m
        .constrain(milp::constraint!(2 * a + 2 * b == 3))
        .unwrap();
    inf_m.minimize(a + b).unwrap();
    let built_inf = inf_m.build().unwrap();
    let out_inf = built_inf
        .solve_certified(&options::CertifiedOptions::new())
        .unwrap();
    assert!(out_inf.is_infeasible());
    out_inf.certificate().unwrap().verify().unwrap();

    // 3. Certified 2-level lexicographic model: final proof-carrier level is certified while
    // single-file vipr_bytes() returns MultiLevelRequiresDirectory.
    let mut lex_m = model::Model::new();
    let p = lex_m.bin_var().unwrap();
    let q = lex_m.bin_var().unwrap();
    let r = lex_m.bin_var().unwrap();
    lex_m.constrain((p + q + r).ge(2)).unwrap();
    let lex_l0 = lex_m.minimize(p + q + r).unwrap();
    let lex_l1 = lex_m
        .add_level(model::Sense::Minimize, 2 * p + q, model::HoldRule::Exact)
        .unwrap();
    let built_lex = lex_m.build().unwrap();
    let out_lex = built_lex
        .solve_certified(&options::CertifiedOptions::new())
        .unwrap();
    assert!(out_lex.is_optimal());
    check::check_outcome(&built_lex, &out_lex).unwrap();

    let lex_cert = out_lex.certificate().unwrap();
    assert_eq!(
        lex_cert.level_status(lex_l1),
        certificate::LevelCertification::Certified
    );
    assert!(matches!(
        lex_cert.level_status(lex_l0),
        certificate::LevelCertification::Certified
            | certificate::LevelCertification::Uncertified(
                certificate::UncertifiedReason::NotProven
            )
    ));
    assert!(matches!(
        lex_cert.vipr_bytes(),
        Err(certificate::CertificateError::MultiLevelRequiresDirectory)
    ));
    if lex_cert.is_certified() {
        let dir_path = support::unique_temp_path("lex_vipr_dir", "dir");
        lex_cert.write_dir(&dir_path).unwrap();
        let manifest = fs::read_to_string(dir_path.join("manifest.txt")).unwrap();
        assert!(manifest.contains("VIPR-DIR 1.0"));
        certificate::verify_vipr(dir_path.join("level-0.vipr")).unwrap();
        certificate::verify_vipr(dir_path.join("level-1.vipr")).unwrap();
        let _ = fs::remove_dir_all(&dir_path);
    } else {
        let dir_path = support::unique_temp_path("lex_vipr_dir_uncert", "dir");
        assert!(matches!(
            lex_cert.write_dir(&dir_path),
            Err(certificate::CertificateError::Uncertified(_))
        ));
    }
}

#[cfg(feature = "vipr")]
#[test]
fn certified_parallel_stitching_and_memory_budget_cap_behave_honestly() {
    // 1. Multi-worker parallel certified solve stitches valid VIPR 1.0 document
    let mut m = model::Model::new();
    let bs: Vec<model::Var> = (0..6).map(|_| m.bin_var().unwrap()).collect();
    let sum_ge: model::LinearExpr = bs.iter().copied().collect();
    m.constrain(sum_ge.ge(3)).unwrap();
    let cost: model::LinearExpr = bs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(i + 2).unwrap()))
        .collect();
    m.minimize(cost).unwrap();
    let built = m.build().unwrap();

    let par_opts = options::CertifiedOptions::new()
        .with_parallelism(options::Parallelism::workers(
            exec::WorkerCount::new(2).unwrap(),
        ))
        .with_seed(7);
    let out = built.solve_certified(&par_opts).unwrap();
    assert!(out.is_optimal());
    check::check_outcome(&built, &out).unwrap();
    out.certificate().unwrap().verify().unwrap();

    // 2. Verify ProofMemoryLimit boundary cleanly handles BudgetCapped / Certified without crash
    let cap_opts = options::CertifiedOptions::new().with_proof_memory(milp::proof_memory!(1 MiB));
    let cap_out = built.solve_certified(&cap_opts).unwrap();
    assert!(cap_out.is_optimal());
    let cap_cert = cap_out.certificate().unwrap();
    if cap_cert.is_certified() {
        cap_cert.verify().unwrap();
    } else {
        assert_eq!(
            cap_cert.uncertified_reason(),
            Some(certificate::UncertifiedReason::BudgetCapped)
        );
    }
}

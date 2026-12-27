//! Integration tests for exact `.mps` and `.mps.gz` parsing, scaling, indicators, pure-LP
//! dispatch, and unscaled verification through [`milp::mps`].

use std::fs;

use milp::{check, exact, model, mps, options, outcome};

use crate::support;

const SCALED_MAX_OFFSET_MPS: &str = "\
NAME          SCALEDMAX
OBJSENSE
 MAX
ROWS
 N  OBJ
 L  R1
COLUMNS
    X1        OBJ       2.5
    X1        R1        1.5
    INTORG    'MARKER'                 'INTORG'
    Y1        OBJ       4
    Y1        R1        2
    INTEND    'MARKER'                 'INTEND'
RHS
    RHS1      OBJ       -1.5
    RHS1      R1        5
BOUNDS
 UP BND       X1        4
 UP BND       Y1        3
ENDATA
";

const INDICATOR_MPS: &str = "\
NAME          INDMPS
ROWS
 N  OBJ
 G  R_IND
COLUMNS
    Z         'MARKER'                 'INTORG'
    Z         OBJ       10
    X         R_IND     1
    ZEND      'MARKER'                 'INTEND'
RHS
    RHS1      R_IND     4
BOUNDS
 BV BND       Z
 UP BND       X         6
INDICATORS
    IF R_IND  Z         1
ENDATA
";

#[test]
fn load_str_and_mps_gz_file_round_trip_unscale_objective_and_offset() {
    let loaded = mps::load_str(SCALED_MAX_OFFSET_MPS).unwrap();
    assert_eq!(loaded.name(), "SCALEDMAX");
    assert_eq!(loaded.sense(), model::Sense::Maximize);
    assert_eq!(loaded.num_vars(), 2);
    assert_eq!(loaded.num_rows(), 1);
    assert!(loaded.is_scaled());
    assert!(loaded.var("X1").is_some());
    assert!(loaded.var("Y1").is_some());
    assert_eq!(loaded.vars().count(), 2);

    let out = loaded.solve(&options::Options::default()).unwrap();
    check::check_mps(&loaded, &out).unwrap();
    let outcome::Outcome::Optimal(opt) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    // Maximize 2.5*X1 + 4*Y1 + (-(-1.5) or -1.5 offset depending on MPS RHS convention)
    // Verify via check_mps exact raw-model agreement AND test .mps + .mps.gz round-trip match.
    let mps_path = support::unique_temp_path("scaled_max", "mps");
    let gz_path = support::unique_temp_path("scaled_max", "mps.gz");
    fs::write(&mps_path, SCALED_MAX_OFFSET_MPS.as_bytes()).unwrap();
    support::write_gzip_stored(&gz_path, SCALED_MAX_OFFSET_MPS.as_bytes()).unwrap();

    let from_mps = mps::load_file(&mps_path).unwrap();
    let from_gz = mps::load_file(&gz_path).unwrap();
    let out_mps = from_mps.solve(&options::Options::default()).unwrap();
    let out_gz = from_gz.solve(&options::Options::default()).unwrap();

    assert_eq!(out_mps.objective(), Some(opt.objective()));
    assert_eq!(out_gz.objective(), Some(opt.objective()));
    check::check_mps(&from_mps, &out_mps).unwrap();
    check::check_mps(&from_gz, &out_gz).unwrap();

    let _ = fs::remove_file(&mps_path);
    let _ = fs::remove_file(&gz_path);
}

#[test]
fn pure_lp_mps_dispatches_without_branching_and_solves_indicators() {
    let lp_mps = "\
NAME          PURELP
OBJSENSE
 MIN
ROWS
 N  COST
 L  CAP
 G  REQ
COLUMNS
    A         COST      2
    A         CAP       2
    A         REQ       1
    B         COST      3
    B         CAP       1
    B         REQ       1
RHS
    R         CAP       4
    R         REQ       3
BOUNDS
 UP BND       A         10
 UP BND       B         10
ENDATA
";
    let loaded_lp = mps::load_str(lp_mps).unwrap();
    let built_lp = loaded_lp.model().expect("non-empty LP model");
    assert!(built_lp.is_pure_lp());

    let out_lp = loaded_lp.solve(&options::Options::default()).unwrap();
    check::check_mps(&loaded_lp, &out_lp).unwrap();
    assert!(out_lp.is_optimal());
    assert_eq!(out_lp.stats().nodes, 0);
    // min 2a + 3b s.t. 2a+b<=4, a+b>=3, 0<=a,b<=10 => intersection: a=1, b=2 => cost = 2+6 = 8.
    assert_eq!(out_lp.objective(), Some(&exact::Rational::from(8)));

    // Indicator MPS test
    let ind_loaded = mps::load_str(INDICATOR_MPS).unwrap();
    let z = ind_loaded.var("Z").unwrap();
    let x = ind_loaded.var("X").unwrap();
    let ind_out = ind_loaded.solve(&options::Options::default()).unwrap();
    check::check_mps(&ind_loaded, &ind_out).unwrap();
    let outcome::Outcome::Optimal(opt_ind) = ind_out else {
        panic!("expected Optimal indicator MPS outcome, got {ind_out:?}");
    };
    // Minimizing 10*Z with Z=1 => X>=4: optimal sets Z=0, X=0 => obj=0.
    assert_eq!(opt_ind.objective(), &exact::Rational::ZERO);
    assert_eq!(opt_ind.get(z).unwrap(), &exact::Rational::ZERO);
    let _ = x;
}

#[test]
fn mps_unbounded_infeasible_box_and_parse_errors() {
    // 1. Unbounded LP MPS with scaled cost returns Unbounded or InfeasibleOrUnbounded
    let unb_mps = "\
NAME          UNBMPS
OBJSENSE
 MAX
ROWS
 N  OBJ
COLUMNS
    U         OBJ       1.5
BOUNDS
 LO BND       U         2
ENDATA
";
    let unb_loaded = mps::load_str(unb_mps).unwrap();
    let unb_out = unb_loaded.solve(&options::Options::default()).unwrap();
    check::check_mps(&unb_loaded, &unb_out).unwrap();
    assert!(matches!(
        unb_out,
        outcome::Outcome::Unbounded(_) | outcome::Outcome::Unknown(_)
    ));
    if let Some(ray) = unb_out.ray() {
        let u = unb_loaded.var("U").unwrap();
        assert!(ray.step(u) > 0);
    }

    // 2. Trivially infeasible fractional integer box rounded empty at load time
    let empty_int_mps = "\
NAME          EMPTYINT
ROWS
 N  OBJ
COLUMNS
    INTORG    'MARKER'                 'INTORG'
    K         OBJ       1
    INTEND    'MARKER'                 'INTEND'
BOUNDS
 LO BND       K         1.25
 UP BND       K         1.75
ENDATA
";
    let inf_loaded = mps::load_str(empty_int_mps).unwrap();
    assert!(inf_loaded.model().is_none());
    let inf_out = inf_loaded.solve(&options::Options::default()).unwrap();
    assert!(inf_out.is_infeasible());

    // 3. Invalid MPS text returns MpsError::Parse
    assert!(matches!(
        mps::load_str("NOT A VALID MPS FILE"),
        Err(mps::MpsError::Parse { .. })
    ));
}

#[test]
fn mps_unbounded_lp_and_milp_carry_exact_rays() {
    // max 2x + 3y over 3x - 7y <= 5, x, y >= 0: continuous and integral, the improving ray is
    // (7, 3), which needs the row and x's stand-in to move together.
    for (label, marker) in [("lp", false), ("milp", true)] {
        let (open, close) = if marker {
            (
                "    INTORG    'MARKER'                 'INTORG'\n",
                "    INTEND    'MARKER'                 'INTEND'\n",
            )
        } else {
            ("", "")
        };
        let text = format!(
            "NAME          UNBSTAND\nOBJSENSE\n MAX\nROWS\n N  OBJ\n L  R\nCOLUMNS\n{open}    \
             X         OBJ       2              R         3\n    \
             Y         OBJ       3              R         -7\n{close}RHS\n    \
             RHS       R         5\nBOUNDS\n PL BND       X\n PL BND       Y\nENDATA\n"
        );
        let loaded = mps::load_str(&text).unwrap();
        let out = loaded.solve(&options::Options::default()).unwrap();
        check::check_mps(&loaded, &out).unwrap();
        assert!(out.is_unbounded(), "{label}: {out:?}");
        let ray = out.ray().unwrap();
        let (x, y) = (loaded.var("X").unwrap(), loaded.var("Y").unwrap());
        assert!(3 * ray.step(x) - 7 * ray.step(y) <= 0, "{label}: {ray:?}");
        assert!(2 * ray.step(x) + 3 * ray.step(y) > 0, "{label}: {ray:?}");
    }
}

#[test]
fn row_sides_past_the_bound_limit_solve_and_check_exactly() {
    // Cleared of its denominators, the side of LO is past the bound limit, so scaling appends
    // columns of its own. None of them may show in the result.
    let text = |sense: &str, bound: &str| {
        format!(
            "NAME          BIGSIDE\nOBJSENSE\n {sense}\nROWS\n N  OBJ\n G  LO\n L  HI\nCOLUMNS\n    \
             X         OBJ       1              LO        0.000000000003\n    \
             X         HI        1\n    \
             Y         OBJ       2              LO        1\n    \
             Y         HI        -0.7\nRHS\n    \
             RHS       LO        123456789      HI        3.1\nBOUNDS\n \
             LO BND       X         0.5\n{bound}ENDATA\n"
        )
    };

    // LO is tight at the least X, which is 0.5, or 1 when X is integral.
    for (bound, objective) in [
        ("", 246_913_578_499_999_999_997),
        (" LI BND       X         1\n", 246_913_578_999_999_999_994),
    ] {
        let loaded = mps::load_str(&text("MIN", bound)).unwrap();
        assert!(loaded.model().unwrap().num_vars() > 2);
        assert_eq!(loaded.num_vars(), 2);
        assert_eq!(loaded.vars().count(), 2);

        let out = loaded.solve(&options::Options::default()).unwrap();
        check::check_mps(&loaded, &out).unwrap();
        assert!(out.is_optimal(), "{out:?}");
        assert_eq!(
            out.objective(),
            Some(&exact::Rational::new(objective, 1_000_000_000_000).unwrap())
        );
        assert_eq!(out.solution().unwrap().values().len(), 2);
    }

    // Upwards the model is unbounded, along a ray that moves the surplus of LO.
    let loaded = mps::load_str(&text("MAX", "")).unwrap();
    let out = loaded.solve(&options::Options::default()).unwrap();
    assert!(out.is_unbounded(), "{out:?}");
    let ray = out.ray().unwrap();
    assert!(ray.entries().iter().all(|(var, _)| var.index() < 2));
    check::check_mps(&loaded, &out).unwrap();
}

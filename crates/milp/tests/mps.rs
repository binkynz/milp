#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg(feature = "mps")]

use milp::{check, exact, model, mps, options, solve};

#[test]
fn mps_loads_scales_solves_and_rescales_mixed_maximize_with_offset() {
    // Maximize 2.5*x + 4*y + 10 (RHS on OBJ row = -10 => constant +10)
    // s.t. 0.5*x + 1.0*y <= 3.5, 1.0*x + 0.5*y <= 3.0, 0 <= x <= 2.5 (cont), y in {0..=3} (int).
    // Optimal: y = 3, x = 1 => 2.5(1) + 4(3) + 10 = 49/2.
    let mps_text = "\
NAME          BLEND_OFF
OBJSENSE
 MAX
ROWS
 N  PROFIT
 L  CAP_A
 L  CAP_B
COLUMNS
    x_cont    PROFIT            2.5   CAP_A             0.5
    x_cont    CAP_B             1.0
    MARK0000  'MARKER'                 'INTORG'
    y_int     PROFIT            4.0   CAP_A             1.0
    y_int     CAP_B             0.5
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs       PROFIT          -10.0   CAP_A             3.5
    rhs       CAP_B             3.0
BOUNDS
 UP bnd       x_cont            2.5
 UP bnd       y_int             3.0
ENDATA
";

    let loaded = mps::load_str(mps_text).unwrap();
    assert_eq!(loaded.name(), "BLEND_OFF");
    assert_eq!(loaded.sense(), model::Sense::Maximize);
    assert_eq!(loaded.num_vars(), 2);
    assert!(loaded.is_scaled());
    let x = loaded.var("x_cont").unwrap();
    let y = loaded.var("y_int").unwrap();

    let out = loaded.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), exact::Rational::new(49, 2).as_ref().ok());
    assert_eq!(out.bound(), exact::Rational::new(49, 2).as_ref().ok());
    let sol = out.solution().unwrap();
    assert_eq!(sol.value(x), Some(&exact::Rational::from(1)));
    assert_eq!(sol.value(y), Some(&exact::Rational::from(3)));
    let checked = check::check_mps(&loaded, sol, check::CheckMode::Integral).unwrap();
    assert_eq!(checked, vec![exact::Rational::new(49, 2).unwrap()]);
}

#[test]
fn mps_pure_lp_file_roundtrip_and_trivially_infeasible_integer_box() {
    let lp_mps = "\
NAME          PURE_LP
ROWS
 N  COST
 G  DEMAND
COLUMNS
    x         COST              1.5   DEMAND            2.0
    y         COST              2.0   DEMAND            1.0
RHS
    rhs       DEMAND            3.0
BOUNDS
 UP bnd       x                 1.0
 UP bnd       y                 5.0
ENDATA
";
    // min 1.5x + 2y s.t. 2x + y >= 3, x in [0, 1], y in [0, 5] => x = 1, y = 1 => obj = 7/2.
    let path = std::env::temp_dir().join("milp-test-pure-lp.mps");
    std::fs::write(&path, lp_mps).unwrap();
    let loaded = mps::load_file(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let out = loaded.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.stats().tree.nodes, 0, "pure LP MPS must auto-dispatch");
    assert_eq!(out.objective(), exact::Rational::new(7, 2).as_ref().ok());
    let sol = out.solution().unwrap();
    assert_eq!(
        sol.value(loaded.var("x").unwrap()),
        Some(&exact::Rational::from(1))
    );
    assert_eq!(
        sol.value(loaded.var("y").unwrap()),
        Some(&exact::Rational::from(1))
    );

    // Integer variable with fractional bounds [1.2, 1.8] is trivially infeasible at load time.
    let empty_int_mps = "\
NAME          EMPTY_INT
ROWS
 N  OBJ
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    k         OBJ               1.0
    MARK0001  'MARKER'                 'INTEND'
BOUNDS
 LO bnd       k                 1.2
 UP bnd       k                 1.8
ENDATA
";
    let empty_loaded = mps::load_str(empty_int_mps).unwrap();
    assert!(empty_loaded.model().is_none());
    let inf = empty_loaded.solve(&options::Options::default()).unwrap();
    assert_eq!(inf.status(), solve::Status::Infeasible);
}

#[test]
fn mps_unbounded_scaled_lp_clears_ray_denominators_into_coprime_integer_ray() {
    // min -0.3*x - 0.7*y s.t. x >= 0, y >= 0, 0.3*x - 0.2*y >= 0.
    // Scaled columns clear fractional decimals (e.g. col scale 10), so unscaling the simplex
    // ray produces fractional rationals that must clear denominators into a coprime integer ray.
    let unb_mps = "\
NAME          UNB_SCALED
ROWS
 N  OBJ
 G  R1
COLUMNS
    x         OBJ              -0.3   R1                0.3
    y         OBJ              -0.7   R1               -0.2
RHS
    rhs       R1                0.0
BOUNDS
 PL bnd       x
 PL bnd       y
ENDATA
";
    let loaded = mps::load_str(unb_mps).unwrap();
    assert!(loaded.is_scaled());
    let out = loaded.solve(&options::Options::default()).unwrap();
    assert!(
        matches!(
            out.status(),
            solve::Status::Unbounded | solve::Status::InfeasibleOrUnbounded
        ),
        "unexpected status: {:?}",
        out.status()
    );
    let ray = out
        .ray()
        .expect("scaled unbounded MPS must return an integer ray");
    assert!(ray.iter().next().is_some());
    let x = loaded.var("x").unwrap();
    let y = loaded.var("y").unwrap();
    let rx = ray.get(x).unwrap_or(0);
    let ry = ray.get(y).unwrap_or(0);
    assert!(rx >= 0 && ry >= 0);
    // R1: 0.3*rx - 0.2*ry >= 0 => 3*rx >= 2*ry; OBJ: -0.3*rx - 0.7*ry < 0 => 3*rx + 7*ry > 0.
    assert!(3 * rx >= 2 * ry);
    assert!(3 * rx + 7 * ry > 0);
}

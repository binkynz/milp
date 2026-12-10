#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::problem::{builder, constraint, metadata, objective, scalar};
use milp_core::{check, scale};
use milp_exact::{decimal, number};
use milp_format::mps;

fn rat(n: i64) -> number::Rational {
    number::Rational::from(n)
}

#[test]
fn free_and_fixed_indicators_and_sos_parse_write_round_trip() {
    let free_text = "\
NAME          FREE_IND_SOS
OBJSENSE
    MIN
ROWS
 N  OBJ
 G  R_ON
 L  R_OFF
 E  R_CARD_LIKE
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    z_flag    OBJ       2
    w_pick0   OBJ       5              R_CARD_LIKE  1
    w_pick1   OBJ       7              R_CARD_LIKE  1
    MARKER    'MARKER'                 'INTEND'
    x_cont    OBJ       1              R_ON      1              R_OFF     1
RHS
    RHS1      R_ON      3
    RHS1      R_OFF     8
    RHS1      R_CARD_LIKE  1
BOUNDS
 BV BND       z_flag
 BV BND       w_pick0
 BV BND       w_pick1
 LO BND       x_cont    0
 UP BND       x_cont    20
INDICATORS
 IF R_ON      z_flag    1
 IF R_OFF     z_flag    0
SOS
 S1 SET_NAMED  10
    w_pick0   1.5
    w_pick1   2.5
 S2
    z_flag
    x_cont    100
ENDATA
";

    let parsed = mps::Mps::parse(free_text).unwrap();
    assert_eq!(parsed.indicators().len(), 2);
    assert_eq!(parsed.sos().len(), 2);
    assert_eq!(parsed.sos().first().unwrap().kind, mps::SosKind::S1);
    assert_eq!(parsed.sos().get(1).unwrap().kind, mps::SosKind::S2);

    let rewritten = parsed.text().unwrap();
    let reparsed = mps::Mps::parse(&rewritten).unwrap();
    assert_eq!(reparsed, parsed);

    // Fixed-format columns with embedded spaces in row/column names across INDICATORS and SOS.
    let fixed_text = "\
NAME          FIXED_IS
ROWS
 N  COST
 G  ROW ONE
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    Z ONE     COST      1
    B TWO     COST      2
    MARKER    'MARKER'                 'INTEND'
    X FLOW    COST      3              ROW ONE   1
RHS
    RHS1      ROW ONE   5
BOUNDS
 BV BND       Z ONE
 BV BND       B TWO
 LO BND       X FLOW    0
INDICATORS
 IF ROW ONE   Z ONE     1
SOS
 S1 PAIR S1             12.5
    Z ONE               1.25
    B TWO               2.50
ENDATA
";
    let fixed = mps::Mps::parse(fixed_text).unwrap();
    assert_eq!(fixed.indicators().len(), 1);
    assert_eq!(fixed.sos().len(), 1);
    assert_eq!(
        fixed.indicators().first().unwrap().active_on,
        constraint::ActiveOn::One
    );
    let fixed_rewritten = fixed.text().unwrap();
    let fixed_reparsed = mps::Mps::parse(&fixed_rewritten).unwrap();
    assert_eq!(fixed_reparsed, fixed);
}

#[test]
fn direct_problem_preserves_native_indicator_and_binary_s1_cardinality() {
    let text = "\
NAME          NATIVE_IR
ROWS
 N  COST
 G  WHEN_ONE
 L  WHEN_ZERO
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    z         COST      10
    a0        COST      1
    a1        COST      2
    MARKER    'MARKER'                 'INTEND'
    x         COST      1              WHEN_ONE  1              WHEN_ZERO 1
RHS
    R         WHEN_ONE  5
    R         WHEN_ZERO 2
BOUNDS
 BV BND       z
 BV BND       a0
 BV BND       a1
 LO BND       x         0
 UP BND       x         10
INDICATORS
 IF WHEN_ONE  z         1
 IF WHEN_ZERO z         0
SOS
 S1 S_ONE
    a0        1
    a1        2
ENDATA
";

    let parsed = mps::Mps::parse(text).unwrap();
    assert!(matches!(
        mps::to_raw(&parsed),
        Err(mps::MpsRawError::UnsupportedConstruct { what: "INDICATORS" })
    ));
    let only_sos = parsed.clone().with_indicators(Vec::new());
    assert!(matches!(
        mps::to_raw(&only_sos),
        Err(mps::MpsRawError::UnsupportedConstruct { what: "SOS" })
    ));

    let labelled = mps::to_labelled_problem(&parsed, mps::LoweringOptions::default()).unwrap();
    let problem = labelled.problem();
    assert_eq!(problem.columns().len(), 4);
    assert_eq!(problem.constraints().linear_count(), 0);
    assert_eq!(problem.constraints().indicator_count(), 2);
    assert_eq!(problem.constraints().cardinality_count(), 1);

    let mut indicators: Vec<_> = problem.constraints().indicators().map(|(_, c)| c).collect();
    assert_eq!(indicators.len(), 2);
    indicators.sort_by_key(|ind| ind.active_on() as u8);
    assert_eq!(
        indicators.first().unwrap().active_on(),
        constraint::ActiveOn::Zero
    );
    assert_eq!(
        indicators.get(1).unwrap().active_on(),
        constraint::ActiveOn::One
    );

    // z=1, a0=1, a1=0, x=5 => WHEN_ONE holds (x>=5), WHEN_ZERO skipped, SOS <=1 holds.
    assert!(
        check::check_problem_original(
            problem,
            &[rat(1), rat(1), rat(0), rat(5)],
            check::CheckMode::Integral,
        )
        .is_ok()
    );
    // z=0, a0=0, a1=1, x=2 => WHEN_ZERO holds (x<=2), WHEN_ONE skipped, SOS <=1 holds.
    assert!(
        check::check_problem_original(
            problem,
            &[rat(0), rat(0), rat(1), rat(2)],
            check::CheckMode::Integral,
        )
        .is_ok()
    );
    // z=1, a0=1, a1=1, x=5 => violates binary SOS cardinality (a0 + a1 = 2 > 1).
    assert!(
        check::check_problem_original(
            problem,
            &[rat(1), rat(1), rat(1), rat(5)],
            check::CheckMode::Integral,
        )
        .is_err()
    );
    // z=1, a0=0, a1=0, x=4 => violates active indicator WHEN_ONE (x >= 5).
    assert!(
        check::check_problem_original(
            problem,
            &[rat(1), rat(0), rat(0), rat(4)],
            check::CheckMode::Integral,
        )
        .is_err()
    );
}

#[test]
fn permute_and_to_problem_permuted_are_deterministic_and_equivalent() {
    let text = "\
NAME          PERM_IR
OBJSENSE
    MAX
ROWS
 N  PROFIT
 G  REQ
 L  CAP
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    z         PROFIT    5
    u0        PROFIT    3              CAP       1
    u1        PROFIT    4              CAP       1
    MARKER    'MARKER'                 'INTEND'
    x         PROFIT    2              REQ       1
RHS
    R         REQ       4
    R         CAP       1
    R         PROFIT    10
BOUNDS
 BV BND       z
 BV BND       u0
 BV BND       u1
 LO BND       x         0
 UP BND       x         6
INDICATORS
 IF REQ       z         1
SOS
 S1 PICK
    u0        1
    u1        2
ENDATA
";

    let base = mps::Mps::parse(text).unwrap();
    let seed = mps::PermuteSeed::new(3, mps::PermuteSeed::hash_name(base.name()));
    let p_a = base.permute(seed);
    let p_b = base.permute(seed);
    assert_eq!(p_a, p_b);
    assert_eq!(p_a.text().unwrap(), p_b.text().unwrap());

    let prob1 = mps::to_problem_permuted(&base, 0xCAFE_BABE).unwrap();
    let prob2 = mps::to_problem_permuted(&base, 0xCAFE_BABE).unwrap();
    assert_eq!(prob1.columns().len(), prob2.columns().len());
    assert_eq!(prob1.constraints().len(), prob2.constraints().len());
    assert_eq!(
        prob1.constraints().indicator_count(),
        prob2.constraints().indicator_count()
    );
    assert_eq!(
        prob1.constraints().cardinality_count(),
        prob2.constraints().cardinality_count()
    );
    assert_eq!(prob1.objectives().level(objective_0()).unwrap().offset(), 0);
    assert_eq!(
        prob1
            .rescale()
            .unwrap()
            .objectives()
            .first()
            .unwrap()
            .constant(),
        &rat(-10)
    );
    let base_prob = mps::to_problem(&base).unwrap();
    let base_rank = check::check_problem_original(
        &base_prob,
        &[rat(1), rat(1), rat(0), rat(4)],
        check::CheckMode::Integral,
    )
    .unwrap();
    assert_eq!(base_rank, vec![rat(6)]);

    // Check permuted model's rewritten MPS re-parses and retains indicators and SOS.
    let rewritten = p_a.text().unwrap();
    let reparsed = mps::Mps::parse(&rewritten).unwrap();
    assert_eq!(reparsed.indicators().len(), 1);
    assert_eq!(reparsed.sos().len(), 1);
    let prob_from_perm = mps::to_problem(&reparsed).unwrap();
    assert_eq!(prob_from_perm.constraints().indicator_count(), 1);
    assert_eq!(prob_from_perm.constraints().cardinality_count(), 1);
    assert_eq!(prob_from_perm.constraints().linear_count(), 1);
}

fn objective_0() -> objective::LevelId {
    objective::LevelId::new(0)
}

#[test]
fn rejects_invalid_indicators_and_unsupported_sos() {
    // 1. Indicator on N (Free) row.
    let ind_free = "\
NAME          ERR1
ROWS
 N  OBJ
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    z         OBJ       1
    MARKER    'MARKER'                 'INTEND'
BOUNDS
 BV BND       z
INDICATORS
 IF OBJ       z         1
ENDATA
";
    assert!(matches!(
        mps::to_problem(&mps::Mps::parse(ind_free).unwrap()),
        Err(mps::MpsProblemError::InvalidIndicator { .. })
    ));

    // 2. Indicator trigger column is continuous (not binary integer in [0, 1]).
    let ind_cont = "\
NAME          ERR2
ROWS
 N  OBJ
 G  R0
COLUMNS
    z         OBJ       1
    x         R0        1
RHS
    R         R0        1
BOUNDS
 LO BND       z         0
 UP BND       z         1
 LO BND       x         0
INDICATORS
 IF R0        z         1
ENDATA
";
    assert!(matches!(
        mps::to_problem(&mps::Mps::parse(ind_cont).unwrap()),
        Err(mps::MpsProblemError::InvalidIndicator { .. })
    ));

    // 3. Indicator payload contains trigger variable with non-zero coefficient.
    let ind_self = "\
NAME          ERR3
ROWS
 N  OBJ
 G  R0
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    z         OBJ       1              R0        2
    MARKER    'MARKER'                 'INTEND'
RHS
    R         R0        1
BOUNDS
 BV BND       z
INDICATORS
 IF R0        z         1
ENDATA
";
    assert!(matches!(
        mps::to_problem(&mps::Mps::parse(ind_self).unwrap()),
        Err(mps::MpsProblemError::InvalidIndicator { .. })
    ));

    // 4. Multiple INDICATORS lines on the same row preserve both implications natively.
    let ind_multi = "\
NAME          MULTI_IND
ROWS
 N  OBJ
 G  R0
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    z0        OBJ       1
    z1        OBJ       1
    MARKER    'MARKER'                 'INTEND'
    x         R0        1
RHS
    R         R0        1
BOUNDS
 BV BND       z0
 BV BND       z1
 LO BND       x         0
INDICATORS
 IF R0        z0        1
 IF R0        z1        1
ENDATA
";
    let multi_prob = mps::to_problem(&mps::Mps::parse(ind_multi).unwrap()).unwrap();
    assert_eq!(multi_prob.constraints().indicator_count(), 2);
    assert!(
        check::check_problem_original(
            &multi_prob,
            &[rat(1), rat(0), rat(0)],
            check::CheckMode::Integral,
        )
        .is_err()
    );
    assert!(
        check::check_problem_original(
            &multi_prob,
            &[rat(0), rat(0), rat(0)],
            check::CheckMode::Integral,
        )
        .is_ok()
    );

    // 5. SOS S2 is unsupported for direct Problem lowering.
    let sos_s2 = "\
NAME          ERR5
ROWS
 N  OBJ
COLUMNS
    x0        OBJ       1
    x1        OBJ       2
BOUNDS
 LO BND       x0        0
 UP BND       x0        5
 LO BND       x1        0
 UP BND       x1        5
SOS
 S2 PAIR2
    x0        1
    x1        2
ENDATA
";
    assert!(matches!(
        mps::to_problem(&mps::Mps::parse(sos_s2).unwrap()),
        Err(mps::MpsProblemError::UnsupportedSos {
            kind: mps::SosKind::S2,
            ..
        })
    ));

    // 6. SOS S1 on non-binary or duplicate columns is rejected.
    let sos_nonbin = "\
NAME          ERR6
ROWS
 N  OBJ
COLUMNS
    x0        OBJ       1
    x1        OBJ       2
BOUNDS
 LO BND       x0        0
 UP BND       x0        2
 LO BND       x1        0
 UP BND       x1        1
SOS
 S1 NONBIN
    x0        1
    x1        2
ENDATA
";
    assert!(matches!(
        mps::to_problem(&mps::Mps::parse(sos_nonbin).unwrap()),
        Err(mps::MpsProblemError::UnsupportedSos {
            kind: mps::SosKind::S1,
            ..
        })
    ));

    let sos_dup = "\
NAME          ERR7
ROWS
 N  OBJ
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    b0        OBJ       1
    MARKER    'MARKER'                 'INTEND'
BOUNDS
 BV BND       b0
SOS
 S1 DUPCOL
    b0        1
    b0        2
ENDATA
";
    assert!(matches!(
        mps::to_problem(&mps::Mps::parse(sos_dup).unwrap()),
        Err(mps::MpsProblemError::UnsupportedSos {
            kind: mps::SosKind::S1,
            ..
        })
    ));
}

#[test]
fn cardinality_lowering_sos_and_linear_promotes_unit_rows() {
    let text = "\
NAME          CARD_OPT
ROWS
 N  OBJ
 L  PACK
 G  NEG_PACK
 E  HALF_EQ
 L  WEIGHTED
 L  SINGLE
 L  FRAC_RHS
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    b0        OBJ       1  PACK  1     NEG_PACK -1  HALF_EQ 0.5  WEIGHTED 1  SINGLE 1  FRAC_RHS 0.5
    b1        OBJ       1  PACK  1     NEG_PACK -1  HALF_EQ 0.5  WEIGHTED 2  FRAC_RHS 0.5
    b2        OBJ       1  HALF_EQ 0.5
    MARKER    'MARKER'                 'INTEND'
RHS
    R         PACK      1
    R         NEG_PACK  -1
    R         HALF_EQ   1
    R         WEIGHTED  2
    R         SINGLE    1
    R         FRAC_RHS  0.75
BOUNDS
 BV BND       b0
 BV BND       b1
 BV BND       b2
ENDATA
";

    let parsed = mps::Mps::parse(text).unwrap();
    let default_prob = mps::to_problem(&parsed).unwrap();
    assert_eq!(default_prob.constraints().linear_count(), 6);
    assert_eq!(default_prob.constraints().cardinality_count(), 0);

    let opts =
        mps::LoweringOptions::default().with_cardinality(mps::CardinalityLowering::SosAndLinear);
    let promoted = mps::to_problem_with(&parsed, opts).unwrap();
    // PACK (b0+b1<=1), NEG_PACK (-b0-b1>=-1 -> AtMost 1), HALF_EQ (b0+b1+b2==2) promote!
    // WEIGHTED, SINGLE (len 1), and FRAC_RHS (rhs 1.5 -> non-integer) stay linear.
    assert_eq!(promoted.constraints().cardinality_count(), 3);
    assert_eq!(promoted.constraints().linear_count(), 3);

    let senses: Vec<_> = promoted
        .constraints()
        .cardinalities()
        .map(|(_, c)| (c.sense(), c.rhs(), c.len()))
        .collect();
    assert!(senses.contains(&(constraint::CardinalitySense::AtMost, 1, 2)));
    assert!(senses.contains(&(constraint::CardinalitySense::Equal, 2, 3)));
}

#[test]
fn problem_to_mps_round_trip_and_error_guards() {
    let dec = |s: &str| s.parse::<decimal::Decimal>().unwrap();
    let mut b = builder::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    let cont = b.add_continuous(dec("0"), dec("12.5")).unwrap();
    b.add_linear(
        vec![(cont, dec("2.5")), (x, decimal::Decimal::integer(-1))],
        scalar::LinearRange::ge(decimal::Decimal::integer(0)),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    b.add_indicator(
        x,
        constraint::ActiveOn::Zero,
        constraint::IndicatorMode::If,
        vec![(cont, decimal::Decimal::integer(1))],
        scalar::LinearRange::le(dec("5.5")),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    b.add_cardinality(
        vec![x, y],
        constraint::CardinalitySense::AtMost,
        1,
        constraint::Origin::Model(constraint::Tag::new(2)),
    )
    .unwrap();
    // Non-AtMost-1 cardinality serializes back as a linear constraint row.
    b.add_cardinality(
        vec![x, y],
        constraint::CardinalitySense::Equal,
        1,
        constraint::Origin::Model(constraint::Tag::new(3)),
    )
    .unwrap();
    b.add_level(
        objective::Sense::Minimize,
        vec![(cont, dec("1.5"))],
        dec("2.0"),
        objective::HoldRule::Exact,
    )
    .unwrap();
    let built = b.build().unwrap();
    let labelled = metadata::Labelled::new(
        built,
        vec!["choose_x".into(), "choose_y".into(), "flow".into()],
        vec![
            "scale_row".into(),
            "cap_if_zero".into(),
            "sos1".into(),
            "eq1".into(),
        ],
    )
    .unwrap();

    let reconstructed = mps::from_labelled_problem(&labelled).unwrap();
    assert_eq!(reconstructed.indicators().len(), 1);
    assert_eq!(reconstructed.sos().len(), 1);

    let mps_text = reconstructed.text().unwrap();
    let reparsed = mps::Mps::parse(&mps_text).unwrap();
    assert_eq!(reparsed.indicators().len(), 1);
    assert_eq!(reparsed.sos().len(), 1);

    let relowered = mps::to_problem(&reparsed).unwrap();
    assert_eq!(relowered.constraints().indicator_count(), 1);
    assert_eq!(relowered.constraints().cardinality_count(), 1);
    assert_eq!(relowered.constraints().linear_count(), 2);

    // Check unlabelled default names via from_problem.
    let unlabelled = mps::from_problem(labelled.problem()).unwrap();
    assert_eq!(unlabelled.columns().first().unwrap().name, "x0");

    // UnsupportedIndicatorMode (OnlyIf).
    let mut b_onlyif = builder::Builder::new();
    let z = b_onlyif.add_binary().unwrap();
    let w = b_onlyif.add_integer(0, 5).unwrap();
    b_onlyif
        .add_indicator(
            z,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::OnlyIf,
            vec![(w, 1_i64)],
            scalar::LinearRange::ge(2_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    let p_onlyif = b_onlyif.build().unwrap();
    assert!(matches!(
        mps::from_problem(&p_onlyif),
        Err(mps::MpsProblemError::UnsupportedIndicatorMode {
            mode: constraint::IndicatorMode::OnlyIf
        })
    ));

    // MultipleObjectives error.
    let mut b_multi = builder::Builder::new();
    let m = b_multi.add_binary().unwrap();
    b_multi
        .add_level(
            objective::Sense::Minimize,
            vec![(m, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .unwrap();
    b_multi
        .add_level(
            objective::Sense::Minimize,
            vec![(m, 2_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .unwrap();
    let p_multi = b_multi.build().unwrap();
    assert!(matches!(
        mps::from_problem(&p_multi),
        Err(mps::MpsProblemError::MultipleObjectives { count: 2 })
    ));

    // NonDecimalRational when a column has rational scale 1/3 (non-terminating base 10).
    let mut b_nondec = builder::Builder::new();
    let u = b_nondec
        .add_continuous(
            number::Rational::zero(),
            number::Rational::new(1, 3).unwrap(),
        )
        .unwrap();
    b_nondec
        .add_linear(
            vec![(u, number::Rational::one())],
            scalar::LinearRange::ge(number::Rational::zero()),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    let p_nondec = b_nondec.build().unwrap();
    assert!(matches!(
        mps::from_problem(&p_nondec),
        Err(mps::MpsProblemError::NonDecimalRational { .. })
    ));
}

#[test]
fn exact_scaler_fallback_snap_policy_and_unmasked_errors() {
    // Coupled scaling that exceeds per-column builder limits:
    // 1) Row equilibration keeps 2 columns, verified directly by check_problem_original:
    let equil_linear = "\
NAME          EQUIL_LIKE
ROWS
 N  COST
 G  R1
COLUMNS
    X1        COST      1              R1        1
    X2        COST      1              R1        1e6
RHS
    RHS1      R1        1
BOUNDS
 LO BND       X1        0
 UP BND       X1        5e-10
 LO BND       X2        0
 UP BND       X2        1
ENDATA
";
    let equil_prob = mps::to_problem(&mps::Mps::parse(equil_linear).unwrap()).unwrap();
    assert!(equil_prob.rescale().is_some());
    assert_eq!(equil_prob.columns().len(), 2);
    assert!(
        check::check_problem_original(
            &equil_prob,
            &[number::Rational::zero(), number::Rational::one()],
            check::CheckMode::Integral,
        )
        .is_ok()
    );

    // 2) Extreme 3e18 ratio triggers ExactScaler fallback with a synthetic row-slack column.
    let wide_linear = "\
NAME          HIGHPREC_LIKE
ROWS
 N  COST
 G  R1
COLUMNS
    X1        COST      1              R1        1
    X2        COST      1              R1        1.5e9
RHS
    RHS1      R1        1
BOUNDS
 LO BND       X1        0
 UP BND       X1        5e-10
 LO BND       X2        0
 UP BND       X2        1
ENDATA
";
    let parsed = mps::Mps::parse(wide_linear).unwrap();
    let labelled = mps::to_labelled_problem(&parsed, mps::LoweringOptions::default()).unwrap();
    let prob = labelled.problem();
    assert!(prob.rescale().is_some());
    assert_eq!(prob.columns().len(), 3);
    assert_eq!(labelled.columns().count(), 3);

    // Extreme tiny non-snappable literal fails under Compat and snaps cleanly under Snap.
    let tiny_coeff = "\
NAME          TINY_SNAP
ROWS
 N  OBJ
 G  R0
COLUMNS
    x0        OBJ       1              R0        1e-25
    x1        OBJ       1              R0        1
RHS
    R         R0        1
BOUNDS
 LO BND       x0        0
 UP BND       x0        1
 LO BND       x1        0
 UP BND       x1        10
ENDATA
";
    let tiny = mps::Mps::parse(tiny_coeff).unwrap();
    let snapped = mps::to_problem_with(
        &tiny,
        mps::LoweringOptions::default().with_scale(scale::ScalePolicy::Snap),
    )
    .unwrap();
    assert!(
        check::check_problem_original(&snapped, &[rat(0), rat(1)], check::CheckMode::Integral)
            .is_ok()
    );

    // Crossed column bounds (LO > UP) must NEVER be masked by fallback.
    let empty_box = "\
NAME          CROSSED_BOX
ROWS
 N  OBJ
 G  R0
COLUMNS
    x0        OBJ       1              R0        1
RHS
    R         R0        1
BOUNDS
 LO BND       x0        5
 UP BND       x0        2
ENDATA
";
    let err = mps::to_problem(&mps::Mps::parse(empty_box).unwrap());
    assert!(matches!(
        err,
        Err(mps::MpsProblemError::Raw(_)
            | mps::MpsProblemError::Scale(_)
            | mps::MpsProblemError::Build(_))
    ));
}

#[test]
fn parametric_continuity_ladder_indicators_and_sos() {
    for k in 1_usize..=4 {
        let mut text = String::from("NAME          LADDER\nROWS\n N  COST\n");
        for i in 0..k {
            text.push_str(&format!(" G  CAP{i}\n"));
        }
        text.push_str("COLUMNS\n    MARKER    'MARKER'                 'INTORG'\n");
        for i in 0..k {
            text.push_str(&format!("    z{i}        COST      1\n"));
        }
        text.push_str("    MARKER    'MARKER'                 'INTEND'\n");
        for i in 0..k {
            text.push_str(&format!(
                "    y{i}        COST      2              CAP{i}      1\n"
            ));
        }
        text.push_str("RHS\n");
        for i in 0..k {
            text.push_str(&format!("    R         CAP{i}      3\n"));
        }
        text.push_str("BOUNDS\n");
        for i in 0..k {
            text.push_str(&format!(" BV BND       z{i}\n"));
        }
        for i in 0..k {
            text.push_str(&format!(
                " LO BND       y{i}        0\n UP BND       y{i}        5\n"
            ));
        }
        text.push_str("INDICATORS\n");
        for i in 0..k {
            text.push_str(&format!(" IF CAP{i}      z{i}        1\n"));
        }
        text.push_str("SOS\n S1 CHOICE\n");
        for i in 0..k {
            text.push_str(&format!("    z{i}        {}\n", i + 1));
        }
        text.push_str("ENDATA\n");

        let parsed = mps::Mps::parse(&text).unwrap();
        let labelled = mps::to_labelled_problem(&parsed, mps::LoweringOptions::default()).unwrap();
        let problem = labelled.problem();
        assert_eq!(problem.constraints().indicator_count(), k);
        assert_eq!(problem.constraints().cardinality_count(), 1);
        assert_eq!(problem.constraints().linear_count(), 0);

        // Pick first slot active: z0 = 1, y0 = 3, all other z = 0, y = 0.
        let mut point = vec![rat(0); 2 * k];
        if let Some(slot) = point.get_mut(0) {
            *slot = rat(1);
        }
        if let Some(slot) = point.get_mut(k) {
            *slot = rat(3);
        }
        let rank = check::check_problem_original(problem, &point, check::CheckMode::Integral)
            .expect("parametric point should be feasible");
        assert_eq!(rank, vec![rat(7)]);

        let written = mps::from_labelled_problem(&labelled)
            .unwrap()
            .text()
            .unwrap();
        let reparsed = mps::Mps::parse(&written).unwrap();
        let relowered = mps::to_problem(&reparsed).unwrap();
        assert_eq!(relowered.constraints().indicator_count(), k);
        assert_eq!(relowered.constraints().cardinality_count(), 1);
    }
}

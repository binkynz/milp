#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Differential oracle tests comparing [`milp`] against an independent exact brute-force
//! solver (`oracle::BruteForce`) across LPs, MILPs, indicators, cardinalities,
//! multi-objective holds, effort presets, and parallel execution.

use milp::{check, exact, exec, model, options, outcome};
use milp_core::domain;
use milp_core::problem::column as core_column;

#[path = "support/generator.rs"]
mod generator;
#[path = "support/oracle.rs"]
mod oracle;
mod support;

fn check_against_oracle(
    label: &str,
    spec: &oracle::SmallMilp,
    opts: &options::Options,
    oracle_limit: u64,
) {
    let built = spec
        .to_built_model()
        .unwrap_or_else(|e| panic!("{label}: build failed: {e}"));
    let expected = oracle::BruteForce::with_limit(oracle_limit).solve(spec);
    if matches!(expected, oracle::OracleOutcome::Incomplete) {
        return;
    }

    let out = built
        .solve(opts)
        .unwrap_or_else(|e| panic!("{label}: solve failed: {e}"));
    check::check_outcome(&built, &out)
        .unwrap_or_else(|e| panic!("{label}: check_outcome failed: {e}"));
    support::assert_outcome_valid(label, &built, &out);

    match (&expected, &out) {
        (oracle::OracleOutcome::Optimal { objectives, .. }, outcome::Outcome::Optimal(opt)) => {
            let expected_rats: Vec<exact::Rational> =
                objectives.iter().map(support::to_facade_rational).collect();
            assert_eq!(
                opt.objectives(),
                expected_rats.as_slice(),
                "{label}: objective vector mismatch vs brute-force oracle"
            );
        }
        (oracle::OracleOutcome::Infeasible, outcome::Outcome::Infeasible(_)) => {}
        _ => panic!("{label}: oracle={expected:?}, solver={out:?}"),
    }
}

#[test]
fn curated_seeds_match_brute_force_oracle_across_efforts_and_parallel_workers() {
    let seeds = generator::curated_v3_milp_seeds();
    assert!(!seeds.is_empty());

    let regimes = [
        (
            "minimal",
            options::Options::new().with_effort(options::Effort::Minimal),
        ),
        (
            "standard",
            options::Options::new().with_effort(options::Effort::Standard),
        ),
        (
            "thorough",
            options::Options::new().with_effort(options::Effort::Thorough),
        ),
        (
            "search_only",
            options::Options::new().with_effort(options::Effort::SearchOnly),
        ),
        (
            "workers_4",
            options::Options::new()
                .with_effort(options::Effort::Thorough)
                .with_parallelism(options::Parallelism::workers(
                    exec::WorkerCount::new(4).unwrap(),
                )),
        ),
    ];

    for (name, fuzz_spec) in &seeds {
        let small = fuzz_spec.to_small_milp(name, true);
        for (regime_name, opts) in &regimes {
            let label = format!("curated_{name}_{regime_name}");
            check_against_oracle(&label, &small, opts, 2_048);
        }
    }
}

#[test]
fn indicators_cardinalities_and_multi_level_holds_match_brute_force_oracle() {
    let ind_lex = oracle::SmallMilp {
        name: String::from("ind_card_lex"),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: core_column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: core_column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: core_column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 6,
                kind: core_column::Integrality::Integer,
            },
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(0, 2), (1, 3), (3, 1)],
            range: domain::Range::AtLeast(4),
        }],
        indicators: vec![
            oracle::IndicatorSpec {
                literal: 0,
                active_on: model::ActiveOn::One,
                mode: model::IndicatorMode::If,
                terms: vec![(3, 1)],
                range: domain::Range::AtMost(3),
            },
            oracle::IndicatorSpec {
                literal: 2,
                active_on: model::ActiveOn::Zero,
                mode: model::IndicatorMode::Iff,
                terms: vec![(1, 1)],
                range: domain::Range::Equal(0),
            },
        ],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1, 2],
            sense: model::CardinalitySense::AtMost,
            rhs: 2,
        }],
        objectives: vec![
            oracle::ObjectiveSpec {
                sense: model::Sense::Minimize,
                terms: vec![(0, 3), (1, 4), (3, 2)],
                offset: 1,
                hold: oracle::HoldSpec::Absolute(2),
            },
            oracle::ObjectiveSpec {
                sense: model::Sense::Maximize,
                terms: vec![(2, 5), (3, 1)],
                offset: 0,
                hold: oracle::HoldSpec::Exact,
            },
        ],
        ties: Vec::new(),
    };

    for effort in [
        options::Effort::Minimal,
        options::Effort::Standard,
        options::Effort::Thorough,
    ] {
        let opts = options::Options::new().with_effort(effort);
        check_against_oracle(&format!("ind_lex_{effort:?}"), &ind_lex, &opts, 2_048);
    }
}

#[test]
fn random_small_milps_and_mixed_models_match_oracle() {
    let mut rng = support::SplitMix64::new(0xD1FF_E2E4_71A1_0001);
    let mut tested = 0_usize;

    for case in 0..80 {
        let seed = rng.next_u64();
        let cont_cols = usize::from(case % 4 == 0);
        let levels = if cont_cols == 0 && case % 5 == 0 {
            2
        } else {
            1
        };
        let int_cols = 3 + (case % 3);
        let rows = 2 + (case % 3);

        let spec = generator::random_small_milp(seed, int_cols, cont_cols, rows, levels);
        if spec.to_built_model().is_err() {
            continue;
        }
        let expected = oracle::BruteForce::with_limit(1_024).solve(&spec);
        if matches!(expected, oracle::OracleOutcome::Incomplete) {
            continue;
        }

        let effort = match case % 3 {
            0 => options::Effort::Minimal,
            1 => options::Effort::Standard,
            _ => options::Effort::Thorough,
        };
        let opts = options::Options::new()
            .with_effort(effort)
            .with_seed(rng.next_u64());

        check_against_oracle(&format!("rand_small_{case}"), &spec, &opts, 1_024);
        tested = tested.saturating_add(1);
    }

    assert!(
        tested >= 40,
        "expected >= 40 non-trivial oracle cases, got {tested}"
    );
}

#[test]
fn generated_lp_and_milp_specs_pass_independent_oracle_and_vipr() {
    let mut rng = support::SplitMix64::new(0x51A1_B007_CAFE_BABE);

    for idx in 0..24 {
        let seed = rng.next_u64();
        let mut s_rng = support::SplitMix64::new(seed);

        let ncols = s_rng.range_usize(1, 5);
        let nrows = s_rng.range_usize(1, 5);
        let bounds = (0..ncols)
            .map(|_| match s_rng.range_usize(0, 4) {
                0 => {
                    let lo = s_rng.range_i64(-10, 5);
                    let hi = lo + s_rng.range_i64(0, 15);
                    generator::FuzzLpBound::Bounded {
                        lower: lo,
                        upper: hi,
                    }
                }
                1 => generator::FuzzLpBound::AtLeast(s_rng.range_i64(-10, 5)),
                2 => generator::FuzzLpBound::AtMost(s_rng.range_i64(-5, 15)),
                _ => generator::FuzzLpBound::Free,
            })
            .collect();
        let rows = (0..nrows)
            .map(|_| {
                let mut terms: Vec<(usize, i64)> = (0..ncols)
                    .filter_map(|c| {
                        let v = s_rng.range_i64(-8, 8);
                        (v != 0).then_some((c, v))
                    })
                    .collect();
                if terms.is_empty() {
                    terms.push((0, 1));
                }
                let rhs = s_rng.range_i64(-15, 25);
                let range = match s_rng.range_usize(0, 4) {
                    0 => domain::Range::AtMost(rhs),
                    1 => domain::Range::AtLeast(rhs),
                    2 => domain::Range::Equal(rhs),
                    _ => domain::Range::between(rhs - 5, rhs + 5)
                        .unwrap_or(domain::Range::Equal(rhs)),
                };
                generator::FuzzRow { terms, range }
            })
            .collect();
        let costs = (0..ncols).map(|_| s_rng.range_i64(-20, 20)).collect();
        let lp_spec = generator::FuzzLp {
            sense: if idx % 2 == 0 {
                generator::FuzzSense::Minimize
            } else {
                generator::FuzzSense::Maximize
            },
            bounds,
            rows,
            costs,
        };
        let encoded_lp = lp_spec.encode();
        let decoded_lp = generator::FuzzLp::decode(&encoded_lp).unwrap();
        generator::verify_lp_spec(&decoded_lp)
            .unwrap_or_else(|e| panic!("LP seed {idx} failed: {e:?}"));

        let mut milp_bytes = Vec::with_capacity(128);
        for _ in 0..128 {
            milp_bytes.push(((s_rng.next_u64() >> 8) & 0xFF) as u8);
        }
        if let Some(milp_spec) = generator::FuzzMilp::decode(&milp_bytes) {
            generator::verify_milp_spec(&milp_spec)
                .unwrap_or_else(|e| panic!("MILP fuzz seed {idx} failed: {e:?}"));
        }
    }
}

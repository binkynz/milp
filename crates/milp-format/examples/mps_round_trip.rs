//! Round-trip linear `RawModel`, structured MPS (`INDICATORS` + `SOS`) direct `Problem` IR
//! lowering, and exact `.sol` / `.json` solution records.

use std::collections::BTreeMap;
use std::error::Error;

use milp_core::{check, raw};
use milp_exact::{decimal, number};
use milp_format::{mps, sol};

fn main() -> Result<(), Box<dyn Error>> {
    // 1. Classic linear/integer RawModel <-> MPS text round-trip.
    let d = decimal::Decimal::integer;
    let model = raw::RawModel::new(
        "tiny",
        vec![
            raw::RawColumn::new(
                "x",
                raw::RawVarKind::Integer,
                raw::RawBounds::new(Some(d(0)), Some(d(10))),
            ),
            raw::RawColumn::new(
                "y",
                raw::RawVarKind::Integer,
                raw::RawBounds::new(Some(d(0)), Some(d(10))),
            ),
        ],
        vec![
            raw::RawRow::at_least("cover", vec![(0, d(1)), (1, d(1))], d(4)),
            raw::RawRow::between("balance", vec![(0, d(1)), (1, d(-1))], d(-2), d(2))?,
        ],
        vec![raw::RawObjective::minimize(
            "cost",
            vec![(0, d(3)), (1, d(2))],
        )],
    )?;

    let text = mps::from_raw(&model)?.text()?;
    print!("{text}");

    let read = mps::Mps::parse(&text)?;
    println!(
        "raw round-trip: {} rows, {} columns, exact={}",
        read.rows().len(),
        read.columns().len(),
        mps::to_raw(&read)? == model
    );

    // 2. Structured MPS (INDICATORS + binary S1 SOS) -> canonical Problem IR -> MPS text.
    let structured_mps = "\
NAME          STRUCTURED
ROWS
 N  COST
 G  ACTIVATE
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    Z0        COST      2              ACTIVATE  0
    Z1        COST      3              ACTIVATE  0
    MARKER    'MARKER'                 'INTEND'
    X         COST      1              ACTIVATE  1
RHS
    RHS1      ACTIVATE  4
BOUNDS
 BV BND       Z0
 BV BND       Z1
 LO BND       X         0
 UP BND       X         10
INDICATORS
 IF ACTIVATE  Z0        1
SOS
 S1 S_PICK
    Z0        1
    Z1        2
ENDATA
";
    let parsed_ir = mps::Mps::parse(structured_mps)?;
    let labelled = mps::to_labelled_problem(&parsed_ir, mps::LoweringOptions::default())?;
    let problem = labelled.problem();
    println!(
        "direct Problem IR: {} linear, {} indicator, {} cardinality",
        problem.constraints().linear_count(),
        problem.constraints().indicator_count(),
        problem.constraints().cardinality_count(),
    );

    // Check candidate point (Z0=1, Z1=0, X=4 => COST = 2*1 + 3*0 + 1*4 = 6) in original coordinates.
    let candidate = vec![
        number::Rational::from(1),
        number::Rational::from(0),
        number::Rational::from(4),
    ];
    let objectives =
        check::check_problem_original(problem, &candidate, check::CheckMode::Integral)?;
    println!("candidate checked feasible, objective rank = {objectives:?}");

    let written_back = mps::from_labelled_problem(&labelled)?.text()?;
    let reparsed = mps::Mps::parse(&written_back)?;
    let relowered = mps::to_problem(&reparsed)?;
    println!(
        "MPS -> Problem -> MPS -> Problem preserved: indicators={}, cardinalities={}",
        relowered.constraints().indicator_count(),
        relowered.constraints().cardinality_count(),
    );

    // 3. Exact rational .sol / JSON solution codec round-trip.
    let mut values = BTreeMap::new();
    values.insert(String::from("x"), number::Rational::from(1));
    values.insert(String::from("y"), number::Rational::from(3));
    values.insert(String::from("slack"), "3/2".parse::<number::Rational>()?);
    let record = sol::SolutionRecord {
        status: Some(String::from("optimal")),
        objective: Some(number::Rational::from(9)),
        values,
    };

    let sol_text = sol::write_sol(&record);
    let sol_roundtrip = sol::parse_sol(&sol_text)?;
    println!("sol round-trip matches: {}", sol_roundtrip == record);

    let json_text = sol::write_json(&record);
    let json_roundtrip = sol::parse_json(&json_text)?;
    println!("json round-trip matches: {}", json_roundtrip == record);

    Ok(())
}

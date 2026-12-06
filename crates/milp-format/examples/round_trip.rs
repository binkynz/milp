//! Build a small MILP as plain `RawModel` data, round-trip it through MPS text, and
//! round-trip an exact rational `SolutionRecord` through both `.sol` and `.json` formats.

use std::collections::BTreeMap;
use std::error::Error;

use milp_core::raw;
use milp_exact::{decimal, number};
use milp_format::{mps, sol};

fn main() -> Result<(), Box<dyn Error>> {
    // min 3x + 2y subject to x + y >= 4 and x - y in [-2, 2], with x and y integers in [0, 10]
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
        "read back: {} rows, {} columns",
        read.rows().len(),
        read.columns().len()
    );
    println!("same model: {}", mps::to_raw(&read)? == model);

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
    print!("{sol_text}");

    let json_text = sol::write_json(&record);
    let json_roundtrip = sol::parse_json(&json_text)?;
    println!("json round-trip matches: {}", json_roundtrip == record);
    print!("{json_text}");

    Ok(())
}

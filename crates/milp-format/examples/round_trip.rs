// Build a small MILP as plain `Instance` data, round-trip it through MPS text, and
// round-trip an exact rational `SolutionRecord` through both `.sol` and `.json` formats.
use std::collections::BTreeMap;
use std::error::Error;

use milp_exact::number;
use milp_format::{instance, mps, sol};

fn main() -> Result<(), Box<dyn Error>> {
    // min 3x + 2y subject to x + y >= 4 and x - y in [-2, 2], with x and y integers in [0, 10]
    let mut lp = instance::Instance::new("tiny");
    let x = lp.column("x", 0, 10, instance::Kind::Integer);
    let y = lp.column("y", 0, 10, instance::Kind::Integer);
    let term = |column, value| instance::Term { column, value };
    lp.row(
        "cover",
        [term(x, 1), term(y, 1)],
        instance::Range::AtLeast(4),
    );
    let gap = instance::Range::Between {
        lower: -2,
        upper: 2,
    };
    lp.row("balance", [term(x, 1), term(y, -1)], gap);
    lp.objective("cost", [term(x, 3), term(y, 2)]);

    let text = mps::Mps::from_instance(&lp).text()?;
    print!("{text}");

    let read = mps::Mps::parse(&text)?;
    println!(
        "read back: {} rows, {} columns",
        read.rows().len(),
        read.columns().len()
    );
    println!("same instance: {}", read.instance()? == lp);

    let raw = read.to_raw()?;
    let rebuilt = mps::Mps::from_raw(&raw)?;
    println!("same RawModel: {}", rebuilt.to_raw()? == raw);
    let permuted = read.to_raw_permuted(7)?;
    println!(
        "permuted RawModel: {} rows, {} columns",
        permuted.rows.len(),
        permuted.columns.len()
    );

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

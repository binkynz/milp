// Build a small LP as plain `Instance` data, write it as MPS text, read it back, and read an
// expected-result file of the kind the committed test data carries.
use std::error::Error;

use milp_exact::decimal;
use milp_format::{expected, instance, mps};

fn main() -> Result<(), Box<dyn Error>> {
    // min 3x + 2y subject to x + y ≥ 4 and x - y in [-2, 2], with x and y integers in [0, 10]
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

    let expected = expected::Expected::parse("status optimal\nobjective 9\n")?;
    let objective = expected.objective.as_ref().ok_or("no objective")?;
    println!("expected: {:?} at {objective}", expected.status);
    println!("as an integer: {:?}", objective.to_i64());
    println!(
        "a decimal sum: {}",
        "0.1".parse::<decimal::Decimal>()?.add(&"0.2".parse()?)?
    );
    Ok(())
}

//! Demonstrates native indicator constraints (`If`, `OnlyIf`, `Iff`) and binary cardinality rows.

use milp::check;
use milp::prelude::*;

fn main() -> Result<(), milp::Error> {
    let mut m = Model::new();
    let open_a = m.bin_var_named("open_a")?;
    let open_b = m.bin_var_named("open_b")?;
    let open_c = m.bin_var_named("open_c")?;
    let flow_a = m.int_var_named("flow_a", 0..=10)?;
    let flow_b = m.int_var_named("flow_b", 0..=10)?;
    let flow_c = m.int_var_named("flow_c", 0..=10)?;

    // Open facilities cannot produce unless their activation binary is 1.
    m.constrain(open_a.is_zero().implies(flow_a.le(0)))?;
    m.constrain(constraint!(open_b == 1 <=> flow_b >= 4))?;
    m.constrain(constraint!(open_c == 1 <- flow_c >= 1))?;
    m.constrain(constraint!(open_c == 0 => flow_c <= 0))?;
    m.constrain(constraint!(open_c == 1 => flow_c >= 1))?;

    // Open at most 2 facilities and serve total demand >= 11.
    m.cardinality([open_a, open_b, open_c], CardinalitySense::AtMost, 2)?;
    m.constrain(constraint!(flow_a + flow_b + flow_c >= 11))?;
    m.constrain(flow_a.le(6))?;
    m.constrain(flow_b.le(8))?;
    m.constrain(flow_c.le(7))?;

    m.minimize(10 * open_a + 12 * open_b + 8 * open_c + 2 * flow_a + flow_b + 3 * flow_c)?;

    let built = m.build()?;
    let out = built.solve(&Options::default())?;
    check::check_outcome(&built, &out)?;

    assert!(
        out.is_optimal(),
        "expected optimal facility schedule, got {out:?}"
    );
    if let Outcome::Optimal(opt) = out {
        println!("Optimal facility cost = {}", opt.objective());
        println!(
            "open = ({:?}, {:?}, {:?}), flow = ({:?}, {:?}, {:?})",
            opt.get(open_a),
            opt.get(open_b),
            opt.get(open_c),
            opt.get(flow_a),
            opt.get(flow_b),
            opt.get(flow_c),
        );
        assert!(
            !(opt.get(flow_a).is_none_or(|v| v > &Rational::ZERO)
                && opt.get(open_a) != Some(&Rational::ONE)),
            "indicator violated on facility A"
        );
    }

    Ok(())
}

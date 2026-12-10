//! Demonstrates native indicator constraints (`If`, `OnlyIf`, `Iff`) and binary cardinality rows.

use milp::{check, exact, model, options, outcome};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut m = model::Model::new();
    let open_a = m.bin_var_named("open_a")?;
    let open_b = m.bin_var_named("open_b")?;
    let open_c = m.bin_var_named("open_c")?;
    let flow_a = m.int_var_named("flow_a", 0..=10)?;
    let flow_b = m.int_var_named("flow_b", 0..=10)?;
    let flow_c = m.int_var_named("flow_c", 0..=10)?;

    // Open facilities cannot produce unless their activation binary is 1.
    m.indicator(open_a, model::ActiveOn::Zero, flow_a.le(0))?;
    m.indicator_with_mode(
        open_b,
        model::ActiveOn::One,
        model::IndicatorMode::Iff,
        flow_b.ge(4),
    )?;
    m.indicator_with_mode(
        open_c,
        model::ActiveOn::Zero,
        model::IndicatorMode::If,
        flow_c.le(0),
    )?;

    // Open at most 2 facilities and serve total demand >= 11.
    m.cardinality([open_a, open_b, open_c], model::CardinalitySense::AtMost, 2)?;
    m.constrain((flow_a + flow_b + flow_c).ge(11))?;
    m.constrain(flow_a.le(6))?;
    m.constrain(flow_b.le(8))?;
    m.constrain(flow_c.le(7))?;

    m.minimize(10 * open_a + 12 * open_b + 8 * open_c + 2 * flow_a + flow_b + 3 * flow_c)?;

    let built = m.build()?;
    let out = built.solve(&options::Options::default())?;
    check::check_outcome(&built, &out)?;

    let outcome::Outcome::Optimal(opt) = out else {
        return Err(format!("expected optimal facility schedule, got {out:?}").into());
    };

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
    if opt.get(flow_a).is_none_or(|v| v > &exact::Rational::ZERO)
        && opt.get(open_a) != Some(&exact::Rational::ONE)
    {
        return Err("indicator violated on facility A".into());
    }

    Ok(())
}

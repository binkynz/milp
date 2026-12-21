# milp-exact

Internal workspace crate of `milp`; depend on `milp` directly.

By default (`default = []`), `milp-exact` has **zero external dependencies** and provides checked
384-bit (`wide::Wide`) and 3,584-bit (`vast::Vast`) integers, Jebelean exact division
(`integer::{Division, Divisor, Fraction}`), and exact 384-bit rationals (`value::Value`).

Enabling `bigint` adds canonical rationals (`number::Rational`), arbitrary-precision decimals
(`decimal::Decimal`), exact rational/dyadic scaling (`rational`), multi-prime p-adic Dixon
solving (`dixon`), and a unified Dixon-plus-Markowitz sparse exact linear solver (`linear`).

## Example

```rust
use milp_exact::{value, wide};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let val = value::Value::fraction(wide::Wide::from_i128(14), 0, wide::Wide::from_i128(3))
        .ok_or("invalid fraction")?;
    assert_eq!(val.floor(), Some(4));
    assert_eq!(val.ceil(), Some(5));
    Ok(())
}
```

Run the sparse exact linear solver example with `bigint`:

```sh
cargo run -p milp-exact --features bigint --example exact_linear
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

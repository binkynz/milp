# milp-exact

Internal workspace crate of `milp`; depend on `milp` directly.

By default (`default = []`), `milp-exact` has **zero external dependencies** and provides checked
384-bit (`wide::Wide`) and 3,584-bit (`vast::Vast`) integer arithmetic, Jebelean exact division
(`integer::Division`, `integer::Divisor`, `integer::Fraction`), and exact 384-bit rational values
(`value::Value`).

Enabling the optional `bigint` feature adds canonical inline-or-boxed rationals
(`number::Rational`), arbitrary-precision decimal parsing (`decimal::Decimal`), exact
rational/dyadic helpers (`rational`), multi-prime p-adic Dixon linear system solving (`dixon` over
`PRIME = 2^61 - 1` with `SECONDARY_PRIME = 2^61 - 31` fallback, bidirectional Markowitz modular LU
pivoting, relaxed hint-seeded Wang rational reconstruction, and Hadamard-derived adaptive step
ceilings up to `HARD_MAX_STEPS = 8192`), and the unified Dixon-plus-Markowitz sparse exact linear
solver (`linear`, supporting both `DixonPolicy::UnlimitedOnly` and `DixonPolicy::AlwaysFirst`
bounded multi-prime Dixon reconstruction before sparse rational Markowitz fallback).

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

Run the sparse rational Dixon + Markowitz solver example with `bigint` enabled:

```sh
cargo run -p milp-exact --features bigint --example exact_linear
```

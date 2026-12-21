# milp-format

Internal workspace crate of `milp`; depend on `milp` directly.

Provides an exact decimal-preserving `.mps` / `.mps.gz` reader, writer, deterministic `PermuteSeed`
permuter, `RawModel` converter, and direct `Problem` IR lowering (`mps`, preserving `INDICATORS` as
native `Indicator` and binary `SOS` `S1` sets as `Cardinality`), exact rational `.sol`/`.json`
codecs (`sol`), and optional VIPR 1.0 certificate formatting, `ProofDag` export, SHA-256 hashing,
and exact verification (`vipr` feature). Independent of `milp-simplex` and the MIP crates.

Feature split: `default = ["mps"]` (`mps` enables `flate2` for gzip I/O); `--no-default-features
--features vipr` pulls `sha2` without `flate2`.

## Example

```rust
use milp_format::mps;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = "\
NAME          TINY
ROWS
 N  OBJ
 L  R0
COLUMNS
    x0        OBJ       1
    x0        R0        1
RHS
    rhs       R0        4
ENDATA
";
    let parsed = mps::Mps::parse(text)?;
    let problem = mps::to_problem(&parsed)?;
    assert_eq!(problem.columns().len(), 1);
    assert_eq!(problem.constraints().linear_count(), 1);
    Ok(())
}
```

Run the crate examples (`vipr_verify` requires `--features vipr`):

```sh
cargo run -p milp-format --example mps_round_trip
cargo run -p milp-format --features vipr --example vipr_verify
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

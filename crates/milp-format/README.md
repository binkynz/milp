# milp-format

Internal workspace crate of `milp`; depend on `milp` directly.

Provides an exact decimal-preserving MPS reader, writer, deterministic `PermuteSeed` permutation,
`milp_core::raw::RawModel` conversion, and direct `milp_core::problem::Problem` IR lowering
(preserving `INDICATORS` as native `Indicator` and binary `SOS` `S1` sets as `Cardinality`)
(`mps`), exact rational `.sol`, `.sol.gz`, and `.json` primal solution codecs (`sol`), and
optional VIPR 1.0 certificate formatting, `milp_core::proof::vipr::ProofDag` export, SHA-256
hashing, and exact verification behind the `vipr` feature (`vipr`). Independent of `milp-simplex`,
`milp-lp`, `milp-presolve`, `milp-cuts`, and `milp-mip`.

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
    let raw_model = mps::to_raw(&parsed)?;
    assert_eq!(raw_model.columns.len(), 1);
    assert_eq!(raw_model.rows.len(), 1);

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

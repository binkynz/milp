# milp-mip

Internal workspace crate of `milp`; depend on `milp` directly.

Unified, deterministic mixed-integer programming engine over `milp-core`, `milp-exact`, and
`milp-simplex` (`vipr` enables `milp-format` proof export):

- **`policy`, `kernel`, `lp_bridge`:** Validated `MipPolicy` (`#![deny(dead_code)]`), CSR models
  preserving `Indicator`/`Cardinality` constraints, trails, 1-UIP conflicts, sparse propagation,
  12-phase metrics, `DetClock`/`DummyClockGuard` LP bridge, and exact rational completion.
- **`presolve`, `symmetry`, `cuts`:** Six-phase indicator/disjunctive presolve + `Postsolve`/`Replay`,
  tolerance-free bipartite symmetry breaking, and nine exact cut families (`CutLoopController`).
- **`branch`, `heur`, `search`, `cert`:** Hybrid branching, unified ROI `HeurScheduler`,
  barrier-synchronized `LexLevelCoordinator`, and parallel VIPR 1.0 proof stitching (`vipr`).

## Example

```rust
use std::sync::Arc;

use milp_core::{clock, domain};
use milp_core::problem::{builder, constraint, objective};
use milp_mip::{kernel::{model, propagation, structure, trail}, lp_bridge::session, policy};

let mut mb = builder::Builder::new();
let (x, y) = (mb.add_integer(0, 5)?, mb.add_integer(0, 5)?);
mb.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(3), constraint::Origin::Model(constraint::Tag::new(0)))?;
mb.add_level(objective::Sense::Minimize, vec![(x, 2), (y, 5)], 0_i64, objective::HoldRule::exact())?;

let pol = policy::MipPolicy::default();
let km = Arc::new(model::Model::from_problem(&mb.build()?)?);
let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
let st = structure::Structure::extract_from_model(&km, &mut clk);
let _ = propagation::Propagation::new(Arc::clone(&km)).propagate(&mut trail::Trail::from_model(&km), &st, objective::LevelId::new(0), None, &mut clk);

let mut lp = session::LpSession::from_kernel_model(&km, pol.lp_bridge)?;
assert!(matches!(lp.solve(session::LpRequest::from_policy(&pol.lp_bridge), None, &mut clk)?, session::LpOutcome::Optimal { .. }));
# Ok::<(), Box<dyn std::error::Error>>(())
```

Run the crate example with `cargo run -p milp-mip --all-features --example solve_levels`.

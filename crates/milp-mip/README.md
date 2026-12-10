# milp-mip

Unified, deterministic mixed-integer linear programming crate consolidating
policy configuration (`policy`), the constraint-programming kernel (`kernel`),
dual simplex LP bridging (`lp_bridge`), and extension surfaces for presolve,
symmetry breaking, cutting planes, and proof certification.

## Subsystems

- `policy`: Validated `MipPolicy` composed of `PresolvePolicy`,
  `SymmetryPolicy`, `CutsPolicy`, `LpBridgePolicy`, `CertPolicy`, `KernelPolicy`,
  and `ExecutionPolicy` with bounded checked newtypes and smooth `DetClock`
  budgets.
- `kernel` (`kernel/{model, trail, conflict, propagation, structure, metrics}`):
  Exact `i128`/CSR working models preserving linear rows alongside native
  `Indicator` and `Cardinality` constraints, reversible bound trails, indexed
  conflict clause store with global unit promotion and 1-UIP resolution helpers,
  bipartite structural graphs, sparse activity propagation, and 11-phase metrics.
- `lp_bridge` (`lp_bridge/{session, basis, completion, verify, row_scale, direct}`):
  Incremental wrapper over `milp_simplex::session::Session` using unified
  `DetClock` and `DummyClockGuard` isolation, honoring `SteeringOnly` vs. exact
  `safe_direct()` bound contracts, exact rational continuous completion, and
  non-dropping auxiliary settlement transfer.
- `presolve`, `symmetry`, `cuts`, `cert`: Subsystem boundaries integrating with
  the unified policy, kernel, and LP bridge contracts.

## Example

```rust
use std::sync::Arc;

use milp_core::{clock, domain};
use milp_core::problem::{builder, constraint, objective};
use milp_mip::kernel::{model, propagation, structure, trail};
use milp_mip::lp_bridge::session;
use milp_mip::policy;

let mut mb = builder::Builder::new();
let x = mb.add_integer(0, 5)?;
let y = mb.add_integer(0, 5)?;
mb.add_linear_domain(
    vec![(x, 1), (y, 1)],
    domain::Range::AtLeast(3),
    constraint::Origin::Model(constraint::Tag::new(0)),
)?;
mb.add_level(
    objective::Sense::Minimize,
    vec![(x, 2), (y, 5)],
    0_i64,
    objective::HoldRule::exact(),
)?;
let prob = mb.build()?;

let pol = policy::MipPolicy::default();
pol.validate()?;

let km = Arc::new(model::Model::from_problem(&prob)?);
let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
let st = structure::Structure::extract_from_model(&km, &mut clk);
let mut tr = trail::Trail::from_model(&km);
let mut prop = propagation::Propagation::new(Arc::clone(&km));
let _ = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);

let mut lp = session::LpSession::from_kernel_model(&km, pol.lp_bridge)?;
let outcome = lp.solve(session::LpRequest::from_policy(&pol.lp_bridge), None, &mut clk)?;
assert!(matches!(outcome, session::LpOutcome::Optimal { .. }));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Runnable Example

```sh
cargo run -p milp-mip --all-features --example solve_levels
```

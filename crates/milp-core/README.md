# milp-core

Internal workspace crate of `milp`; depend on `milp` directly.

Under zero-`bigint` default features (`default = []`, zero `num-bigint`, `milp-simplex`, or
`milp-format` dependencies), `milp-core` provides pure backend-free domain bounds (`domain`), dense
typed-key tables (`index`), invariant errors (`invariant`), lightweight row origin identifiers
(`row_origin`), worker-local deterministic work clocks (`clock`: `WorkClock`, `ClockView`,
`ClockFrame`, `GlobalClock`, `DeterministicRng`, `CancelToken`), and bounded caller-owned
execution pools (`exec`: `Execution`, `ThreadPool`, `ThreadPoolConfig`, `WorkerCount`, `SolveId`).

Enabling the optional `bigint` feature adds unscaled exact-decimal intermediate representation
(`raw`), exact rational scaling and lossless rescaling (`scale`), canonical exact integer-data MIP
problem representation (`model`), coordinate spaces and validity regions (`space`), exact proof
objects (`certificate`), and independent rational verification (`check`).

## Example

```rust
use milp_core::{clock, exec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let weights = clock::FamilyWeights::uniform();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(exec::WorkerCount::new(2)?))?;
    let solve = pool.next_solve_id();
    let totals = pool.execute_epoch(solve, exec::WorkerCount::new(2)?, None, move |worker| {
        let mut local = clock::WorkClock::new(worker, weights);
        let mut frame = local.push_frame(1_000);
        frame.record(clock::CounterFamily::Engine, 16);
        let _spent = frame.finish();
        local.spent_raw()
    })?;
    assert_eq!(totals, vec![16, 16]);
    Ok(())
}
```

Run the scaling and exact verification example with `bigint` enabled:

```sh
cargo run -p milp-core --features bigint --example clock_and_scale
```

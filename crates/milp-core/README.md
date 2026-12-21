# milp-core

Internal workspace crate of `milp`; depend on `milp` directly.

Under zero-`bigint` defaults (`default = []`, zero `num-bigint`/`milp-simplex`/`milp-format`),
`milp-core` provides domain bounds (`domain`), dense typed-key tables (`index`), invariant errors
(`invariant`), row origins (`row_origin`), shared checked utilities (`util`), deterministic work
clocks (`clock`: `DetClock` at `2^20` sub-ticks per coarse tick and `1 WorkUnit = 1,024` sub-ticks,
`QuantizedCap`, `ClockFrame`, `DummyClockGuard`, `GlobalClock`), and bounded execution pools
(`exec::ThreadPool`).

Enabling `bigint` adds unscaled decimal IR (`raw`), exact rational scaling (`scale`), canonical
immutable `Problem` IR (`problem` with native linear, `Indicator`, and `Cardinality` rows),
coordinate spaces (`space`), exact proofs (`proof`), and independent checking (`check`).

## Example

```rust
use milp_core::{clock, exec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let weights = clock::FamilyWeights::uniform();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(exec::WorkerCount::new(2)?))?;
    let solve = pool.next_solve_id();
    let totals = pool.execute_epoch(solve, exec::WorkerCount::new(2)?, None, move |worker| {
        let mut local = clock::DetClock::new(worker, weights);
        let mut frame = local.push_frame(clock::QuantizedCap::from_ticks(1_000));
        frame.record(clock::CounterFamily::Engine, 16);
        let _ = frame.finish();
        local.spent_sub_ticks()
    })?;
    assert_eq!(totals, vec![16 * 1_024, 16 * 1_024]);
    Ok(())
}
```

Run the problem IR and clock example with `bigint`:

```sh
cargo run -p milp-core --features bigint --example problem_and_clock
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

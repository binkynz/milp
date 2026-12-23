//! Canonical wave dispatch of indexed root tasks whose results count only up to the first stopped
//! worker.

use std::sync::Arc;

use milp_core::{clock, exec};

use crate::{self as search, worker_budget};

/// Indexed tasks of one batch in canonical `WorkerId` order.
pub(crate) struct WaveSpec<'a> {
    pub(crate) execution: &'a exec::Execution,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) planned_caps: &'a [u64],
    pub(crate) global_rem: Option<u64>,
}

/// What the batch does after one output is settled.
pub(crate) enum WaveStep {
    /// Goes on with the work left behind the settled output (`None`: unlimited).
    Continue(Option<u64>),
    /// Drops every later output and starts no further wave.
    Stop,
}

/// Runs `spec.planned_caps.len()` indexed tasks in waves whose stop caps follow
/// [`worker_budget::next_wave_stop_caps`], and hands their outputs to `settle` in `WorkerId`
/// order up to and including the first stopped one. Returns `true` when all were settled
/// without a stop.
///
/// Whenever a worker stops at a wave stop cap strictly smaller than the serial remaining budget
/// left by the unstopped prefix ahead of it, that stopped attempt (and every worker after it in
/// the wave) is dropped and the worker is re-run alone with the exact remaining budget.
pub(crate) fn run_waves<T, F>(
    spec: WaveSpec<'_>,
    run_worker: Arc<F>,
    info: impl Fn(&T) -> (clock::WorkerId, bool),
    mut settle: impl FnMut(T) -> Result<WaveStep, search::SearchError>,
) -> Result<bool, search::SearchError>
where
    T: Send + 'static,
    F: Fn(clock::WorkerId, Option<u64>) -> Result<T, search::SearchError> + Send + Sync + 'static,
{
    let workers = spec.planned_caps.len();
    let mut settled = 0_usize;
    let mut wave_rem = spec.global_rem;
    let mut retry_lone = false;

    while settled < workers {
        let first = settled;
        let first_id = u16::try_from(first).unwrap_or(u16::MAX);
        let wave = if retry_lone {
            vec![wave_rem]
        } else {
            worker_budget::next_wave_stop_caps(
                spec.planned_caps.get(first..).unwrap_or_default(),
                wave_rem,
            )
        };
        retry_lone = false;
        let run = Arc::clone(&run_worker);
        let wave_caps = wave.clone();
        let raw_res = spec.execution.execute_epoch(
            search::next_solve_id(spec.execution),
            spec.cancel,
            move |slot| {
                let stop = wave_caps.get(slot.index()).copied()?;
                Some(run(
                    clock::WorkerId::new(slot.get().saturating_add(first_id)),
                    stop,
                ))
            },
        );
        let mut outputs = match raw_res {
            Ok(list) => list.into_iter().flatten().collect::<Result<Vec<_>, _>>()?,
            Err(exec::ExecError::Cancelled { .. }) => Vec::new(),
            Err(source) => return Err(search::SearchError::Exec { source }),
        };
        if outputs.is_empty() {
            return Ok(false);
        }
        outputs.sort_by_key(|w| info(w).0);
        for w in outputs {
            let (wid, stopped) = info(&w);
            let stop_cap = wid
                .index()
                .checked_sub(first)
                .and_then(|slot_idx| wave.get(slot_idx))
                .copied()
                .flatten();
            if stopped
                && let (Some(actual_rem), Some(cap)) = (wave_rem, stop_cap)
                && actual_rem > cap
            {
                // Earlier workers finished below their planned caps, so this worker's wave stop
                // cap was strictly smaller than the serial remaining budget. Drop this stopped
                // attempt and re-run it alone with the exact remaining budget.
                retry_lone = true;
                break;
            }
            let step = settle(w)?;
            settled = settled.saturating_add(1);
            match step {
                WaveStep::Continue(rem) if !stopped => wave_rem = rem,
                WaveStep::Continue(_) | WaveStep::Stop => return Ok(false),
            }
            if wave_rem == Some(0) {
                return Ok(settled >= workers);
            }
        }
    }

    Ok(true)
}

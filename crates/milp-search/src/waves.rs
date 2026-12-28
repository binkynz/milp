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
    /// Whether the wave's leading worker (`wid.index() == first`) may be dropped and re-run alone
    /// when its cap differs from `wave_rem`. Set `false` when worker 0 owns single-use live state
    /// (such as a paused primary LP race) that must not be discarded by a lone retry.
    pub(crate) retry_first: bool,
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
/// `info` reports each output's id, spent work, and whether a stop cap ended it. A wave plans stop
/// caps before the work of the workers ahead is known. A worker that stopped under a cap other
/// than the budget really left to it, or that spent more than that budget, is dropped with every
/// worker after it in the wave and re-run alone with the exact remaining budget (unless it is the
/// wave's leading worker and `spec.retry_first` is `false`). A worker planned without work never
/// counts as stopped.
pub(crate) fn run_waves<T, F>(
    spec: WaveSpec<'_>,
    run_worker: Arc<F>,
    info: impl Fn(&T) -> (clock::WorkerId, u64, bool),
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
            spec.execution.next_solve_id(),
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
            let (wid, spent, stopped) = info(&w);
            // A worker planned without work had none to be cut off from.
            let stopped = stopped && spec.planned_caps.get(wid.index()) != Some(&0);
            let stop_cap = wid
                .index()
                .checked_sub(first)
                .and_then(|slot_idx| wave.get(slot_idx))
                .copied()
                .flatten();
            if (spec.retry_first || wid.index() > first)
                && let (Some(actual_rem), Some(cap)) = (wave_rem, stop_cap)
                && cap != actual_rem
                && (stopped || spent > actual_rem)
            {
                // The workers ahead spent more or less than planned, so this cap was not the
                // serial remaining budget and the attempt ended early or ran past the limit.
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

#[cfg(test)]
mod tests {
    use std::sync::{self, Arc};

    use milp_core::{clock, exec};

    /// Settled `(worker, spent, stopped)` outputs of two workers of 10 units each planned, where
    /// settling worker 0 costs `settle_cost` more.
    fn settled_outputs(limit: u64, settle_cost: u64) -> (Vec<(usize, u64, bool)>, bool) {
        let workers = exec::WorkerCount::new(2).expect("worker count");
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).expect("pool");
        let execution = exec::Execution::Pool { pool, workers };
        let mut rem = limit;
        let mut settled = Vec::new();
        let all_ran = super::run_waves(
            super::WaveSpec {
                execution: &execution,
                cancel: None,
                planned_caps: &[10, 10],
                global_rem: Some(limit),
                retry_first: true,
            },
            Arc::new(|wid: clock::WorkerId, stop_cap: Option<u64>| {
                let spent = stop_cap.map_or(10, |cap| cap.min(10));
                Ok((wid, spent, spent < 10))
            }),
            |w| *w,
            |(wid, spent, stopped)| {
                let extra = if wid.index() == 0 { settle_cost } else { 0 };
                rem = rem.saturating_sub(spent.saturating_add(extra));
                settled.push((wid.index(), spent, stopped));
                Ok(super::WaveStep::Continue(Some(rem)))
            },
        )
        .expect("waves run");
        (settled, all_ran)
    }

    #[test]
    fn worker_planned_without_work_neither_reruns_nor_ends_the_batch() {
        let workers = exec::WorkerCount::new(3).expect("worker count");
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).expect("pool");
        let execution = exec::Execution::Pool { pool, workers };
        let runs = Arc::new(sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&runs);
        let mut settled = Vec::new();
        let all_ran = super::run_waves(
            super::WaveSpec {
                execution: &execution,
                cancel: None,
                planned_caps: &[10, 0, 10],
                global_rem: Some(40),
                retry_first: true,
            },
            Arc::new(move |wid: clock::WorkerId, stop_cap: Option<u64>| {
                seen.lock().expect("runs").push(wid.index());
                let spent = stop_cap.map_or(0, |cap| cap.min(10));
                // An empty frame expires at once, so the idle worker reports a stop.
                Ok((wid, spent, stop_cap == Some(0)))
            }),
            |w| *w,
            |(wid, _, _)| {
                settled.push(wid.index());
                Ok(super::WaveStep::Continue(Some(30)))
            },
        )
        .expect("waves run");

        assert!(all_ran);
        assert_eq!(settled, vec![0, 1, 2]);
        let mut runs = runs.lock().expect("runs").clone();
        runs.sort_unstable();
        assert_eq!(runs, vec![0, 1, 2]);
    }

    #[test]
    fn worker_that_outran_the_budget_left_to_it_is_rerun_within_that_budget() {
        // Both plans fit into 20, but settling worker 0 leaves worker 1 only 5 of its 10.
        assert_eq!(
            settled_outputs(20, 5),
            (vec![(0, 10, false), (1, 5, true)], false)
        );
        // With enough left behind worker 0, the first attempt stands.
        let whole = vec![(0, 10, false), (1, 10, false)];
        assert_eq!(settled_outputs(20, 0), (whole.clone(), true));
        assert_eq!(settled_outputs(40, 5), (whole, true));
    }

    #[test]
    fn leading_worker_retries_only_when_retry_first_is_enabled() {
        let run_case = |retry_first: bool| {
            let workers = exec::WorkerCount::new(2).expect("worker count");
            let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).expect("pool");
            let execution = exec::Execution::Pool { pool, workers };
            let attempts = Arc::new(sync::Mutex::new(Vec::new()));
            let seen = Arc::clone(&attempts);
            let mut settled = Vec::new();
            let all_ran = super::run_waves(
                super::WaveSpec {
                    execution: &execution,
                    cancel: None,
                    planned_caps: &[10, 10],
                    global_rem: Some(25),
                    retry_first,
                },
                Arc::new(move |wid: clock::WorkerId, stop_cap: Option<u64>| {
                    let is_first_attempt = {
                        let mut log = seen.lock().expect("attempts");
                        log.push((wid.index(), stop_cap));
                        log.iter().filter(|&&(id, _)| id == wid.index()).count() == 1
                    };
                    // Wave 0 gives worker 0 cap=13 (< global_rem=25). On its first attempt, worker 0
                    // reports a stop under that cap; on a lone retry it receives cap=25 and finishes.
                    let stopped = wid.index() == 0 && is_first_attempt && stop_cap != Some(25);
                    let spent = 10;
                    Ok((wid, spent, stopped))
                }),
                |w| *w,
                |(wid, _, stopped)| {
                    settled.push((wid.index(), stopped));
                    Ok(super::WaveStep::Continue(Some(15)))
                },
            )
            .expect("waves run");
            let w0_caps: Vec<Option<u64>> = attempts
                .lock()
                .expect("attempts")
                .iter()
                .filter(|&&(id, _)| id == 0)
                .map(|&(_, cap)| cap)
                .collect();
            (w0_caps, settled, all_ran)
        };

        // Stage 4 (`retry_first = true`): worker 0 is dropped and retried alone with full `25`.
        assert_eq!(
            run_case(true),
            (vec![Some(13), Some(25)], vec![(0, false), (1, false)], true)
        );
        // `par_root` with single-use `resume_lp` (`retry_first = false`): worker 0 is settled once.
        assert_eq!(run_case(false), (vec![Some(13)], vec![(0, true)], false));
    }
}

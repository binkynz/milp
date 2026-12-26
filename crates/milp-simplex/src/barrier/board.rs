//! Where a worker of a running epoch has its work shared by those that have none left.
//!
//! Epochs do not nest, so a worker in need of others cannot start one. The idle workers of its own
//! epoch wait at a board instead, until it posts a task there or closes the board. The one that
//! posts does whatever nobody has come for, and waits only for workers that are at the task
//! already, so it gets on however few of them there are.

use std::fmt;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use milp_core::{exec, util};

use crate::session;

const SITE: &&str = &"barrier::board";

type Task = Arc<dyn Fn() + Send + Sync>;

/// Who shares the work of a solve.
#[derive(Clone, Debug)]
pub(crate) enum Hands {
    /// The workers of an epoch of its own for every task. A pool must not be the one the caller is
    /// running an epoch on.
    Epochs(exec::Execution),
    /// Those waiting at the board, at most so many together with the solve itself.
    Waiting(Arc<Board>, exec::WorkerCount),
}

impl Hands {
    /// How many can work side by side at the most.
    pub(super) fn most(&self) -> exec::WorkerCount {
        match self {
            Hands::Epochs(execution) => execution.workers(),
            Hands::Waiting(_, workers) => *workers,
        }
    }

    /// Whether anyone would share a task posted now.
    pub(super) fn any(&self) -> bool {
        match self {
            Hands::Epochs(execution) => {
                execution.sub_executor(execution.workers()).workers() > exec::WorkerCount::ONE
            }
            Hands::Waiting(board, _) => board.idle(),
        }
    }

    /// Runs `task` on this thread and on all that come to share it, and returns once all of them
    /// are done with it and have let go of it.
    pub(super) fn run(
        &self,
        task: impl Fn() + Send + Sync + 'static,
    ) -> Result<(), session::InvariantError> {
        match self {
            Hands::Epochs(execution) => execution
                .sub_executor(execution.workers())
                .execute_epoch(execution.next_solve_id(), None, move |_| task())
                .map(|_| ())
                .map_err(|error| session::InvariantError::epoch(&error)),
            Hands::Waiting(board, _) => board.share(Arc::new(task)),
        }
    }
}

/// The meeting point of one worker with work to share and those without any.
#[derive(Default)]
pub(crate) struct Board {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    open: bool,
    task: Option<Task>,
    // Tasks posted so far.
    posted: u64,
    idle: usize,
    busy: usize,
    // Whether a worker panicked at the current task.
    failed: bool,
}

impl fmt::Debug for Board {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Board").finish_non_exhaustive()
    }
}

impl Board {
    /// Has the workers that come from now on wait for tasks.
    pub(crate) fn open(&self) {
        util::lock_unpoisoned(&self.state).open = true;
    }

    /// Sends everyone away once the guard is dropped, by a panic too.
    pub(crate) fn closing(&self) -> Closing<'_> {
        Closing { board: self }
    }

    /// Shares the tasks posted until the board closes, which it must be sure to do.
    pub(crate) fn help(&self) {
        let mut state = util::lock_unpoisoned(&self.state);
        let mut taken = state.posted;
        // One that comes while a task is up can still share it.
        if state.task.is_some() {
            taken = taken.wrapping_sub(1);
        }
        state.idle += 1;
        while state.open {
            match &state.task {
                Some(task) if state.posted != taken => {
                    let task = Arc::clone(task);
                    taken = state.posted;
                    state.idle -= 1;
                    state.busy += 1;
                    drop(state);
                    self.attend(task);
                    state = util::lock_unpoisoned(&self.state);
                    state.idle += 1;
                }
                _ => {
                    state = self
                        .changed
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        state.idle -= 1;
    }

    fn idle(&self) -> bool {
        util::lock_unpoisoned(&self.state).idle > 0
    }

    // Lets go of the task before it counts itself out, so that whoever posted it holds the last.
    fn attend(&self, task: Task) {
        let _leaving = Leaving { board: self };
        let task = task;
        task();
        drop(task);
    }

    fn share(&self, task: Task) -> Result<(), session::InvariantError> {
        {
            let mut state = util::lock_unpoisoned(&self.state);
            state.task = Some(Arc::clone(&task));
            state.posted = state.posted.wrapping_add(1);
            state.failed = false;
        }
        self.changed.notify_all();
        let withdrawing = Withdrawing { board: self };
        task();
        drop(task);
        drop(withdrawing);

        if util::lock_unpoisoned(&self.state).failed {
            return Err(session::InvariantError { at: SITE });
        }
        Ok(())
    }
}

/// Closes a [`Board`] when dropped.
pub(crate) struct Closing<'a> {
    board: &'a Board,
}

impl Drop for Closing<'_> {
    fn drop(&mut self) {
        util::lock_unpoisoned(&self.board.state).open = false;
        self.board.changed.notify_all();
    }
}

// Counts a worker out of the task it shares.
struct Leaving<'a> {
    board: &'a Board,
}

impl Drop for Leaving<'_> {
    fn drop(&mut self) {
        let mut state = util::lock_unpoisoned(&self.board.state);
        state.busy -= 1;
        state.failed |= std::thread::panicking();
        drop(state);
        self.board.changed.notify_all();
    }
}

// Takes the task off the board and waits for those still at it.
struct Withdrawing<'a> {
    board: &'a Board,
}

impl Drop for Withdrawing<'_> {
    fn drop(&mut self) {
        let mut state = util::lock_unpoisoned(&self.board.state);
        state.task = None;
        while state.busy > 0 {
            state = self
                .board
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;

    use milp_core::exec;

    use crate::barrier::{board, fixture};

    fn hands(board: &Arc<board::Board>) -> board::Hands {
        board::Hands::Waiting(Arc::clone(board), exec::WorkerCount::new(8).unwrap())
    }

    // The task ends only once everyone is at it.
    #[test]
    fn all_that_wait_share_every_task_and_let_go_of_it() {
        for count in 0..5 {
            let ((), panicked) = fixture::beside(count, |board| {
                for _ in 0..50 {
                    let met = Arc::new((Barrier::new(count + 1), AtomicUsize::new(0)));
                    let own = Arc::clone(&met);
                    hands(board)
                        .run(move || {
                            own.0.wait();
                            own.1.fetch_add(1, Ordering::Relaxed);
                        })
                        .unwrap();
                    let (_, seen) = Arc::into_inner(met).expect("nobody holds the task");
                    assert_eq!(seen.into_inner(), count + 1);
                }
            });
            assert_eq!(panicked, 0);
        }
    }

    #[test]
    fn a_panic_in_an_epoch_is_told_apart_from_a_broken_board() {
        let workers = exec::WorkerCount::new(2).unwrap();
        let hands = board::Hands::Epochs(exec::Execution::Dedicated(workers));
        let fault = hands.run(|| panic!("a task's fault")).unwrap_err();
        assert_eq!(fault.at(), "epoch: a worker panicked");
        assert_eq!(hands.run(|| {}), Ok(()));
    }

    #[test]
    fn a_panic_of_a_helper_is_an_error_and_holds_nobody_up() {
        let (result, panicked) = fixture::beside(2, |board| {
            let turn = Barrier::new(3);
            let caller = thread::current().id();
            let shared = hands(board).run(move || {
                turn.wait();
                assert_eq!(thread::current().id(), caller, "a helper");
            });
            // Nobody is left, and the next task is as good as any.
            (shared.is_err(), hands(board).any(), hands(board).run(|| {}))
        });

        assert_eq!(result, (true, false, Ok(())));
        assert_eq!(panicked, 2);
    }

    #[test]
    fn a_panic_of_the_one_that_posts_sends_everyone_away() {
        let (result, panicked) = fixture::beside(3, |board| {
            let caller = thread::current().id();
            panic::catch_unwind(AssertUnwindSafe(|| {
                let _closing = board.closing();
                hands(board).run(move || assert_ne!(thread::current().id(), caller, "own"))
            }))
        });

        assert!(result.is_err());
        assert_eq!(panicked, 0);
    }

    #[test]
    fn nobody_waits_at_a_closed_board() {
        let board = Arc::new(board::Board::default());
        board.help();
        board.open();
        drop(board.closing());
        board.help();

        assert!(!hands(&board).any());
        assert_eq!(hands(&board).run(|| {}), Ok(()));
    }
}

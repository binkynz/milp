//! Pre-search exact/bound pass executed before opening portfolio members at a level.

use milp_core::control::{self, job, schedule, tally, work};
use milp_core::invariant;
use milp_core::model::level;
use milp_core::space::method as core_method;
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, record};

use crate::ledger::{self, kept};
use crate::member::{self, blocks, first_point};
use crate::portfolio::method;
use crate::portfolio::{self, run};
use crate::state;

/// Result of opening a case's level before its first turn.
pub enum Opened {
    /// Pre-search closed the level or hit a terminal stop before portfolio members opened.
    Ended(portfolio::Ended),
    /// Pre-search ran and left the level open; portfolio members have been opened in `Run`.
    Ran(run::Run),
    /// Pre-search was skipped; portfolio members have been opened in `Run`.
    Ready(run::Run),
}

// What running the dedicated pre-search pass did for the current `(level, holds)`.
pub(crate) enum Outcome {
    Skipped,
    Ran,
    Ended(portfolio::Ended),
}

// Dedicated pre-search exact/bound pass owned by `lex::case::Case`, tracking the last
// `(level, holds)` it completed so `Entry::Again` retries never re-enter it.
pub(crate) struct PreSearch<'p, A: acceptor::Acceptor> {
    blocks: Option<blocks::Blocks<'p, A>>,
    ran: Option<LevelKey>,
}

impl<'p, A> PreSearch<'p, A>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
{
    pub(crate) fn new(blocks: Option<blocks::Blocks<'p, A>>) -> PreSearch<'p, A> {
        PreSearch { blocks, ran: None }
    }

    // Runs the dedicated pre-search exact/bound pass (and bounded LP-free start on large models)
    // once per `(level, holds)` when not halted and the level is still open.
    pub(crate) fn run<D>(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        first: &mut first_point::FirstPoint<'p, A, D>,
        budget: work::Units,
    ) -> Result<Outcome, invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        if let Some(ended) = Self::halted(state, control::Point::Level) {
            return Ok(Outcome::Ended(ended));
        }
        if state.reading().closed() == state::Closure::Closed {
            return Ok(Outcome::Skipped);
        }
        let blocks_outcome = self.run_blocks(state, budget)?;
        if let Outcome::Ended(ended) = blocks_outcome {
            return Ok(Outcome::Ended(ended));
        }
        if state.reading().closed() == state::Closure::Closed || state.incumbent().is_some() {
            return Ok(blocks_outcome);
        }
        let pre_lp_ran = first.run_pre_lp(state, budget)?;
        if let Some(ended) = Self::halted(state, control::Point::Level) {
            return Ok(Outcome::Ended(ended));
        }

        Ok(match (blocks_outcome, pre_lp_ran) {
            (Outcome::Ran, _) | (_, true) => Outcome::Ran,
            _ => Outcome::Skipped,
        })
    }

    fn run_blocks<D>(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        budget: work::Units,
    ) -> Result<Outcome, invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        let key = LevelKey {
            level: state.level().id(),
            holds: state.held().len(),
        };
        if self.ran == Some(key) {
            return Ok(Outcome::Skipped);
        }
        let Some(blocks) = self.blocks.as_mut() else {
            return Ok(Outcome::Skipped);
        };
        state.advancing(method::Kind::Blocks);
        let read = member::Member::open(blocks, state)?;
        if read.get() > 0 {
            state.charge(read);
        }
        let level = state.level().id();
        let applicability = member::Member::<kept::Kept<D>>::applicability(blocks, level);
        tracing::debug!(
            method = ?method::Kind::Blocks,
            level = level.get(),
            applicability = ?applicability,
            "applicability"
        );
        match applicability {
            core_method::Applicability::Blocked(_) | core_method::Applicability::Unsuited => {
                self.ran = Some(key);
                return Ok(Outcome::Skipped);
            }
            core_method::Applicability::BoundOnly
                if state.reading().standing() == schedule::Standing::Tied =>
            {
                return Ok(Outcome::Skipped);
            }
            core_method::Applicability::Exact | core_method::Applicability::BoundOnly => {}
        }

        let span = tracing::info_span!(
            "pre_search",
            method = ?method::Kind::Blocks,
            level = level.get(),
            spent = tracing::field::Empty,
        );
        let progress = span.in_scope(|| blocks.run_pass(state))?;
        let (spent, apart, stopped) = match progress {
            core_method::Progress::Finished { spent, apart } => {
                if budget.get() == 0 {
                    record::Recorder::count(state.domain_mut(), tally::Tally::charged(spent));
                }
                (spent, apart, None)
            }
            core_method::Progress::Working { spent, apart, .. } => (spent, apart, None),
            core_method::Progress::Stopped {
                spent,
                apart,
                cause,
            } => (spent, apart, Some(portfolio::Ended::of(cause))),
        };
        state.charge(spent);
        let ended = stopped.or_else(|| Self::halted(state, control::Point::Level));
        state.set_aside(apart);
        span.record("spent", spent.get());
        if let Some(ended) = ended {
            return Ok(Outcome::Ended(ended));
        }

        let closed = member::Member::close(blocks, state)?;
        if closed.get() > 0 {
            state.charge(closed);
        }
        member::Member::retire(blocks, state);
        self.ran = Some(key);

        Ok(Outcome::Ran)
    }

    fn halted<D: ledger::Hook>(
        state: &state::MipState<kept::Kept<D>>,
        point: control::Point,
    ) -> Option<portfolio::Ended> {
        match state.job()?.at(point) {
            job::Verdict::Go => None,
            job::Verdict::Stop(cause) => Some(portfolio::Ended::of(cause)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LevelKey {
    level: level::Id,
    holds: usize,
}

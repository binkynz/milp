//! Session component wrapping a single lexicographic [`case::Case`].

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::invariant;
use milp_core::model::{level, value};
use milp_core::space::{self, acceptor, hold};

use crate::ledger::{self, kept};
use crate::lex::levels;
use crate::lex::{self, case, polished};
use crate::member;
use crate::portfolio;
use crate::portfolio::{method, schedule};
use crate::state;

/// Parameters handed to a component for one level run pass.
#[derive(Clone, Copy, Debug)]
pub struct RunRequest {
    /// Target level id and position.
    pub level: level::View,
    /// Weighted portfolio schedule for the pass.
    pub schedule: schedule::Weighted,
    /// Work budget allotted to this component.
    pub budget: work::Units,
    /// Optional tie-search work allowance.
    pub allowance: Option<work::Units>,
    /// Whether this pass enters the level fresh or retries for an incumbent.
    pub entry: lex::Entry,
}

/// One independent component in a lexicographic session, wrapping a single [`case::Case`].
pub struct Component<'p, A: acceptor::Acceptor, D: ledger::Hook> {
    case: Box<case::Case<'p, A, D>>,
}

impl<'p, A: acceptor::Acceptor, D: ledger::Hook> Component<'p, A, D> {
    /// Wraps `case` as a session component.
    pub fn new(case: case::Case<'p, A, D>) -> Component<'p, A, D> {
        Component {
            case: Box::new(case),
        }
    }

    /// Returns a reference to the underlying [`case::Case`].
    pub fn case(&self) -> &case::Case<'p, A, D> {
        &self.case
    }

    /// Returns a mutable reference to the underlying [`case::Case`].
    pub fn case_mut(&mut self) -> &mut case::Case<'p, A, D> {
        &mut self.case
    }

    /// Unwraps and returns the underlying [`case::Case`].
    pub fn into_case(self) -> case::Case<'p, A, D> {
        *self.case
    }
}

impl<'p, A, D> Component<'p, A, D>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
    D: ledger::Hook<Witness = A::Witness>,
{
    /// Returns this component's shared state for tracing and reporting.
    pub fn states(&self) -> Vec<&state::MipState<kept::Kept<D>>> {
        vec![self.case.shared()]
    }

    /// Returns this component's budget weight.
    pub fn lines(&self) -> u64 {
        self.case.lines()
    }

    /// Returns this component's current best incumbent, if any.
    pub fn incumbent(&self) -> Option<&state::Incumbent<D::Witness, D::Rank>> {
        self.case.shared().incumbent()
    }

    /// Returns this component's incumbent value in the minimized sense, if any.
    pub fn value(&self) -> Option<value::Value> {
        let shared = self.case.shared();

        Some(ledger::Hook::value(
            shared.domain().hook(),
            shared.incumbent()?.rank(),
        ))
    }

    /// Returns whether this component's incumbent participates in `Max` level combination.
    pub fn participation(&self) -> Option<levels::Participation> {
        let shared = self.case.shared();

        Some(ledger::Hook::participation(
            shared.domain().hook(),
            shared.incumbent()?.witness(),
        ))
    }

    /// Returns this component's proven lower bound at the active level, if any.
    pub fn bound(&self) -> Option<proof::Proven> {
        self.case.shared().bound()
    }

    /// Returns this component's level closure reading.
    pub fn reading(&self) -> state::Reading {
        self.case.shared().reading()
    }

    /// Returns this component's tie-order verdict.
    pub fn ties(&self) -> state::Ties {
        self.case.shared().ties()
    }

    /// Returns total deterministic work spent by this component.
    pub fn spent(&self) -> work::Units {
        self.case.shared().spent()
    }

    /// Returns the portion of spent work set aside by members.
    pub fn apart(&self) -> work::Units {
        self.case.shared().apart()
    }

    /// Returns the portion of set-aside work charged past every share.
    pub fn past(&self) -> work::Units {
        self.case.shared().past()
    }

    /// Returns the method kind that found the current incumbent, if any.
    pub fn found_by(&self) -> Option<method::Kind> {
        self.case.shared().found_by()
    }

    /// Runs one level pass described by `request`.
    pub fn run<W: lex::Observer<D>>(
        &mut self,
        request: RunRequest,
        watch: Option<&mut W>,
    ) -> Result<portfolio::Ended, invariant::Error> {
        let watch = watch.map(|watch| watch as &mut dyn lex::Observer<D>);

        self.case.run(
            request.level,
            request.schedule,
            request.budget,
            request.allowance,
            request.entry,
            watch,
        )
    }

    /// Runs rescue construction if lacking an incumbent, returning work spent.
    pub fn seed(&mut self, left: work::Units) -> Result<work::Units, invariant::Error> {
        self.case.seed(left)
    }

    /// Offers held closing trial points with zero work cost.
    pub fn release(&mut self) -> Result<(), invariant::Error> {
        self.case.release()
    }

    /// Runs the pre-retry construction trial, returning work spent and whether a closing point was found.
    pub fn probe(
        &mut self,
        left: work::Units,
        offer: member::ProbeOffer,
        then: Option<level::Id>,
    ) -> Result<(work::Units, member::Trial), invariant::Error> {
        let bound = self.case.shared().bound();

        self.case.probe(left, bound, offer, then)
    }

    /// Runs post-member polish passes, returning in-budget and past-share work.
    pub fn polish(
        &mut self,
        left: work::Units,
        beyond: work::Units,
    ) -> Result<polished::Polished, invariant::Error> {
        self.case.polish(left, beyond)
    }

    /// Updates the remaining past-share work allowance visible to this component.
    pub fn allow_past(&mut self, beyond: Option<work::Units>) {
        self.case.shared_mut().allow_past(beyond);
    }

    /// Records wall-clock timing metadata on this component's ledger.
    pub fn time(&mut self, timing: ledger::Timing) {
        self.case.time(timing);
    }

    /// Installs a hold limit on `level` for this component.
    pub fn hold(&mut self, limit: value::Value, level: level::Id) {
        self.case.hold(limit, level);
    }
}

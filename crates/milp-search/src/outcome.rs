//! Search status enums, level/solve outcomes, observer events, and error types.

use thiserror::Error;

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::{clock, exec, invariant, problem, proof};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{estimate, metrics, model};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;
use milp_presolve::record as presolve_record;
use milp_sym as symmetry;

use crate::branch;

/// Certification outcome recorded for a single level solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ViprStatus {
    /// Proof recording was not requested for this level.
    #[default]
    NotRequested,
    /// Proof certifies optimality, infeasibility, or a finite dual lower bound within `proof_cap`.
    Certified,
    /// Proof size exceeded the configured `proof_cap` byte budget.
    BudgetCapped,
    /// Solve stopped without deriving an infeasibility or finite dual lower bound proof.
    NotProven,
}

/// Exact anytime termination status produced for a level or full multi-level solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SolveStatus {
    /// Proven exact optimality matching incumbent objective and exact dual bound.
    Optimal,
    /// Proven exact primal infeasibility across all feasible assignments and disjunctions.
    Infeasible,
    /// Proven exact dual infeasibility with unbounded minimization ray.
    Unbounded,
    /// Solver proved either primal infeasibility or unboundedness without settling between them.
    InfeasibleOrUnbounded,
    /// Stopped early under a valid budget or cancel request while holding a verified incumbent.
    FeasibleStopped {
        /// Deterministic stop trigger that terminated search.
        reason: clock::StopReason,
    },
    /// Stopped early without a verified primal incumbent; never implies infeasibility.
    UnsettledStopped {
        /// Deterministic stop trigger that terminated search.
        reason: clock::StopReason,
    },
}

/// Lexicographic hold state settled after completing one objective level.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoldState {
    /// No hold installed (single-level problem, level did not settle cleanly, or no row can
    /// express its exact hold).
    None,
    /// Exact or tolerance hold lowered onto downstream levels in `LexWorkingClone`.
    Enforced {
        /// Held objective level identifier.
        level: problem::objective::LevelId,
        /// Exact rational hold limit enforced on downstream levels.
        bound: number::Rational,
    },
    /// Earlier hold dropped unsettled, cascading downstream validity invalidation.
    DroppedUnsettled {
        /// Earliest dropped objective level identifier.
        level: problem::objective::LevelId,
    },
}

/// Coarse execution stage transitions reported through [`SearchObserver`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriverStage {
    /// Presolve reduction and component analysis.
    Presolve,
    /// Fast pre-LP implied/probing pass and race gate.
    BeforeLpGate,
    /// Parallel root strategies and coordinated Node 0 cutting-plane loop.
    ParRoot,
    /// Barrier-synchronous tree exploration epochs.
    EpochTreeSearch,
    /// Post-incumbent solution polishing stage.
    Polish,
    /// Lexicographic hold tightening and level carry-over transition.
    LexHoldTransition,
}

/// Role assigned to a worker participating in parallel root execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootTaskRole {
    /// Main root cutting-plane separation and LP resolve loop.
    CutLoop,
    /// Parallel diving / heuristic root search worker.
    DiveWorker,
    /// Auxiliary alternative-strategy root LP solver.
    AuxLp,
}

/// Task kind planned for one worker slot inside a search epoch.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpochTaskKind {
    /// Bounded batch of branch-and-bound node evaluations and child generation.
    NodeBatch,
    /// Parallel strong branching probe evaluation.
    StrongBranchProbe,
    /// Targeted heuristic rule execution ([`heur::RuleFamily`]).
    HeuristicRule(heur::RuleFamily),
}

/// Settled result summary for one objective level inside [`SolveOutcome`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelOutcome {
    /// Objective level identifier.
    pub level: problem::objective::LevelId,
    /// Settled or stopped level status.
    pub status: SolveStatus,
    /// Tightest exact dual bound established at this level, if available.
    pub best_dual_bound: Option<number::Rational>,
    /// Best verified primal objective achieved at this level, if any.
    pub best_incumbent: Option<number::Rational>,
    /// Hold enforcement state handed forward to subsequent levels.
    pub hold_state: HoldState,
    /// Total branch-and-bound nodes explored for this level.
    pub nodes_explored: u64,
    /// Deterministic sub-ticks expended on this level.
    pub work_spent_sub_ticks: u64,
    /// First and final incumbent attribution on this level (telemetry only).
    pub incumbent_trail: crate::IncumbentTrail,
}

/// Exact verification witnesses and optional VIPR proof emitted by a solve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolveWitnesses {
    /// Exact global optimality proof across objectives and ties when proven optimal.
    pub optimality: Option<proof::Optimality>,
    /// Exact recession ray witness when proven unbounded.
    pub infeasibility_ray: Option<proof::Ray>,
    /// Exact certificate emission status.
    pub vipr_status: ViprStatus,
    /// Emitted VIPR proof certificate bytes and checksum when `vipr` feature is enabled.
    #[cfg(feature = "vipr")]
    pub vipr_proof: Option<cert::EmittedProof>,
    /// Per-level VIPR status and certificate retained across lexicographic levels.
    #[cfg(feature = "vipr")]
    pub level_vipr_proofs: Vec<(
        problem::objective::LevelId,
        ViprStatus,
        Option<cert::EmittedProof>,
    )>,
}

/// Complete final result returned by [`crate::SolveDriver::solve`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    /// Overall terminal or stopped status.
    pub status: SolveStatus,
    /// Verified incumbent solution whenever feasible (`Some` required whenever `FeasibleStopped`).
    pub incumbent: Option<crate::IncumbentRecord>,
    /// Per-level execution outcomes in lexicographic order.
    pub levels: Vec<LevelOutcome>,
    /// Deterministic search work and event counters.
    pub metrics: metrics::Metrics,
    /// Why tree nodes and strong-branching probe arms closed (telemetry only).
    pub closes: branch::close_reason::CloseCounts,
    /// Accumulated per-rule heuristic scheduler state.
    pub heuristics: heur::scheduler::HeurScheduler,
    /// Exact solution, ray, and certificate witnesses.
    pub witnesses: SolveWitnesses,
}

impl SolveOutcome {
    /// Returns `true` iff the solve proved global optimality with a verified incumbent.
    #[must_use]
    pub const fn is_optimal(&self) -> bool {
        matches!(self.status, SolveStatus::Optimal)
    }

    /// Returns `true` iff a verified primal incumbent solution was found.
    #[must_use]
    pub const fn has_incumbent(&self) -> bool {
        self.incumbent.is_some()
    }

    /// First and final incumbent attribution for the whole solve: the first incumbent of the
    /// earliest level that found one, and the attribution of the reported final incumbent.
    #[must_use]
    pub fn incumbent_trail(&self) -> crate::IncumbentTrail {
        let last = self.incumbent.as_ref().map(crate::IncumbentRecord::found);
        crate::IncumbentTrail {
            first: self
                .levels
                .iter()
                .find_map(|l| l.incumbent_trail.first)
                .or(last),
            last,
        }
    }
}

/// Structured deterministic search progress event emitted to [`SearchObserver`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchEvent {
    /// Driver transitioned into `stage` while solving `level`.
    StageEntered {
        /// Entered solver stage.
        stage: DriverStage,
        /// Active objective level.
        level: problem::objective::LevelId,
    },
    /// Verified strictly improving incumbent accepted during search.
    IncumbentAccepted {
        /// Level at which candidate was evaluated.
        level: problem::objective::LevelId,
        /// Exact objective value of accepted solution.
        objective: number::Rational,
        /// Heuristic or relaxation source identifier.
        source: heur::CandidateSource,
        /// Cumulative deterministic solve sub-ticks when the incumbent was accepted.
        cumulative_sub_ticks: u64,
    },
    /// Root dual bound of `level` improved outside an epoch commit: after the root LP, each root
    /// cut round, the cut loop, a root proof, or a root restart. Values are level values (blocks
    /// are lifted by the rest of the level) and strictly increase per level across this event and
    /// [`SearchEvent::EpochCommitted`].
    DualBoundImproved {
        /// Level the bound applies to.
        level: problem::objective::LevelId,
        /// Exact dual bound, never above the incumbent known when it was established.
        bound: number::Rational,
        /// Cumulative deterministic solve sub-ticks when the bound was established.
        cumulative_sub_ticks: u64,
    },
    /// Barrier epoch committed cleanly with monotonic dual bound and node counts.
    EpochCommitted {
        /// Active objective level.
        level: problem::objective::LevelId,
        /// One-based committed epoch ordinal.
        epoch: u64,
        /// Total nodes explored so far.
        nodes_explored: u64,
        /// Tightest exact dual bound known after commit, if any.
        best_dual_bound: Option<number::Rational>,
        /// Cumulative deterministic solve sub-ticks after the commit.
        cumulative_sub_ticks: u64,
        /// Forecast progress, closed tree weight, and estimated remaining tree work after the commit.
        tree_progress: estimate::TreeProgress,
    },
    /// Lexicographic level finished execution and recorded hold transition state.
    LexLevelSettled {
        /// Completed level summary.
        outcome: LevelOutcome,
    },
}

/// Observer receiving deterministic coarse search events during [`crate::SolveDriver::solve`].
pub trait SearchObserver {
    /// Receives one deterministic progress event.
    fn on_event(&mut self, event: &SearchEvent);
}

/// Zero-overhead [`SearchObserver`] discarding all events.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullObserver;

impl SearchObserver for NullObserver {
    fn on_event(&mut self, _event: &SearchEvent) {}
}

/// Errors returned by global search orchestration or level coordination.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SearchError {
    /// Caller supplied an invalid policy configuration.
    #[error("invalid policy: {error}")]
    InvalidPolicy {
        /// Underlying policy validation error.
        #[from]
        error: policy::PolicyError,
    },
    /// Input model or kernel compilation failed.
    #[error("model error: {detail}")]
    Model {
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Presolve reduction encountered an invalid formulation state.
    #[error("presolve error: {error}")]
    Presolve {
        /// Underlying presolve error.
        #[from]
        error: presolve_record::PresolveError,
    },
    /// Symmetry detection or graph compilation failed.
    #[error("symmetry error: {error}")]
    Symmetry {
        /// Underlying symmetry error.
        #[from]
        error: symmetry::SymmetryError,
    },
    /// LP relaxation lower or session solve failed.
    #[error("LP bridge error: {detail}")]
    Lp {
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Exact bound/Farkas/rational candidate verification failed.
    #[error("verification error: {detail}")]
    Verify {
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Branch-and-cut node evaluation or branching step failed.
    #[error("branching error: {error}")]
    Branch {
        /// Underlying branch error.
        #[source]
        error: branch::BranchError,
    },
    /// Primal heuristic engine returned an internal fault.
    #[error("heuristic error: {error}")]
    Heur {
        /// Underlying heuristic error.
        #[source]
        error: heur::HeurError,
    },
    /// Parallel worker execution runtime faulted.
    #[error("execution error: {source}")]
    Exec {
        /// Underlying execution runtime error.
        #[from]
        source: exec::ExecError,
    },
    /// Proof recording or emission failed.
    #[cfg(feature = "vipr")]
    #[error("VIPR proof error: {error}")]
    Vipr {
        /// Underlying certification error.
        #[from]
        error: cert::ViprError,
    },
    /// Internal invariant guard failed loudly.
    #[error("invariant violation: {detail}")]
    Invariant {
        /// Exact invariant failure metadata.
        detail: invariant::Error,
    },
}

impl From<model::ModelError> for SearchError {
    fn from(err: model::ModelError) -> Self {
        Self::Model {
            detail: err.to_string(),
        }
    }
}

impl From<direct::DirectError> for SearchError {
    fn from(err: direct::DirectError) -> Self {
        Self::fault_or(err.engine_fault(), || Self::Lp {
            detail: err.to_string(),
        })
    }
}

impl From<session::SessionError> for SearchError {
    fn from(err: session::SessionError) -> Self {
        Self::fault_or(err.engine_fault(), || Self::Lp {
            detail: err.to_string(),
        })
    }
}

impl From<basis::BridgeBasisError> for SearchError {
    fn from(err: basis::BridgeBasisError) -> Self {
        Self::fault_or(err.engine_fault(), || Self::Lp {
            detail: err.to_string(),
        })
    }
}

impl From<milp_lp::LpError> for SearchError {
    fn from(err: milp_lp::LpError) -> Self {
        Self::fault_or(err.engine_fault(), || Self::Lp {
            detail: err.to_string(),
        })
    }
}

impl From<branch::BranchError> for SearchError {
    fn from(error: branch::BranchError) -> Self {
        match error {
            branch::BranchError::Invariant(detail) => return Self::Invariant { detail },
            branch::BranchError::Session(ref err) => {
                if let Some(fault) = err.engine_fault() {
                    return Self::Invariant {
                        detail: fault.into(),
                    };
                }
            }
            branch::BranchError::Basis(ref err) => {
                if let Some(fault) = err.engine_fault() {
                    return Self::Invariant {
                        detail: fault.into(),
                    };
                }
            }
            _ => {}
        }
        Self::Branch { error }
    }
}

impl From<heur::HeurError> for SearchError {
    fn from(error: heur::HeurError) -> Self {
        match error {
            heur::HeurError::Invariant(detail) => return Self::Invariant { detail },
            heur::HeurError::SubSolve(source) => {
                return match source.downcast::<Self>() {
                    Ok(own) => *own,
                    Err(source) => Self::Heur {
                        error: heur::HeurError::SubSolve(source),
                    },
                };
            }
            heur::HeurError::Verify(ref err) => {
                if let Some(fault) = err.engine_fault() {
                    return Self::Invariant {
                        detail: fault.into(),
                    };
                }
            }
            heur::HeurError::LpSession(ref err) => {
                if let Some(fault) = err.engine_fault() {
                    return Self::Invariant {
                        detail: fault.into(),
                    };
                }
            }
            heur::HeurError::LpDirect(ref err) => {
                if let Some(fault) = err.engine_fault() {
                    return Self::Invariant {
                        detail: fault.into(),
                    };
                }
            }
            _ => {}
        }
        Self::Heur { error }
    }
}

impl SearchError {
    /// Reports a broken engine invariant as [`Self::Invariant`], and anything else as `refused`.
    fn fault_or(
        fault: Option<impl Into<invariant::Error>>,
        refused: impl FnOnce() -> Self,
    ) -> Self {
        fault.map_or_else(refused, |fault| Self::Invariant {
            detail: fault.into(),
        })
    }

    /// Whether the error is a fault that must end the solve.
    ///
    /// Only the listed errors are not: an LP or a certificate check that declined, a computation
    /// that was stopped, and presolve integer-range overflow. A new error is a fault until it is
    /// listed here.
    pub(crate) fn is_fatal(&self) -> bool {
        let expected = match self {
            Self::Lp { .. }
            | Self::Verify { .. }
            | Self::Exec {
                source: exec::ExecError::Cancelled { .. },
            }
            | Self::Presolve {
                error: presolve_record::PresolveError::ArithmeticOverflow,
            }
            | Self::Branch {
                error: branch::BranchError::Stopped { .. },
            }
            | Self::Heur {
                error: heur::HeurError::Stopped { .. },
            } => true,
            Self::Branch {
                error: branch::BranchError::Session(refused),
            }
            | Self::Heur {
                error: heur::HeurError::LpSession(refused),
            } => refused.engine_fault().is_none(),
            Self::Branch {
                error: branch::BranchError::Basis(refused),
            } => refused.engine_fault().is_none(),
            Self::Heur {
                error: heur::HeurError::LpDirect(refused),
            } => refused.engine_fault().is_none(),
            Self::Heur {
                error: heur::HeurError::Verify(refused),
            } => refused.engine_fault().is_none(),
            _ => false,
        };

        !expected
    }

    /// Turns a refusal the caller has a fallback for into `None`, passing on every fault.
    pub(crate) fn recoverable<T, E>(res: Result<T, E>) -> Result<Option<T>, Self>
    where
        Self: From<E>,
    {
        match res.map_err(Self::from) {
            Ok(value) => Ok(Some(value)),
            Err(err) if err.is_fatal() => Err(err),
            Err(_) => Ok(None),
        }
    }
}

impl From<invariant::Error> for SearchError {
    fn from(detail: invariant::Error) -> Self {
        Self::Invariant { detail }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, exec, invariant};
    use milp_heur as heur;
    use milp_model::kernel::model as kernel_model;
    use milp_model::lp_bridge::{basis, direct, session, verify};
    use milp_model::policy;
    use milp_presolve::record as presolve_record;
    use milp_simplex::model::builder;
    use milp_simplex::session::{self as simplex_session, rowset, snapshot};

    use crate as search;
    use crate::branch;

    fn engine_fault() -> simplex_session::InvariantError {
        match rowset::Error::from(builder::Error::NoObjective) {
            rowset::Error::Invariant(fault) => fault,
            other => panic!("expected an engine fault, got {other:?}"),
        }
    }

    #[test]
    fn engine_faults_reach_the_search_error_as_invariants_through_every_wrapper() {
        let fault = engine_fault();
        let basis_fault = || basis::BridgeBasisError::RestoreFailed {
            error: snapshot::Error::Invariant(fault),
        };
        let raised: Vec<search::SearchError> = vec![
            direct::DirectError::from(fault).into(),
            session::SessionError::from(fault).into(),
            basis_fault().into(),
            branch::BranchError::Session(fault.into()).into(),
            branch::BranchError::Basis(basis_fault()).into(),
            branch::BranchError::Invariant(fault.into()).into(),
            heur::HeurError::LpSession(fault.into()).into(),
            heur::HeurError::LpDirect(fault.into()).into(),
            heur::HeurError::Verify(verify::VerifyError::SimplexInvariant { error: fault }).into(),
            heur::HeurError::Invariant(fault.into()).into(),
        ];
        for err in raised {
            let search::SearchError::Invariant { detail } = err else {
                panic!("expected an invariant, got {err:?}");
            };
            assert_eq!(detail.origin(), invariant::Origin::Engine);
            assert_eq!(detail.at(), fault.at());
        }
    }

    #[test]
    fn recoverable_drops_refusals_and_keeps_every_invariant() {
        type Outcome<E> = Result<u8, E>;

        let refused: Outcome<_> = Err(session::SessionError::CutRejected);
        assert!(matches!(
            search::SearchError::recoverable(refused),
            Ok(None)
        ));
        let fine: Outcome<session::SessionError> = Ok(3);
        assert!(matches!(
            search::SearchError::recoverable(fine),
            Ok(Some(3))
        ));

        let fault: Outcome<_> = Err(session::SessionError::from(engine_fault()));
        assert!(matches!(
            search::SearchError::recoverable(fault),
            Err(search::SearchError::Invariant { .. })
        ));
        let own = invariant::Error::new(&"outcome::tests");
        let branch: Outcome<_> = Err(branch::BranchError::Invariant(own));
        assert!(search::SearchError::recoverable(branch).is_err());
        let heur: Outcome<_> = Err(heur::HeurError::Invariant(own));
        assert!(search::SearchError::recoverable(heur).is_err());
    }

    fn worker_panicked() -> exec::ExecError {
        exec::ExecError::WorkerPanicked {
            solve: exec::SolveId::new(0),
            worker: clock::WorkerId::MAIN,
        }
    }

    // Each of these once came back as `Ok(None)`, as if the LP had declined.
    #[test]
    fn recoverable_passes_on_everything_but_the_expected_refusals() {
        let model = || kernel_model::ModelError::OffsetOverflow;
        let faults: Vec<search::SearchError> = vec![
            worker_panicked().into(),
            exec::ExecError::PoolShutDown.into(),
            policy::PolicyError::PerMilleOutOfRange { value: 1_001 }.into(),
            model().into(),
            presolve_record::PresolveError::from(invariant::Error::new(&"outcome::tests")).into(),
            branch::BranchError::from(policy::PolicyError::PerMilleOutOfRange { value: 1_001 })
                .into(),
            branch::BranchError::from(model()).into(),
            branch::BranchError::EmptyCandidateSet.into(),
            heur::HeurError::from(policy::PolicyError::PerMilleOutOfRange { value: 1_001 }).into(),
            heur::HeurError::from(model()).into(),
        ];
        for fault in faults {
            assert!(fault.is_fatal(), "{fault}");
            let kept = fault.to_string();
            match search::SearchError::recoverable::<(), _>(Err(fault)) {
                Err(passed) => assert_eq!(passed.to_string(), kept),
                Ok(_) => panic!("swallowed: {kept}"),
            }
        }
    }

    #[test]
    fn recoverable_takes_refusals_and_stops_for_none() {
        let limit = clock::StopReason::WorkLimit;
        let refusals: Vec<search::SearchError> = vec![
            session::SessionError::CutRejected.into(),
            search::SearchError::Verify {
                detail: String::new(),
            },
            exec::ExecError::Cancelled {
                solve: exec::SolveId::new(0),
            }
            .into(),
            presolve_record::PresolveError::ArithmeticOverflow.into(),
            branch::BranchError::from(session::SessionError::CutRejected).into(),
            branch::BranchError::Stopped { reason: limit }.into(),
            heur::HeurError::from(session::SessionError::CutRejected).into(),
            heur::HeurError::from(verify::VerifyError::BoundRejected).into(),
            heur::HeurError::Stopped { reason: limit }.into(),
        ];
        for refusal in refusals {
            assert!(!refusal.is_fatal(), "{refusal}");
            assert!(matches!(
                search::SearchError::recoverable::<(), _>(Err(refusal)),
                Ok(None)
            ));
        }
    }

    // A fault inside a sub-MIP comes out of the heuristic that ran it as the error it was.
    #[test]
    fn a_sub_solve_fault_keeps_its_type_through_the_heuristics() {
        let carried =
            heur::HeurError::SubSolve(Box::new(search::SearchError::from(worker_panicked())));
        assert!(matches!(
            search::SearchError::from(carried),
            search::SearchError::Exec {
                source: exec::ExecError::WorkerPanicked { .. }
            }
        ));
    }
}

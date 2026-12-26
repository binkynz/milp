//! Exact-rational linear programming relaxation, verification, scaling, basis reconstruction,
//! recession-cone analysis, and incremental session engine for `milp`.
//!
//! Unifies exact rational-to-`i64` row/column clearing ([`scale`]), dyadic multiplier decoding
//! ([`dyadic`]), `i128` fast-path + `BigInt` fallback primal/dual verification ([`verify`]),
//! p-adic lifting and sparse Markowitz basis reconstruction ([`reconstruct`]), tight-tolerance
//! basis polishing (`polish`), exact LP presolve/postsolve ([`presolve`]), pure-linear
//! recession-cone ray certification ([`recession`]), and the incremental warm-started
//! [`ExactLpSession`] implementing [`ExactLpRelaxation`] ([`session`]).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod dyadic;
pub(crate) mod polish;
pub mod presolve;
pub mod recession;
pub mod reconstruct;
pub mod scale;
pub mod session;
pub mod verify;

mod outcome;

use thiserror::Error;

use milp_core::{clock, domain, invariant, raw, scale as core_scale};
use milp_exact::number;
use milp_simplex::{session as simplex_session, solve as simplex_solve};

pub use self::outcome::{
    FarkasProof, LpDuals, LpMethod, LpOptions, LpPresolve, LpRay, LpScaling, LpSolution,
};
pub use self::scale::ScalingError;
pub use self::session::ExactLpSession;

/// Optimization direction of a linear objective.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LpSense {
    /// Minimize `c^T x`.
    #[default]
    Minimize,
    /// Maximize `c^T x`.
    Maximize,
}

impl LpSense {
    /// Converts to [`raw::RawSense`].
    #[must_use]
    pub const fn to_raw(self) -> raw::RawSense {
        match self {
            Self::Minimize => raw::RawSense::Minimize,
            Self::Maximize => raw::RawSense::Maximize,
        }
    }

    /// Converts from [`raw::RawSense`].
    #[must_use]
    pub const fn from_raw(sense: raw::RawSense) -> Self {
        match sense {
            raw::RawSense::Minimize => Self::Minimize,
            raw::RawSense::Maximize => Self::Maximize,
        }
    }
}

/// Opaque variable handle addressing a structural LP column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(u32);

impl Var {
    /// Constructs a [`Var`] from a zero-based slot index.
    #[must_use]
    pub const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based variable index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the raw `u32` slot identifier.
    #[must_use]
    pub const fn slot(self) -> u32 {
        self.0
    }
}

/// Opaque constraint row handle addressing a base or appended LP row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Row(u32);

impl Row {
    /// Constructs a [`Row`] from a zero-based slot index.
    #[must_use]
    pub const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based constraint row index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the raw `u32` slot identifier.
    #[must_use]
    pub const fn slot(self) -> u32 {
        self.0
    }
}

/// Variable bound side for incremental tightening (`Lower` or `Upper`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Lower bound side (`x >= bound`).
    Lower,
    /// Upper bound side (`x <= bound`).
    Upper,
}

impl Side {
    /// Converts to [`domain::Side`].
    #[must_use]
    pub const fn to_core(self) -> domain::Side {
        match self {
            Self::Lower => domain::Side::Lower,
            Self::Upper => domain::Side::Upper,
        }
    }
}

/// Result of tightening a variable bound in an [`ExactLpRelaxation`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tightened {
    /// Requested bound strictly narrowed the variable box and was recorded on the trail.
    Applied,
    /// Requested bound was no tighter than the currently active box; state unchanged.
    Unchanged,
    /// Requested bound crossed the opposite bound without modifying state.
    Empty,
}

/// Partition status of a structural LP variable at optimality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BasisStatus {
    /// Variable lies in the simplex basis.
    Basic,
    /// Nonbasic variable fixed at its lower bound.
    Lower,
    /// Nonbasic variable fixed at its upper bound.
    Upper,
}

impl BasisStatus {
    /// Converts from simplex snapshot status.
    #[must_use]
    pub const fn from_simplex(status: simplex_session::snapshot::Status) -> Self {
        match status {
            simplex_session::snapshot::Status::Basic => Self::Basic,
            simplex_session::snapshot::Status::Lower => Self::Lower,
            simplex_session::snapshot::Status::Upper => Self::Upper,
        }
    }
}

/// Terminal outcome status of an LP solve invocation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Exact rational primal-dual optimum established.
    Optimal,
    /// Proven primal infeasible (with exact Farkas dual ray when available).
    Infeasible,
    /// Proven dual infeasible (primal unbounded) with exact improving ray.
    Unbounded,
    /// Objective bound exceeded caller-supplied cutoff value.
    Cutoff,
    /// Stopped early on pivot/work limit, cancellation, or numerical instability.
    Unsolved,
}

/// Reason a solve terminated.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Normal completion (optimal, infeasible, unbounded, or cutoff).
    Completed,
    /// Deterministic work limit or pivot limit reached.
    WorkLimit,
    /// Cooperative cancellation token signalled.
    Cancelled,
    /// Numerical failure or unverified basis left unresolved.
    Aborted,
}

/// Opaque undo-trail checkpoint returned by [`ExactLpRelaxation::mark`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    solver_id: u64,
    scale_gen: u64,
    top_len: usize,
    top_stamp: Option<u64>,
    simplex_mark: simplex_session::trail::Mark,
}

impl Mark {
    pub(crate) const fn new(
        solver_id: u64,
        scale_gen: u64,
        top_len: usize,
        top_stamp: Option<u64>,
        simplex_mark: simplex_session::trail::Mark,
    ) -> Self {
        Self {
            solver_id,
            scale_gen,
            top_len,
            top_stamp,
            simplex_mark,
        }
    }

    pub(crate) const fn solver_id(self) -> u64 {
        self.solver_id
    }

    pub(crate) const fn scale_gen(self) -> u64 {
        self.scale_gen
    }

    pub(crate) const fn top_len(self) -> usize {
        self.top_len
    }

    pub(crate) const fn top_stamp(self) -> Option<u64> {
        self.top_stamp
    }

    pub(crate) const fn simplex_mark(self) -> simplex_session::trail::Mark {
        self.simplex_mark
    }
}

/// Errors returned by exact LP construction, mutation, or solve operations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LpError {
    /// Linear scaling or denominator clearing failed.
    #[error(transparent)]
    Scaling(#[from] ScalingError),
    /// Lower or upper bound interval is empty (`lower > upper`).
    #[error("variable or row bounds are empty (lower > upper)")]
    EmptyBounds,
    /// Constant row contradicts its bounds.
    #[error("empty constraint cannot satisfy its bounds")]
    UnreachableRow,
    /// Constraint carries neither lower nor upper finite bound.
    #[error("constraint has neither finite lower nor upper bound")]
    InfiniteConstraint,
    /// Source problem contains non-linear constraints or integer variables.
    #[error("problem is not a pure single-level continuous LP: {reason}")]
    NotPureLp {
        /// Plain explanation.
        reason: &'static str,
    },
    /// Referenced variable does not belong to this LP session.
    #[error("referenced LP variable does not belong to this session")]
    UnknownVar(Var),
    /// Supplied trail [`Mark`] came from another session or was invalidated by restore.
    #[error("LP undo trail mark is stale or belongs to another session")]
    StaleMark,
    /// Attempted to widen a variable bound with `tighten_bound`.
    #[error("tighten value {reason} widens current variable interval")]
    WidensBound {
        /// Detail.
        reason: &'static str,
    },
    /// Coefficient, bound, or arithmetic value overflowed exact engine limits.
    #[error("LP coordinate or coefficient exceeds exact solver bounds")]
    Overflow,
    /// Simplex model builder, snapshot, or session edit refused its input.
    #[error("simplex engine error: {detail}")]
    Simplex {
        /// Diagnostic description.
        detail: String,
    },
    /// Internal invariant of the simplex engine or of the exact LP layer over it failed.
    ///
    /// Numerical trouble never ends here: it leaves a solve unsolved. The session's iterate is
    /// unspecified afterwards.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

impl LpError {
    /// Returns the broken internal invariant behind this error, or `None` when the input was
    /// refused.
    #[must_use]
    pub const fn engine_fault(&self) -> Option<invariant::Error> {
        match self {
            Self::Invariant(fault) => Some(*fault),
            _ => None,
        }
    }
}

/// Turns a refusal the caller has a fallback for into `None`, leaving engine faults as errors.
pub(crate) fn recoverable<T>(res: Result<T, LpError>) -> Result<Option<T>, LpError> {
    match res {
        Ok(value) => Ok(Some(value)),
        Err(err) if err.engine_fault().is_some() => Err(err),
        Err(_) => Ok(None),
    }
}

/// Scaled-space linear row stored in the exact LP mirror.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirrorRow {
    /// Non-zero `(column_slot, coeff)` pairs in scaled space.
    pub terms: Vec<(usize, i64)>,
    /// Scaled constraint range, or `None` for a tautological empty row.
    pub range: Option<domain::Range>,
    /// Positive rational multiplier relating scaled row to original units.
    pub scale: number::Rational,
}

/// Scaled-space linear objective stored in the exact LP mirror.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirrorObjective {
    /// Original optimization sense.
    pub sense: LpSense,
    /// Scaled minimization objective `(column_slot, coeff)` pairs.
    pub terms: Vec<(usize, i64)>,
    /// Exact objective rescaling mapping between scaled minimization and original units.
    pub rescale: core_scale::ObjectiveRescale,
}

/// Borrowed immutable view over a scaled-space LP mirror and its simplex column identifiers.
pub struct MirrorView<'a> {
    /// Active scaled-space `(lower, upper)` column bounds (`None` denotes an open side).
    pub prime_bounds: &'a [(Option<i64>, Option<i64>)],
    /// Scaled mirror rows.
    pub rows: &'a [MirrorRow],
    /// Scaled mirror objective.
    pub objective: &'a MirrorObjective,
    /// Column scale factors mapping original `x` to scaled `x_s = cs * x`.
    pub col_scales: &'a [number::Rational],
    /// Corresponding simplex column identifiers.
    pub col_ids: &'a [milp_simplex::model::column::Id],
}

/// Core exact-rational LP relaxation contract implemented by [`ExactLpSession`].
pub trait ExactLpRelaxation {
    /// Solves the active LP relaxation under `opts`, metering all deterministic work onto `clock`.
    fn solve(
        &mut self,
        opts: &LpOptions,
        clock: &mut clock::DetClock,
    ) -> Result<LpSolution, LpError>;

    /// Tightens `side` bound of `var` to exact rational `value`, recording the change on the undo
    /// trail when applied.
    fn tighten_bound(
        &mut self,
        var: Var,
        side: Side,
        value: &number::Rational,
    ) -> Result<Tightened, LpError>;

    /// Appends a linear constraint row (cut) in place while keeping the warm basis.
    fn add_cut_row(
        &mut self,
        terms: &[(Var, number::Rational)],
        range: Option<domain::Range>,
    ) -> Result<Row, LpError>;

    /// Captures a reversible checkpoint for subsequent [`Self::tighten_bound`] calls.
    fn mark(&mut self) -> Mark;

    /// Restores variable bounds (and column scaling if needed) back to `mark`.
    fn restore(&mut self, mark: Mark) -> Result<(), LpError>;

    /// Returns a deterministic estimate of the current basis conditioning number when available.
    fn estimated_kappa(&self) -> Option<f64>;
}

pub(crate) fn map_simplex_build_err(err: milp_simplex::model::builder::Error) -> LpError {
    match err {
        milp_simplex::model::builder::Error::UnreachableRange { .. } => LpError::UnreachableRow,
        milp_simplex::model::builder::Error::RowNotRepresentable { .. } => LpError::Overflow,
        other => LpError::Simplex {
            detail: other.to_string(),
        },
    }
}

pub(crate) fn map_simplex_solve_err(err: simplex_solve::Error) -> LpError {
    match err {
        simplex_solve::Error::Invariant(fault) => map_simplex_invariant_err(fault),
        other => LpError::Simplex {
            detail: other.to_string(),
        },
    }
}

/// Reports why the engine stopped short of a proof.
pub(crate) const fn stop_reason(cause: simplex_solve::Cause) -> StopReason {
    match cause {
        simplex_solve::Cause::Budget => StopReason::WorkLimit,
        simplex_solve::Cause::Cancelled => StopReason::Cancelled,
        _ => StopReason::Aborted,
    }
}

pub(crate) fn map_simplex_snapshot_err(err: simplex_session::snapshot::Error) -> LpError {
    match err {
        simplex_session::snapshot::Error::Invariant(fault) => map_simplex_invariant_err(fault),
        other => LpError::Simplex {
            detail: other.to_string(),
        },
    }
}

pub(crate) fn map_simplex_invariant_err(fault: simplex_session::InvariantError) -> LpError {
    LpError::Invariant(fault.into())
}

#[cfg(test)]
mod tests {
    use milp_core::invariant;
    use milp_simplex::model::builder;
    use milp_simplex::session::{self as simplex_session, rowset, snapshot};
    use milp_simplex::solve as simplex_solve;

    // The one engine fault an outside crate can raise on demand.
    fn engine_fault() -> simplex_session::InvariantError {
        match rowset::Error::from(builder::Error::NoObjective) {
            rowset::Error::Invariant(fault) => fault,
            other => panic!("expected an engine fault, got {other:?}"),
        }
    }

    #[test]
    fn engine_faults_keep_their_site_and_origin_through_every_mapping() {
        let fault = engine_fault();
        for err in [
            crate::map_simplex_invariant_err(fault),
            crate::map_simplex_solve_err(simplex_solve::Error::Invariant(fault)),
            crate::map_simplex_snapshot_err(snapshot::Error::Invariant(fault)),
            crate::session::map_simplex_append_err(rowset::Error::Invariant(fault)),
        ] {
            let kept = err.engine_fault().expect("typed payload");
            assert_eq!(kept.at(), fault.at());
            assert_eq!(kept.origin(), invariant::Origin::Engine);
            assert_eq!(err.to_string(), fault.to_string());
        }
    }

    #[test]
    fn only_refusals_are_recoverable() {
        let refused = crate::map_simplex_snapshot_err(snapshot::Error::Foreign);
        assert_eq!(refused.engine_fault(), None);
        assert_eq!(crate::recoverable::<()>(Err(refused)), Ok(None));
        assert_eq!(crate::recoverable(Ok(7)), Ok(Some(7)));

        let fault = crate::map_simplex_invariant_err(engine_fault());
        assert_eq!(crate::recoverable::<()>(Err(fault.clone())), Err(fault));
    }
}

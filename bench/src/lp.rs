//! Composable LP preparation, deterministic execution, exact verification, and scoring types.

mod exec;
mod verify;

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};

use milp_core::clock::{DetClock, FamilyWeights, RunControl, StopKind, Tallies};
use milp_core::coord::{ObjectiveId, WorkerId};
use milp_core::domain::ObjSense;
use milp_core::raw::{RawObjective, RawProblem};
use milp_core::scale::{Error as ScaleError, ScaledProblem, scale_problem};
use milp_exact::Rational;
use milp_format::mps::{ReadOptions, read_path, read_str};
use milp_simplex::{Model, solve};

pub use self::exec::{Arm, Executor, SolveSample, SolveSpec};
use crate::ledger::{CheckLevel, Row, RowIdentity, RowOutcome, RowStats, Shape, Status, Verdict};
use crate::reference::{KochCheck, KochOptimum, Scientific};

/// Independently verified outcome expressed in original unscaled coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifiedOutcome {
    /// Optimal primal and dual certificates verified against both scaled and raw models.
    Optimal {
        /// Exact objective including the original RHS offset.
        objective: Rational,
        /// Exact objective excluding the original RHS offset.
        objective_without_offset: Rational,
        /// Exact dual bound verified against the unscaled problem.
        dual_bound: Rational,
    },
    /// Farkas infeasibility proof verified against both scaled and raw models.
    Infeasible {
        /// Strictly positive contradiction margin in original coordinates.
        margin: Rational,
    },
    /// Unboundedness base point and recession ray verified against both scaled and raw models.
    Unbounded {
        /// Objective improvement rate per unit step along the ray.
        rate: Rational,
    },
    /// Dual infeasibility detected without distinguishing infeasible from unbounded.
    DualInfeasible,
    /// Cooperative stop before reaching a terminal proof.
    Stopped {
        /// Stop condition reported by the solver.
        kind: StopKind,
        /// Unscaled verified dual bound, if available (including offset).
        dual_bound: Option<Rational>,
        /// Unscaled verified dual bound excluding the original RHS offset.
        dual_bound_without_offset: Option<Rational>,
    },
}

impl VerifiedOutcome {
    /// Returns `true` when `self` and `other` represent the exact same verified result.
    #[must_use]
    pub fn agrees_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Optimal { objective: a, .. }, Self::Optimal { objective: b, .. }) => a == b,
            (Self::Infeasible { .. }, Self::Infeasible { .. })
            | (Self::Unbounded { .. }, Self::Unbounded { .. })
            | (Self::DualInfeasible, Self::DualInfeasible) => true,
            (Self::Stopped { kind: a, .. }, Self::Stopped { kind: b, .. }) => a == b,
            (
                Self::Optimal { .. }
                | Self::Infeasible { .. }
                | Self::Unbounded { .. }
                | Self::DualInfeasible
                | Self::Stopped { .. },
                _,
            ) => false,
        }
    }

    /// Scores this verified outcome against an optional published [`KochOptimum`].
    #[must_use]
    pub fn score(&self, sense: ObjSense, optimum: Option<&KochOptimum>) -> RowOutcome {
        let published = optimum.map_or("-", KochOptimum::printed).to_owned();
        let (status, verdict, check, objective, bound, detail) = match self {
            Self::Optimal {
                objective,
                objective_without_offset,
                dual_bound,
            } => {
                let cmp = if optimum.is_some() {
                    objective_without_offset
                } else {
                    objective
                };
                let (v, d) = match optimum {
                    Some(r) => match r.check(cmp) {
                        c @ KochCheck::Exact { .. } => (Verdict::Exact, c.to_string()),
                        c @ KochCheck::Wrong { .. } => (Verdict::Wrong, c.to_string()),
                    },
                    None => (Verdict::Pass, "-".to_owned()),
                };
                (
                    Status::Optimal,
                    v,
                    CheckLevel::Exact,
                    Scientific::new(cmp, 20).to_string(),
                    Scientific::new(dual_bound, 16).to_string(),
                    d,
                )
            }
            Self::Infeasible { margin } => {
                let (v, d) = if optimum.is_some() {
                    (Verdict::Wrong, "infeasible vs published".to_owned())
                } else {
                    (
                        Verdict::Pass,
                        format!("margin={}", Scientific::new(margin, 8)),
                    )
                };
                (
                    Status::Infeasible,
                    v,
                    CheckLevel::Exact,
                    "-".to_owned(),
                    "-".to_owned(),
                    d,
                )
            }
            Self::Unbounded { rate } => {
                let (v, d) = if optimum.is_some() {
                    (Verdict::Wrong, "unbounded vs published".to_owned())
                } else {
                    (Verdict::Pass, format!("rate={}", Scientific::new(rate, 8)))
                };
                (
                    Status::Unbounded,
                    v,
                    CheckLevel::Exact,
                    "-".to_owned(),
                    "-".to_owned(),
                    d,
                )
            }
            Self::DualInfeasible => (
                Status::DualInfeasible,
                if optimum.is_some() {
                    Verdict::Wrong
                } else {
                    Verdict::Open
                },
                CheckLevel::None,
                "-".to_owned(),
                "-".to_owned(),
                "dual_infeasible".to_owned(),
            ),
            Self::Stopped {
                kind,
                dual_bound,
                dual_bound_without_offset,
            } => {
                let shown = if optimum.is_some() {
                    dual_bound_without_offset.as_ref()
                } else {
                    dual_bound.as_ref()
                };
                let (v, d) = match (shown, optimum) {
                    (Some(b), Some(r)) if !r.permits_bound(sense, b) => (
                        Verdict::Wrong,
                        "dual bound contradicts published".to_owned(),
                    ),
                    _ => (Verdict::Unsolved, format!("{kind:?}")),
                };
                (
                    Status::Stopped,
                    v,
                    if shown.is_some() {
                        CheckLevel::Exact
                    } else {
                        CheckLevel::None
                    },
                    "-".to_owned(),
                    shown.map_or_else(|| "-".to_owned(), |b| Scientific::new(b, 16).to_string()),
                    d,
                )
            }
        };
        RowOutcome {
            status,
            verdict,
            check,
            objective,
            bound,
            published,
            detail,
        }
    }
}

impl fmt::Display for VerifiedOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Optimal { objective, .. } => write!(f, "optimal({objective})"),
            Self::Infeasible { .. } => f.write_str("infeasible"),
            Self::Unbounded { .. } => f.write_str("unbounded"),
            Self::DualInfeasible => f.write_str("dual_infeasible"),
            Self::Stopped { kind, .. } => write!(f, "stopped({kind:?})"),
        }
    }
}

/// Independently verified outcome paired with deterministic execution tallies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedSample {
    /// Independently verified outcome.
    pub verified: VerifiedOutcome,
    /// Deterministic effort tallies.
    pub tallies: Tallies,
}

impl VerifiedSample {
    /// Converts this verified sample into a [`Row`] scored against an optional [`KochOptimum`].
    #[must_use]
    pub fn to_row(
        &self,
        id: RowIdentity,
        shape: Shape,
        sense: ObjSense,
        optimum: Option<&KochOptimum>,
    ) -> Row {
        Row {
            id,
            shape,
            outcome: self.verified.score(sense, optimum),
            stats: RowStats {
                work: self.tallies.work.get(),
                iters: self.tallies.iterations,
                refactors: self.tallies.refactorizations,
                exact_solves: self.tallies.exact_solves,
                nodes: 0,
            },
        }
    }
}

/// Paired verified comparison returned by [`Instance::compare`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Comparison {
    /// Instance label.
    pub instance: String,
    /// Label of the left arm.
    pub left_name: String,
    /// Left verified sample.
    pub left: VerifiedSample,
    /// Label of the right arm.
    pub right_name: String,
    /// Right verified sample.
    pub right: VerifiedSample,
}

impl Comparison {
    /// Signed work delta (`right - left`).
    #[must_use]
    pub fn work_delta(&self) -> i128 {
        i128::from(self.right.tallies.work.get()) - i128::from(self.left.tallies.work.get())
    }

    /// Signed iteration delta (`right - left`).
    #[must_use]
    pub fn iter_delta(&self) -> i128 {
        i128::from(self.right.tallies.iterations) - i128::from(self.left.tallies.iterations)
    }

    /// Signed refactorization delta (`right - left`).
    #[must_use]
    pub fn refactor_delta(&self) -> i128 {
        i128::from(self.right.tallies.refactorizations)
            - i128::from(self.left.tallies.refactorizations)
    }

    /// Signed exact-solve delta (`right - left`).
    #[must_use]
    pub fn exact_solve_delta(&self) -> i128 {
        i128::from(self.right.tallies.exact_solves) - i128::from(self.left.tallies.exact_solves)
    }
}

impl fmt::Display for Comparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {}={} (work={}, iters={}) | {}={} (work={}, iters={}) | \
             delta(work={}, iters={}, refactors={}, exact_solves={})",
            self.instance,
            self.left_name,
            self.left.verified,
            self.left.tallies.work.get(),
            self.left.tallies.iterations,
            self.right_name,
            self.right.verified,
            self.right.tallies.work.get(),
            self.right.tallies.iterations,
            self.work_delta(),
            self.iter_delta(),
            self.refactor_delta(),
            self.exact_solve_delta(),
        )
    }
}

/// Validated, exact-scaled LP instance ready for solving and independent verification.
#[derive(Clone, Debug)]
pub struct Instance {
    raw: RawProblem,
    scaled: ScaledProblem,
    model: Model,
    shape: Shape,
    sense: ObjSense,
    raw_obj_offset: Rational,
}

impl Instance {
    /// Attempts to scale and compile `raw`, preserving typed [`ScaleError`] for sweep reporting.
    ///
    /// # Errors
    ///
    /// Returns [`ScaleError`] when `raw` cannot fit the exact integer grid.
    ///
    /// # Panics
    ///
    /// Panics if converting the validated scaled problem into a simplex [`Model`] fails.
    pub fn try_from_raw(mut raw: RawProblem) -> Result<Self, ScaleError> {
        if raw.objectives.is_empty() {
            raw.objectives.push(RawObjective {
                name: String::new(),
                sense: ObjSense::Minimize,
                offset: Rational::ZERO,
                terms: Vec::new(),
            });
        }
        let shape = Shape::of_raw(&raw);
        let (sense, raw_obj_offset) = raw
            .objectives
            .first()
            .map_or((ObjSense::Minimize, Rational::ZERO), |obj| {
                (obj.sense, obj.offset.clone())
            });
        let scaled = scale_problem(&raw)?;
        let model = Model::try_from_problem(&scaled.problem, ObjectiveId::new(0))
            .expect("scaled problem compiles to simplex model");
        Ok(Self {
            raw,
            scaled,
            model,
            shape,
            sense,
            raw_obj_offset,
        })
    }

    /// Parses an in-memory MPS string and prepares it for exact-verified solving.
    ///
    /// # Panics
    ///
    /// Panics on parse, scaling, or model compilation failure.
    #[must_use]
    pub fn from_mps_str(text: &str) -> Self {
        let raw = match read_str(text, ReadOptions::default()) {
            Ok(raw) => raw,
            Err(err) => panic!("failed to parse MPS string: {err}"),
        };
        match Self::try_from_raw(raw) {
            Ok(instance) => instance,
            Err(err) => panic!("failed to scale MPS: {err}"),
        }
    }

    /// Reads an `.mps` or `.mps.gz` file from disk and prepares it for exact-verified solving.
    ///
    /// # Panics
    ///
    /// Panics on read, parse, scaling, or model compilation failure.
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        let raw = match read_path(path, ReadOptions::default()) {
            Ok(raw) => raw,
            Err(err) => panic!("failed to read `{}`: {err}", path.display()),
        };
        match Self::try_from_raw(raw) {
            Ok(instance) => instance,
            Err(err) => panic!("failed to scale `{}`: {err}", path.display()),
        }
    }

    /// Original problem dimensions and non-free sparsity.
    #[must_use]
    pub const fn shape(&self) -> Shape {
        self.shape
    }

    /// Objective optimization sense.
    #[must_use]
    pub const fn sense(&self) -> ObjSense {
        self.sense
    }

    /// Compiled simplex model.
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Solves the compiled model deterministically under `spec`.
    ///
    /// # Errors
    ///
    /// Returns [`milp_simplex::Error`] on solver failure.
    pub fn try_solve(&self, spec: &SolveSpec) -> Result<SolveSample, milp_simplex::Error> {
        let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut control = RunControl::new(&mut clock, spec.limits());
        let exec = spec.execution();
        let outcome = solve(&self.model, spec.policy(), &exec, &mut control)?;
        Ok(SolveSample {
            outcome,
            tallies: *control.tallies(),
        })
    }

    /// Solves the compiled model deterministically under `spec`.
    ///
    /// # Panics
    ///
    /// Panics if the solver returns an error.
    #[must_use]
    pub fn solve(&self, spec: &SolveSpec) -> SolveSample {
        match self.try_solve(spec) {
            Ok(sample) => sample,
            Err(err) => panic!("solver error: {err}"),
        }
    }

    /// Solves and independently verifies the resulting certificate against both scaled and raw
    /// models.
    #[must_use]
    pub fn solve_verified(&self, spec: &SolveSpec) -> VerifiedSample {
        let sample = self.solve(spec);
        VerifiedSample {
            verified: self.verify(&sample.outcome),
            tallies: sample.tallies,
        }
    }

    /// Solves, independently verifies, and scores this instance into a [`Row`].
    #[must_use]
    pub fn evaluate_row(
        &self,
        id: RowIdentity,
        spec: &SolveSpec,
        optimum: Option<&KochOptimum>,
    ) -> Row {
        let sample = self.solve(spec);
        VerifiedSample {
            verified: self.verify(&sample.outcome),
            tallies: sample.tallies,
        }
        .to_row(id, self.shape, self.sense, optimum)
    }

    /// Compares two configuration arms and asserts exact verified agreement.
    ///
    /// # Panics
    ///
    /// Panics if the two arms disagree on status or exact objective.
    #[must_use]
    pub fn compare(
        &self,
        label: &str,
        left_arm: Arm<'_>,
        right_arm: Arm<'_>,
        base: &SolveSpec,
    ) -> Comparison {
        let left = self.solve_verified(&base.with_policy(left_arm.policy));
        let right = self.solve_verified(&base.with_policy(right_arm.policy));
        assert!(
            left.verified.agrees_with(&right.verified),
            "outcome mismatch on `{label}`: {}={} vs {}={}",
            left_arm.name,
            left.verified,
            right_arm.name,
            right.verified
        );
        Comparison {
            instance: label.to_owned(),
            left_name: left_arm.name.to_owned(),
            left,
            right_name: right_arm.name.to_owned(),
            right,
        }
    }

    /// Runs `runs` repeated solves and asserts bit-identical [`milp_simplex::LpOutcome`] and
    /// [`Tallies`].
    ///
    /// # Panics
    ///
    /// Panics when `runs < 2` or any repeat differs from run 0.
    #[must_use]
    pub fn check_determinism(&self, label: &str, spec: &SolveSpec, runs: usize) -> VerifiedSample {
        assert!(runs >= 2, "--runs must be at least 2");
        let baseline = self.solve(spec);
        let verified = self.verify(&baseline.outcome);
        for run in 1..runs {
            let current = self.solve(spec);
            assert_eq!(
                current, baseline,
                "determinism violation on `{label}` at run {run}"
            );
        }
        VerifiedSample {
            verified,
            tallies: baseline.tallies,
        }
    }

    /// Maps an exact scaling failure into a scored ledger [`Row`].
    #[must_use]
    pub fn scale_failure_row(
        id: RowIdentity,
        shape: Shape,
        optimum: Option<&KochOptimum>,
        source: &ScaleError,
    ) -> Row {
        let published = optimum.map_or("-", KochOptimum::printed);
        let (status, verdict) = match source {
            ScaleError::EmptyInterval { .. } | ScaleError::InvertedRange { .. } => (
                Status::Infeasible,
                if optimum.is_some() {
                    Verdict::Wrong
                } else {
                    Verdict::Open
                },
            ),
            ScaleError::UnrepresentableCoefficient { .. }
            | ScaleError::UnrepresentableCost { .. }
            | ScaleError::UnrepresentableRhs { .. }
            | ScaleError::UnrepresentableBound { .. } => {
                (Status::Unrepresentable, Verdict::Unrepresentable)
            }
            ScaleError::UnknownCol { .. }
            | ScaleError::UnknownRow { .. }
            | ScaleError::Problem(_)
            | ScaleError::Invariant(_)
            | _ => (Status::Refused, Verdict::Refused),
        };
        Row::failure(id, shape, status, verdict, published, source.to_string())
    }
}

/// Sorted, deduplicated collection of `.mps` and `.mps.gz` fixture paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSet {
    paths: Vec<PathBuf>,
}

impl FileSet {
    /// Recursively discovers unique `.mps` and `.mps.gz` paths under `roots`.
    ///
    /// # Panics
    ///
    /// Panics if `roots` is empty, no matching MPS files are found, or directory traversal fails.
    #[must_use]
    pub fn discover(roots: &[PathBuf]) -> Self {
        assert!(
            !roots.is_empty(),
            "--suite files requires at least one file or directory path"
        );
        let mut unique = BTreeSet::new();
        for root in roots {
            if root.is_dir() {
                Self::collect_dir(root, &mut unique);
            } else {
                let _ = unique.insert(root.clone());
            }
        }
        assert!(!unique.is_empty(), "no MPS files found in provided paths");
        Self {
            paths: unique.into_iter().collect(),
        }
    }

    /// Borrows the sorted fixture paths.
    #[must_use]
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    fn collect_dir(dir: &Path, out: &mut BTreeSet<PathBuf>) {
        let entries = std::fs::read_dir(dir)
            .unwrap_or_else(|err| panic!("failed to read `{}`: {err}", dir.display()));
        for entry in entries {
            let path = entry
                .unwrap_or_else(|err| panic!("failed to read entry in `{}`: {err}", dir.display()))
                .path();
            if path.is_dir() {
                Self::collect_dir(&path, out);
            } else if Self::is_mps(&path) {
                let _ = out.insert(path);
            }
        }
    }

    fn is_mps(path: &Path) -> bool {
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mps"))
        {
            return true;
        }
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
            && path
                .file_stem()
                .and_then(|stem| Path::new(stem).extension())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mps"))
    }
}

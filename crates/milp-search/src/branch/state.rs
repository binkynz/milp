//! Search-level immutable context, incumbent records, and exact cutoff helpers shared across
//! branch-and-bound workers.

use std::sync::Arc;

use num_traits::ToPrimitive as _;

use milp_core::invariant;
use milp_core::problem::{self, column, objective};
use milp_core::space::{self, lazy, validity};
use milp_exact::{number, value};
use milp_model::kernel::{model, structure};
use milp_model::lp_bridge::session;
use milp_presolve::{postsolve, record as presolve_record};
use milp_sym as symmetry;

/// Shared immutable problem representations for original and reduced spaces.
#[non_exhaustive]
#[derive(Clone)]
pub struct ProblemBundle {
    /// Active reduced/working problem solved at this level.
    pub problem: Arc<problem::Problem>,
    /// Original unpresolved problem for lazy callbacks and final exact checks.
    pub original_problem: Arc<problem::Problem>,
    /// Canonical CSR kernel model lowered from `problem`.
    pub kernel_model: Arc<model::Model>,
    /// Extracted clique, GUB, implication, and VUB tables for `problem`.
    pub structure: Arc<structure::Structure>,
    /// Bidirectional presolve/postsolve reconstruction map between original and reduced spaces.
    pub postsolve: Arc<postsolve::Postsolve>,
}

impl ProblemBundle {
    /// Creates a bundle assuming `problem` is unreduced (`original == problem`, identity postsolve).
    pub fn unreduced(problem: Arc<problem::Problem>) -> Result<Self, model::ModelError> {
        let km = Arc::new(model::Model::from_problem(&problem)?);
        let mut clk = milp_core::clock::DetClock::new(
            milp_core::clock::WorkerId::MAIN,
            milp_core::clock::FamilyWeights::uniform(),
        );
        let st = Arc::new(structure::Structure::extract_from_model(&km, &mut clk));
        let original = Arc::clone(&problem);
        let identity = postsolve::Postsolve::identity().with_reduced(&problem);

        Ok(Self {
            problem,
            original_problem: original,
            kernel_model: km,
            structure: st,
            postsolve: Arc::new(identity),
        })
    }

    /// Creates a full bundle pairing presolved problem, original problem, kernel model,
    /// structure tables, and postsolve mapping.
    #[must_use]
    pub const fn new(
        problem: Arc<problem::Problem>,
        original_problem: Arc<problem::Problem>,
        kernel_model: Arc<model::Model>,
        structure: Arc<structure::Structure>,
        postsolve: Arc<postsolve::Postsolve>,
    ) -> Self {
        Self {
            problem,
            original_problem,
            kernel_model,
            structure,
            postsolve,
        }
    }
}

/// Active lexicographic objective tier metadata and cutoff validity anchor.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectiveState {
    /// Identifier of the lexicographic level being minimized.
    pub active_level: objective::LevelId,
    /// Zero-based dense level index matching LP bridge objective slots.
    pub active_slot: usize,
    /// Whether further lexicographic levels follow or this is the final level.
    pub position: objective::Position,
    /// Exact hold tolerance rule applied upon finishing this level.
    pub hold_rule: objective::HoldRule,
    /// Constant objective offset `c0` such that original objective equals `c^T x + offset`.
    pub offset: i128,
    /// Base validity of claims derived at `active_level`: global at the first level, otherwise
    /// valid after the previous held level, so they hold at `active_level` and carry forward.
    pub base_validity: validity::Validity,
    /// `true` iff every nonzero objective term at this level lies on an integer column.
    pub all_integer_objective: bool,
    /// Objective lattice step `g >= 1` when every feasible objective value is a multiple of `g`.
    pub objective_grid: Option<i128>,
}

impl ObjectiveState {
    /// Builds objective metadata from `prob` at level slot `active_slot`, or an invariant error
    /// when no [`objective::LevelId`] can represent the slot.
    pub fn from_problem(
        prob: &problem::Problem,
        active_slot: usize,
    ) -> Result<Self, invariant::Error> {
        let active_level = u32::try_from(active_slot)
            .map(objective::LevelId::new)
            .map_err(|_| invariant::Error::new(&"branch::state::from_problem::active_slot"))?;
        let (position, hold_rule, offset, obj_terms_all_int, objective_grid) = if let Some(lvl) =
            prob.objectives().level(active_level)
        {
            let obj = prob.objectives().objective(lvl.objective());
            let all_int = obj.is_some_and(|o| {
                o.terms().iter().all(|(col, _)| {
                    prob.columns()
                        .get(*col)
                        .is_some_and(|c| c.integrality() == column::Integrality::Integer)
                })
            });
            let grid = lvl.grid().filter(|&g| {
                g >= 1
                    && all_int
                    && lvl.offset() % g == 0
                    && obj.is_some_and(|o| o.terms().iter().all(|(_, c)| i128::from(*c) % g == 0))
            });
            (lvl.position(), lvl.rule(), lvl.offset(), all_int, grid)
        } else {
            let all_int = prob
                .objectives()
                .objectives()
                .get(active_slot)
                .is_some_and(|o| {
                    o.terms().iter().all(|(col, _)| {
                        prob.columns()
                            .get(*col)
                            .is_some_and(|c| c.integrality() == column::Integrality::Integer)
                    })
                });
            (
                objective::Position::Last,
                objective::HoldRule::exact(),
                0_i128,
                all_int,
                None,
            )
        };

        Ok(Self {
            active_level,
            active_slot,
            position,
            hold_rule,
            offset,
            base_validity: match active_level.get().checked_sub(1) {
                None => prob.validity(),
                Some(held) => objective::View::new(
                    objective::LevelId::new(held),
                    objective::Position::Earlier,
                )
                .after(),
            },
            all_integer_objective: obj_terms_all_int,
            objective_grid,
        })
    }

    /// Converts a low-level exact [`value::Value`] safe dual bound into canonical [`number::Rational`],
    /// including this level's constant [`Self::offset`], tightening to the integer lattice (or
    /// [`Self::objective_grid`] when `grid > 1`) when every objective variable is integral.
    #[must_use]
    pub fn bound_from_safe(&self, safe: value::Value) -> number::Rational {
        self.snap_rational_to_lattice(&number::Rational::from_value(safe))
    }

    /// Adds [`Self::offset`] to `raw_lp_bound` and snaps onto the integer or objective grid
    /// lattice when every objective variable is integral.
    #[must_use]
    pub(crate) fn snap_rational_to_lattice(
        &self,
        raw_lp_bound: &number::Rational,
    ) -> number::Rational {
        let raw = raw_lp_bound.clone() + number::Rational::from(self.offset);
        if !self.all_integer_objective {
            return raw;
        }
        if let Some(grid) = self.objective_grid.filter(|&g| g > 1) {
            let g_big = num_bigint::BigInt::from(grid);
            let scaled =
                raw.to_big_rational() / num_rational::BigRational::from_integer(g_big.clone());
            let snapped = scaled.ceil().to_integer() * g_big;
            return number::Rational::from_big(num_rational::BigRational::from_integer(snapped));
        }
        if raw.as_i128().is_none() {
            number::Rational::from_big(raw.ceil_bigint().into())
        } else {
            raw
        }
    }

    /// Computes the exact reduced-cost cutoff bound for `incumbent`, tightening by one grid
    /// quantum when `self.position == Position::Last`, `prob.tie()` is empty, and all objective
    /// columns are integral.
    #[must_use]
    pub(crate) fn strict_rc_cutoff(
        &self,
        prob: &problem::Problem,
        incumbent: &number::Rational,
    ) -> number::Rational {
        let can_prune_ties =
            self.position == objective::Position::Last && prob.tie().entries().is_empty();
        if !can_prune_ties || !self.all_integer_objective {
            return incumbent.clone();
        }
        let grid = self.objective_grid.filter(|&g| g > 1).unwrap_or(1);
        if grid == 1 {
            let ceil_big = incumbent.ceil_bigint();
            return number::Rational::from_big(num_rational::BigRational::from_integer(
                ceil_big - num_bigint::BigInt::from(1),
            ));
        }
        let g_big = num_bigint::BigInt::from(grid);
        let scaled =
            incumbent.to_big_rational() / num_rational::BigRational::from_integer(g_big.clone());
        let snapped = (scaled.ceil().to_integer() - num_bigint::BigInt::from(1)) * g_big;

        number::Rational::from_big(num_rational::BigRational::from_integer(snapped))
    }

    /// Returns the level-scoped validity (`Reach::Level(active_level)`) required for any
    /// objective-cutoff-dependent fixing or deduction made at this level.
    #[must_use]
    pub fn cutoff_validity(&self) -> validity::Validity {
        objective::View::new(self.active_level, self.position).at_cutoff()
    }

    /// Computes a conservative integer LP cutoff from `incumbent` such that any node whose
    /// verified exact lower bound strictly exceeds the returned `i64` is provably dominated.
    #[must_use]
    pub fn safe_lp_cutoff(
        &self,
        prob: &problem::Problem,
        incumbent: &number::Rational,
    ) -> Option<i64> {
        let can_prune_ties =
            self.position == objective::Position::Last && prob.tie().entries().is_empty();
        self.safe_lp_cutoff_with_ties(can_prune_ties, incumbent)
    }

    /// Computes a conservative integer LP cutoff from `incumbent` without tightening for ties
    /// (preserving tied objectives when lower lexicographic ranks or tie vectors remain open).
    #[must_use]
    pub fn safe_lp_cutoff_without_ties(&self, incumbent: &number::Rational) -> Option<i64> {
        self.safe_lp_cutoff_with_ties(false, incumbent)
    }

    fn safe_lp_cutoff_with_ties(
        &self,
        can_prune_ties: bool,
        incumbent: &number::Rational,
    ) -> Option<i64> {
        let global_cut = if self.all_integer_objective
            && let Some(grid) = self.objective_grid.filter(|&g| g > 1)
        {
            if can_prune_ties {
                ceil_grid_i128(incumbent, grid)?.checked_sub(grid)?
            } else {
                floor_grid_i128(incumbent, grid)?
            }
        } else {
            let ceil_int = integer_ceil_i128(incumbent)?;
            if can_prune_ties && self.all_integer_objective {
                // Every integral feasible point achieves an integer objective; safe_bound > k - 1
                // proves no integer solution strictly improves upon incumbent `k` or ties at `< k`.
                ceil_int.checked_sub(1)?
            } else {
                // Otherwise only strictly worse values (> ceil(incumbent)) can be cut safely.
                ceil_int
            }
        };
        let adj = global_cut.checked_sub(self.offset)?;

        i64::try_from(adj).ok()
    }
}

/// How far presolve took the linear reductions of a level's problem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinearPresolve {
    /// Presolve did not run, or stopped before one pass over every linear reduction.
    #[default]
    Partial,
    /// At least one pass over every linear reduction ran to its end.
    Complete,
}

impl LinearPresolve {
    /// Reads how far the presolve that returned `outcome` got.
    ///
    /// Clique extraction follows the linear reductions of a round, so a first round stopped after
    /// it has completed them too.
    #[must_use]
    pub fn of(outcome: &presolve_record::Outcome) -> Self {
        let counts = match outcome {
            presolve_record::Outcome::Unchanged { counts, .. }
            | presolve_record::Outcome::Infeasible { counts, .. } => counts,
            presolve_record::Outcome::Reduced(reduced) => &reduced.counts,
            presolve_record::Outcome::Stopped(stopped) => &stopped.partial.counts,
        };
        if counts.rounds > 0 || counts.cliques_extracted > 0 {
            Self::Complete
        } else {
            Self::Partial
        }
    }
}

/// Complete immutable search context supplied to worker node execution at one level.
#[non_exhaustive]
#[derive(Clone)]
pub struct LevelContext {
    /// Reduced and original problem views plus kernel/postsolve tables.
    pub problems: ProblemBundle,
    /// Active objective level and cutoff conversion helpers.
    pub objective: ObjectiveState,
    /// Optional symmetry-breaking propagator shared across workers.
    pub symmetry: Option<Arc<symmetry::propagate::SymmetryPropagator>>,
    /// How far presolve took the linear reductions of `problems.problem`.
    pub linear_presolve: LinearPresolve,
}

impl LevelContext {
    /// Creates a [`LevelContext`] for `problems` targeting `active_slot`, failing as
    /// [`ObjectiveState::from_problem`] does.
    pub fn new(
        problems: ProblemBundle,
        active_slot: usize,
        symmetry: Option<Arc<symmetry::propagate::SymmetryPropagator>>,
    ) -> Result<Self, invariant::Error> {
        let objective = ObjectiveState::from_problem(&problems.problem, active_slot)?;

        Ok(Self {
            problems,
            objective,
            symmetry,
            linear_presolve: LinearPresolve::default(),
        })
    }

    /// Records how far presolve took the linear reductions of the problem.
    #[must_use]
    pub fn with_linear_presolve(mut self, linear_presolve: LinearPresolve) -> Self {
        self.linear_presolve = linear_presolve;
        self
    }
}

/// Exact lexicographic rank (objective levels + tie coordinates) in original problem space,
/// avoiding bounded `i128`/`i64` projection loss during dominance checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactRank {
    /// Exact original-space objective level values (minimized lexicographically).
    pub levels: Vec<number::Rational>,
    /// Exact original-space tie-coordinate sums (maximized lexicographically).
    pub tie: Vec<number::Rational>,
}

impl ExactRank {
    /// Creates an exact rank from original-space objective levels and tie-coordinate sums.
    pub fn new(levels: Vec<number::Rational>, tie: Vec<number::Rational>) -> Self {
        Self { levels, tie }
    }

    /// Compares two exact ranks using the solver's dominance order (smaller is better:
    /// levels minimized, then zero-padded tie coordinates maximized).
    pub fn cmp_rank(&self, other: &ExactRank) -> std::cmp::Ordering {
        let level_ord = self.levels.cmp(&other.levels);
        if level_ord != std::cmp::Ordering::Equal {
            return level_ord;
        }
        let max_tie = self.tie.len().max(other.tie.len());
        let zero = number::Rational::zero();
        for idx in 0..max_tie {
            let lhs = self.tie.get(idx).unwrap_or(&zero);
            let rhs = other.tie.get(idx).unwrap_or(&zero);
            let ord = rhs.cmp(lhs);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }

        std::cmp::Ordering::Equal
    }
}

/// Verified integral candidate solution with coordinates in both reduced and original spaces.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncumbentCandidate {
    /// Exact integral primal assignment in working/reduced problem coordinates.
    pub point: space::Point,
    /// Exact integral primal assignment uncrushed into original problem coordinates.
    pub original_point: space::Point,
    /// Exact rational vector in working/reduced coordinates (`i64` for integers, `Rational` for continuous).
    pub rational_values: Vec<number::Rational>,
    /// Exact rational vector in original uncrushed coordinates (`Rational` for continuous).
    pub original_rational_values: Vec<number::Rational>,
    /// Exact reduced-space objective value at the active level.
    pub active_value: number::Rational,
    /// Bounded lexicographic rank projection in original problem space, or `None` when a
    /// positive level exceeds `i128::MAX` (or `Value::ratio` fails) or a negative tie falls
    /// below `i64::MIN` so no optimistic fallback is ever stored.
    pub rank: Option<space::Rank>,
    /// Exact rational lexicographic rank (objective levels + tie coordinates) in original space.
    pub exact_rank: ExactRank,
    /// Provenance category of this candidate (`Node`, `Heuristic`, etc.).
    pub source: lazy::Source,
}

/// Incumbent holder wrapping a verified [`IncumbentCandidate`] and exactness flag.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncumbentState {
    /// Candidate solution and exact rank.
    pub candidate: IncumbentCandidate,
    /// Whether all constraints, continuous completions, and integral lazy families held in exact arithmetic.
    pub exact_proven: bool,
}

/// Accumulates monotonic best verified safe lower bounds across chunked LP steps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkBoundTracker {
    best_lower: Option<number::Rational>,
}

impl ChunkBoundTracker {
    /// Updates the tracked best verified dual lower bound from a chunk `outcome`.
    pub fn record(&mut self, obj: &ObjectiveState, outcome: &session::LpOutcome) {
        let cand = match outcome {
            session::LpOutcome::Optimal {
                safe_bound: Some(sb),
                ..
            } => Some(obj.bound_from_safe(sb.value())),
            session::LpOutcome::Cutoff { safe_bound } => {
                Some(obj.bound_from_safe(safe_bound.value()))
            }
            session::LpOutcome::Unsolved {
                bound: Some(sb), ..
            } => Some(obj.bound_from_safe(sb.value())),
            _ => None,
        };
        if let Some(next) = cand {
            self.best_lower = Some(match &self.best_lower {
                Some(cur) => cur.max(&next).clone(),
                None => next,
            });
        }
    }

    /// Returns the tightest verified rational bound accumulated across chunks.
    #[must_use]
    pub fn best_lower(&self) -> Option<&number::Rational> {
        self.best_lower.as_ref()
    }
}

/// Returns the tighter lower bound between an existing optional bound and a paused LP chunk outcome.
#[must_use]
pub fn merge_unsolved_lower(
    ctx: &LevelContext,
    current_lower: Option<&number::Rational>,
    unsolved: &session::LpOutcome,
) -> Option<number::Rational> {
    let mut tracker = ChunkBoundTracker::default();
    tracker.record(&ctx.objective, unsolved);
    if let session::LpOutcome::Unsolved {
        bound: Some(sb), ..
    } = unsolved
    {
        let rat = ctx.objective.bound_from_safe(sb.value());
        return Some(current_lower.map_or(rat.clone(), |c| c.max(&rat).clone()));
    }
    tracker
        .best_lower()
        .cloned()
        .or_else(|| current_lower.cloned())
}

fn integer_ceil_i128(q: &number::Rational) -> Option<i128> {
    if let Some(whole) = q.as_i128() {
        return Some(whole);
    }
    let big = q.to_big_rational();
    let ceil_big = big.ceil().to_integer();

    ceil_big.to_i128()
}

fn ceil_grid_i128(q: &number::Rational, grid: i128) -> Option<i128> {
    let g_big = num_bigint::BigInt::from(grid);
    let scaled = q.to_big_rational() / num_rational::BigRational::from_integer(g_big.clone());
    let snapped = scaled.ceil().to_integer() * g_big;

    snapped.to_i128()
}

fn floor_grid_i128(q: &number::Rational, grid: i128) -> Option<i128> {
    let g_big = num_bigint::BigInt::from(grid);
    let scaled = q.to_big_rational() / num_rational::BigRational::from_integer(g_big.clone());
    let snapped = scaled.floor().to_integer() * g_big;

    snapped.to_i128()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_exact::number;

    use crate::branch::state;

    #[test]
    fn base_validity_holds_at_its_own_level_and_joins_its_cutoff_across_level_ladder() {
        for levels in 1_u32..=4 {
            let mut mb = builder::Builder::new();
            let xs: Vec<_> = (0..levels).map(|_| mb.add_binary().unwrap()).collect();
            mb.add_linear_domain(
                xs.iter().map(|&x| (x, 1)).collect(),
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            for (k, &x) in xs.iter().enumerate() {
                mb.add_level(
                    objective::Sense::Minimize,
                    vec![(x, i64::from(u32::try_from(k).unwrap()) + 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            }
            let prob = Arc::new(mb.build().unwrap());
            for slot in 0..usize::try_from(levels).unwrap() {
                let obj = state::ObjectiveState::from_problem(&prob, slot).unwrap();
                let reach = obj.base_validity.reach();
                assert!(reach.holds_at(obj.active_level), "slot {slot} of {levels}");
                for later in obj.active_level.get()..levels.saturating_add(2) {
                    assert!(reach.holds_at(objective::LevelId::new(later)));
                }
                assert_eq!(
                    obj.base_validity.join(obj.cutoff_validity()),
                    Some(obj.cutoff_validity()),
                    "cutoff claims at slot {slot} of {levels}"
                );
                if let Some(prev) = obj.active_level.get().checked_sub(1) {
                    assert!(!reach.holds_at(objective::LevelId::new(prev)));
                }
            }
        }
    }

    #[test]
    fn unrepresentable_level_slot_fails_loudly_instead_of_targeting_level_zero() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let site = "branch::state::from_problem::active_slot";

        let err = state::ObjectiveState::from_problem(&prob, usize::MAX).unwrap_err();
        assert_eq!(err.at(), site);

        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let err = state::LevelContext::new(bundle, usize::MAX, None)
            .err()
            .unwrap();
        assert_eq!(err.at(), site);
    }

    #[test]
    fn objective_state_computes_conservative_integer_cutoff() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 3), (x1, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());

        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        assert!(ctx.objective.all_integer_objective);

        // At Last level with empty ties and integer objective, inc = 5 -> cutoff = 4 (lb > 4 implies lb >= 5).
        let inc5 = number::Rational::from(5_i128);
        assert_eq!(ctx.objective.safe_lp_cutoff(&prob, &inc5), Some(4));

        // Fractional bound 5/2 -> ceil = 3 -> cutoff = 2 (lb > 2 => integer obj >= 3).
        let frac = number::Rational::new(5, 2).unwrap();
        assert_eq!(ctx.objective.safe_lp_cutoff(&prob, &frac), Some(2));
    }

    #[test]
    fn objective_state_aligns_bounds_and_cutoffs_to_objective_grid() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        // Coefficients (4, 6) and offset 2 yield objective_grid = 2 via raw level.
        let obj_id = mb.objective(vec![(x0, 4), (x1, 6)]).unwrap();
        mb.level(objective::Level::new(
            obj_id,
            2_i128,
            Some(2_i128),
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        assert_eq!(ctx.objective.objective_grid, Some(2));

        // safe = 5 -> raw = 7 -> snapped up to multiple of 2 = 8.
        let safe5 = milp_exact::value::Value::from_i128(5);
        assert_eq!(
            ctx.objective.bound_from_safe(safe5),
            number::Rational::from(8_i128)
        );
        // safe = 9/2 -> raw = 13/2 -> snapped up to multiple of 2 = 8.
        let safe_half = milp_exact::value::Value::new(milp_exact::wide::Wide::from_i128(9), 1);
        assert_eq!(
            ctx.objective.bound_from_safe(safe_half),
            number::Rational::from(8_i128)
        );
        // Negative safe = -7 -> raw = -5 -> snapped up to multiple of 2 = -4.
        let safe_neg = milp_exact::value::Value::from_i128(-7);
        assert_eq!(
            ctx.objective.bound_from_safe(safe_neg),
            number::Rational::from(-4_i128)
        );

        // Position::Last, empty ties, inc = 10 -> global_cut = 8 -> adj = 8 - 2 = 6.
        let inc10 = number::Rational::from(10_i128);
        assert_eq!(ctx.objective.safe_lp_cutoff(&prob, &inc10), Some(6));

        // Position::Earlier must preserve ties: inc = 10 -> global_cut = 10 -> adj = 10 - 2 = 8,
        // while off-grid inc = 9 -> floor_grid(9, 2) = 8 -> adj = 6.
        let mut earlier_obj = ctx.objective;
        earlier_obj.position = objective::Position::Earlier;
        assert_eq!(earlier_obj.safe_lp_cutoff(&prob, &inc10), Some(8));
        let inc9 = number::Rational::from(9_i128);
        assert_eq!(earlier_obj.safe_lp_cutoff(&prob, &inc9), Some(6));
    }
}

//! Exact primal/dual proofs, recession ray verification, Farkas certificates, and VIPR proof DAGs.
//!
//! # References
//!
//! - Vasek Chvatal (1983). Linear Programming. W. H. Freeman.
//! - Kevin Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.

use std::fmt;

use thiserror::Error;

use crate::problem::{self, column, constraint, objective, value};
use crate::space::{self, hold, lazy, validity};

pub mod farkas;
pub mod vipr;

#[cfg(test)]
mod tests;

/// Primal solution accepted together with its solver comparison rank and witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted<W> {
    point: space::Point,
    rank: space::Rank,
    witness: W,
}

impl<W> Accepted<W> {
    /// Records an accepted primal `point`, lexicographic `rank`, and solver `witness`.
    pub fn new(point: space::Point, rank: space::Rank, witness: W) -> Accepted<W> {
        Accepted {
            point,
            rank,
            witness,
        }
    }

    /// Returns the accepted integral point.
    pub fn point(&self) -> &space::Point {
        &self.point
    }

    /// Returns the full lexicographic comparison rank of this solution.
    pub fn rank(&self) -> &space::Rank {
        &self.rank
    }

    /// Returns the objective value at the solved level, if present in the rank.
    pub fn value(&self) -> Option<value::Value> {
        self.rank.value()
    }

    /// Returns a reference to the attached solver witness.
    pub fn witness(&self) -> &W {
        &self.witness
    }

    /// Maps the attached witness while keeping the point and rank unchanged.
    pub fn map_witness<U>(self, map: impl FnOnce(W) -> U) -> Accepted<U> {
        Accepted {
            point: self.point,
            rank: self.rank,
            witness: map(self.witness),
        }
    }
}

/// Verified optimality proof at a single lexicographic level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Optimality {
    point: space::Point,
    rank: space::Rank,
    level: objective::LevelId,
    claim: Option<vipr::ProofClaim>,
}

impl Optimality {
    /// Creates an optimality proof for `point` and `rank` at `level`.
    pub fn new(point: space::Point, rank: space::Rank, level: objective::LevelId) -> Optimality {
        Optimality {
            point,
            rank,
            level,
            claim: None,
        }
    }

    /// Attaches an optional verified VIPR proof claim supporting optimality at this level.
    pub fn with_claim(mut self, claim: vipr::ProofClaim) -> Optimality {
        self.claim = Some(claim);
        self
    }

    /// Returns the optimal primal point.
    pub fn point(&self) -> &space::Point {
        &self.point
    }

    /// Returns the lexicographic comparison rank of the optimal point.
    pub fn rank(&self) -> &space::Rank {
        &self.rank
    }

    /// Returns the exact optimal value at this level, if recorded in `rank`.
    pub fn value(&self) -> Option<value::Value> {
        self.rank.value()
    }

    /// Returns the proved lexicographic level identifier.
    pub fn level(&self) -> objective::LevelId {
        self.level
    }

    /// Returns the attached VIPR optimality/bound claim, if present.
    pub fn claim(&self) -> Option<&vipr::ProofClaim> {
        self.claim.as_ref()
    }
}

/// Verified infeasibility-or-unboundedness witness at a lexicographic level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InfeasibleOrUnbounded {
    level: objective::LevelId,
    ray: Ray,
    validity: validity::Validity,
}

impl InfeasibleOrUnbounded {
    /// Creates an infeasible-or-unbounded certificate at `level` with verified recession `ray`
    /// and holding-scope `validity`.
    pub fn new(
        level: objective::LevelId,
        ray: Ray,
        validity: validity::Validity,
    ) -> InfeasibleOrUnbounded {
        InfeasibleOrUnbounded {
            level,
            ray,
            validity,
        }
    }

    /// Returns the lexicographic level where the ray improves indefinitely.
    pub fn level(&self) -> objective::LevelId {
        self.level
    }

    /// Returns the verified exact recession ray.
    pub fn ray(&self) -> &Ray {
        &self.ray
    }

    /// Returns the scope over which this ray witness holds.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }
}

/// Verified unboundedness witness combining a feasible primal point and an improving recession ray.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unbounded<W> {
    point: Accepted<W>,
    ray: Ray,
    level: objective::LevelId,
}

impl<W> Unbounded<W> {
    /// Creates an unboundedness certificate from feasible `point`, verified `ray`, and `level`.
    pub fn new(point: Accepted<W>, ray: Ray, level: objective::LevelId) -> Unbounded<W> {
        Unbounded { point, ray, level }
    }

    /// Returns the feasible base point from which stepping along `ray` remains feasible.
    pub fn point(&self) -> &Accepted<W> {
        &self.point
    }

    /// Returns the verified recession ray.
    pub fn ray(&self) -> &Ray {
        &self.ray
    }

    /// Returns the lexicographic level that decreases indefinitely along the ray.
    pub fn level(&self) -> objective::LevelId {
        self.level
    }
}

/// Complete exact outcome proof for a solve or level.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Proven {
    /// Problem or level solved to exact proven optimality.
    Optimal(Optimality),
    /// Problem proved infeasible with an exact rational Farkas or VIPR certificate.
    Infeasible(farkas::FarkasCertificate),
    /// Problem proved infeasible or unbounded at `InfeasibleOrUnbounded::level`.
    InfeasibleOrUnbounded(InfeasibleOrUnbounded),
    /// Active level proved unbounded from feasible `point` along verified `ray`.
    Unbounded {
        /// Feasible integral base point.
        point: space::Point,
        /// Rank of the feasible base point.
        rank: space::Rank,
        /// Verified improving recession ray.
        ray: Ray,
        /// Unbounded lexicographic level.
        level: objective::LevelId,
    },
}

/// Policy specifying which earlier lexicographic levels restrict a candidate recession [`Ray`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeldLevels<'a> {
    /// Enforce non-increase on every objective level strictly before the active level.
    AllEarlier,
    /// Enforce non-increase only on the listed held objective levels (skipping dropped levels).
    Only(&'a [objective::LevelId]),
}

impl HeldLevels<'_> {
    fn includes(self, earlier: objective::LevelId) -> bool {
        match self {
            HeldLevels::AllEarlier => true,
            HeldLevels::Only(held) => held.iter().any(|id| id.slot() == earlier.slot()),
        }
    }
}

/// Exact integer recession direction `d` stored in strictly increasing [`column::Id`] order
/// with non-zero `i128` step sizes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ray {
    entries: Vec<(column::Id, i128)>,
}

impl Ray {
    /// Wraps raw `(column, delta)` pairs without checking canonical order or feasibility.
    ///
    /// Use [`Ray::check`] or [`Ray::check_at`] to validate the ray against a [`problem::Problem`].
    pub fn new(entries: Vec<(column::Id, i128)>) -> Ray {
        Ray { entries }
    }

    /// Returns the ray entries in declared order.
    pub fn entries(&self) -> &[(column::Id, i128)] {
        &self.entries
    }

    /// Verifies that `self` is a valid global recession direction for `problem` at active
    /// `level` under held `effects` and lazy `families`.
    ///
    /// Checks strict ordering, non-zero steps, column side compatibility, linear constraints,
    /// cardinality binary invariance, fixed-active `If`/`Iff` and fixed-inactive `OnlyIf`/`Iff`
    /// indicator constraints, held boxes/constraints, lazy family locks, earlier held-level
    /// non-increase, and strict objective improvement at `level`.
    pub fn check(
        &self,
        problem: &problem::Problem,
        level: objective::LevelId,
        effects: &[hold::Effect],
        families: &[&dyn lazy::LazyFamily],
    ) -> Result<(), Refusal> {
        self.check_with_held_levels(problem, level, effects, families, HeldLevels::AllEarlier)
    }

    /// Verifies [`Ray::check`] while restricting earlier-level objective non-increase checks to
    /// `held_levels`.
    pub fn check_with_held_levels(
        &self,
        problem: &problem::Problem,
        level: objective::LevelId,
        effects: &[hold::Effect],
        families: &[&dyn lazy::LazyFamily],
        held_levels: HeldLevels<'_>,
    ) -> Result<(), Refusal> {
        self.check_common(problem, level, effects, families, held_levels)?;

        for (cid, item) in problem.constraints().iter() {
            if let constraint::ConstraintKind::Indicator(ind) = item.kind()
                && let Some(lit) = problem.columns().get(ind.literal())
            {
                if ind.mode().includes_if() && is_fixed_active(lit, ind.active_on()) {
                    let activity = dot_with_entries(ind.terms(), &self.entries)?;
                    if !recedes_inside_range(activity, ind.range()) {
                        return Err(Refusal::Indicator(cid));
                    }
                } else if ind.mode().includes_only_if() && is_fixed_inactive(lit, ind.active_on()) {
                    let activity = dot_with_entries(ind.terms(), &self.entries)?;
                    if !recedes_outside_range_unanchored(activity, ind.range()) {
                        return Err(Refusal::Indicator(cid));
                    }
                }
            }
        }

        Ok(())
    }

    /// Verifies both global recession compatibility and base-point indicator activation
    /// compatibility at `point` across all `If`, `OnlyIf`, and `Iff` indicators.
    pub fn check_at(
        &self,
        problem: &problem::Problem,
        point: &space::Point,
        level: objective::LevelId,
        effects: &[hold::Effect],
        families: &[&dyn lazy::LazyFamily],
    ) -> Result<(), Refusal> {
        self.check_at_with_held_levels(
            problem,
            point,
            level,
            effects,
            families,
            HeldLevels::AllEarlier,
        )
    }

    /// Verifies [`Ray::check_at`] while restricting earlier-level objective non-increase checks to
    /// `held_levels`.
    pub fn check_at_with_held_levels(
        &self,
        problem: &problem::Problem,
        point: &space::Point,
        level: objective::LevelId,
        effects: &[hold::Effect],
        families: &[&dyn lazy::LazyFamily],
        held_levels: HeldLevels<'_>,
    ) -> Result<(), Refusal> {
        if point.values().len() != problem.columns().len() {
            return Err(Refusal::PointMismatch);
        }
        self.check_common(problem, level, effects, families, held_levels)?;

        for (cid, item) in problem.constraints().iter() {
            if let constraint::ConstraintKind::Indicator(ind) = item.kind() {
                let Some(lit_val) = point.value(ind.literal()) else {
                    return Err(Refusal::Indicator(cid));
                };
                if lit_val == ind.active_on().value() {
                    if ind.mode().includes_if() {
                        let activity = dot_with_entries(ind.terms(), &self.entries)?;
                        if !recedes_inside_range(activity, ind.range()) {
                            return Err(Refusal::Indicator(cid));
                        }
                    }
                } else if lit_val == ind.active_on().other().value() {
                    if ind.mode().includes_only_if() {
                        let activity = dot_with_entries(ind.terms(), &self.entries)?;
                        let base_activity = dot_with_slice(ind.terms(), point.values())?;
                        if !recedes_outside_range(activity, base_activity, ind.range()) {
                            return Err(Refusal::Indicator(cid));
                        }
                    }
                } else {
                    return Err(Refusal::Indicator(cid));
                }
            }
        }

        Ok(())
    }

    fn check_common(
        &self,
        problem: &problem::Problem,
        level: objective::LevelId,
        effects: &[hold::Effect],
        families: &[&dyn lazy::LazyFamily],
        held_levels: HeldLevels<'_>,
    ) -> Result<(), Refusal> {
        if self.entries.is_empty() {
            return Err(Refusal::Empty);
        }

        let mut prev: Option<column::Id> = None;
        for &(col_id, _) in &self.entries {
            if let Some(last) = prev
                && col_id <= last
            {
                return Err(Refusal::Order);
            }
            prev = Some(col_id);
        }

        for &(col_id, delta) in &self.entries {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(Refusal::Unknown(col_id));
            };
            if delta == 0 {
                return Err(Refusal::Column(col_id));
            }
            if delta > 0 && matches!(col.upper(), column::Side::Finite(_)) {
                return Err(Refusal::Column(col_id));
            }
            if delta < 0 && matches!(col.lower(), column::Side::Finite(_)) {
                return Err(Refusal::Column(col_id));
            }
        }

        for &(col_id, delta) in &self.entries {
            for family in families {
                if (family.support().contains(&col_id) || family.owned().contains(&col_id))
                    && family_refuses_step(*family, col_id, delta)
                {
                    return Err(Refusal::Lazy(family.id()));
                }
            }
        }

        for effect in effects {
            for &(held_col, _) in effect.boxes() {
                if step_for(&self.entries, held_col) > 0 {
                    return Err(Refusal::Held(held_col));
                }
            }
            for &(held_cid, _) in effect.ranges() {
                let Some(item) = problem.constraints().get(held_cid) else {
                    return Err(Refusal::Constraint(held_cid));
                };
                if let Some(terms) = constraint_linear_terms(item.kind()) {
                    let dot = dot_with_entries(terms, &self.entries)?;
                    if dot > 0 {
                        return Err(Refusal::Constraint(held_cid));
                    }
                }
            }
        }

        for (cid, item) in problem.constraints().iter() {
            match item.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    let activity = dot_with_entries(lin.terms(), &self.entries)?;
                    if !recedes_inside_range(activity, lin.range()) {
                        return Err(Refusal::Constraint(cid));
                    }
                }
                constraint::ConstraintKind::Cardinality(card) => {
                    if card
                        .columns()
                        .iter()
                        .any(|&c| step_for(&self.entries, c) != 0)
                    {
                        return Err(Refusal::Constraint(cid));
                    }
                }
                constraint::ConstraintKind::Indicator(ind) => {
                    if step_for(&self.entries, ind.literal()) != 0 {
                        return Err(Refusal::Indicator(cid));
                    }
                }
            }
        }

        let Some(active_lvl) = problem.objectives().level(level) else {
            return Err(Refusal::Level(level));
        };
        for (earlier_id, earlier_lvl) in problem.objectives().levels() {
            if earlier_id >= level {
                break;
            }
            if !held_levels.includes(earlier_id) {
                continue;
            }
            let Some(obj) = problem.objectives().objective(earlier_lvl.objective()) else {
                return Err(Refusal::Level(earlier_id));
            };
            let rate = dot_with_entries(obj.terms(), &self.entries)?;
            if rate > 0 {
                return Err(Refusal::Level(earlier_id));
            }
        }

        let Some(active_obj) = problem.objectives().objective(active_lvl.objective()) else {
            return Err(Refusal::Level(level));
        };
        let active_rate = dot_with_entries(active_obj.terms(), &self.entries)?;
        if active_rate >= 0 {
            return Err(Refusal::Level(level));
        }

        Ok(())
    }
}

/// Reason a candidate recession [`Ray`] or proof check was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Error)]
pub enum Refusal {
    /// Ray carried no nonzero step entries.
    #[error("recession ray is empty")]
    Empty,
    /// Ray entries were not strictly sorted by ascending column identifier.
    #[error("recession ray entries are out of column order or contain duplicates")]
    Order,
    /// Ray referenced a column identifier absent from the problem.
    #[error("recession ray references unknown column {0:?}")]
    Unknown(column::Id),
    /// Column bounds or zero-step entry forbid stepping along the ray.
    #[error("recession ray violates bounds or non-zero requirement on column {0:?}")]
    Column(column::Id),
    /// An active held level box bound forbids increasing this column.
    #[error("recession ray violates held box upper cap on column {0:?}")]
    Held(column::Id),
    /// Ray fails recession compatibility on this linear, cardinality, or held constraint.
    #[error("recession ray violates constraint {0:?}")]
    Constraint(constraint::Id),
    /// Ray violates an active indicator constraint.
    #[error("recession ray violates active indicator constraint {0:?}")]
    Indicator(constraint::Id),
    /// Lazy family locks or opaque lock declaration refuse movement along the ray.
    #[error("recession ray violates locks on lazy family {0:?}")]
    Lazy(lazy::Id),
    /// Ray failed either earlier-level hold monotonicity or active-level strict descent.
    #[error("recession ray fails objective requirement at level {0:?}")]
    Level(objective::LevelId),
    /// Base point length does not match the problem's column count.
    #[error("base point length does not match problem column count")]
    PointMismatch,
    /// Exact `i128` inner product overflowed.
    #[error("recession ray inner product overflowed exact i128 arithmetic")]
    Overflow,
}

impl fmt::Display for Ray {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Ray({} entries)", self.entries.len())
    }
}

fn step_for(entries: &[(column::Id, i128)], target: column::Id) -> i128 {
    match entries.binary_search_by_key(&target, |&(col, _)| col) {
        Ok(pos) => entries.get(pos).map_or(0, |&(_, delta)| delta),
        Err(_) => 0,
    }
}

fn dot_with_entries(
    terms: &[(column::Id, i64)],
    entries: &[(column::Id, i128)],
) -> Result<i128, Refusal> {
    let mut total = 0_i128;
    for &(col, coeff) in terms {
        let delta = step_for(entries, col);
        if delta != 0 && coeff != 0 {
            let term = i128::from(coeff)
                .checked_mul(delta)
                .ok_or(Refusal::Overflow)?;
            total = total.checked_add(term).ok_or(Refusal::Overflow)?;
        }
    }

    Ok(total)
}

fn dot_with_slice(terms: &[(column::Id, i64)], values: &[i64]) -> Result<i128, Refusal> {
    let mut total = 0_i128;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let val = *values.get(col.slot()).ok_or(Refusal::Unknown(col))?;
        let term = i128::from(coeff)
            .checked_mul(i128::from(val))
            .ok_or(Refusal::Overflow)?;
        total = total.checked_add(term).ok_or(Refusal::Overflow)?;
    }

    Ok(total)
}

fn recedes_inside_range(activity: i128, range: crate::domain::Range) -> bool {
    let (lower, upper) = range.bounds();
    if lower.is_some() && activity < 0 {
        return false;
    }
    if upper.is_some() && activity > 0 {
        return false;
    }

    true
}

fn recedes_outside_range_unanchored(activity: i128, range: crate::domain::Range) -> bool {
    if activity == 0 {
        return true;
    }
    match range {
        crate::domain::Range::AtLeast(_) => activity <= 0,
        crate::domain::Range::AtMost(_) => activity >= 0,
        crate::domain::Range::Equal(_) | crate::domain::Range::Between(_) => false,
    }
}

fn recedes_outside_range(activity: i128, base_activity: i128, range: crate::domain::Range) -> bool {
    if range.contains(base_activity) {
        return false;
    }
    if activity == 0 {
        return true;
    }
    match range {
        crate::domain::Range::AtLeast(_) => activity <= 0,
        crate::domain::Range::AtMost(_) => activity >= 0,
        crate::domain::Range::Equal(target) => {
            if base_activity < i128::from(target) {
                activity <= 0
            } else {
                activity >= 0
            }
        }
        crate::domain::Range::Between(_) => {
            if let (Some(lo), _) = range.bounds()
                && base_activity < i128::from(lo)
            {
                activity <= 0
            } else {
                activity >= 0
            }
        }
    }
}

fn is_fixed_active(lit: &column::Column, active_on: constraint::ActiveOn) -> bool {
    let target = active_on.value();
    lit.lower() == column::Side::Finite(target) && lit.upper() == column::Side::Finite(target)
}

fn is_fixed_inactive(lit: &column::Column, active_on: constraint::ActiveOn) -> bool {
    let target = active_on.other().value();
    lit.lower() == column::Side::Finite(target) && lit.upper() == column::Side::Finite(target)
}

fn constraint_linear_terms(kind: &constraint::ConstraintKind) -> Option<&[(column::Id, i64)]> {
    match kind {
        constraint::ConstraintKind::Linear(lin) => Some(lin.terms()),
        constraint::ConstraintKind::Indicator(ind) => Some(ind.terms()),
        constraint::ConstraintKind::Cardinality(_) => None,
    }
}

fn family_refuses_step(family: &dyn lazy::LazyFamily, col: column::Id, delta: i128) -> bool {
    match family.locks(col) {
        None => true,
        Some(locks) => (delta > 0 && locks.up() > 0) || (delta < 0 && locks.down() > 0),
    }
}

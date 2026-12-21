//! Exact primal/dual proofs, recession ray verification, Farkas certificates, and VIPR proof DAGs.
//!
//! # References
//!
//! - Vasek Chvatal (1983). Linear Programming. W. H. Freeman.
//! - Kevin Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.

use crate::problem::{objective, value};
use crate::space::{self, validity};

pub mod farkas;
mod ray;
pub mod vipr;

#[cfg(test)]
mod tests;

pub use self::ray::{HeldLevels, Ray, RayCheck, Refusal, is_fixed_active, is_fixed_inactive};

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

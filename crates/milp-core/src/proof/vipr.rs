//! Branch-and-cut proofs in the VIPR 1.0 vocabulary.
//!
//! A [`Certificate`] is the parsed form of a VIPR file, section by section, and serves the solver
//! and the file formats alike:
//!
//! | Section | Field | Contents |
//! | --- | --- | --- |
//! | `VAR`, `INT` | [`vars`](Certificate::vars) | names and integrality |
//! | `OBJ` | [`objective`](Certificate::objective) | sense and coefficients |
//! | `CON` | [`axioms`](Certificate::axioms) | rows and variable bounds taken as given |
//! | `RTP` | [`goal`](Certificate::goal) | relation to prove |
//! | `SOL` | [`solutions`](Certificate::solutions) | feasible points |
//! | `DER` | [`steps`](Certificate::steps) | facts derived one after the other |
//!
//! [`FactId`] numbers axioms and steps consecutively, as VIPR does. A step may only refer to facts
//! before it, so replaying the steps in order cannot run in circles.
//!
//! # Verification
//!
//! [`Certificate::verify`] checks that the certificate is right about itself: every solution
//! satisfies the axioms, every step follows from its [`ProofStep`], and the goal is proved.
//! [`Certificate::verify_against`] also checks that the axioms, variables, objective, and solutions
//! belong to a given [`Problem`](crate::problem::Problem).
//!
//! Each step carries the set of assumptions that it rests on. Only a split can discharge one, and a
//! fact with an open assumption never proves the goal. A step is accepted when its reason
//! *dominates* it: the reason proves the same linear form with an equal or tighter side, or a
//! contradiction.
//!
//! VIPR objectives have no constant, so goals refer to the linear part of an objective.

mod axiom;
mod verify;

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;

use milp_exact::Rational;

use crate::coord::OrigCol;
use crate::domain::{Interval, ObjSense, RelSense};
use crate::index::{self, IndexVec};

index::define_index_id! {
    /// Position of an axiom or step: axioms come first, steps follow.
    pub struct FactId;
}

impl fmt::Display for FactId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "fact#{}", self.get())
    }
}

/// Linear relation `terms sense rhs` with merged, nonzero terms in ascending column order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Statement {
    terms: Vec<(OrigCol, Rational)>,
    sense: RelSense,
    rhs: Rational,
}

impl Statement {
    /// Builds a relation, adding up repeated columns and dropping zeros.
    #[must_use]
    pub fn new(
        terms: impl IntoIterator<Item = (OrigCol, Rational)>,
        sense: RelSense,
        rhs: Rational,
    ) -> Statement {
        let mut merged: BTreeMap<OrigCol, Rational> = BTreeMap::new();
        for (col, value) in terms {
            *merged.entry(col).or_default() += value;
        }
        merged.retain(|_, value| !value.is_zero());
        Statement {
            terms: merged.into_iter().collect(),
            sense,
            rhs,
        }
    }

    /// Returns the coefficients in ascending column order.
    #[must_use]
    pub fn terms(&self) -> &[(OrigCol, Rational)] {
        &self.terms
    }

    /// Returns the relation between the two sides.
    #[must_use]
    pub const fn sense(&self) -> RelSense {
        self.sense
    }

    /// Returns the right-hand side.
    #[must_use]
    pub const fn rhs(&self) -> &Rational {
        &self.rhs
    }

    /// Returns `true` if the relation has no terms and is false, such as `0 >= 1`.
    #[must_use]
    pub fn is_contradiction(&self) -> bool {
        self.terms.is_empty() && !self.admits(&Rational::ZERO)
    }

    /// Returns `true` if the relation has no terms and is true, such as `0 <= 1`.
    #[must_use]
    pub fn is_tautology(&self) -> bool {
        self.terms.is_empty() && self.admits(&Rational::ZERO)
    }

    /// Returns `true` if `other` follows from this relation without combining or scaling anything.
    #[must_use]
    pub fn dominates(&self, other: &Statement) -> bool {
        if self.is_contradiction() || other.is_tautology() {
            return true;
        }
        self.terms == other.terms
            && match (self.sense, other.sense) {
                (RelSense::Eq, _) => other.admits(&self.rhs),
                (RelSense::Le, RelSense::Le) => self.rhs <= other.rhs,
                (RelSense::Ge, RelSense::Ge) => self.rhs >= other.rhs,
                (RelSense::Le | RelSense::Ge, _) => false,
            }
    }

    /// Returns `true` if a left-hand side equal to `activity` satisfies the relation.
    #[must_use]
    pub fn admits(&self, activity: &Rational) -> bool {
        match self.sense {
            RelSense::Le => *activity <= self.rhs,
            RelSense::Eq => *activity == self.rhs,
            RelSense::Ge => *activity >= self.rhs,
        }
    }
}

/// Variable declared by a certificate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variable {
    /// Symbolic name.
    pub name: String,
    /// Whether only integer values are allowed.
    pub is_integral: bool,
}

/// Objective of a certificate, without a constant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objective {
    /// Optimization direction.
    pub sense: ObjSense,
    /// Coefficients in any order; repeated columns add up.
    pub terms: Vec<(OrigCol, Rational)>,
}

/// Named relation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fact {
    /// Symbolic name.
    pub name: String,
    /// The relation itself.
    pub statement: Statement,
}

/// Reason of a derived fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofStep {
    /// `asm`: assumed until a split discharges it.
    Assumption,
    /// `lin`: sum of earlier facts times multipliers.
    ///
    /// After applying the signs of the multipliers, all inequalities must point the same way.
    Linear(Vec<(FactId, Rational)>),
    /// `rnd`: a [`Linear`](Self::Linear) sum with its side rounded to an integer.
    ///
    /// The sum must have integer coefficients on integral variables only.
    Rounded(Vec<(FactId, Rational)>),
    /// `uns`: the fact holds in both cases of a split.
    ///
    /// The cases are assumptions `a <= b` and `a >= b + 1` in either order, where `a` has integer
    /// coefficients on integral variables only and `b` is an integer.
    Unsplit {
        /// Fact that proves the first case.
        first: FactId,
        /// Assumption that defines the first case.
        first_case: FactId,
        /// Fact that proves the second case.
        second: FactId,
        /// Assumption that defines the second case.
        second_case: FactId,
    },
    /// `sol`: the objective is at least as good as in the best listed solution.
    ///
    /// This cuts off worse points, which is sound because a goal only speaks of the optimum.
    Solution,
}

/// Fact together with its reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    /// Derived fact.
    pub fact: Fact,
    /// Why it holds.
    pub step: ProofStep,
}

/// Feasible point; columns without an entry are zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Solution {
    /// Symbolic name.
    pub name: String,
    /// Values by column.
    pub values: BTreeMap<OrigCol, Rational>,
}

impl Solution {
    /// Returns the exact value of a linear form at this point.
    fn dot(&self, terms: &[(OrigCol, Rational)]) -> Rational {
        let mut sum = Rational::ZERO;
        for (col, coefficient) in terms {
            if let Some(value) = self.values.get(col) {
                sum += coefficient * value;
            }
        }
        sum
    }
}

/// Relation that a certificate sets out to prove.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Goal {
    /// The model has no solution.
    Infeasible,
    /// The optimal objective value, without any constant, lies in the interval.
    ///
    /// The dual side is proved by a derived fact and the primal side by a listed solution. Which
    /// side is which depends on the sense of the objective.
    Range(Interval<Rational>),
}

/// Typestate marker for a certificate whose steps have not yet been verified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Unverified;

/// Typestate marker for a certificate that has passed verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Verified;

/// Complete VIPR proof parameterized by its verification state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate<State = Unverified> {
    vars: IndexVec<OrigCol, Variable>,
    objective: Objective,
    axioms: Vec<Fact>,
    goal: Goal,
    solutions: Vec<Solution>,
    steps: Vec<Derivation>,
    state: PhantomData<State>,
}

impl<State> Certificate<State> {
    /// Returns the declared variables.
    #[must_use]
    pub const fn vars(&self) -> &IndexVec<OrigCol, Variable> {
        &self.vars
    }

    /// Returns the model objective.
    #[must_use]
    pub const fn objective(&self) -> &Objective {
        &self.objective
    }

    /// Returns the facts taken from the model.
    #[must_use]
    pub fn axioms(&self) -> &[Fact] {
        &self.axioms
    }

    /// Returns the relation the certificate sets out to prove.
    #[must_use]
    pub const fn goal(&self) -> &Goal {
        &self.goal
    }

    /// Returns the listed feasible points.
    #[must_use]
    pub fn solutions(&self) -> &[Solution] {
        &self.solutions
    }

    /// Returns the derived steps in replay order.
    #[must_use]
    pub fn steps(&self) -> &[Derivation] {
        &self.steps
    }
}

impl Certificate<Unverified> {
    /// Constructs an unverified proof draft from its sections.
    #[must_use]
    pub fn draft(
        vars: IndexVec<OrigCol, Variable>,
        objective: Objective,
        axioms: Vec<Fact>,
        goal: Goal,
        solutions: Vec<Solution>,
        steps: Vec<Derivation>,
    ) -> Certificate<Unverified> {
        Certificate {
            vars,
            objective,
            axioms,
            goal,
            solutions,
            steps,
            state: PhantomData,
        }
    }

    /// Mutable access to declared variables before verification.
    pub fn vars_mut(&mut self) -> &mut IndexVec<OrigCol, Variable> {
        &mut self.vars
    }

    /// Mutable access to the objective before verification.
    pub fn objective_mut(&mut self) -> &mut Objective {
        &mut self.objective
    }

    /// Mutable access to axioms before verification.
    pub fn axioms_mut(&mut self) -> &mut Vec<Fact> {
        &mut self.axioms
    }

    /// Replaces the goal before verification.
    pub fn set_goal(&mut self, goal: Goal) {
        self.goal = goal;
    }

    /// Mutable access to listed solutions before verification.
    pub fn solutions_mut(&mut self) -> &mut Vec<Solution> {
        &mut self.solutions
    }

    /// Mutable access to derived steps before verification.
    pub fn steps_mut(&mut self) -> &mut Vec<Derivation> {
        &mut self.steps
    }
}

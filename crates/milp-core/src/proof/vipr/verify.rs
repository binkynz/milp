//! Replay of a certificate.

use std::collections::BTreeSet;
use std::marker::PhantomData;

use milp_exact::Rational;

use super::{
    Certificate, Derivation, Fact, FactId, Goal, Objective, ProofStep, Statement, Unverified,
    Verified,
};
use crate::coord::OrigCol;
use crate::domain::{BoundSide, ObjSense, RelSense};
use crate::index::{IndexVec, Key};
use crate::proof::Error;

impl Objective {
    /// States that the objective is at most `rhs`.
    pub(super) fn at_most(&self, rhs: Rational) -> Statement {
        Statement::new(self.terms.iter().cloned(), RelSense::Le, rhs)
    }

    /// States that the objective is at least as good as `value`.
    fn no_worse_than(&self, value: Rational) -> Statement {
        let sense = match self.sense {
            ObjSense::Minimize => RelSense::Le,
            ObjSense::Maximize => RelSense::Ge,
        };
        Statement::new(self.terms.iter().cloned(), sense, value)
    }

    /// States that the objective is no better than `value`.
    fn no_better_than(&self, value: Rational) -> Statement {
        let sense = match self.sense {
            ObjSense::Minimize => RelSense::Ge,
            ObjSense::Maximize => RelSense::Le,
        };
        Statement::new(self.terms.iter().cloned(), sense, value)
    }
}

impl Certificate<Unverified> {
    /// Verifies that the goal follows from the axioms, promoting this draft to
    /// [`Certificate<Verified>`].
    ///
    /// # Errors
    ///
    /// Returns an error that names the first solution or step at fault, or says why the goal is not
    /// proved.
    pub fn verify(self) -> Result<Certificate<Verified>, Error> {
        self.check_columns()?;
        let best = self.check_solutions()?;
        let cutoff = best
            .as_ref()
            .map(|value| self.objective.no_worse_than(value.clone()));
        let mut replay = Replay {
            certificate: &self,
            facts: IndexVec::with_capacity(self.axioms.len() + self.steps.len()),
        };
        for (_, axiom) in self.numbered_axioms()? {
            replay
                .facts
                .push(Known {
                    statement: &axiom.statement,
                    assumptions: BTreeSet::new(),
                    is_assumption: false,
                })
                .map_err(|_| Error::CapacityExceeded)?;
        }
        for derivation in &self.steps {
            replay.advance(derivation, cutoff.as_ref())?;
        }
        self.check_goal(&replay, best.as_ref())?;
        drop(replay);
        Ok(Certificate {
            vars: self.vars,
            objective: self.objective,
            axioms: self.axioms,
            goal: self.goal,
            solutions: self.solutions,
            steps: self.steps,
            state: PhantomData,
        })
    }
}

impl<State> Certificate<State> {
    /// Numbers the axioms, after checking that every fact has an index.
    pub(super) fn numbered_axioms(&self) -> Result<impl Iterator<Item = (FactId, &Fact)>, Error> {
        let fact_count = self.axioms.len().saturating_add(self.steps.len());
        u32::try_from(fact_count).map_err(|_| Error::CapacityExceeded)?;
        Ok((0_u32..).map(FactId::from_index).zip(&self.axioms))
    }

    /// Checks that every column mentioned anywhere is declared.
    fn check_columns(&self) -> Result<(), Error> {
        let steps = self.steps.iter().map(|derivation| &derivation.fact);
        let facts = self.axioms.iter().chain(steps);
        let mut cols = facts
            .flat_map(|fact| fact.statement.terms())
            .chain(&self.objective.terms)
            .map(|(col, _)| *col)
            .chain(
                self.solutions
                    .iter()
                    .flat_map(|solution| solution.values.keys().copied()),
            );
        match cols.find(|&col| self.vars.get(col).is_none()) {
            Some(col) => Err(Error::UnknownCol { col }),
            None => Ok(()),
        }
    }

    /// Checks every solution and returns the best objective value among them.
    fn check_solutions(&self) -> Result<Option<Rational>, Error> {
        let mut best: Option<Rational> = None;
        for (index, solution) in self.solutions.iter().enumerate() {
            for (&col, value) in &solution.values {
                if !value.is_integer() && self.is_integral(col) {
                    return Err(Error::FractionalSolution { index, col });
                }
            }
            for (fact, axiom) in self.numbered_axioms()? {
                let statement = &axiom.statement;
                if !statement.admits(&solution.dot(statement.terms())) {
                    return Err(Error::InfeasibleSolution { index, fact });
                }
            }
            let value = solution.dot(&self.objective.terms);
            best = Some(match (best, self.objective.sense) {
                (None, _) => value,
                (Some(best), ObjSense::Minimize) => best.min(value),
                (Some(best), ObjSense::Maximize) => best.max(value),
            });
        }
        Ok(best)
    }

    fn check_goal(&self, replay: &Replay<'_, State>, best: Option<&Rational>) -> Result<(), Error> {
        let interval = match &self.goal {
            Goal::Infeasible => {
                let contradiction = Statement::new([], RelSense::Ge, Rational::ONE);
                return replay.prove(&contradiction);
            }
            Goal::Range(interval) => interval,
        };
        let dual_side = match self.objective.sense {
            ObjSense::Minimize => BoundSide::Lower,
            ObjSense::Maximize => BoundSide::Upper,
        };
        if let Some(bound) = interval.side(dual_side).as_finite() {
            replay.prove(&self.objective.no_better_than(bound.clone()))?;
        }
        if let Some(bound) = interval.side(dual_side.other()).as_finite() {
            let is_attained = best.is_some_and(|best| match self.objective.sense {
                ObjSense::Minimize => best <= bound,
                ObjSense::Maximize => best >= bound,
            });
            if !is_attained {
                return Err(Error::UnattainedGoal);
            }
        }
        Ok(())
    }

    fn is_integral(&self, col: OrigCol) -> bool {
        self.vars.get(col).is_some_and(|var| var.is_integral)
    }

    /// Returns `true` if a linear form takes integer values only.
    fn is_integral_form(&self, terms: &[(OrigCol, Rational)]) -> bool {
        terms
            .iter()
            .all(|(col, coefficient)| coefficient.is_integer() && self.is_integral(*col))
    }
}

/// Fact that was already accepted.
struct Known<'a> {
    statement: &'a Statement,
    /// Assumptions that the fact rests on.
    assumptions: BTreeSet<FactId>,
    is_assumption: bool,
}

/// Accepted facts of a certificate.
struct Replay<'a, State> {
    certificate: &'a Certificate<State>,
    facts: IndexVec<FactId, Known<'a>>,
}

impl<'a, State> Replay<'a, State> {
    /// Verifies the next step and adds its fact.
    fn advance(
        &mut self,
        derivation: &'a Derivation,
        cutoff: Option<&Statement>,
    ) -> Result<(), Error> {
        let step = u32::try_from(self.facts.len())
            .map(FactId::new)
            .map_err(|_| Error::CapacityExceeded)?;
        let statement = &derivation.fact.statement;
        let implied = |reason: &Statement| {
            if reason.dominates(statement) {
                Ok(())
            } else {
                Err(Error::NotImplied { step })
            }
        };
        let assumptions = match &derivation.step {
            ProofStep::Assumption => BTreeSet::from([step]),
            ProofStep::Linear(multipliers) => {
                implied(&self.combine(step, multipliers)?)?;
                self.assumptions_of(multipliers)
            }
            ProofStep::Rounded(multipliers) => {
                implied(&self.round(step, self.combine(step, multipliers)?)?)?;
                self.assumptions_of(multipliers)
            }
            &ProofStep::Unsplit {
                first,
                first_case,
                second,
                second_case,
            } => {
                let cases = [
                    self.known(step, first_case)?,
                    self.known(step, second_case)?,
                ];
                let is_split = cases.iter().all(|case| case.is_assumption)
                    && self.is_exhaustive(cases.map(|case| case.statement));
                if !is_split {
                    return Err(Error::InvalidSplit { step });
                }
                let mut open = BTreeSet::new();
                for (fact, case) in [(first, first_case), (second, second_case)] {
                    let known = self.known(step, fact)?;
                    implied(known.statement)?;
                    open.extend(known.assumptions.iter().filter(|&&id| id != case));
                }
                open
            }
            ProofStep::Solution => {
                implied(cutoff.ok_or(Error::MissingSolution { step })?)?;
                BTreeSet::new()
            }
        };
        self.facts
            .push(Known {
                statement,
                assumptions,
                is_assumption: derivation.step == ProofStep::Assumption,
            })
            .map_err(|_| Error::CapacityExceeded)?;
        Ok(())
    }

    /// Looks up a fact that `step` refers to; facts that do not precede it are not there yet.
    fn known(&self, step: FactId, fact: FactId) -> Result<&Known<'a>, Error> {
        self.facts
            .get(fact)
            .ok_or(Error::UnknownFact { step, fact })
    }

    /// Adds up facts times multipliers.
    ///
    /// An equality fits any direction. A zero multiplier contributes `0 = 0`, whatever the fact.
    fn combine(
        &self,
        step: FactId,
        multipliers: &[(FactId, Rational)],
    ) -> Result<Statement, Error> {
        let mut terms = Vec::new();
        let mut rhs = Rational::ZERO;
        let mut direction = RelSense::Eq;
        for (fact, multiplier) in multipliers {
            let statement = self.known(step, *fact)?.statement;
            if multiplier.is_zero() {
                continue;
            }
            let sense = if multiplier.is_negative() {
                statement.sense.flipped()
            } else {
                statement.sense
            };
            if direction == RelSense::Eq {
                direction = sense;
            } else if sense != RelSense::Eq && sense != direction {
                return Err(Error::MixedSenses { step, fact: *fact });
            }
            let scaled = statement.terms.iter();
            terms.extend(scaled.map(|(col, value)| (*col, multiplier * value)));
            rhs += multiplier * &statement.rhs;
        }
        Ok(Statement::new(terms, direction, rhs))
    }

    /// Rounds the side of a statement whose left-hand side is always an integer.
    fn round(&self, step: FactId, statement: Statement) -> Result<Statement, Error> {
        if !self.certificate.is_integral_form(&statement.terms) {
            return Err(Error::UnroundableStep { step });
        }
        let rhs = match statement.sense {
            RelSense::Le => Rational::from(statement.rhs.floor()),
            RelSense::Ge => Rational::from(statement.rhs.ceil()),
            RelSense::Eq if statement.rhs.is_integer() => statement.rhs,
            RelSense::Eq => return Err(Error::UnroundableStep { step }),
        };
        Ok(Statement { rhs, ..statement })
    }

    /// Returns `true` if the cases are `a <= b` and `a >= b + 1` for an integer-valued form `a`.
    fn is_exhaustive(&self, cases: [&Statement; 2]) -> bool {
        let (below, above) = match cases {
            [first, second] if first.sense == RelSense::Le => (first, second),
            [first, second] => (second, first),
        };
        (below.sense, above.sense) == (RelSense::Le, RelSense::Ge)
            && below.terms == above.terms
            && below.rhs.is_integer()
            && &below.rhs + Rational::ONE == above.rhs
            && self.certificate.is_integral_form(&below.terms)
    }

    fn assumptions_of(&self, multipliers: &[(FactId, Rational)]) -> BTreeSet<FactId> {
        multipliers
            .iter()
            .filter_map(|(fact, _)| self.facts.get(*fact))
            .flat_map(|known| known.assumptions.iter().copied())
            .collect()
    }

    /// Finds a fact without open assumptions that dominates `goal`, latest first.
    fn prove(&self, goal: &Statement) -> Result<(), Error> {
        if goal.is_tautology() {
            return Ok(());
        }
        let mut closest = Error::UnprovedGoal;
        for fact in self.facts.keys().collect::<Vec<_>>().into_iter().rev() {
            let known = self.facts.get_checked(fact)?;
            if !known.statement.dominates(goal) {
                continue;
            }
            match known.assumptions.first() {
                None => return Ok(()),
                Some(&assumption) if closest == Error::UnprovedGoal => {
                    closest = Error::OpenAssumption { fact, assumption };
                }
                Some(_) => {}
            }
        }
        Err(closest)
    }
}

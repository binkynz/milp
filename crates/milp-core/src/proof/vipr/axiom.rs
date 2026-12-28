//! Link between the axioms of a certificate and the problem that it speaks about.

use std::collections::BTreeSet;

use milp_exact::Rational;

use super::{Certificate, Fact, Goal, Objective, Statement, Variable};
use crate::coord::OrigCol;
use crate::domain::{BoundSide, Endpoint, RelSense};
use crate::index::IndexVec;
use crate::problem::{Column, Constraint, Problem};
use crate::proof::Error;

impl Certificate {
    /// Starts a certificate about the objective at position `index` of `problem`.
    ///
    /// The axioms are the rows in order, with a range split into its lower and upper side, followed
    /// by the finite bounds of the columns in order. Solutions and steps are left empty.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownObjective`] when there is no such objective.
    pub fn for_problem(problem: &Problem, index: usize, goal: Goal) -> Result<Certificate, Error> {
        let rows = problem.rows().iter().flat_map(|(_, row)| row_facts(row));
        let bounds = problem
            .cols()
            .iter()
            .flat_map(|(col, column)| bound_facts(col, column));
        Ok(Certificate {
            vars: variables(problem),
            objective: objective(problem, index)?,
            axioms: rows.chain(bounds).collect(),
            goal,
            solutions: Vec::new(),
            steps: Vec::new(),
        })
    }

    /// Verifies the certificate as a proof about the objective at position `index` of `problem`.
    ///
    /// Axioms may be any selection of the rows and finite column bounds, in any order. An equality
    /// may also be listed as either of its inequalities. Names are not compared.
    ///
    /// # Errors
    ///
    /// Returns an error when the certificate speaks about another model or
    /// [`verify`](Self::verify) refuses it.
    pub fn verify_against(&self, problem: &Problem, index: usize) -> Result<(), Error> {
        let kinds = |vars: &IndexVec<OrigCol, Variable>| -> Vec<bool> {
            vars.iter().map(|(_, var)| var.is_integral).collect()
        };
        if kinds(&self.vars) != kinds(&variables(problem)) {
            return Err(Error::ForeignVariables);
        }
        let expected = objective(problem, index)?;
        if self.objective.sense != expected.sense
            || self.objective.at_most(Rational::ZERO) != expected.at_most(Rational::ZERO)
        {
            return Err(Error::ForeignObjective);
        }

        let known = known_statements(problem);
        for (fact, axiom) in self.numbered_axioms()? {
            if !known.contains(&axiom.statement) {
                return Err(Error::ForeignAxiom { fact });
            }
        }
        for (index, solution) in self.solutions.iter().enumerate() {
            let point = problem
                .cols()
                .keys()
                .map(|col| solution.values.get(&col).cloned().unwrap_or_default())
                .collect();
            if !problem.is_feasible(&point)? {
                return Err(Error::ForeignSolution { index });
            }
        }
        self.verify()
    }

    fn rational_terms(terms: &[(OrigCol, i64)]) -> Vec<(OrigCol, Rational)> {
        terms
            .iter()
            .map(|&(col, coefficient)| (col, Rational::from(coefficient)))
            .collect()
    }
}

/// Every statement that may be listed as an axiom.
fn known_statements(problem: &Problem) -> BTreeSet<Statement> {
    let rows = problem.rows().iter().flat_map(|(_, row)| {
        let (lower, upper) = row.kind.sides();
        let sides = [(lower, RelSense::Ge), (upper, RelSense::Le)];
        let halves = sides.into_iter().filter_map(|(side, sense)| {
            side.finite()
                .map(|side| Statement::new(row_terms(row), sense, Rational::from(side)))
        });
        halves
            .chain(row_facts(row).into_iter().map(|fact| fact.statement))
            .collect::<Vec<_>>()
    });
    let bounds = problem.cols().iter().flat_map(|(col, column)| {
        bound_facts(col, column)
            .into_iter()
            .map(|fact| fact.statement)
    });
    rows.chain(bounds).collect()
}

fn variables(problem: &Problem) -> IndexVec<OrigCol, Variable> {
    let columns = problem.cols().iter();
    columns
        .map(|(_, column)| Variable {
            name: column.name.clone(),
            is_integral: column.kind.is_integral(),
        })
        .collect()
}

fn objective(problem: &Problem, index: usize) -> Result<Objective, Error> {
    let source = problem
        .objectives()
        .get(index)
        .ok_or(Error::UnknownObjective { index })?;
    Ok(Objective {
        sense: source.sense,
        terms: Certificate::rational_terms(&source.terms),
    })
}

fn row_facts(row: &Constraint) -> Vec<Fact> {
    let (lower, upper) = row.kind.sides();
    let sides = match row.kind.sense() {
        Some(RelSense::Eq) => [(lower, RelSense::Eq), (Endpoint::Unbounded, RelSense::Le)],
        _ => [(lower, RelSense::Ge), (upper, RelSense::Le)],
    };
    sides
        .into_iter()
        .filter_map(|(side, sense)| {
            side.finite().map(|side| Fact {
                name: row.name.clone(),
                statement: Statement::new(row_terms(row), sense, Rational::from(side)),
            })
        })
        .collect()
}

fn bound_facts(col: OrigCol, column: &Column) -> Vec<Fact> {
    [
        (BoundSide::Lower, RelSense::Ge),
        (BoundSide::Upper, RelSense::Le),
    ]
    .into_iter()
    .filter_map(|(side, sense)| {
        column.bounds.side(side).as_finite().map(|&bound| Fact {
            name: format!("{}_{side}", column.name),
            statement: Statement::new([(col, Rational::ONE)], sense, Rational::from(bound)),
        })
    })
    .collect()
}

fn row_terms(row: &Constraint) -> Vec<(OrigCol, Rational)> {
    Certificate::rational_terms(&row.terms)
}

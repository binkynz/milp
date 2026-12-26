//! Problem axiom initialization and gridded cutoff assumption/discharge for [`super::ProofDag`].

use std::sync::Arc;

use num_traits::One as _;

use milp_core::problem::{self, column, constraint, objective};
use milp_exact::number;
use milp_format::vipr as format_vipr;

use crate::{self as cert, basis, derive, remap};

struct AxiomInit {
    constraints: Vec<format_vipr::writer::Constraint>,
    nodes: Vec<basis::ProofNode>,
    step_scopes: Vec<super::StepScope>,
}

impl AxiomInit {
    fn new() -> Self {
        Self {
            constraints: Vec::new(),
            nodes: Vec::new(),
            step_scopes: Vec::new(),
        }
    }

    fn push_axiom(
        &mut self,
        name: String,
        sense: format_vipr::writer::Sense,
        rhs: i64,
        terms: Vec<(usize, num_rational::BigRational)>,
    ) -> Result<(basis::ProofStepId, num_rational::BigRational), cert::ViprError> {
        let line_idx =
            u64::try_from(self.constraints.len()).map_err(|_| cert::ViprError::CapacityOverflow)?;
        let rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(rhs));
        self.constraints.push(format_vipr::writer::Constraint::new(
            name,
            sense,
            rat.clone(),
            Some(terms),
        ));
        let step = derive::push_node_raw(
            &mut self.nodes,
            &mut self.step_scopes,
            basis::ProofNodeKind::Axiom {
                line_index: line_idx,
            },
            super::StepScope::Global,
        )?;
        Ok((step, rat))
    }
}

struct ColumnAxiomInfo {
    names: Vec<String>,
    integer_indices: Vec<usize>,
    integer_cols: Vec<bool>,
    lower: Vec<Option<basis::ActiveBound>>,
    upper: Vec<Option<basis::ActiveBound>>,
}

struct RowAxiomInfo {
    lower: Vec<Option<(basis::ProofStepId, num_rational::BigRational)>>,
    upper: Vec<Option<(basis::ProofStepId, num_rational::BigRational)>>,
    eq: Vec<Option<(basis::ProofStepId, num_rational::BigRational)>>,
}

fn collect_column_axioms(
    problem: &problem::Problem,
    init: &mut AxiomInit,
) -> Result<ColumnAxiomInfo, cert::ViprError> {
    let num_cols = problem.columns().len();
    let mut names = Vec::with_capacity(num_cols);
    let mut integer_indices = Vec::new();
    let mut integer_cols = vec![false; num_cols];
    let mut lower = vec![None; num_cols];
    let mut upper = vec![None; num_cols];

    for (col_id, col_def) in problem.columns().iter() {
        let slot = col_id.slot();
        names.push(format!("x{slot}"));
        if col_def.integrality() == column::Integrality::Integer {
            integer_indices.push(slot);
            if let Some(flag) = integer_cols.get_mut(slot) {
                *flag = true;
            }
        }
        if let column::Side::Finite(lo) = col_def.lower() {
            let (step, rat) = init.push_axiom(
                format!("B{slot}L"),
                format_vipr::writer::Sense::AtLeast,
                lo,
                vec![(slot, num_rational::BigRational::one())],
            )?;
            if let Some(dst) = lower.get_mut(slot) {
                *dst = Some(basis::ActiveBound::new(step, rat));
            }
        }
        if let column::Side::Finite(hi) = col_def.upper() {
            let (step, rat) = init.push_axiom(
                format!("B{slot}U"),
                format_vipr::writer::Sense::AtMost,
                hi,
                vec![(slot, num_rational::BigRational::one())],
            )?;
            if let Some(dst) = upper.get_mut(slot) {
                *dst = Some(basis::ActiveBound::new(step, rat));
            }
        }
    }

    Ok(ColumnAxiomInfo {
        names,
        integer_indices,
        integer_cols,
        lower,
        upper,
    })
}

fn collect_row_axioms(
    problem: &problem::Problem,
    init: &mut AxiomInit,
) -> Result<RowAxiomInfo, cert::ViprError> {
    let num_cons = problem.constraints().len();
    let mut lower = vec![None; num_cons];
    let mut upper = vec![None; num_cons];
    let mut eq = vec![None; num_cons];

    for (cid, con) in problem.constraints().iter() {
        let r_slot = cid.slot();
        let (terms, lo, hi): (
            Vec<(usize, num_rational::BigRational)>,
            Option<i64>,
            Option<i64>,
        ) = match con.kind() {
            constraint::ConstraintKind::Linear(lin) => {
                let t = lin
                    .terms()
                    .iter()
                    .map(|&(c, coeff)| {
                        (
                            c.slot(),
                            num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                                coeff,
                            )),
                        )
                    })
                    .collect();
                let (l, h) = lin.range().bounds();
                (t, l, h)
            }
            constraint::ConstraintKind::Cardinality(card) => {
                let t = card
                    .columns()
                    .iter()
                    .map(|&c| (c.slot(), num_rational::BigRational::one()))
                    .collect();
                let (l, h) = card.range().bounds();
                (t, l, h)
            }
            _ => return Err(cert::ViprError::UnsupportedConstraintKind(cid)),
        };
        match (lo, hi) {
            (Some(l), Some(u)) if l == u => {
                let entry = init.push_axiom(
                    format!("R{r_slot}"),
                    format_vipr::writer::Sense::Equal,
                    l,
                    terms,
                )?;
                if let Some(dst) = eq.get_mut(r_slot) {
                    *dst = Some(entry);
                }
            }
            (Some(l), Some(u)) => {
                let entry_lo = init.push_axiom(
                    format!("R{r_slot}L"),
                    format_vipr::writer::Sense::AtLeast,
                    l,
                    terms.clone(),
                )?;
                if let Some(dst) = lower.get_mut(r_slot) {
                    *dst = Some(entry_lo);
                }
                let entry_hi = init.push_axiom(
                    format!("R{r_slot}U"),
                    format_vipr::writer::Sense::AtMost,
                    u,
                    terms,
                )?;
                if let Some(dst) = upper.get_mut(r_slot) {
                    *dst = Some(entry_hi);
                }
            }
            (Some(l), None) => {
                let entry = init.push_axiom(
                    format!("R{r_slot}"),
                    format_vipr::writer::Sense::AtLeast,
                    l,
                    terms,
                )?;
                if let Some(dst) = lower.get_mut(r_slot) {
                    *dst = Some(entry);
                }
            }
            (None, Some(u)) => {
                let entry = init.push_axiom(
                    format!("R{r_slot}"),
                    format_vipr::writer::Sense::AtMost,
                    u,
                    terms,
                )?;
                if let Some(dst) = upper.get_mut(r_slot) {
                    *dst = Some(entry);
                }
            }
            (None, None) => {}
        }
    }

    Ok(RowAxiomInfo { lower, upper, eq })
}

impl super::ProofDag {
    /// Builds a [`super::ProofDag`] initialized with all column bounds and linear/cardinality
    /// constraints of `problem` at `active_level`.
    pub fn from_problem(
        problem: &problem::Problem,
        active_level: objective::LevelId,
    ) -> Result<Self, cert::ViprError> {
        let lvl = problem
            .objectives()
            .level(active_level)
            .ok_or(cert::ViprError::InvalidLevel(active_level))?;
        let obj = problem
            .objectives()
            .objective(lvl.objective())
            .ok_or(cert::ViprError::InvalidLevel(active_level))?;

        let mut init = AxiomInit::new();
        let cols = collect_column_axioms(problem, &mut init)?;
        let bounds_count = init.constraints.len();
        let rows = collect_row_axioms(problem, &mut init)?;

        let obj_terms: Vec<(column::Id, num_rational::BigRational)> = obj
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .map(|&(col, coeff)| {
                (
                    col,
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff)),
                )
            })
            .collect();
        let initial_con_count =
            u64::try_from(init.constraints.len()).map_err(|_| cert::ViprError::CapacityOverflow)?;
        let vipr_problem = format_vipr::writer::Problem::new(
            cols.names,
            cols.integer_indices,
            format_vipr::writer::Direction::Minimise,
            obj_terms
                .iter()
                .map(|(col, coeff)| (col.slot(), coeff.clone()))
                .collect(),
            init.constraints,
            bounds_count,
        );

        let obj_grid = lvl.grid().filter(|&g| {
            g > 0
                && lvl.offset() % g == 0
                && obj_terms.iter().all(|(col, coeff)| {
                    cols.integer_cols.get(col.slot()).copied().unwrap_or(false)
                        && (coeff
                            / num_rational::BigRational::from_integer(num_bigint::BigInt::from(g)))
                        .is_integer()
                })
        });

        let axioms = basis::ProblemAxioms::new(
            cols.lower,
            cols.upper,
            rows.lower,
            rows.upper,
            rows.eq,
            &init.nodes,
        );
        let basis = Arc::new(basis::ProblemBasis::from_parts(
            vipr_problem,
            initial_con_count,
            axioms,
            obj_terms,
            lvl.offset(),
            obj_grid,
        ));

        Ok(Self {
            nodes: init.nodes,
            step_scopes: init.step_scopes,
            basis,
            cutoff_premises: Vec::new(),
            cached_basis: None,
        })
    }

    /// Returns or introduces the tightest gridded cutoff assumption
    /// `c^T x <= incumbent_without_offset - grid`, strictly gated on gridded integer objectives
    /// (`objective_grid().is_some()`).
    pub(crate) fn assume_gridded_cutoff(
        &mut self,
        incumbent_with_offset: &number::Rational,
    ) -> Result<Option<(basis::ProofStepId, num_rational::BigRational)>, cert::ViprError> {
        let Some(grid) = self.basis.objective_grid() else {
            return Ok(None);
        };
        let inc_no_offset = incumbent_with_offset.to_big_rational() - self.basis.objective_offset();
        let g_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(grid));
        let scaled_inc = &inc_no_offset / &g_rat;
        if !scaled_inc.is_integer() {
            return Ok(None);
        }
        let k_rhs = scaled_inc - num_rational::BigRational::one();
        let unscaled_rhs = &k_rhs * &g_rat;
        if let Some(existing) = self.cutoff_premises.last()
            && existing.k_rhs <= k_rhs
        {
            return Ok(Some((existing.cutoff_step, existing.unscaled_rhs.clone())));
        }
        let scaled_terms = if grid == 1 {
            None
        } else {
            let inv_g = num_rational::BigRational::one() / &g_rat;
            Some(
                self.basis
                    .objective_terms()
                    .iter()
                    .map(|(col, coeff)| (*col, coeff * &inv_g))
                    .collect::<Vec<_>>(),
            )
        };
        let below_asm = self.push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtMost,
                    k_rhs.clone(),
                    scaled_terms,
                ),
            },
            super::StepScope::Cutoff,
        )?;
        let cutoff_step = if grid == 1 {
            below_asm
        } else {
            self.push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtMost,
                        unscaled_rhs.clone(),
                        None,
                    ),
                    terms: vec![(below_asm, g_rat)],
                },
                super::StepScope::Cutoff,
            )?
        };
        self.cutoff_premises.push(basis::CutoffPremise::new(
            below_asm,
            cutoff_step,
            k_rhs,
            unscaled_rhs.clone(),
        ));

        Ok(Some((cutoff_step, unscaled_rhs)))
    }

    fn validate_cutoff_discharge(
        &self,
        proved: &basis::ProvedClaim,
    ) -> Result<Option<i128>, cert::ViprError> {
        let open = remap::open_non_global_assumptions(self, proved.step())?;
        if open.is_empty() {
            return Ok(None);
        }
        for asm in &open {
            if self.step_scope(*asm) != Some(super::StepScope::Cutoff) {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "cutoff discharge cannot leave open non-cutoff assumption",
                ));
            }
        }
        if self.cutoff_premises.is_empty() {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "cannot discharge cutoff assumption without active cutoff premises",
            ));
        }
        self.basis
            .objective_grid()
            .map(Some)
            .ok_or(cert::ViprError::ConflictingTreeUpdate(
                "cannot discharge cutoff assumption without objective grid",
            ))
    }

    fn discharge_cutoff_premise(
        &mut self,
        proved: basis::ProvedClaim,
        premise_idx: usize,
        is_final: bool,
        grid: i128,
        g_rat: &num_rational::BigRational,
        scaled_terms: Option<&[(column::Id, num_rational::BigRational)]>,
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        let (below_asm, above_k) = {
            let premise = self
                .cutoff_premises
                .get(premise_idx)
                .ok_or(cert::ViprError::UnknownReference)?;
            (
                premise.below_asm,
                &premise.k_rhs + num_rational::BigRational::one(),
            )
        };
        let above_rhs = &above_k * g_rat;
        let above_asm = self.push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtLeast,
                    above_k,
                    scaled_terms.map(<[_]>::to_vec),
                ),
            },
            super::StepScope::Cutoff,
        )?;
        let above_derived = if grid == 1 {
            above_asm
        } else {
            self.push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: basis::ViprConstraintSpec::objective_at_least(above_rhs.clone()),
                    terms: vec![(above_asm, g_rat.clone())],
                },
                super::StepScope::Cutoff,
            )?
        };

        let final_rhs = match &proved {
            basis::ProvedClaim::Absurd(_) => above_rhs,
            basis::ProvedClaim::Bound { bound, .. } => bound.min(&above_rhs).clone(),
        };
        let scope = if is_final {
            remap::verify_global_unsplit_discharge(
                self,
                proved.step(),
                below_asm,
                above_derived,
                above_asm,
            )?;
            super::StepScope::Global
        } else {
            super::StepScope::Cutoff
        };

        let step = self.push_with_scope(
            basis::ProofNodeKind::Unsplit {
                constraint: basis::ViprConstraintSpec::objective_at_least(final_rhs.clone()),
                first_derived: proved.step(),
                first_asm: below_asm,
                second_derived: above_derived,
                second_asm: above_asm,
            },
            scope,
        )?;

        Ok(basis::ProvedClaim::Bound {
            step,
            bound: final_rhs,
        })
    }

    /// Discharges every active gridded cutoff premise `c^T x <= U - g` against `c^T x >= U` via
    /// `uns`, yielding an assumption-free objective lower bound cleanly across all stop outcomes.
    ///
    /// Idempotent per claim: returns `Ok(proved)` immediately when `proved` has no open
    /// non-`Global` assumptions. Leaves `self.cutoff_premises` intact so repeated emissions and
    /// caller-held claims referencing those premises remain consistent.
    pub(crate) fn discharge_cutoff(
        &mut self,
        mut proved: basis::ProvedClaim,
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        let Some(grid) = self.validate_cutoff_discharge(&proved)? else {
            return Ok(proved);
        };
        let dag_mark = self.nodes.len();
        let result = (|| -> Result<basis::ProvedClaim, cert::ViprError> {
            let g_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(grid));
            let scaled_terms = if grid == 1 {
                None
            } else {
                let inv_g = num_rational::BigRational::one() / &g_rat;
                Some(
                    self.basis
                        .objective_terms()
                        .iter()
                        .map(|(col, coeff)| (*col, coeff * &inv_g))
                        .collect::<Vec<_>>(),
                )
            };

            let premise_count = self.cutoff_premises.len();
            for idx in 0..premise_count {
                let premise_idx = premise_count
                    .checked_sub(idx + 1)
                    .ok_or(cert::ViprError::UnknownReference)?;
                proved = self.discharge_cutoff_premise(
                    proved,
                    premise_idx,
                    idx + 1 == premise_count,
                    grid,
                    &g_rat,
                    scaled_terms.as_deref(),
                )?;
            }

            Ok(proved)
        })();
        if result.is_err() {
            self.truncate(dag_mark);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_exact::number;

    use crate::{basis, dag};

    #[test]
    fn from_problem_and_gridded_cutoff_roundtrip() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_binary().expect("x0");
        let x1 = pb.add_binary().expect("x1");
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(x0, 2), (x1, 2)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("lvl");
        let prob = pb.build().expect("prob");

        let mut proof_dag = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
        assert_eq!(proof_dag.objective_grid(), Some(1));
        let inc = number::Rational::from(2);
        let cutoff = proof_dag
            .assume_gridded_cutoff(&inc)
            .expect("cutoff ok")
            .expect("gridded cutoff created");
        assert_eq!(cutoff.1, num_rational::BigRational::from_integer(1.into()));
        let active = basis::NodeActiveBounds::from_basis(proof_dag.basis());
        let absurd = proof_dag
            .derive_farkas_leaf(&prob, &active, &[])
            .unwrap_or(basis::ProvedClaim::Absurd(cutoff.0));
        let discharged = proof_dag.discharge_cutoff(absurd).expect("discharge ok");
        assert!(matches!(discharged, basis::ProvedClaim::Bound { .. }));
    }
}

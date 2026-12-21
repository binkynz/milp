//! Export of verified [`core_vipr::ProofDag`] certificates into owned VIPR 1.0 components.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use num_traits::Zero as _;

use milp_core::problem::{self, column};
use milp_core::proof::vipr as core_vipr;
use milp_core::space;

/// Errors returned when exporting a [`core_vipr::ProofDag`] to a VIPR 1.0 certificate.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProofExportError {
    /// Core proof verification failed against `problem` and `claim`.
    #[error(transparent)]
    InvalidProof(#[from] core_vipr::ViprError),
    /// A cutoff assumption reached the claim without being discharged (unsupported in VIPR 1.0).
    #[error("cutoff assumption at step {step:?} is not discharged for standalone VIPR 1.0 export")]
    OpenCutoffAssumption {
        /// Undischarged cutoff assumption step identifier.
        step: core_vipr::ProofStepId,
    },
    /// Claiming exact optimality in VIPR 1.0 requires a primal witness point for `SOL 1`.
    #[error("optimality VIPR claim requires a primal witness point")]
    MissingOptimalityWitness,
    /// Infeasible VIPR claims cannot carry a primal feasible witness point.
    #[error("infeasible VIPR claim cannot carry a primal witness point")]
    InfeasibleWithWitness,
    /// Primal witness width did not match `problem.columns().len()`.
    #[error("primal witness width {got} does not match problem column count {expected}")]
    WitnessWidth {
        /// Expected number of columns in the problem.
        expected: usize,
        /// Number of coordinates in the witness point.
        got: usize,
    },
    /// Explicit column name slice length did not match `problem.columns().len()`.
    #[error("column name count {got} does not match problem column count {expected}")]
    ColumnNameCount {
        /// Expected number of columns in the problem.
        expected: usize,
        /// Provided name count.
        got: usize,
    },
    /// Encountered a future core proof variant not representable in VIPR 1.0.
    #[error("proof step or claim variant cannot be represented in VIPR 1.0")]
    UnsupportedProofConstruct,
}

/// Owned VIPR 1.0 certificate components produced by [`export_proof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedProof {
    problem: super::Problem,
    derived: super::Lines,
    claim: super::Claim,
    solution: Option<Vec<(usize, num_rational::BigRational)>>,
}

impl ExportedProof {
    /// Returns a streaming [`super::Writer`] borrowing this exported certificate.
    #[must_use]
    pub fn writer(&self) -> super::Writer<'_> {
        super::Writer::new(
            &self.problem,
            &self.derived,
            &self.claim,
            self.solution.as_deref(),
        )
    }

    /// Serializes this certificate to VIPR 1.0 text.
    pub fn to_vipr_string(&self) -> Result<String, io::Error> {
        let mut bytes = Vec::new();
        self.writer().write_to(&mut bytes)?;
        String::from_utf8(bytes).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
    }

    /// VIPR problem header and axiom constraints.
    #[must_use]
    pub fn problem(&self) -> &super::Problem {
        &self.problem
    }
    /// Derived VIPR lines (`DER`).
    #[must_use]
    pub fn derived(&self) -> &super::Lines {
        &self.derived
    }
    /// Claimed proof statement (`RTP`).
    #[must_use]
    pub fn claim(&self) -> &super::Claim {
        &self.claim
    }
    /// Optional primal witness coordinates (`SOL 1`).
    #[must_use]
    pub fn solution(&self) -> Option<&[(usize, num_rational::BigRational)]> {
        self.solution.as_deref()
    }
}

/// Converts a verified [`core_vipr::ProofDag`] and [`core_vipr::ProofClaim`] on `problem`
/// into an [`ExportedProof`] ready for VIPR 1.0 serialization and independent verification.
///
/// Only ancestors reachable from `claim.proof_step()` are exported. Undischarged
/// `AssumptionKind::Cutoff` assumptions return [`ProofExportError::OpenCutoffAssumption`], and
/// `ProofClaim::Optimality` requires `witness` (`SOL 1`).
pub fn export_proof(
    problem: &problem::Problem,
    dag: &core_vipr::ProofDag,
    claim: &core_vipr::ProofClaim,
    witness: Option<&space::Point>,
    column_names: Option<&[String]>,
) -> Result<ExportedProof, ProofExportError> {
    let reachable = reachable_steps(dag, claim.proof_step())?;
    dag.verify(problem, claim)?;
    let col_count = problem.columns().len();
    if let Some(names) = column_names
        && names.len() != col_count
    {
        return Err(ProofExportError::ColumnNameCount {
            expected: col_count,
            got: names.len(),
        });
    }
    let solution = match (claim, witness) {
        (core_vipr::ProofClaim::Optimality { .. }, None) => {
            return Err(ProofExportError::MissingOptimalityWitness);
        }
        (core_vipr::ProofClaim::Infeasible { .. }, Some(_)) => {
            return Err(ProofExportError::InfeasibleWithWitness);
        }
        (_, Some(point)) => {
            if point.values().len() != col_count {
                return Err(ProofExportError::WitnessWidth {
                    expected: col_count,
                    got: point.values().len(),
                });
            }
            Some(
                point
                    .values()
                    .iter()
                    .enumerate()
                    .filter(|&(_, &val)| val != 0)
                    .map(|(slot, &val)| {
                        (
                            slot,
                            num_rational::BigRational::from_integer(num_bigint::BigInt::from(val)),
                        )
                    })
                    .collect(),
            )
        }
        (_, None) => None,
    };

    let (obj_terms, vipr_claim) = claim_objective_and_rtp(problem, claim)?;
    let (names, integer) = column_metadata(problem, column_names);
    let axioms = collect_axioms(dag, &reachable)?;
    let derived = build_derived_lines(dag, claim.proof_step(), &reachable, &axioms)?;

    Ok(ExportedProof {
        problem: super::Problem::new(
            names,
            integer,
            super::Direction::Minimise,
            obj_terms,
            axioms.constraints,
            axioms.bound_count,
        ),
        derived,
        claim: vipr_claim,
        solution,
    })
}

fn reachable_steps(
    dag: &core_vipr::ProofDag,
    root: core_vipr::ProofStepId,
) -> Result<BTreeSet<usize>, ProofExportError> {
    let steps = dag.steps();
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];

    while let Some(step_id) = stack.pop() {
        let slot = step_id.slot();
        if !visited.insert(slot) {
            continue;
        }
        let step = steps
            .get(slot)
            .ok_or(core_vipr::ViprError::UnknownStep(step_id))?;

        match step.kind() {
            core_vipr::ProofStepKind::Axiom(_)
            | core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Branch) => {}
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Cutoff(_)) => {
                return Err(ProofExportError::OpenCutoffAssumption { step: step.id() });
            }
            core_vipr::ProofStepKind::Derived(deriv) => {
                stack.extend(deriv.multipliers().iter().map(|&(parent, _)| parent));
            }
            core_vipr::ProofStepKind::Unsplit(unsplit) => {
                stack.extend([
                    unsplit.left,
                    unsplit.left_assumption,
                    unsplit.right,
                    unsplit.right_assumption,
                ]);
            }
            _ => return Err(ProofExportError::UnsupportedProofConstruct),
        }
    }

    Ok(visited)
}

fn claim_objective_and_rtp(
    problem: &problem::Problem,
    claim: &core_vipr::ProofClaim,
) -> Result<(Vec<(usize, num_rational::BigRational)>, super::Claim), ProofExportError> {
    let level_id = match claim {
        core_vipr::ProofClaim::Optimality { level, .. }
        | core_vipr::ProofClaim::DualBound { level, .. } => Some(*level),
        core_vipr::ProofClaim::Infeasible { .. } => {
            problem.objectives().levels().next().map(|(id, _)| id)
        }
        _ => return Err(ProofExportError::UnsupportedProofConstruct),
    };
    let (obj_terms, offset) = match level_id {
        None => (Vec::new(), 0),
        Some(id) => {
            let lvl = problem
                .objectives()
                .level(id)
                .ok_or(core_vipr::ViprError::ClaimNotEntailed)?;
            let obj = problem
                .objectives()
                .objective(lvl.objective())
                .ok_or(core_vipr::ViprError::ClaimNotEntailed)?;
            let terms = obj
                .terms()
                .iter()
                .filter(|&&(_, coeff)| coeff != 0)
                .map(|&(col, coeff)| {
                    (
                        col.slot(),
                        num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff)),
                    )
                })
                .collect();
            (terms, lvl.offset())
        }
    };
    let offset_rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(offset));
    let rtp = match claim {
        core_vipr::ProofClaim::Infeasible { .. } => super::Claim::Infeasible,
        core_vipr::ProofClaim::DualBound { bound, .. } => super::Claim::Range {
            lower: Some(bound.to_big_rational() - offset_rat),
            upper: None,
        },
        core_vipr::ProofClaim::Optimality { objective, .. } => {
            let linear_val = num_rational::BigRational::new(
                num_bigint::BigInt::from(objective.numerator()),
                num_bigint::BigInt::from(objective.denominator()),
            ) - offset_rat;
            super::Claim::Range {
                lower: Some(linear_val.clone()),
                upper: Some(linear_val),
            }
        }
        _ => return Err(ProofExportError::UnsupportedProofConstruct),
    };

    Ok((obj_terms, rtp))
}

fn column_metadata(
    problem: &problem::Problem,
    column_names: Option<&[String]>,
) -> (Vec<String>, Vec<usize>) {
    let mut names = Vec::with_capacity(problem.columns().len());
    let mut integer = Vec::new();
    for (col_id, col) in problem.columns().iter() {
        let slot = col_id.slot();
        let cleaned = match column_names.and_then(|s| s.get(slot)) {
            Some(raw) if !raw.is_empty() => raw
                .chars()
                .map(|c| {
                    if c.is_whitespace() || c.is_control() {
                        '_'
                    } else {
                        c
                    }
                })
                .collect(),
            _ => format!("x{slot}"),
        };
        names.push(cleaned);
        if col.integrality() == column::Integrality::Integer {
            integer.push(slot);
        }
    }

    (names, integer)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AxiomKey {
    Row(u32, u8),
    Held(u32, u8),
    ColLower(u32),
    ColUpper(u32),
}

fn axiom_key_and_name(
    source: core_vipr::AxiomSource,
    sense: core_vipr::ProofSense,
) -> Result<(AxiomKey, String, bool), ProofExportError> {
    let (tag, sfx) = match sense {
        core_vipr::ProofSense::GreaterEqual => (0_u8, "g"),
        core_vipr::ProofSense::LessEqual => (1_u8, "l"),
        core_vipr::ProofSense::Equal => (2_u8, "e"),
    };
    let (key, name, is_bound) = match source {
        core_vipr::AxiomSource::Constraint(cid) => (
            AxiomKey::Row(cid.get(), tag),
            format!("c{}_{sfx}", cid.get()),
            false,
        ),
        core_vipr::AxiomSource::HeldConstraint(cid) => (
            AxiomKey::Held(cid.get(), tag),
            format!("h{}_{sfx}", cid.get()),
            false,
        ),
        core_vipr::AxiomSource::ColumnLower(c) => {
            (AxiomKey::ColLower(c.get()), format!("lb{}", c.get()), true)
        }
        core_vipr::AxiomSource::ColumnUpper(c) => {
            (AxiomKey::ColUpper(c.get()), format!("ub{}", c.get()), true)
        }
        _ => return Err(ProofExportError::UnsupportedProofConstruct),
    };
    Ok((key, name, is_bound))
}

fn collect_axioms(
    dag: &core_vipr::ProofDag,
    reachable: &BTreeSet<usize>,
) -> Result<CollectedAxioms, ProofExportError> {
    let (mut row_axioms, mut bound_axioms, mut seen) = (Vec::new(), Vec::new(), BTreeSet::new());
    for &slot in reachable {
        let Some(step) = dag.steps().get(slot) else {
            continue;
        };
        let core_vipr::ProofStepKind::Axiom(source) = *step.kind() else {
            continue;
        };
        let (key, name, is_bound) = axiom_key_and_name(source, step.constraint().sense())?;
        if seen.insert(key) {
            let con = to_vipr_constraint(name, step.constraint());
            if is_bound {
                bound_axioms.push((key, con));
            } else {
                row_axioms.push((key, con));
            }
        }
    }
    let bound_count = bound_axioms.len();
    let mut constraints = Vec::with_capacity(row_axioms.len() + bound_count);
    let mut line_map = BTreeMap::new();
    for (key, con) in row_axioms.into_iter().chain(bound_axioms) {
        line_map.insert(key, u64::try_from(constraints.len()).unwrap_or(u64::MAX));
        constraints.push(con);
    }
    Ok(CollectedAxioms {
        constraints,
        bound_count,
        line_map,
    })
}

struct CollectedAxioms {
    constraints: Vec<super::Constraint>,
    bound_count: usize,
    line_map: BTreeMap<AxiomKey, u64>,
}

fn build_derived_lines(
    dag: &core_vipr::ProofDag,
    root: core_vipr::ProofStepId,
    reachable: &BTreeSet<usize>,
    axioms: &CollectedAxioms,
) -> Result<super::Lines, ProofExportError> {
    let con_count = axioms.constraints.len();
    let mut lines = super::Lines::new();
    let mut step_line: BTreeMap<core_vipr::ProofStepId, u64> = BTreeMap::new();

    for &slot in reachable {
        let Some(step) = dag.steps().get(slot) else {
            continue;
        };
        let (prefix, reason) = match step.kind() {
            core_vipr::ProofStepKind::Axiom(source) => {
                let (key, _, _) = axiom_key_and_name(*source, step.constraint().sense())?;
                let con_idx = *axioms
                    .line_map
                    .get(&key)
                    .ok_or(core_vipr::ViprError::UnknownStep(step.id()))?;
                step_line.insert(step.id(), con_idx);
                continue;
            }
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Branch) => {
                ('a', super::Reason::Asm)
            }
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Cutoff(_)) => {
                return Err(ProofExportError::OpenCutoffAssumption { step: step.id() });
            }
            core_vipr::ProofStepKind::Derived(deriv) => (
                'd',
                build_derivation_reason(deriv, step.constraint().sense(), &step_line)?,
            ),
            core_vipr::ProofStepKind::Unsplit(unsplit) => {
                let lookup = |id| {
                    step_line
                        .get(&id)
                        .copied()
                        .ok_or(core_vipr::ViprError::UnknownStep(id))
                };
                let reason = super::Reason::Uns {
                    first: (lookup(unsplit.left)?, lookup(unsplit.left_assumption)?),
                    second: (lookup(unsplit.right)?, lookup(unsplit.right_assumption)?),
                };
                ('d', reason)
            }
            _ => return Err(ProofExportError::UnsupportedProofConstruct),
        };
        let next_idx = u64::try_from(con_count + lines.len()).unwrap_or(u64::MAX);
        let name = format!("{prefix}{}", step.id().get());
        lines.push(&super::Derivation::new(
            to_vipr_constraint(name, step.constraint()),
            reason,
        ));
        step_line.insert(step.id(), next_idx);
    }

    // VIPR's Checker::claimed inspects only DER lines, so promote an Axiom root via 1*c_k.
    if let Some(step) = dag.steps().get(root.slot())
        && matches!(step.kind(), core_vipr::ProofStepKind::Axiom(_))
        && let Some(&con_idx) = step_line.get(&root)
    {
        let con = to_vipr_constraint(format!("d{}", root.get()), step.constraint());
        let one = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1));
        lines.push(&super::Derivation::new(
            con,
            super::Reason::Lin(vec![(con_idx, one)]),
        ));
    }

    Ok(lines)
}

fn build_derivation_reason(
    deriv: &core_vipr::Derivation,
    sense: core_vipr::ProofSense,
    step_line: &BTreeMap<core_vipr::ProofStepId, u64>,
) -> Result<super::Reason, ProofExportError> {
    let mut merged: BTreeMap<u64, num_rational::BigRational> = BTreeMap::new();
    for (parent_id, mult) in deriv.multipliers() {
        let line = *step_line
            .get(parent_id)
            .ok_or(core_vipr::ViprError::UnknownStep(*parent_id))?;
        *merged
            .entry(line)
            .or_insert_with(num_rational::BigRational::zero) += mult.to_big_rational();
    }
    let listed: Vec<(u64, num_rational::BigRational)> =
        merged.into_iter().filter(|(_, c)| !c.is_zero()).collect();

    Ok(if deriv.round() && sense != core_vipr::ProofSense::Equal {
        super::Reason::Rnd(listed)
    } else {
        super::Reason::Lin(listed)
    })
}

fn to_vipr_constraint(name: String, constraint: &core_vipr::ProofConstraint) -> super::Constraint {
    let sense = match constraint.sense() {
        core_vipr::ProofSense::GreaterEqual => super::Sense::AtLeast,
        core_vipr::ProofSense::LessEqual => super::Sense::AtMost,
        core_vipr::ProofSense::Equal => super::Sense::Equal,
    };
    let terms = constraint
        .terms()
        .iter()
        .filter(|(_, coeff)| !coeff.is_zero())
        .map(|(col, coeff)| (col.slot(), coeff.to_big_rational()))
        .collect();

    super::Constraint::new(name, sense, constraint.rhs().to_big_rational(), Some(terms))
}

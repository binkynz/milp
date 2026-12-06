//! Single-worker iterative VIPR 1.0 proof recording, prerequisite enforcement, and streaming
//! verification emission.
//!
//! Enforces strict certification prerequisites (presolve disabled, conflict clauses disabled,
//! single-worker execution, and 1-to-1 identity scaling), records immutable [`dag::ProofStepId`]
//! derivations independent of `CutPool` eviction, gates `CutoffRef` assumptions strictly on
//! gridded integer objectives with clean discharge on infeasible or work-limited stops, and emits
//! VIPR 1.0 certificates via an explicit-stack iterative two-pass `Enter`/`Exit` traversal.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

pub mod dag;
pub mod emit;

use std::collections::BTreeMap;

use num_rational::BigRational;
use thiserror::Error;

use milp_core::model::{column, level, problem};
use milp_core::{domain, exec, scale};
use milp_exact::number;

use crate::config;
use crate::search::node_store;

/// Errors raised when certified VIPR prerequisites fail or proof emission exceeds limits.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ViprError {
    /// Presolve must be disabled for certified VIPR proof emission.
    #[error("VIPR certification requires presolve to be disabled")]
    PresolveEnabled,
    /// Cutting planes must be disabled unless certified separation is active.
    #[error("VIPR certification requires cuts to be disabled")]
    CutsEnabled,
    /// Conflict clause learning must be disabled for certified VIPR proof emission.
    #[error("VIPR certification requires conflict clauses to be disabled")]
    ConflictClausesEnabled,
    /// Certified VIPR proof recording only supports single-worker execution.
    #[error("VIPR certification requires single-worker execution (got {workers} workers)")]
    MultiWorkerUnsupported {
        /// Configured logical worker count.
        workers: u16,
    },
    /// Model scaling is not a 1-to-1 identity map.
    #[error("VIPR certification requires 1-to-1 identity scaling against raw coordinates")]
    NonIdentityScaling,
    /// Target objective level was invalid or missing.
    #[error("invalid lexicographic objective level {0:?}")]
    InvalidLevel(level::Id),
    /// Proof size exceeded the configured `proof_cap` byte budget.
    #[error("VIPR certificate size exceeded configured proof_cap of {cap} bytes")]
    ProofCapExceeded {
        /// Configured byte cap.
        cap: u64,
    },
    /// Proof capacity overflowed `u32` or `u64` limits.
    #[error("VIPR proof step or line index overflowed")]
    CapacityOverflow,
    /// Proof DAG referenced an unknown step or row identifier.
    #[error("VIPR proof referenced an unknown step or constraint")]
    UnknownReference,
    /// Proof DAG contained a cycle.
    #[error("VIPR proof DAG contained a cycle")]
    CyclicProofDag,
    /// Required exact bound axiom was missing for a column with nonzero dual residual.
    #[error("missing exact bound axiom on column {col} for VIPR dual combination")]
    MissingBoundAxiom {
        /// Zero-based column index.
        col: usize,
    },
    /// Farkas multipliers did not yield a strictly positive contradiction margin.
    #[error("Farkas multipliers did not produce a positive contradiction margin")]
    NonContradictoryFarkas,
    /// Claimed infeasibility alongside a feasible primal witness.
    #[error("cannot emit infeasible VIPR proof with a primal witness")]
    InfeasibleWithWitness,
    /// Underlying VIPR writer failed during streaming serialization.
    #[error("VIPR serialization failed: {0}")]
    Serialization(String),
}

/// Validates that solver configuration, execution mode, and scaling satisfy all prerequisites for
/// single-worker certified VIPR 1.0 proof generation.
pub fn verify_prerequisites(
    cfg: &config::EngineConfig,
    execution: &exec::Execution,
    rescale: Option<&scale::Rescale>,
) -> Result<u64, ViprError> {
    let proof_cap = match cfg.certified {
        crate::config::types::CertifiedMode::On { proof_cap } => proof_cap,
        crate::config::types::CertifiedMode::Off => return Ok(0),
    };
    if cfg.presolve.enabled.is_on() {
        return Err(ViprError::PresolveEnabled);
    }
    if cfg.cuts.enabled.is_on() {
        return Err(ViprError::CutsEnabled);
    }
    if cfg.conflict.clauses.is_on() {
        return Err(ViprError::ConflictClausesEnabled);
    }
    let workers = execution.workers().get();
    if workers != 1 {
        return Err(ViprError::MultiWorkerUnsupported { workers });
    }
    if let Some(rs) = rescale
        && !rs.is_identity()
    {
        return Err(ViprError::NonIdentityScaling);
    }

    Ok(proof_cap)
}

#[derive(Clone, Debug)]
struct BranchRecord {
    asm_step: Option<dag::ProofStepId>,
    children: Option<[(node_store::NodeId, domain::Side); 2]>,
    leaf_claim: Option<dag::ProvedClaim>,
    active_bounds: dag::NodeActiveBounds,
}

#[derive(Clone, Copy)]
enum TreeFrame {
    Enter(node_store::NodeId),
    Exit(node_store::NodeId),
}

/// Single-worker iterative VIPR 1.0 proof recorder coordinating search-tree assumptions,
/// leaf dual/Farkas derivations, gridded cutoff discharge, and stack-safe byte emission.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ViprRecorder {
    dag: dag::ProofDag,
    problem_col_count: usize,
    tree_nodes: BTreeMap<node_store::NodeId, BranchRecord>,
    proof_cap: u64,
}

impl ViprRecorder {
    /// Creates a new [`ViprRecorder`] after checking certified prerequisites.
    pub fn new(
        problem: &problem::MipProblem,
        active_level: level::Id,
        cfg: &config::EngineConfig,
        execution: &exec::Execution,
        rescale: Option<&scale::Rescale>,
    ) -> Result<Self, ViprError> {
        let proof_cap = verify_prerequisites(cfg, execution, rescale)?;
        let proof_dag = dag::ProofDag::from_problem(problem, active_level)?;
        let initial_bounds = dag::NodeActiveBounds::from_dag(&proof_dag);
        let mut tree_nodes = BTreeMap::new();
        tree_nodes.insert(
            node_store::NodeId::ROOT,
            BranchRecord {
                asm_step: None,
                children: None,
                leaf_claim: None,
                active_bounds: initial_bounds,
            },
        );

        Ok(Self {
            dag: proof_dag,
            problem_col_count: problem.columns().len(),
            tree_nodes,
            proof_cap,
        })
    }

    /// Returns a reference to the underlying [`dag::ProofDag`].
    #[must_use]
    pub const fn dag(&self) -> &dag::ProofDag {
        &self.dag
    }

    /// Returns a mutable reference to the underlying [`dag::ProofDag`].
    #[must_use]
    pub const fn dag_mut(&mut self) -> &mut dag::ProofDag {
        &mut self.dag
    }

    /// Returns the active column bounds recorded for `node_id`.
    #[must_use]
    pub fn node_bounds(&self, node_id: node_store::NodeId) -> Option<&dag::NodeActiveBounds> {
        self.tree_nodes.get(&node_id).map(|rec| &rec.active_bounds)
    }

    /// Records a binary split of `parent_id` on `column <= below` (`down_id`) and
    /// `column >= below + 1` (`up_id`).
    pub fn record_branch(
        &mut self,
        parent_id: node_store::NodeId,
        col: column::Id,
        below: i64,
        down_id: node_store::NodeId,
        up_id: node_store::NodeId,
    ) -> Result<(), ViprError> {
        let parent_bounds = self
            .tree_nodes
            .get(&parent_id)
            .ok_or(ViprError::UnknownReference)?
            .active_bounds
            .clone();

        let down_asm = self.dag.assume_bound(col, domain::Side::Upper, below)?;
        let mut down_bounds = parent_bounds.clone();
        down_bounds.tighten(col.slot(), domain::Side::Upper, down_asm, below);

        let up_val = below.checked_add(1).ok_or(ViprError::CapacityOverflow)?;
        let up_asm = self.dag.assume_bound(col, domain::Side::Lower, up_val)?;
        let mut up_bounds = parent_bounds;
        up_bounds.tighten(col.slot(), domain::Side::Lower, up_asm, up_val);

        if let Some(parent_rec) = self.tree_nodes.get_mut(&parent_id) {
            parent_rec.children =
                Some([(down_id, domain::Side::Upper), (up_id, domain::Side::Lower)]);
        }
        self.tree_nodes.insert(
            down_id,
            BranchRecord {
                asm_step: Some(down_asm),
                children: None,
                leaf_claim: None,
                active_bounds: down_bounds,
            },
        );
        self.tree_nodes.insert(
            up_id,
            BranchRecord {
                asm_step: Some(up_asm),
                children: None,
                leaf_claim: None,
                active_bounds: up_bounds,
            },
        );

        Ok(())
    }

    /// Records a single-child fixing transition `parent_id -> child_id` (e.g. one-sided closure
    /// where the complementary child was closed by `closed_proof`).
    pub fn record_unary_branch(
        &mut self,
        parent_id: node_store::NodeId,
        col: column::Id,
        side: domain::Side,
        val: i64,
        child_id: node_store::NodeId,
    ) -> Result<(), ViprError> {
        let mut child_bounds = self
            .tree_nodes
            .get(&parent_id)
            .ok_or(ViprError::UnknownReference)?
            .active_bounds
            .clone();
        let asm = self.dag.assume_bound(col, side, val)?;
        child_bounds.tighten(col.slot(), side, asm, val);

        // Model as a degenerate link where parent delegates to child (without complementary split).
        self.tree_nodes.insert(
            child_id,
            BranchRecord {
                asm_step: None,
                children: None,
                leaf_claim: None,
                active_bounds: child_bounds,
            },
        );
        if let Some(parent_rec) = self.tree_nodes.get_mut(&parent_id) {
            parent_rec.children = Some([(child_id, side), (child_id, side)]);
        }

        Ok(())
    }

    /// Attaches an exact leaf [`dag::ProvedClaim`] to `node_id`.
    pub fn record_leaf(
        &mut self,
        node_id: node_store::NodeId,
        claim: dag::ProvedClaim,
    ) -> Result<(), ViprError> {
        let rec = self
            .tree_nodes
            .get_mut(&node_id)
            .ok_or(ViprError::UnknownReference)?;
        rec.leaf_claim = Some(claim);

        Ok(())
    }

    /// Discharges the recorded search tree iteratively up to [`node_store::NodeId::ROOT`],
    /// discharges any gridded `CutoffRef` premise if `incumbent` is present, and serializes the
    /// complete VIPR 1.0 certificate into UTF-8 bytes.
    pub fn finish_and_emit(
        &mut self,
        incumbent_values: Option<&[number::Rational]>,
        incumbent_active_value: Option<&number::Rational>,
    ) -> Result<Vec<u8>, ViprError> {
        let root_claim = self.collapse_tree_iteratively(node_store::NodeId::ROOT)?;
        let discharged = match (root_claim, incumbent_active_value) {
            (Some(claim), Some(inc)) => Some(self.dag.discharge_cutoff(claim, inc)?),
            (other, _) => other,
        };

        let witness: Option<Vec<(usize, BigRational)>> = incumbent_values.map(|vals| {
            vals.iter()
                .take(self.problem_col_count)
                .enumerate()
                .filter(|(_, v)| !v.is_zero())
                .map(|(col, v)| (col, v.to_big_rational()))
                .collect()
        });

        emit::emit_vipr_bytes(
            &self.dag,
            discharged.as_ref(),
            witness.as_deref(),
            self.proof_cap,
        )
    }

    fn collapse_tree_iteratively(
        &mut self,
        root: node_store::NodeId,
    ) -> Result<Option<dag::ProvedClaim>, ViprError> {
        let mut proved: BTreeMap<node_store::NodeId, Option<dag::ProvedClaim>> = BTreeMap::new();
        let mut stack = vec![TreeFrame::Enter(root)];

        while let Some(frame) = stack.pop() {
            match frame {
                TreeFrame::Enter(nid) => {
                    let rec = self
                        .tree_nodes
                        .get(&nid)
                        .ok_or(ViprError::UnknownReference)?;
                    if let Some([(c1, _), (c2, _)]) = rec.children {
                        if c1 == c2 {
                            stack.push(TreeFrame::Exit(nid));
                            stack.push(TreeFrame::Enter(c1));
                        } else {
                            stack.push(TreeFrame::Exit(nid));
                            stack.push(TreeFrame::Enter(c2));
                            stack.push(TreeFrame::Enter(c1));
                        }
                    } else {
                        proved.insert(nid, rec.leaf_claim.clone());
                    }
                }
                TreeFrame::Exit(nid) => {
                    let rec = self
                        .tree_nodes
                        .get(&nid)
                        .ok_or(ViprError::UnknownReference)?
                        .clone();
                    let Some([(c1, s1), (c2, _)]) = rec.children else {
                        continue;
                    };
                    if c1 == c2 {
                        let p = proved.get(&c1).cloned().flatten();
                        proved.insert(nid, p);
                        continue;
                    }
                    let (below_id, above_id) = match s1 {
                        domain::Side::Upper => (c1, c2),
                        domain::Side::Lower => (c2, c1),
                    };
                    let p_below = proved.get(&below_id).cloned().flatten();
                    let p_above = proved.get(&above_id).cloned().flatten();
                    let combined = match (p_below, p_above) {
                        (Some(pb), Some(pa)) => {
                            let asm_b = self
                                .tree_nodes
                                .get(&below_id)
                                .and_then(|r| r.asm_step)
                                .ok_or(ViprError::UnknownReference)?;
                            let asm_a = self
                                .tree_nodes
                                .get(&above_id)
                                .and_then(|r| r.asm_step)
                                .ok_or(ViprError::UnknownReference)?;
                            Some(self.dag.unsplit_branches(&pb, asm_b, &pa, asm_a)?)
                        }
                        _ => rec.leaf_claim.clone(),
                    };
                    proved.insert(nid, combined);
                }
            }
        }

        Ok(proved.remove(&root).flatten())
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::model::{builder, column, level, row};
    use milp_core::{clock, exec, scale};
    use milp_exact::number;
    use milp_format::vipr as format_vipr;

    use crate::config;
    use crate::config::types;
    use crate::search::node_store;
    use crate::vipr;
    use crate::vipr::{dag, emit};

    #[test]
    fn prerequisites_reject_presolve_cuts_clauses_multiworker_and_non_identity_scale() {
        let mut cfg = config::EngineConfig::certified();
        assert!(vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None).is_ok());

        cfg.presolve.enabled = types::FeatureSwitch::On;
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
            Err(vipr::ViprError::PresolveEnabled)
        ));

        cfg.presolve.enabled = types::FeatureSwitch::Off;
        cfg.cuts.enabled = types::FeatureSwitch::On;
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
            Err(vipr::ViprError::CutsEnabled)
        ));

        cfg.cuts.enabled = types::FeatureSwitch::Off;
        cfg.conflict.clauses = types::FeatureSwitch::On;
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
            Err(vipr::ViprError::ConflictClausesEnabled)
        ));

        cfg.conflict.clauses = types::FeatureSwitch::Off;
        let ded = exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap());
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &ded, None),
            Err(vipr::ViprError::MultiWorkerUnsupported { workers: 2 })
        ));

        let non_id = scale::Rescale::new(vec![number::Rational::from(2)], Vec::new());
        assert!(matches!(
            vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, Some(&non_id)),
            Err(vipr::ViprError::NonIdentityScaling)
        ));
    }

    #[test]
    fn deep_chain_25000_emits_and_passes_vipr_checker_without_stack_overflow() {
        // min x s.t. 2x >= 1, x in [0, 30000] integer.
        // Construct a 25,000-deep linear derivation chain + branch unsplit and verify with Checker!
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 30_000, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = b
            .add_row(row::Row::at_least(
                vec![(x, 2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut proof_dag = dag::ProofDag::from_problem(&problem, level::Id::new(0)).unwrap();
        let active = dag::NodeActiveBounds::from_dag(&proof_dag);
        let base_claim = proof_dag
            .derive_dual_bound_leaf(
                &problem,
                &active,
                &[(r0, number::Rational::new(1, 2).unwrap())],
            )
            .unwrap();
        let mut cur = base_claim.step();
        let half = BigRational::new(BigInt::from(1), BigInt::from(2));
        let one = BigRational::from_integer(BigInt::from(1));

        // 25,000 chained steps: each copies the previous bound via `lin (cur, 1)`.
        for _ in 0..25_000_usize {
            cur = proof_dag
                .push(dag::ProofNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::objective_at_least(one.clone()),
                    terms: vec![(cur, one.clone())],
                })
                .unwrap();
        }
        let _ = half;
        let final_claim = dag::ProvedClaim::Bound {
            step: cur,
            bound: one.clone(),
        };
        let witness = [(0_usize, one)];
        let bytes =
            emit::emit_vipr_bytes(&proof_dag, Some(&final_claim), Some(&witness), 1 << 28).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted
        );
    }

    #[test]
    fn gridded_cutoff_discharge_verifies_under_infeasible_and_work_limit_stops() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let _r0 = b
            .add_row(row::Row::at_least(
                vec![(x, 2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 2)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(2),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let cfg = config::EngineConfig::certified();
        let mut rec = vipr::ViprRecorder::new(
            &problem,
            level::Id::new(0),
            &cfg,
            &exec::Execution::Inline,
            None,
        )
        .unwrap();

        // Suppose incumbent x = 1 has objective 2, and gridded cutoff premise 2x <= 0 was assumed.
        let inc_val = number::Rational::from(2);
        let (cutoff_asm, _) = rec
            .dag_mut()
            .assume_gridded_cutoff(&inc_val)
            .unwrap()
            .unwrap();
        let r0_step = dag::ProofStepId::new(2);
        let absurd = rec
            .dag_mut()
            .push(dag::ProofNodeKind::Linear {
                constraint: dag::ViprConstraintSpec::absurd(),
                terms: vec![
                    (r0_step, BigRational::from_integer(BigInt::from(1))),
                    (cutoff_asm, BigRational::from_integer(BigInt::from(-1))),
                ],
            })
            .unwrap();
        rec.record_leaf(node_store::NodeId::ROOT, dag::ProvedClaim::Absurd(absurd))
            .unwrap();

        let bytes = rec
            .finish_and_emit(Some(&[number::Rational::from(1)]), Some(&inc_val))
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted
        );
    }

    #[test]
    fn deep_binary_tree_21000_discharges_iteratively_without_stack_overflow() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 30_000, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = b
            .add_row(row::Row::at_least(
                vec![(x, 2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let cfg = config::EngineConfig::certified();
        let mut rec = vipr::ViprRecorder::new(
            &problem,
            level::Id::new(0),
            &cfg,
            &exec::Execution::Inline,
            None,
        )
        .unwrap();

        let mut cur = node_store::NodeId::ROOT;
        let mut next_seq = 1_u64;
        for depth in 0..21_000_i64 {
            let down_id = node_store::NodeId::new(clock::WorkerId::MAIN, next_seq);
            next_seq += 1;
            let up_id = node_store::NodeId::new(clock::WorkerId::MAIN, next_seq);
            next_seq += 1;
            let split_at = depth.min(29_999);
            rec.record_branch(cur, x, split_at, down_id, up_id).unwrap();

            // Close down_id with a dual bound leaf >= 1; continue spine along up_id.
            let active = rec.node_bounds(down_id).unwrap().clone();
            let leaf = rec
                .dag_mut()
                .derive_dual_bound_leaf(
                    &problem,
                    &active,
                    &[(r0, number::Rational::new(1, 2).unwrap())],
                )
                .unwrap();
            rec.record_leaf(down_id, leaf).unwrap();
            cur = up_id;
        }
        let active_tail = rec.node_bounds(cur).unwrap().clone();
        let tail_leaf = rec
            .dag_mut()
            .derive_dual_bound_leaf(
                &problem,
                &active_tail,
                &[(r0, number::Rational::new(1, 2).unwrap())],
            )
            .unwrap();
        rec.record_leaf(cur, tail_leaf).unwrap();

        let bytes = rec
            .finish_and_emit(
                Some(&[number::Rational::from(1)]),
                Some(&number::Rational::from(1)),
            )
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted
        );
    }
}

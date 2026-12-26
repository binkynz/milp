//! Inter-level block transition: hold projection, optimal-face fixing, and dynamic splitting.

use std::sync::Arc;

use milp_core::{clock, domain, invariant, problem};
use milp_exact::number;
use milp_model::kernel::{cert_policy, conflict, metrics};
use milp_model::policy;
use milp_presolve::postsolve;

use super::decompose;
use super::gain_carry;
use super::loop_step;
use super::project;
use super::reassemble;
use crate as search;
use crate::{coordinator, cut_carry, holds, holds_apply};

pub(super) struct TransitionContext<'a> {
    pub(super) problem: &'a problem::Problem,
    pub(super) level_defs: &'a [(problem::objective::LevelId, problem::objective::Level)],
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) level_overrides: &'a [(problem::objective::LevelId, policy::MipPolicy)],
    pub(super) lvl_idx: usize,
    pub(super) lvl_id: problem::objective::LevelId,
    pub(super) lvl_def: problem::objective::Level,
    pub(super) fixed_offset_here: i128,
    pub(super) level_all_optimal: bool,
    pub(super) kind: holds::HoldKind,
    pub(super) comb_inc: Option<&'a number::Rational>,
}

pub(super) struct TransitionTables<'a> {
    pub(super) blocks: Vec<super::ActiveBlock>,
    pub(super) fixed_parent_cols: &'a mut [Option<i64>],
    pub(super) all_fixed_obj_offsets: &'a mut [i128],
    pub(super) hold_table: &'a holds::HoldTable,
}

pub(super) struct TransitionOutcome {
    pub(super) blocks: Vec<super::ActiveBlock>,
    /// Whether every hold and fixing the next level needs is installed on its blocks.
    pub(super) next_level: holds_apply::HoldStatus,
    pub(super) trans_sub: u64,
}

/// Returns the identifier of the level at `lvl_idx` in solve order.
fn level_id_at(
    level_defs: &[(problem::objective::LevelId, problem::objective::Level)],
    lvl_idx: usize,
) -> Result<problem::objective::LevelId, invariant::Error> {
    level_defs
        .get(lvl_idx)
        .map(|&(id, _)| id)
        .ok_or_else(|| invariant::Error::new(&"levels::transition::level_id_at"))
}

/// The next level and the holds its blocks take on.
struct NextLevel<'a> {
    tctx: &'a TransitionContext<'a>,
    hold_table: &'a holds::HoldTable,
    idx: usize,
    id: problem::objective::LevelId,
    policy: &'a policy::MipPolicy,
    /// Limit installed on the finished level's whole objective.
    installed_parent_lim: Option<number::Rational>,
    can_split: bool,
    single_block: bool,
}

/// Facts about a finished level's reduction that decide which carried tables stay valid.
struct FinishedReduction {
    cached: Option<coordinator::CachedReducedState>,
    postsolve: Option<Arc<postsolve::Postsolve>>,
    has_orig_fixings: bool,
}

/// Blocks accepted for the next level and the worst hold status among them.
struct NextBlocks {
    blocks: Vec<super::ActiveBlock>,
    status: holds_apply::HoldStatus,
}

impl NextBlocks {
    fn push(&mut self, block: super::ActiveBlock, status: holds_apply::HoldStatus) {
        self.status = self.status.max(status);
        self.blocks.push(block);
    }
}

pub(super) fn advance_blocks_to_next_level(
    tctx: &TransitionContext<'_>,
    tables: TransitionTables<'_>,
    acc: &mut loop_step::LevelAccumulators,
) -> Result<TransitionOutcome, search::SearchError> {
    let TransitionTables {
        blocks,
        fixed_parent_cols,
        all_fixed_obj_offsets,
        hold_table,
    } = tables;
    if blocks.is_empty() {
        return Ok(TransitionOutcome {
            blocks,
            next_level: holds_apply::HoldStatus::Consistent,
            trans_sub: 0,
        });
    }

    let next = NextLevel::new(tctx, hold_table, blocks.len())?;
    let mut trans_clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        next.policy.execution.family_weights(),
    );
    let mut out = NextBlocks {
        blocks: Vec::with_capacity(blocks.len()),
        status: holds_apply::HoldStatus::Consistent,
    };
    for mut block in blocks {
        let exact_hold_satisfied = next.exact_hold_satisfied(&block);
        let face_fixings = next.carry_over_level(&mut block, exact_hold_satisfied, &mut trans_clk);
        if next.can_split {
            next.split_block(
                block,
                exact_hold_satisfied,
                &face_fixings,
                (&mut *fixed_parent_cols, &mut *all_fixed_obj_offsets),
                &mut out,
                &mut trans_clk,
            )?;
        } else {
            next.keep_block(block, &face_fixings, &mut out, &mut trans_clk)?;
        }
    }

    let trans_sub = reassemble::merge_transition_clock(
        next.policy,
        &mut acc.cumulative_sub_ticks,
        &mut acc.cumulative_stats,
        trans_clk.take_delta(),
    );
    if trans_sub > 0 {
        acc.total_metrics
            .record_phase(metrics::Phase::RestartLexHandoff, trans_sub);
    }

    Ok(TransitionOutcome {
        blocks: out.blocks,
        next_level: out.status,
        trans_sub,
    })
}

impl<'a> NextLevel<'a> {
    fn new(
        tctx: &'a TransitionContext<'a>,
        hold_table: &'a holds::HoldTable,
        num_blocks: usize,
    ) -> Result<Self, invariant::Error> {
        let idx = tctx.lvl_idx + 1;
        let id = level_id_at(tctx.level_defs, idx)?;
        let policy = decompose::policy_for_level(tctx.mip_policy, tctx.level_overrides, id);
        let installed_parent_lim = hold_table
            .exact_holds_for_component(0, idx)
            .into_iter()
            .find(|(id, _)| *id == tctx.lvl_id)
            .map(|(_, lim)| lim);
        let can_split = !hold_table.has_dropped()
            && decompose::can_auto_split_from(tctx.problem, tctx.level_defs, policy, idx);

        Ok(Self {
            tctx,
            hold_table,
            idx,
            id,
            policy,
            installed_parent_lim,
            can_split,
            single_block: num_blocks == 1,
        })
    }

    /// Returns `true` when `block` holds the finished level exactly at its optimum.
    fn exact_hold_satisfied(&self, block: &super::ActiveBlock) -> bool {
        self.tctx.level_all_optimal
            && !self.hold_table.has_dropped()
            && block.settled_optimal
            && (!self.single_block
                || matches!(
                    self.tctx.lvl_def.rule(),
                    problem::objective::HoldRule::Exact
                )
                || matches!(
                    (&self.installed_parent_lim, self.tctx.comb_inc),
                    (Some(lim), Some(opt)) if lim <= opt
                ))
    }

    /// Limit the finished level puts on `block`'s own objective share.
    fn block_limit(&self, block: &super::ActiveBlock) -> Option<number::Rational> {
        if self.single_block {
            self.installed_parent_lim
                .as_ref()
                .map(|lim| lim - &number::Rational::from(self.tctx.fixed_offset_here))
        } else if !matches!(self.tctx.kind, holds::HoldKind::Dropped) && block.settled_optimal {
            block.last_reading.clone()
        } else {
            None
        }
    }

    /// Installs the finished level's hold on `block`, moves its tables onto the next level's
    /// working space, and returns the finished level's optimal-face fixings.
    fn carry_over_level(
        &self,
        block: &mut super::ActiveBlock,
        exact_hold_satisfied: bool,
        trans_clk: &mut clock::DetClock,
    ) -> Vec<(problem::column::Id, domain::Side, i64)> {
        if let Some(resumable) = block.resumable.take() {
            resumable.extract_working_tables(&mut block.working, &mut block.cached_reduced);
        }
        let cached = block.cached_reduced.take();
        let finished = FinishedReduction {
            postsolve: cached
                .as_ref()
                .map(|cached| Arc::clone(&cached.ctx.problems.postsolve))
                .or_else(|| block.last_postsolve.clone()),
            has_orig_fixings: cached
                .as_ref()
                .is_some_and(|cached| !cached.orig_fixings.is_empty()),
            cached,
        };
        if let Some(block_lim) = self.block_limit(block) {
            project::set_local_hold(&mut block.local_exact_holds, self.tctx.lvl_id, block_lim);
        }

        let face_fixings = if !self.hold_table.has_dropped()
            && let Some(ref reading) = block.last_reading
            && block.settled_optimal
        {
            holds_apply::extract_optimal_face_fixings(holds_apply::FaceExtractionInput {
                problem: &block.working.current_problem,
                active_level: self.tctx.lvl_id,
                exact_hold_satisfied,
                postsolve: block.last_postsolve.as_deref(),
                safe_rc: block.last_reduced_costs.as_ref(),
                incumbent: reading,
            })
        } else {
            Vec::new()
        };

        self.carry_tables(&mut block.working, &finished, trans_clk);
        face_fixings
    }

    /// Moves the finished level's search tables in `working` onto the next level, dropping those
    /// its reduction or symmetry breaking makes invalid.
    fn carry_tables(
        &self,
        working: &mut holds::LexWorkingClone,
        finished: &FinishedReduction,
        trans_clk: &mut clock::DetClock,
    ) {
        let lex_pol = &self.policy.search.lex_hold;
        // Epoch commits drain the update buffer, so the finished tree's table is the only record.
        working.carried_pseudocosts = finished
            .cached
            .as_ref()
            .filter(|_| !finished.has_orig_fixings && lex_pol.carry_pseudocosts.is_on())
            .and_then(|cached| {
                let objectives = self.tctx.problem.objectives();
                let next = objectives.objective(objectives.level(self.id)?.objective())?;
                gain_carry::export_gains(
                    cached.pseudocost_table.as_ref()?,
                    cached.ctx.problems.problem.columns().len(),
                    next.terms(),
                    trans_clk,
                )
            });

        let fresh_clauses = || conflict::ConflictStore::from_policy(&self.policy.kernel);
        let postsolve = finished.postsolve.as_deref();
        if finished.has_orig_fixings {
            working.carried_basis = None;
            working.carried_fixings.clear();
            working.carried_clauses = fresh_clauses();
        } else if let Some(ps) = postsolve.filter(|ps| !ps.is_identity()) {
            if !coordinator::records::is_column_identity(ps) {
                working.carried_basis = None;
            }
            working.carried_pseudocosts = working.carried_pseudocosts.take().and_then(|pending| {
                pending.remap_columns(|col| ps.unmerged_original_column(col.into()).map(Into::into))
            });
            working.carried_fixings =
                reassemble::map_fixings_to_working(&working.carried_fixings, postsolve);
            working.carried_clauses = fresh_clauses();
        } else if finished
            .cached
            .as_ref()
            .is_some_and(|cached| cached.ctx.symmetry.is_some())
        {
            // Static lex pairs are clauses too, and learned clauses may resolve against them.
            working.carried_clauses = fresh_clauses();
        }
        working.filter_for_next_level(self.id, self.hold_table, lex_pol);
        // Filtered first, so cuts the next level cannot use take no room in the lifted pool.
        cut_carry::lift_carried(
            working,
            finished.cached.as_ref().and_then(|cached| {
                cut_carry::liftable_postsolve(
                    cached,
                    cert_policy::CertificationPolicy::from_policy(self.policy.cert),
                )
            }),
            self.policy.cuts.pool_capacity.as_usize(),
            trans_clk,
        );
    }

    /// Applies `fixings` to the hold-free `base_problem`, leaving it alone unless they fit.
    fn fix_base(
        &self,
        block: &mut super::ActiveBlock,
        fixings: &[(problem::column::Id, domain::Side, i64)],
        trans_clk: &mut clock::DetClock,
    ) -> Result<holds_apply::HoldStatus, search::SearchError> {
        let outcome = holds_apply::apply_exact_holds_and_face_fixings(
            &block.working.base_problem,
            &[],
            fixings,
            self.id,
            trans_clk,
        )?;
        Ok(match outcome {
            holds_apply::HoldApplyOutcome::Applied(rebuilt) => {
                block.working.base_problem = *rebuilt;
                holds_apply::HoldStatus::Consistent
            }
            holds_apply::HoldApplyOutcome::Infeasible => holds_apply::HoldStatus::Infeasible,
            holds_apply::HoldApplyOutcome::Unrepresentable => {
                holds_apply::HoldStatus::Unrepresentable
            }
        })
    }

    /// Tightens `block` with its holds and `face_fixings` and adds it to `out`.
    fn tighten_block(
        &self,
        mut block: super::ActiveBlock,
        face_fixings: &[(problem::column::Id, domain::Side, i64)],
        out: &mut NextBlocks,
        trans_clk: &mut clock::DetClock,
    ) -> Result<(), search::SearchError> {
        let status = block.working.tighten_holds_with_fixings(
            &block.local_exact_holds,
            face_fixings,
            self.id,
            &self.policy.search.lex_hold,
            trans_clk,
        )?;
        out.push(block, status);

        Ok(())
    }

    /// Splits `block` into its independent components where it has more than one.
    fn split_block(
        &self,
        mut block: super::ActiveBlock,
        exact_hold_satisfied: bool,
        face_fixings: &[(problem::column::Id, domain::Side, i64)],
        (fixed_parent_cols, all_fixed_obj_offsets): (&mut [Option<i64>], &mut [i128]),
        out: &mut NextBlocks,
        trans_clk: &mut clock::DetClock,
    ) -> Result<(), search::SearchError> {
        // Apply ONLY face fixings and prior column tightenings onto the hold-free
        // `base_problem` before splitting so dense objective hold rows never couple
        // independent components; lower `local_exact_holds` onto children afterward.
        let split_fixings = decompose::collect_split_face_fixings(
            &block.working.base_problem,
            &block.working.current_problem,
            face_fixings,
        );
        let base_status = self.fix_base(&mut block, &split_fixings, trans_clk)?;
        if base_status != holds_apply::HoldStatus::Consistent {
            out.push(block, base_status);
            return Ok(());
        }

        let split_ctx = decompose::SplitContext {
            lvl_id: self.tctx.lvl_id,
            next_lvl_idx: self.idx,
            exact_hold_satisfied,
            mip_policy: self.policy,
        };
        match decompose::try_split_block_after_level(
            block,
            &split_ctx,
            fixed_parent_cols,
            all_fixed_obj_offsets,
            trans_clk,
        )? {
            decompose::SplitAction::Infeasible => {
                out.status = holds_apply::HoldStatus::Infeasible;
            }
            decompose::SplitAction::Unsplit(unsplit_block) => {
                self.tighten_block(*unsplit_block, face_fixings, out, trans_clk)?;
            }
            decompose::SplitAction::Children(children) => {
                for child in children {
                    self.tighten_block(child, &[], out, trans_clk)?;
                }
            }
        }

        Ok(())
    }

    /// Keeps `block` whole, fixing the optimal face on both of its problems.
    fn keep_block(
        &self,
        mut block: super::ActiveBlock,
        face_fixings: &[(problem::column::Id, domain::Side, i64)],
        out: &mut NextBlocks,
        trans_clk: &mut clock::DetClock,
    ) -> Result<(), search::SearchError> {
        if !face_fixings.is_empty() {
            let base_status = self.fix_base(&mut block, face_fixings, trans_clk)?;
            if base_status != holds_apply::HoldStatus::Consistent {
                out.push(block, base_status);
                return Ok(());
            }
        }

        self.tighten_block(block, face_fixings, out, trans_clk)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};
    use milp_core::space::validity;
    use milp_core::{clock, domain, problem};
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::metrics;
    use milp_model::policy;

    use crate::holds;

    #[test]
    fn level_id_at_fails_loudly_past_the_last_level() {
        let mut b = builder::Builder::new();
        let x = b.add_binary().expect("x");
        let only = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("level");
        let prob = b.build().expect("problem");
        let level_defs: Vec<_> = prob
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();

        assert_eq!(super::level_id_at(&level_defs, 0), Ok(only));
        let err = super::level_id_at(&level_defs, 1).unwrap_err();
        assert_eq!(err.at(), "levels::transition::level_id_at");
    }

    #[test]
    fn non_split_base_problem_infeasible_marks_the_next_level_infeasible() {
        // Base problem enforces x + y >= 2 (binary), while working current_problem omits that
        // constraint so only the base_problem check in the non-split branch detects infeasibility.
        let mut base_b = builder::Builder::new();
        let x = base_b.add_binary().expect("x");
        let y = base_b.add_binary().expect("y");
        base_b
            .add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtLeast(2),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("c0");
        let l0 = base_b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1), (y, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("l0");
        let _l1 = base_b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("l1");
        let base_prob = base_b.build().expect("base_prob");

        let mut cur_b = builder::Builder::new();
        let cx = cur_b.add_binary().expect("cx");
        let cy = cur_b.add_binary().expect("cy");
        let cobj0 = cur_b.objective(vec![(cx, 1), (cy, 1)]).expect("cobj0");
        let _ = cur_b
            .level(objective::Level::new(
                cobj0,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Earlier,
            ))
            .expect("cl0");
        let cobj1 = cur_b.objective(vec![(cx, 1)]).expect("cobj1");
        let _ = cur_b
            .level(objective::Level::new(
                cobj1,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .expect("cl1");
        let cur_prob = cur_b.build().expect("cur_prob");

        let mut mip = policy::MipPolicy::default();
        mip.search.lex_hold.persistent_working_clone = policy::Switch::On;
        mip.search.epoch.component_decomposition = policy::Switch::Off;

        let mut working = holds::LexWorkingClone::new(base_prob.clone(), &mip);
        working.current_problem = cur_prob;

        let block = super::super::ActiveBlock {
            orig_col_map: None,
            working,
            warm_starts: Vec::new(),
            local_exact_holds: vec![(l0, number::Rational::zero())],
            last_postsolve: None,
            last_reduced_costs: None,
            last_reading: Some(number::Rational::zero()),
            cached_reduced: None,
            resumable: None,
            settled_optimal: true,
        };

        let level_defs: Vec<_> = base_prob
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();
        let (_, lvl_def) = *level_defs.first().expect("l0 def");
        let mut hold_table = holds::HoldTable::new(level_defs.len(), 1);
        let reading = number::Rational::zero();
        let kind = hold_table
            .install_level(
                0,
                lvl_def.rule(),
                holds::Combination::Sum,
                true,
                &[Some(reading.clone())],
                &mip.search.lex_hold,
            )
            .expect("install hold");

        let mut fixed_parent_cols = vec![None; 2];
        let mut all_fixed_obj_offsets = vec![0_i128; 2];
        let mut acc = super::super::loop_step::LevelAccumulators {
            cumulative_sub_ticks: 0,
            cumulative_stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
            total_metrics: metrics::Metrics::new(),
            total_closes: crate::branch::close_reason::CloseCounts::default(),
            total_heur: heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur),
            final_ray: None,
            final_opt: None,
            final_vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            final_vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::new(),
        };

        let out = super::advance_blocks_to_next_level(
            &super::TransitionContext {
                problem: &base_prob,
                level_defs: &level_defs,
                mip_policy: &mip,
                level_overrides: &[],
                lvl_idx: 0,
                lvl_id: l0,
                lvl_def,
                fixed_offset_here: 0,
                level_all_optimal: true,
                kind,
                comb_inc: Some(&reading),
            },
            super::TransitionTables {
                blocks: vec![block],
                fixed_parent_cols: &mut fixed_parent_cols,
                all_fixed_obj_offsets: &mut all_fixed_obj_offsets,
                hold_table: &hold_table,
            },
            &mut acc,
        )
        .expect("transition succeeds");

        assert_eq!(
            out.next_level,
            crate::holds_apply::HoldStatus::Infeasible,
            "non-split branch must report an infeasible base_problem + face_fixings"
        );
        assert_eq!(out.blocks.len(), 1);
    }

    #[test]
    fn restarted_block_with_identity_postsolve_and_orig_fixings_clears_tables_across_levels() {
        use std::sync::Arc;

        use milp_cuts::pool;
        use milp_model::kernel::{cut, cut_proof, model, structure, trail};
        use milp_model::lp_bridge::{basis, session};
        use milp_presolve::postsolve;

        use crate::branch::{pseudocost, reduced_costs, store};
        use crate::{commit, restart};

        let mut b = builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        b.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        let l0 = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("l0");
        let _l1 = b
            .add_level(
                objective::Sense::Minimize,
                vec![(y, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("l1");
        let prob = Arc::new(b.build().expect("prob"));

        let mut mip = policy::MipPolicy::default();
        mip.search.lex_hold.carry_warm_basis = policy::Switch::On;
        mip.search.lex_hold.carry_pseudocosts = policy::Switch::On;
        mip.search.lex_hold.carry_valid_cuts_and_clauses = policy::Switch::On;
        mip.search.epoch.component_decomposition = policy::Switch::Off;

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let st = structure::Structure::extract_from_model(
            &model::Model::from_problem(&prob).expect("km"),
            &mut clk,
        );
        let ctx = Arc::new(
            restart::root_restart::build_level_ctx(
                Arc::clone(&prob),
                Arc::clone(&prob),
                postsolve::Postsolve::identity().with_reduced(&prob),
                st,
                0,
            )
            .expect("ctx"),
        );
        assert!(ctx.problems.postsolve.is_identity());

        let mut cut_pool = pool::CutPool::with_capacity(8);
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        let c = cut::Cut::new(cut::SeparatorSlot::Cglp, vec![(x, 1)], 0, proof).expect("cut");
        let _ = cut_pool.insert(c).expect("ins");

        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let leaked_fix = reduced_costs::GlobalFixing::new(
            x,
            domain::Side::Upper,
            0,
            ctx.objective.base_validity,
        );
        let _ = fixings.merge_fixings(&[leaked_fix]);

        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let dummy_basis = lp.capture_basis(basis::CaptureWeights::from(policy::Switch::Off));

        let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool,
            fixings,
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        });
        let _ = coord
            .tables
            .clauses
            .mutate(None, |store| {
                store.insert_with_lbd(
                    &[trail::Literal::upper(x, 0)],
                    validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
                    1,
                    l0,
                    None,
                    &mut clk,
                )
            })
            .expect("clause");
        coord
            .tables
            .pending_pseudocosts
            .observations
            .push(pseudocost::PseudocostObservation {
                col: x,
                dir: crate::branch::BranchDirection::Up,
                unit_gain_ppm: 1_000_000,
                probe_work_sub_ticks: 10,
            });
        // Simulate a restarted problem where presolve returned Unchanged after baking a
        // level-scoped cutoff fixing into tightened_prob.
        let baked = reduced_costs::GlobalFixing::new(
            x,
            domain::Side::Upper,
            0,
            ctx.objective.cutoff_validity(),
        );
        coord.fixings.orig_fixings.push(baked);

        let finalized = restart::finalize::finalize_tree_search(
            restart::finalize::TreeFinalizeInput {
                ctx: &ctx,
                #[cfg(feature = "vipr")]
                prob: &prob,
                active_level: l0,
                mip_policy: &mip,
                root: restart::finalize::TreeRootState {
                    basis: Some(dummy_basis),
                    postsolve: None,
                    reduced_costs: None,
                    dual_bound: None,
                },
                exit: Some(restart::finalize::TreeExit::Stopped(
                    clock::StopReason::WorkLimit,
                )),
                candidate_ray: None,
                #[cfg(not(feature = "vipr"))]
                cert_pol: milp_model::kernel::cert_policy::CertificationPolicy::default(),
                table_retention: restart::finalize::TableRetention::PreserveWorkingSpace,
                cancel: None,
            },
            coord,
            clock::GlobalClock::new(mip.execution.family_weights()),
            metrics::Metrics::new(),
            (
                heur::scheduler::HeurScheduler::default(),
                heur::scheduler::SchedulerDelta::new(),
            ),
            #[cfg(feature = "vipr")]
            None,
            &mut crate::NullObserver,
        )
        .expect("finalize");
        assert!(
            finalized
                .carryover
                .cached_reduced
                .as_ref()
                .is_some_and(|c| !c.orig_fixings.is_empty()),
            "PreserveWorkingSpace keeps orig_fixings until cross-level transition"
        );

        let mut working = holds::LexWorkingClone::new((*prob).clone(), &mip);
        working.carried_basis = finalized.carryover.final_basis;
        working.carried_cuts = finalized.carryover.surviving_cuts;
        working.carried_clauses = finalized.carryover.surviving_clauses;
        working.carried_fixings = finalized.carryover.surviving_fixings;
        working.carried_pseudocosts = finalized.carryover.surviving_pseudocosts;
        assert!(working.carried_basis.is_some());
        assert!(!working.carried_cuts.is_empty());
        assert_eq!(working.carried_clauses.unit_count(), 1);
        assert!(!working.carried_fixings.is_empty());
        assert!(working.carried_pseudocosts.is_some());

        let block = super::super::ActiveBlock {
            orig_col_map: None,
            working,
            warm_starts: Vec::new(),
            local_exact_holds: vec![(l0, number::Rational::zero())],
            last_postsolve: None,
            last_reduced_costs: None,
            last_reading: Some(number::Rational::zero()),
            cached_reduced: finalized.carryover.cached_reduced,
            resumable: None,
            settled_optimal: true,
        };

        let level_defs: Vec<_> = prob
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();
        let (_, lvl_def) = *level_defs.first().expect("l0 def");
        let mut hold_table = holds::HoldTable::new(level_defs.len(), 1);
        let reading = number::Rational::zero();
        let kind = hold_table
            .install_level(
                0,
                lvl_def.rule(),
                holds::Combination::Sum,
                true,
                &[Some(reading.clone())],
                &mip.search.lex_hold,
            )
            .expect("install hold");

        let mut fixed_parent_cols = vec![None; 2];
        let mut all_fixed_obj_offsets = vec![0_i128; 2];
        let mut acc = super::super::loop_step::LevelAccumulators {
            cumulative_sub_ticks: 0,
            cumulative_stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
            total_metrics: metrics::Metrics::new(),
            total_closes: crate::branch::close_reason::CloseCounts::default(),
            total_heur: heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur),
            final_ray: None,
            final_opt: None,
            final_vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            final_vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::new(),
        };

        let out = super::advance_blocks_to_next_level(
            &super::TransitionContext {
                problem: &prob,
                level_defs: &level_defs,
                mip_policy: &mip,
                level_overrides: &[],
                lvl_idx: 0,
                lvl_id: l0,
                lvl_def,
                fixed_offset_here: 0,
                level_all_optimal: true,
                kind,
                comb_inc: Some(&reading),
            },
            super::TransitionTables {
                blocks: vec![block],
                fixed_parent_cols: &mut fixed_parent_cols,
                all_fixed_obj_offsets: &mut all_fixed_obj_offsets,
                hold_table: &hold_table,
            },
            &mut acc,
        )
        .expect("transition succeeds");

        let next = out.blocks.first().expect("next block");
        assert!(next.cached_reduced.is_none());
        assert!(next.working.carried_basis.is_none());
        assert!(next.working.carried_pseudocosts.is_none());
        assert!(next.working.carried_fixings.is_empty());
        assert!(next.working.carried_cuts.is_empty());
        assert_eq!(next.working.carried_clauses.unit_count(), 0);
    }

    /// Two binaries under one trivial row, with one exact level per column.
    fn two_level_problem() -> problem::Problem {
        let mut b = builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        b.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        for col in [x, y] {
            b.add_level(
                objective::Sense::Minimize,
                vec![(col, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("level");
        }
        b.build().expect("problem")
    }

    /// Finishes level 0 of [`two_level_problem`] with one cut and one clause in hand, and returns
    /// how many of each, and of the learned gains, reach level 1.
    fn carried_past_level_zero(
        cached_reduced: Option<crate::coordinator::CachedReducedState>,
        cert: policy::CertifiedMode,
    ) -> (usize, usize, usize) {
        use milp_model::kernel::{cut, cut_proof, trail};

        let prob = two_level_problem();
        let mut mip = policy::MipPolicy::default();
        mip.cert.mode = cert;
        mip.search.epoch.component_decomposition = policy::Switch::Off;
        let (x, y) = (problem::column::Id::new(0), problem::column::Id::new(1));
        let mut working = holds::LexWorkingClone::new(prob.clone(), &mip);
        let cut = cut::Cut::new(
            cut::SeparatorSlot::Implied,
            vec![(y, 1), (x, -1)],
            0,
            cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
                prob.validity(),
                false,
            )),
        );
        let _ = working
            .carried_cuts
            .insert(cut.expect("cut"))
            .expect("insert");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let level_defs: Vec<_> = prob
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();
        let (l0, lvl_def) = *level_defs.first().expect("level 0");
        let _ = working
            .carried_clauses
            .insert_with_lbd(
                &[trail::Literal::upper(y, 0), trail::Literal::lower(x, 1)],
                validity::ValidityGuard::from_authorized(prob.validity(), false),
                1,
                l0,
                None,
                &mut clk,
            )
            .expect("clause");

        let reading = number::Rational::zero();
        let block = super::super::ActiveBlock {
            orig_col_map: None,
            working,
            warm_starts: Vec::new(),
            local_exact_holds: vec![(l0, reading.clone())],
            last_postsolve: None,
            last_reduced_costs: None,
            last_reading: Some(reading.clone()),
            cached_reduced,
            resumable: None,
            settled_optimal: true,
        };
        let mut hold_table = holds::HoldTable::new(level_defs.len(), 1);
        let kind = hold_table
            .install_level(
                0,
                lvl_def.rule(),
                holds::Combination::Sum,
                true,
                &[Some(reading.clone())],
                &mip.search.lex_hold,
            )
            .expect("install hold");
        let mut acc = super::super::loop_step::LevelAccumulators {
            cumulative_sub_ticks: 0,
            cumulative_stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
            total_metrics: metrics::Metrics::new(),
            total_closes: crate::branch::close_reason::CloseCounts::default(),
            total_heur: heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur),
            final_ray: None,
            final_opt: None,
            final_vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            final_vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::new(),
        };
        let out = super::advance_blocks_to_next_level(
            &super::TransitionContext {
                problem: &prob,
                level_defs: &level_defs,
                mip_policy: &mip,
                level_overrides: &[],
                lvl_idx: 0,
                lvl_id: l0,
                lvl_def,
                fixed_offset_here: 0,
                level_all_optimal: true,
                kind,
                comb_inc: Some(&reading),
            },
            super::TransitionTables {
                blocks: vec![block],
                fixed_parent_cols: &mut [None; 2],
                all_fixed_obj_offsets: &mut [0_i128; 2],
                hold_table: &hold_table,
            },
            &mut acc,
        )
        .expect("transition");
        let working = &out.blocks.first().expect("block").working;
        assert!(working.cuts_in_working_space);
        (
            working.carried_cuts.len(),
            working.carried_clauses.live_multi_count(),
            working
                .carried_pseudocosts
                .as_ref()
                .map_or(0, |pending| pending.observations.len()),
        )
    }

    #[test]
    fn learned_state_crosses_a_transition_only_from_a_known_space() {
        use std::sync::Arc;

        use crate::branch::{self, reduced_costs, state};
        use crate::coordinator;

        let prob = Arc::new(two_level_problem());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let plain = Arc::new(state::LevelContext::new(bundle, 0, None).expect("context"));
        let mut broken = (*plain).clone();
        let mip = policy::MipPolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let det = coordinator::records::run_bounded_symmetry(&prob, &mip, None, None, &mut clk)
            .expect("detection");
        broken.symmetry = Some(Arc::new(det.propagator));
        let broken = Arc::new(broken);
        let baked = reduced_costs::GlobalFixing::new(
            problem::column::Id::new(0),
            domain::Side::Upper,
            0,
            plain.objective.cutoff_validity(),
        );
        let mut learned = branch::PseudocostTable::new();
        learned.record_observation(
            problem::column::Id::new(1),
            branch::BranchDirection::Up,
            7,
            0,
        );
        let learned = Arc::new(learned);
        let cached = |ctx: &Arc<state::LevelContext>, orig_fixings| {
            Some(coordinator::CachedReducedState {
                ctx: Arc::clone(ctx),
                pseudocost_table: Some(Arc::clone(&learned)),
                orig_fixings,
            })
        };

        let plain_mode = mip.cert.mode;
        let run = |cached, mode| carried_past_level_zero(cached, mode);
        assert_eq!(run(cached(&plain, Vec::new()), plain_mode), (1, 1, 1));
        // The space of these cuts is unknown.
        let unknown = run(None, plain_mode);
        assert_eq!((unknown.0, unknown.2), (0, 0));
        // Symmetry-breaking pairs and whatever was derived from them stay behind; gains only steer.
        assert_eq!(run(cached(&broken, Vec::new()), plain_mode), (0, 0, 1));
        assert_eq!(run(cached(&plain, vec![baked]), plain_mode), (0, 0, 0));
        assert_eq!(
            run(cached(&plain, Vec::new()), policy::CertifiedMode::Vipr).0,
            0
        );
    }
}

//! Pool selection, in-place tightening, insertion, and NNZ-cap purging for
//! [`super::super::CutRound`].

use milp_core::{clock, problem, row_origin, util};
use milp_model::kernel::cut;
use milp_model::policy;

use super::super::prep;
use crate::control as scheduler;
use crate::env as separate;
use crate::exact;
use crate::pool;
use crate::pool::select as pool_select;
use crate::separator;
use crate::settings;

pub(in crate::control::round) struct SelectedCutsOutcome {
    pub(in crate::control::round) accepted: Vec<cut::Cut>,
    pub(in crate::control::round) pool_refs: Vec<row_origin::StampedPoolRef>,
    pub(in crate::control::round) pool_hits: Vec<row_origin::StampedPoolRef>,
    pub(in crate::control::round) error: Option<separator::CutError>,
}

/// Density-adjusted selection thresholds and cut budget shared by every selection pass of a round.
pub(in crate::control::round) struct RoundSelection<'a> {
    input: &'a super::super::CutRoundInput<'a>,
    active_cuts: &'a [separate::ActiveCutSnapshot<'a>],
    pool_hits: &'a [row_origin::StampedPoolRef],
    settings: settings::CutSettings,
    cuts_budget: usize,
}

impl<'a> RoundSelection<'a> {
    pub(in crate::control::round) fn new(
        input: &'a super::super::CutRoundInput<'a>,
        active_cuts: &'a [separate::ActiveCutSnapshot<'a>],
        pool_hits: &'a [row_origin::StampedPoolRef],
        controller: &scheduler::CutLoopController,
    ) -> Self {
        let density = controller.density_control();
        let mut sel_settings = input.settings;
        if density.min_efficacy() > sel_settings.knapsack.min_efficacy.approximate() {
            let eff_ppm = (density.min_efficacy() * 1_000_000.0).round() as i128;
            if let Some(val) = problem::value::Value::ratio(eff_ppm.max(1), 1_000_000) {
                sel_settings.knapsack.min_efficacy = val;
            }
        }
        if density.min_efficacy() > sel_settings.structural.min_efficacy.approximate() {
            let eff_ppm = (density.min_efficacy() * 1_000_000.0).round() as i128;
            if let Some(val) = problem::value::Value::ratio(eff_ppm.max(1), 1_000_000) {
                sel_settings.structural.min_efficacy = val;
            }
        }
        if density.max_cosine_scale() < 1.0 {
            let base_ortho = f64::from(sel_settings.policy.min_ortho_per_mille.get()) / 1_000.0;
            let base_sim = 1.0 - base_ortho;
            let min_sim = base_sim.min(0.75);
            let scaled_sim = (base_sim * density.max_cosine_scale()).max(min_sim);
            let new_ortho_pm = ((1.0 - scaled_sim) * 1_000.0).round().clamp(0.0, 1_000.0) as u32;
            sel_settings.policy.min_ortho_per_mille = policy::PerMille::const_clamped(new_ortho_pm);
        }
        let cuts_budget = if input.budget.cuts_remaining == 0 {
            0
        } else {
            let scaled = util::sat_u64(input.budget.cuts_remaining)
                .saturating_mul(u64::from(density.round_cap_scale_milli()))
                / 1_000;
            usize::try_from(scaled).unwrap_or(usize::MAX).max(1)
        };

        Self {
            input,
            active_cuts,
            pool_hits,
            settings: sel_settings,
            cuts_budget,
        }
    }

    /// Picks the cuts of the round among `candidates` and the violated pool entries, charging the
    /// scan to `clock`.
    pub(in crate::control::round) fn select(
        &self,
        candidates: Vec<cut::Cut>,
        cut_pool: &pool::CutPool,
        clock: &mut clock::DetClock,
        work_spent: &mut u64,
    ) -> pool_select::SelectedCuts {
        let input = self.input;
        let hits = self
            .pool_hits
            .iter()
            .filter_map(|hit| {
                cut_pool
                    .entry(hit.row_ref)
                    .filter(|entry| entry.generation() == hit.generation)
            })
            .map(pool::PoolEntry::cut);
        let cand_nnz_ops = candidates
            .iter()
            .chain(hits)
            .map(|c| exact::sweep_ops(c.support()))
            .fold(0_u64, u64::saturating_add);
        let mut sel_req = pool_select::SelectionRequest::new(
            input.model.problem,
            input.relaxation.col_sides,
            input.relaxation.point,
            input.relaxation.incumbent_point,
            &self.settings,
            self.cuts_budget,
            input.budget.nnz_remaining,
        )
        .with_level(input.scope.level)
        .with_active_cuts(self.active_cuts)
        .with_cut_pool(Some(cut_pool))
        .with_pool_hits(self.pool_hits)
        .with_pool_dedup_scope(pool_select::PoolDedupScope::ActiveOnly)
        .with_certified(input.certified)
        .with_lineage(input.scope.lineage)
        .with_node_validity(Some(input.scope.validity));
        if input.orig_nnz > 0 || input.active_lp_nnz > 0 {
            sel_req = sel_req.with_active_lp_footprint(input.orig_nnz, input.active_lp_nnz);
        }
        let selected = pool_select::select_cuts(&sel_req, candidates);
        prep::charge_scan(
            clock,
            cand_nnz_ops.saturating_add(selected.work_ops),
            work_spent,
        );

        selected
    }
}

pub(in crate::control::round) fn select_and_insert_cuts(
    input: &super::super::CutRoundInput<'_>,
    selected: pool_select::SelectedCuts,
    round_clock: &mut clock::DetClock,
    cut_pool: &mut pool::CutPool,
    work_spent: &mut u64,
) -> SelectedCutsOutcome {
    let mut round_error: Option<separator::CutError> = None;
    for (old_rref, new_cut) in selected.replaced_pool_refs {
        if cut_pool.update_in_place(old_rref, new_cut).is_none() {
            round_error = Some(separator::CutError::SinkRejected(
                "in-place pool update missed superseded handle",
            ));
            break;
        }
    }

    let mut pool_budget = separator::CutPassBudget::new(
        input.budget.cuts_remaining,
        input.budget.nnz_remaining,
        input.budget.work_remaining,
    );
    let protected = selected.reactivated.iter().map(|hit| hit.row_ref).collect();
    let mut pool_sink = separator::PoolCutSink::new(
        cut_pool,
        &mut pool_budget,
        selected.accepted.len(),
        input.scope.validity,
        protected,
    );
    if round_error.is_none() {
        for c in selected.accepted {
            if let Err(err) =
                <separator::PoolCutSink<'_> as separator::CutSink>::push_cut(&mut pool_sink, c)
            {
                round_error = Some(err);
                break;
            }
        }
    }
    let (accepted, pool_refs, kept_rrefs) = pool_sink.finish();
    if round_error.is_none() {
        for c in selected.unselected_valid {
            if cut_pool.len() >= cut_pool.capacity() {
                break;
            }
            if cut_pool.insert_dormant(c).is_none() {
                // Pool capacity is exhausted or slot index space is saturated; stop caching unselected cuts.
                break;
            }
        }
    }
    let nnz_cap = pool_select::pool_nnz_cap(input.orig_nnz);
    if cut_pool.total_nnz() > nnz_cap {
        let purge_ops =
            cut_pool.purge_dormant_to_nnz_cap(nnz_cap, Some(input.relaxation.point), &kept_rrefs);
        if purge_ops > 0 {
            prep::charge_scan(round_clock, purge_ops, work_spent);
        }
    }

    SelectedCutsOutcome {
        accepted,
        pool_refs,
        pool_hits: selected.reactivated,
        error: round_error,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::problem::{self, builder, column, constraint, objective};
    use milp_core::space::{node, validity};
    use milp_core::{clock, domain};
    use milp_model::kernel::{cut, cut_proof, structure};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::pool::select as pool_select;
    use crate::{exact, pool, settings};

    struct RoundFixture {
        prob: problem::Problem,
        st: structure::Structure,
        col_sides: Vec<exact::BoundSides>,
        row_sides: Vec<exact::BoundSides>,
        point: [f64; 1],
        cfg: settings::CutSettings,
        x0: column::Id,
    }

    impl RoundFixture {
        fn new() -> Self {
            let mut b = builder::Builder::new();
            let x0 = b.add_binary().expect("x0");
            b.add_level(
                objective::Sense::Minimize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            Self {
                prob,
                st: structure::Structure::new(),
                col_sides,
                row_sides,
                point: [0.5_f64],
                cfg: settings::CutSettings::from_policy(policy::CutsPolicy::default()),
                x0,
            }
        }

        fn input(&self) -> round::CutRoundInput<'_> {
            round::CutRoundInput::new(
                separate::ModelContext::new(&self.prob, &self.st),
                separate::RelaxationState::new(&self.col_sides, &self.row_sides, &self.point),
                separate::SeparationScope::root(self.prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(8, 64, clock::DetClock::work_units_to_sub_ticks(1_024)),
                self.cfg,
            )
        }
    }

    fn make_cut(col: column::Id, upper: i64) -> cut::Cut {
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(
                validity::Validity::below(node::NodeId::new(0, 0)),
                false,
            ),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(
                        constraint::Id::new(0),
                        domain::Side::Upper,
                        1,
                        1,
                    ),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        cut::Cut::new(cut::SeparatorSlot::Mir, vec![(col, 1)], upper, proof).expect("cut")
    }

    #[test]
    fn full_dormant_pool_delivers_multiple_distinct_accepted_cuts() {
        let fx = RoundFixture::new();
        let input = fx.input();

        // Fill a 4-slot pool completely with fresh, age-0, never-activated dormant cuts.
        let mut cut_pool = pool::CutPool::with_capacity(4);
        for upper in 10..14 {
            assert!(cut_pool.insert_dormant(make_cut(fx.x0, upper)).is_some());
        }
        assert_eq!(cut_pool.len(), 4);

        let accepted_cuts: Vec<cut::Cut> = (1..=4).map(|upper| make_cut(fx.x0, upper)).collect();
        let picked = pool_select::SelectedCuts {
            accepted: accepted_cuts,
            reactivated: Vec::new(),
            replaced_pool_refs: Vec::new(),
            unselected_valid: Vec::new(),
            total_nnz: 4,
            rejected_count: 0,
            work_ops: 0,
        };
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut work_spent = 0_u64;
        let out =
            super::select_and_insert_cuts(&input, picked, &mut det, &mut cut_pool, &mut work_spent);
        assert!(out.error.is_none());
        assert_eq!(out.accepted.len(), 4);
        assert_eq!(out.pool_refs.len(), 4);

        // Every accepted cut must occupy a distinct live pool slot with a matching generation
        // so batch deduplication forwards all 4 cuts to the LP.
        let mut seen = BTreeSet::new();
        for sref in &out.pool_refs {
            assert!(seen.insert(sref.row_ref), "reused slot {sref:?}");
            let entry = cut_pool.entry(sref.row_ref).expect("live slot");
            assert_eq!(entry.generation(), sref.generation);
        }
        assert_eq!(seen.len(), 4);

        // When more cuts are offered than pool capacity, admitted cuts stop cleanly at capacity
        // without evicting earlier cuts accepted in the same round.
        let mut tiny_pool = pool::CutPool::with_capacity(2);
        for upper in 20..22 {
            assert!(tiny_pool.insert_dormant(make_cut(fx.x0, upper)).is_some());
        }
        let picked_over = pool_select::SelectedCuts {
            accepted: (1..=4).map(|upper| make_cut(fx.x0, upper)).collect(),
            reactivated: Vec::new(),
            replaced_pool_refs: Vec::new(),
            unselected_valid: Vec::new(),
            total_nnz: 4,
            rejected_count: 0,
            work_ops: 0,
        };
        let out_over = super::select_and_insert_cuts(
            &input,
            picked_over,
            &mut det,
            &mut tiny_pool,
            &mut work_spent,
        );
        assert!(out_over.error.is_none());
        assert_eq!(out_over.accepted.len(), 2);
        assert_eq!(out_over.pool_refs.len(), 2);
        let mut seen_over = BTreeSet::new();
        for sref in &out_over.pool_refs {
            assert!(seen_over.insert(sref.row_ref), "reused slot {sref:?}");
            let entry = tiny_pool.entry(sref.row_ref).expect("live slot");
            assert_eq!(entry.generation(), sref.generation);
        }
    }

    #[test]
    fn full_dormant_pool_preserves_reactivated_hit_during_new_insertions() {
        let fx = RoundFixture::new();
        let input = fx.input();

        let mut cut_pool = pool::CutPool::with_capacity(4);
        let initial: Vec<_> = (10..14)
            .map(|upper| {
                cut_pool
                    .insert_dormant(make_cut(fx.x0, upper))
                    .expect("seed")
            })
            .collect();
        assert_eq!(cut_pool.len(), 4);
        let reactivated_hit = initial.get(2).copied().expect("slot 2");

        let picked = pool_select::SelectedCuts {
            accepted: (1..=3).map(|upper| make_cut(fx.x0, upper)).collect(),
            reactivated: vec![reactivated_hit],
            replaced_pool_refs: Vec::new(),
            unselected_valid: Vec::new(),
            total_nnz: 3,
            rejected_count: 0,
            work_ops: 0,
        };
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut work_spent = 0_u64;
        let out =
            super::select_and_insert_cuts(&input, picked, &mut det, &mut cut_pool, &mut work_spent);
        assert!(out.error.is_none());
        assert_eq!(out.pool_hits, vec![reactivated_hit]);
        assert_eq!(out.accepted.len(), 3);
        assert_eq!(out.pool_refs.len(), 3);

        let mut seen = BTreeSet::new();
        for hit in &out.pool_hits {
            assert!(seen.insert(hit.row_ref), "duplicate hit slot {hit:?}");
            let entry = cut_pool
                .entry(hit.row_ref)
                .expect("reactivated hit evicted");
            assert_eq!(entry.generation(), hit.generation);
        }
        for sref in &out.pool_refs {
            assert!(seen.insert(sref.row_ref), "reused slot {sref:?}");
            let entry = cut_pool.entry(sref.row_ref).expect("live accepted slot");
            assert_eq!(entry.generation(), sref.generation);
        }
        assert_eq!(seen.len(), 4);
    }
}

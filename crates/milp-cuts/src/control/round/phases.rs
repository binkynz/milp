//! Base preparation, family eligibility classification, conservation-chain collection, and
//! pool selection phases for [`super::CutRound`].

pub(super) mod classify;
pub(super) mod families;
pub(super) mod select;

use milp_core::{clock, util};
use milp_model::kernel::cut;

use super::{facility, prep};
use crate::control as scheduler;
use crate::env as separate;
use crate::exact;
use crate::families::flow::twin;

/// Bases and variable-bound index of a round, empty when they live in the controller's cache.
#[derive(Default)]
pub(super) struct PreparedBases {
    local: Option<(
        Vec<separate::BaseInequality>,
        Option<crate::vub::DerivedVubIndex>,
    )>,
}

impl PreparedBases {
    /// The bases of the round, given those in the cache.
    pub(super) fn bases<'a>(
        &'a self,
        cached: &'a [separate::BaseInequality],
    ) -> &'a [separate::BaseInequality] {
        self.local
            .as_ref()
            .map_or(cached, |(bases, _)| bases.as_slice())
    }

    /// The variable-bound index of the round, given the one in the cache.
    pub(super) fn derived_vubs<'a>(
        &'a self,
        cached: Option<&'a scheduler::CachedDerivedVubs>,
    ) -> Option<&'a crate::vub::DerivedVubIndex> {
        match &self.local {
            Some((_, index)) => index.as_ref(),
            None => cached.map(|cached| &cached.index),
        }
    }
}

pub(super) struct BasePrepConfig {
    pub(super) can_cache: bool,
    pub(super) scan_rate: u64,
    pub(super) proj_op_limit: u64,
    pub(super) proj_needed: bool,
}

impl BasePrepConfig {
    pub(super) fn new(input: &super::CutRoundInput<'_>, clock: &clock::DetClock) -> Self {
        let scan_rate = prep::scan_rate(clock);
        let reads_projection = |slot| input.settings.families.contains(slot);
        Self {
            can_cache: input.scope.lineage.is_none(),
            scan_rate,
            proj_op_limit: (input.budget.work_remaining / scan_rate / 4).max(64),
            proj_needed: reads_projection(cut::SeparatorSlot::Knapsack)
                || reads_projection(cut::SeparatorSlot::Mir)
                || reads_projection(cut::SeparatorSlot::Flow),
        }
    }
}

pub(super) fn prepare_round_bases(
    input: &super::CutRoundInput<'_>,
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
    cfg: BasePrepConfig,
    controller: &mut scheduler::CutLoopController,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> PreparedBases {
    let mut stage = BasePrep {
        input,
        cfg,
        clock,
        work_spent,
    };
    if stage.cfg.can_cache {
        let cache = &mut controller.round_cache;
        stage.refresh_static(cache);
        stage.refresh_projection(cache);
        stage.combine(cache);
        stage.prioritize(&mut cache.combined_bases, active_cuts.len());
        stage.refresh_derived_vubs(cache);
        stage.refresh_twins(cache);
        return PreparedBases::default();
    }

    let mut bases = stage.collect();
    if stage.can_project() {
        let projected = stage.project(&bases);
        bases.extend(projected);
    }
    stage.prioritize(&mut bases, active_cuts.len());
    let derived_vubs = stage.build_derived_vubs(&bases);

    PreparedBases {
        local: Some((bases, derived_vubs)),
    }
}

struct BasePrep<'a> {
    input: &'a super::CutRoundInput<'a>,
    cfg: BasePrepConfig,
    clock: &'a mut clock::DetClock,
    work_spent: &'a mut u64,
}

impl BasePrep<'_> {
    fn charge(&mut self, ops: u64) {
        prep::charge_scan(self.clock, ops, self.work_spent);
    }

    /// Charges one comparison or copy of `len` bound sides.
    fn charge_sides(&mut self, len: usize) {
        self.charge(prep::side_sweep_ops(len));
    }

    /// Rereads the problem rows into `cache` when the problem or a row side changed.
    fn refresh_static(&mut self, cache: &mut scheduler::RoundStaticCache) {
        let row_sides = self.input.relaxation.row_sides;
        let validity = Some(self.input.model.problem.validity());
        let is_hit = cache.problem_validity == validity && cache.row_sides == row_sides;
        self.charge_sides(row_sides.len());
        if is_hit {
            return;
        }
        cache.static_bases = self.collect();
        cache.row_sides = row_sides.to_vec();
        self.charge_sides(row_sides.len());
        cache.problem_validity = validity;
        cache.set_projection(None);
        cache.cons_presence = None;
        cache.twins = None;
    }

    /// Reruns the facility projection when it is wanted and a column side or the scope changed,
    /// and drops a stale one when it is not.
    fn refresh_projection(&mut self, cache: &mut scheduler::RoundStaticCache) {
        let can_project = self.can_project();
        if !can_project && !cache.proj_ran {
            return;
        }
        let col_sides = self.input.relaxation.col_sides;
        let scope_validity = Some(self.input.scope.validity);
        let is_hit = cache.proj_ran
            && cache.col_sides == col_sides
            && cache.scope_validity == scope_validity;
        self.charge_sides(col_sides.len());
        if is_hit {
            return;
        }
        if !can_project {
            cache.set_projection(None);
            return;
        }
        let projected = self.project(&cache.static_bases);
        if clock::CancelToken::any_cancelled(self.input.cancel) {
            return;
        }
        cache.col_sides = col_sides.to_vec();
        self.charge_sides(col_sides.len());
        cache.scope_validity = scope_validity;
        cache.set_projection(Some(projected));
    }

    /// Rebuilds the combined list of static and projected bases once dropped.
    fn combine(&mut self, cache: &mut scheduler::RoundStaticCache) {
        if !cache.combined_bases.is_empty()
            || (cache.static_bases.is_empty() && cache.projected_bases.is_empty())
        {
            return;
        }
        let combined: Vec<separate::BaseInequality> = cache
            .static_bases
            .iter()
            .chain(&cache.projected_bases)
            .cloned()
            .collect();
        cache.combined_sig = prep::len2_cut_signature(&combined);
        // Deep copy of every base plus the signature sweep over the two-term bases.
        self.charge(prep::base_copy_ops(&combined));
        cache.combined_bases = combined;
    }

    /// Reindexes the variable bounds of the combined bases unless `cache` holds a current index.
    fn refresh_derived_vubs(&mut self, cache: &mut scheduler::RoundStaticCache) {
        let relaxation = self.input.relaxation;
        let scope_validity = Some(self.input.scope.validity);
        let certified = self.input.certified;
        let sig = cache.combined_sig;
        let side_count = relaxation
            .row_sides
            .len()
            .saturating_add(relaxation.col_sides.len());
        let is_hit = cache
            .derived_vubs
            .as_ref()
            .is_some_and(|held| held.sig == sig && held.certified == certified)
            && cache.row_sides == relaxation.row_sides
            && cache.col_sides == relaxation.col_sides
            && cache.scope_validity == scope_validity;
        if is_hit {
            self.charge(prep::side_sweep_ops(side_count).max(1));
            return;
        }
        cache.derived_vubs = None;
        if let Some(index) = self.build_derived_vubs(&cache.combined_bases) {
            cache.row_sides = relaxation.row_sides.to_vec();
            cache.col_sides = relaxation.col_sides.to_vec();
            self.charge_sides(side_count);
            cache.scope_validity = scope_validity;
            cache.derived_vubs = Some(scheduler::CachedDerivedVubs {
                sig,
                certified,
                index,
            });
        }
    }

    /// Indexes the twin capacity rows once per formulation. A scan the round cannot fund is
    /// repeated in the next one.
    fn refresh_twins(&mut self, cache: &mut scheduler::RoundStaticCache) {
        let input = self.input;
        if cache.twins.is_some() || !input.settings.families.contains(cut::SeparatorSlot::Flow) {
            return;
        }
        let limit = input.budget.work_remaining / self.cfg.scan_rate;
        let scan = twin::TwinScan::new(
            input.model.problem,
            input.relaxation.col_sides,
            limit,
            input.cancel,
        );
        let (twins, ops) = scan.run(&cache.static_bases, input.scope.level);
        self.charge(ops);
        cache.twins = twins;
    }

    fn collect(&mut self) -> Vec<separate::BaseInequality> {
        let problem = self.input.model.problem;
        let collected = separate::collect_base_inequalities(
            problem,
            self.input.relaxation.row_sides,
            problem.validity(),
        );
        self.charge(prep::base_collect_ops(
            &collected,
            problem.constraints().len(),
        ));

        collected
    }

    fn can_project(&self) -> bool {
        self.cfg.proj_needed && !self.clock.is_frame_expired()
    }

    fn project(&mut self, bases: &[separate::BaseInequality]) -> Vec<separate::BaseInequality> {
        let input = self.input;
        let mut frame = self
            .clock
            .push_frame_sub_ticks(input.budget.work_remaining / 4);
        let (projected, ops) = facility::project_facility_bases(
            input.model.problem,
            input.relaxation.col_sides,
            bases,
            input.scope,
            self.cfg.proj_op_limit,
            input.cancel,
        );
        prep::charge_scan(frame.clock_mut(), ops, self.work_spent);
        let _ = frame.finish();

        projected
    }

    fn prioritize(&mut self, bases: &mut [separate::BaseInequality], active_cuts: usize) {
        prep::prioritize_bases_by_slack(bases, self.input.relaxation.point);
        // Activity sweep over every base term, the comparison sort of the ranked bases, and the
        // in-place permutation; the active-cut list is swept once alongside.
        self.charge(
            prep::base_copy_ops(bases)
                .saturating_add(exact::merge_ops(bases.len()))
                .saturating_add(util::sat_u64(active_cuts).div_ceil(4)),
        );
    }

    fn build_derived_vubs(
        &mut self,
        bases: &[separate::BaseInequality],
    ) -> Option<crate::vub::DerivedVubIndex> {
        if self.clock.is_frame_expired() {
            return None;
        }
        let mut frame = self
            .clock
            .push_frame_sub_ticks(self.input.budget.work_remaining);
        let built = prep::build_derived_vub_index(
            self.input,
            bases,
            self.cfg.scan_rate,
            frame.clock_mut(),
            self.work_spent,
        );
        let _ = frame.finish();

        built
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::validity;
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure, trail};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::exact;
    use crate::settings;

    #[test]
    fn derived_vub_cache_keys_on_certified_mode_and_clears_stale_projected_bases() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(vec![(x, 1), (y, -50)], domain::Range::AtMost(0), tag(0))
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut st = structure::Structure::extract_from_model(&km, &mut clk);
        // Add an implication edge without support so only non-VIPR seeding records it.
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y, domain::Side::Upper, 0),
            implied: trail::Literal::new(x, domain::Side::Upper, 10),
            support: None,
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 25.0_f64];
        let scope = separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0));
        let budget = scheduler::RoundBudget::new(16, 1024, 1_000_000);
        let cfg = settings::CutSettings::default();
        let mut controller = scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            scheduler::ContextMode::Root,
            1,
            2,
            1_000_000,
            None,
        );

        let input_std = round::CutRoundInput::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
            budget,
            cfg,
        )
        .with_certified(policy::CertifiedMode::Off);
        let mut work = 0_u64;
        let _ = super::prepare_round_bases(
            &input_std,
            &[],
            super::BasePrepConfig {
                can_cache: true,
                scan_rate: 1,
                proj_op_limit: 64,
                proj_needed: true,
            },
            &mut controller,
            &mut clk,
            &mut work,
        );
        let cached_std = controller
            .round_cache
            .derived_vubs
            .as_ref()
            .expect("cached std vubs");
        assert_eq!(cached_std.certified, policy::CertifiedMode::Off);
        assert!(cached_std.index.has_any(&prob));

        // Reuse controller in VIPR mode with identical sides/validity: must miss cache and rebuild.
        let input_vipr = input_std.with_certified(policy::CertifiedMode::Vipr);
        let _ = super::prepare_round_bases(
            &input_vipr,
            &[],
            super::BasePrepConfig {
                can_cache: true,
                scan_rate: 1,
                proj_op_limit: 64,
                proj_needed: true,
            },
            &mut controller,
            &mut clk,
            &mut work,
        );
        let cached_vipr = controller
            .round_cache
            .derived_vubs
            .as_ref()
            .expect("cached vipr vubs");
        assert_eq!(cached_vipr.certified, policy::CertifiedMode::Vipr);

        // Seed a synthetic projected base so proj_ran == true, then flip proj_needed -> false
        // with unchanged row_sides/problem_validity and changed scope_validity.
        let dummy_base = controller
            .round_cache
            .static_bases
            .first()
            .cloned()
            .expect("static base");
        controller.round_cache.proj_ran = true;
        controller.round_cache.projected_bases = vec![dummy_base];
        controller.round_cache.combined_bases = vec![
            controller
                .round_cache
                .static_bases
                .first()
                .cloned()
                .expect("s"),
            controller
                .round_cache
                .projected_bases
                .first()
                .cloned()
                .expect("p"),
        ];
        let static_len = controller.round_cache.static_bases.len();
        let alt_val = validity::Validity::below(milp_core::space::node::NodeId::new(0, 1));
        let other_scope = separate::SeparationScope::root(alt_val, objective::LevelId::new(1));
        let mut alt_col_sides = col_sides.clone();
        if let Some(slot) = alt_col_sides.get_mut(x.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(0, 80).expect("x bounds"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let input_no_proj = round::CutRoundInput::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&alt_col_sides, &row_sides, &point),
            other_scope,
            budget,
            cfg,
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let _ = super::prepare_round_bases(
            &input_no_proj,
            &[],
            super::BasePrepConfig {
                can_cache: true,
                scan_rate: 1,
                proj_op_limit: 64,
                proj_needed: false,
            },
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert!(!controller.round_cache.proj_ran);
        assert!(controller.round_cache.projected_bases.is_empty());
        assert_eq!(controller.round_cache.combined_bases.len(), static_len);
    }

    #[test]
    fn derived_vub_cache_cleared_on_miss_when_frame_expired_or_cancelled() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(vec![(x, 1), (y, -50)], domain::Range::AtMost(0), tag(0))
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut st = structure::Structure::extract_from_model(&km, &mut clk);
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y, domain::Side::Upper, 0),
            implied: trail::Literal::new(x, domain::Side::Upper, 10),
            support: None,
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 25.0_f64];
        let scope = separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0));
        let budget = scheduler::RoundBudget::new(16, 1024, 1_000_000);
        let cfg = settings::CutSettings::default();
        let mut controller = scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            scheduler::ContextMode::Root,
            1,
            2,
            1_000_000,
            None,
        );
        let prep_cfg = |proj_needed| super::BasePrepConfig {
            can_cache: true,
            scan_rate: 1,
            proj_op_limit: 64,
            proj_needed,
        };
        let input_std = round::CutRoundInput::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
            budget,
            cfg,
        )
        .with_certified(policy::CertifiedMode::Off);
        let mut work = 0_u64;

        // Populate cache in CertifiedMode::Off with proj_needed = false so static_hit stays true
        // and proj_ran stays false across the mode switch.
        let _ = super::prepare_round_bases(
            &input_std,
            &[],
            prep_cfg(false),
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert_eq!(
            controller
                .round_cache
                .derived_vubs
                .as_ref()
                .map(|c| c.certified),
            Some(policy::CertifiedMode::Off)
        );

        // Switching Off -> Vipr with an expired frame must clear the stale Off cache entry.
        let input_vipr = input_std.with_certified(policy::CertifiedMode::Vipr);
        let mut expired = clk.push_frame_sub_ticks(0);
        let _ = super::prepare_round_bases(
            &input_vipr,
            &[],
            prep_cfg(false),
            &mut controller,
            expired.clock_mut(),
            &mut work,
        );
        let _ = expired.finish();
        assert!(
            controller.round_cache.derived_vubs.is_none(),
            "stale Off derived_vubs must be cleared when Vipr rebuild is skipped on expired frame"
        );

        // Re-populate in CertifiedMode::Off, then switch to Vipr with a cancelled token.
        let _ = super::prepare_round_bases(
            &input_std,
            &[],
            prep_cfg(false),
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert_eq!(
            controller
                .round_cache
                .derived_vubs
                .as_ref()
                .map(|c| c.certified),
            Some(policy::CertifiedMode::Off)
        );
        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let input_vipr_cancelled = input_vipr.with_cancel(Some(&cancel));
        let _ = super::prepare_round_bases(
            &input_vipr_cancelled,
            &[],
            prep_cfg(false),
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert!(
            controller.round_cache.derived_vubs.is_none(),
            "stale Off derived_vubs must be cleared when Vipr rebuild returns None on cancellation"
        );
    }
}

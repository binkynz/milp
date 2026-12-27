//! Isolated per-family separation passes and starved-family escalation for
//! [`super::super::CutRound`].

use milp_core::clock;
use milp_model::ablation;
use milp_model::kernel::cut;

use crate::control as scheduler;
use crate::env as separate;
use crate::families::flow::twin;
use crate::families::mir::aggr::chain;
use crate::families::mir::cycle;
use crate::pool;
use crate::pool::select as pool_select;
use crate::separator;
use crate::settings;

const FAMILY_COUNT: usize = cut::SeparatorSlot::ALL.len();
/// Budget growth granted to a family that exhausted its share without emitting a cut.
const STARVED_GROWTH: u64 = 4;
/// Largest fraction (`1 / STARVED_LEDGER_DIVISOR`) of the unspent loop ledger one escalated
/// family may draw.
const STARVED_LEDGER_DIVISOR: u64 = 4;

/// Conservation rows of one round and where the row-based families read them.
pub(in crate::control::round) struct ConservationBases {
    pub(in crate::control::round) rows: Vec<separate::BaseInequality>,
    pub(in crate::control::round) placement: chain::Placement,
}

impl ConservationBases {
    pub(in crate::control::round) const EMPTY: Self = Self {
        rows: Vec::new(),
        placement: chain::Placement::Ahead,
    };
}

/// Base inequalities routed to the separator families of one round.
pub(in crate::control::round) struct FamilyBases<'a> {
    pub(in crate::control::round) shared: &'a [separate::BaseInequality],
    /// Active rank-1 cut rows, chained after `shared` for the mod-2 family.
    pub(in crate::control::round) cuts: &'a [separate::BaseInequality],
    /// Conservation rows, chained to `shared` for the row-based families.
    pub(in crate::control::round) conservation: &'a ConservationBases,
    pub(in crate::control::round) derived_vubs: Option<&'a crate::vub::DerivedVubIndex>,
    pub(in crate::control::round) twins: Option<&'a twin::TwinIndex>,
    pub(in crate::control::round) cycles: Option<cycle::RoundCycles<'a>>,
}

impl<'a> FamilyBases<'a> {
    fn for_slot(&self, slot: cut::SeparatorSlot) -> separate::BaseSlices<'a> {
        match slot {
            cut::SeparatorSlot::ZeroHalf => separate::BaseSlices::chained(self.shared, self.cuts),
            cut::SeparatorSlot::Knapsack
            | cut::SeparatorSlot::Mir
            | cut::SeparatorSlot::StrongCg => match self.conservation.placement {
                chain::Placement::Ahead => {
                    separate::BaseSlices::chained(&self.conservation.rows, self.shared)
                }
                chain::Placement::Behind => {
                    separate::BaseSlices::chained(self.shared, &self.conservation.rows)
                }
            },
            _ => separate::BaseSlices::new(self.shared),
        }
    }
}

/// Families scheduled for one round and the integrality scaling of their shares.
#[derive(Clone, Copy)]
pub(in crate::control::round) struct FamilySchedule {
    pub(in crate::control::round) families: settings::FamilyMask,
    pub(in crate::control::round) int_ratio_ppm: u64,
}

/// Per-family yields, work, and termination state accumulated over one round.
pub(in crate::control::round) struct FamilyPassOutcome {
    pub(in crate::control::round) generated: [Option<usize>; FAMILY_COUNT],
    pub(in crate::control::round) work: [Option<u64>; FAMILY_COUNT],
    pub(in crate::control::round) work_spent: u64,
    pub(in crate::control::round) starved: settings::FamilyMask,
    pub(in crate::control::round) escalated: settings::FamilyMask,
    pub(in crate::control::round) status: separate::SeparationStatus,
    pub(in crate::control::round) error: Option<separator::CutError>,
    /// Selection over every candidate in the sink, when escalation already ran it.
    pub(in crate::control::round) selected: Option<pool_select::SelectedCuts>,
    shares: [u64; FAMILY_COUNT],
}

impl FamilyPassOutcome {
    const fn new() -> Self {
        Self {
            generated: [None; FAMILY_COUNT],
            work: [None; FAMILY_COUNT],
            work_spent: 0,
            starved: settings::FamilyMask::new(0),
            escalated: settings::FamilyMask::new(0),
            status: separate::SeparationStatus::Completed,
            error: None,
            selected: None,
            shares: [0; FAMILY_COUNT],
        }
    }

    fn record(&mut self, slot: cut::SeparatorSlot, share: u64, ran: &FamilyRun) {
        let idx = slot.bit() as usize;
        let sep = &ran.outcome;
        self.work_spent = self.work_spent.saturating_add(sep.work_sub_ticks);
        if let Some(cell) = self.shares.get_mut(idx) {
            *cell = share;
        }
        if let Some(cell) = self.work.get_mut(idx) {
            *cell = Some(cell.unwrap_or(0).saturating_add(sep.work_sub_ticks));
        }
        if let Some(cell) = self.generated.get_mut(idx) {
            *cell = Some(cell.unwrap_or(0).saturating_add(sep.emitted_cuts));
        }
        self.starved = if ran.starved {
            self.starved.with(slot)
        } else {
            self.starved.without(slot)
        };
        if sep.status == separate::SeparationStatus::Cancelled {
            self.status = separate::SeparationStatus::Cancelled;
        }
    }
}

struct FamilyRun {
    outcome: separator::SeparatorOutcome,
    starved: bool,
}

/// Runs scheduled separator families against one shared candidate sink.
pub(in crate::control::round) struct FamilyPass<'a, 's, 'm> {
    pub(in crate::control::round) input: &'a super::super::CutRoundInput<'a>,
    pub(in crate::control::round) controller: &'a scheduler::CutLoopController,
    pub(in crate::control::round) bases: FamilyBases<'a>,
    pub(in crate::control::round) tableau: Option<super::super::TableauInput<'s, 'm>>,
    pub(in crate::control::round) cut_rate: u64,
    pub(in crate::control::round) selection: &'a super::select::RoundSelection<'a>,
    pub(in crate::control::round) cut_pool: &'a pool::CutPool,
}

impl FamilyPass<'_, '_, '_> {
    /// Runs the scheduled families and selects the cuts of the round among their candidates.
    pub(in crate::control::round) fn run_and_select(
        mut self,
        schedule: FamilySchedule,
        clock: &mut clock::DetClock,
        work_spent: &mut u64,
    ) -> (FamilyPassOutcome, pool_select::SelectedCuts) {
        let limits = self.input.budget;
        let budget = separator::CutPassBudget::new(
            limits
                .cuts_remaining
                .saturating_mul(super::super::CANDIDATE_SURPLUS),
            limits
                .nnz_remaining
                .saturating_mul(super::super::CANDIDATE_SURPLUS),
            limits.work_remaining,
        );
        let mut sink =
            separator::CandidateSink::new(self.input.certified, self.input.scope.validity)
                .with_limits(budget.remaining_cuts(), budget.remaining_nnz());
        let mut out = self.run(schedule, budget, *work_spent, &mut sink, clock);
        *work_spent = work_spent.saturating_add(out.work_spent);
        let selected = out.selected.take().unwrap_or_else(|| {
            self.selection
                .select(sink.into_cuts(), self.cut_pool, clock, work_spent)
        });

        (out, selected)
    }

    /// Runs every scheduled family once within its own share of `budget`, then escalates starved
    /// families when a root round would otherwise end empty.
    ///
    /// A family that outspends its share is charged that share against its siblings; the
    /// overrun is still reported as work, so the loop ledger pays for it instead.
    pub(in crate::control::round) fn run(
        &mut self,
        schedule: FamilySchedule,
        mut budget: separator::CutPassBudget,
        ledger_work: u64,
        sink: &mut separator::CandidateSink,
        clock: &mut clock::DetClock,
    ) -> FamilyPassOutcome {
        let mut out = FamilyPassOutcome::new();
        let initial_shares = self.controller.allocate_family_budgets_in_round(
            schedule.families,
            schedule.families,
            budget.work_cap(),
            schedule.int_ratio_ppm,
        );
        let mut remaining = schedule.families;
        // Cycle cuts come first while they move the bound, and enough of them end the round.
        let leading = self.bases.cycles.filter(cycle::RoundCycles::is_leading);
        let first = leading.map(|_| cut::SeparatorSlot::Mir);
        for slot in first.into_iter().chain(self.controller.separation_order()) {
            if self.stopped(&mut out, clock) {
                break;
            }
            if !remaining.contains(slot) {
                continue;
            }
            if budget.exhausted() || budget.remaining_nnz() == 0 {
                break;
            }
            let shares = self.controller.allocate_family_budgets_in_round(
                remaining,
                schedule.families,
                budget.work_cap(),
                schedule.int_ratio_ppm,
            );
            remaining = remaining.without(slot);
            let share = self.family_share(slot, &initial_shares, &shares, budget.work_cap());
            let Some(ran) = self.separate(slot, share, &budget, sink, clock, &mut out) else {
                if out.error.is_some() {
                    break;
                }
                continue;
            };
            budget.consume_work(ran.outcome.work_sub_ticks.min(share));
            budget.consume_cuts(ran.outcome.emitted_cuts, ran.outcome.emitted_nnz);
            out.record(slot, share, &ran);
            let is_full = |cycles: cycle::RoundCycles<'_>| {
                slot == cut::SeparatorSlot::Mir && cycles.fill_round(ran.outcome.emitted_cuts)
            };
            if leading.is_some_and(is_full) {
                return out;
            }
        }
        if self.input.scope.lineage.is_none() && sink.cuts().is_empty() {
            self.escalate_starved(budget, ledger_work, sink, clock, &mut out);
        }

        out
    }

    // A round without cuts ends the cut loop, so families that ran out of work before finishing
    // their scan are rerun in separation order with a larger share of the unspent ledger, until one
    // yields a cut that selection would accept. A family rerun without an accepted cut is not rerun
    // again until it yields; one skipped because an earlier family succeeded keeps its turn.
    // Tableau rows are excluded: that family already drew past its share instead of being cut short
    // by it.
    fn escalate_starved(
        &mut self,
        mut budget: separator::CutPassBudget,
        ledger_work: u64,
        sink: &mut separator::CandidateSink,
        clock: &mut clock::DetClock,
        out: &mut FamilyPassOutcome,
    ) {
        // A dense round that tails off has already ended the loop, so this only sees dense rounds
        // that still moved the bound (or had none to compare). Their long cuts make every re-solve
        // dearer, and ending the loop on the gain in hand beats buying more of them.
        if self.controller.last_round_dense() {
            return;
        }
        let starved = out.starved.without(cut::SeparatorSlot::Gomory);
        for slot in self.controller.separation_order() {
            if out.error.is_some() || self.stopped(out, clock) {
                break;
            }
            if !starved.contains(slot) || self.controller.escalated_dry(slot) {
                continue;
            }
            let ledger_left = self
                .controller
                .remaining_ledger_work()
                .saturating_sub(ledger_work.saturating_add(out.work_spent));
            let prior = out.shares.get(slot.bit() as usize).copied().unwrap_or(0);
            let share = prior
                .saturating_mul(STARVED_GROWTH)
                .min(ledger_left / STARVED_LEDGER_DIVISOR);
            if share <= prior || budget.remaining_cuts() == 0 || budget.remaining_nnz() == 0 {
                continue;
            }
            let Some(ran) = self.separate(slot, share, &budget, sink, clock, out) else {
                // A failed run may leave candidates behind that the last selection never saw.
                out.selected = None;
                continue;
            };
            out.escalated = out.escalated.with(slot);
            out.record(slot, share, &ran);
            if ran.outcome.emitted_cuts == 0 {
                continue;
            }
            // Rejected candidates stay in the sink and keep counting against its limits.
            budget.consume_cuts(ran.outcome.emitted_cuts, ran.outcome.emitted_nnz);
            let selected = self.selection.select(
                sink.cuts().to_vec(),
                self.cut_pool,
                clock,
                &mut out.work_spent,
            );
            let accepted = !selected.accepted.is_empty() || !selected.reactivated.is_empty();
            out.selected = Some(selected);
            if accepted {
                break;
            }
        }
    }

    fn stopped(&self, out: &mut FamilyPassOutcome, clock: &clock::DetClock) -> bool {
        if clock::CancelToken::any_cancelled(self.input.cancel) {
            out.status = separate::SeparationStatus::Cancelled;
        }
        out.status == separate::SeparationStatus::Cancelled || clock.is_frame_expired()
    }

    fn family_share(
        &self,
        slot: cut::SeparatorSlot,
        initial_shares: &[Option<u64>; FAMILY_COUNT],
        shares: &[Option<u64>; FAMILY_COUNT],
        work_cap: u64,
    ) -> u64 {
        let idx = slot.bit() as usize;
        let initial = initial_shares.get(idx).copied().flatten().unwrap_or(0);
        let redist_cap = match slot {
            cut::SeparatorSlot::Cglp | cut::SeparatorSlot::Implied => initial,
            _ => initial.saturating_add(initial / 4),
        }
        .max(self.controller.funding_floor(slot));
        let share = shares
            .get(idx)
            .copied()
            .flatten()
            .unwrap_or(0)
            .min(redist_cap)
            .min(work_cap);
        let scaled = self.input.ablation.map_or(share, |overrides| {
            overrides.apply_to_budget(
                ablation::ComponentId::Cut(separator::slot_to_family(slot)),
                share,
            )
        });

        if scaled == 0 {
            0
        } else if work_cap >= self.cut_rate {
            // One raw cut operation is the smallest grant a separator can act on.
            scaled.min(work_cap).max(self.cut_rate)
        } else {
            0
        }
    }

    // Runs one family with `share` sub-ticks. Returns `None` when the share is empty or on a hard
    // error, which is recorded in `out`.
    fn separate(
        &mut self,
        slot: cut::SeparatorSlot,
        share: u64,
        budget: &separator::CutPassBudget,
        sink: &mut dyn separator::CutSink,
        clock: &mut clock::DetClock,
        out: &mut FamilyPassOutcome,
    ) -> Option<FamilyRun> {
        let raw_budget = share / self.cut_rate;
        if raw_budget == 0 {
            return None;
        }
        let input = self.input;
        let mut env = separate::SeparationEnv::new(input.model, input.relaxation, input.scope)
            .with_control(separate::PassControl::new(
                input.settings,
                raw_budget,
                input.cancel,
            ))
            .with_certified(input.certified)
            .with_twins(self.bases.twins)
            .with_cycles(self.bases.cycles);
        if let Some(derived) = self.bases.derived_vubs {
            env = env.with_derived_vubs(derived);
        }
        let family = separator::slot_to_family(slot);
        let table = separator::builtin_separators();
        let Ok(sep) = table.get(family) else {
            out.error = Some(separator::CutError::UnknownFamily {
                index: family.index(),
            });
            return None;
        };
        let mut pass_budget =
            separator::CutPassBudget::new(budget.remaining_cuts(), budget.remaining_nnz(), share);
        let mut view = separator::SeparatorView::new(&env, self.bases.for_slot(slot))
            .with_tableau(self.tableau.as_mut());
        match sep.separate(&mut view, &mut pass_budget, sink, clock) {
            Ok(mut outcome) => {
                outcome.status = outcome.status.within_budget(outcome.raw_work, raw_budget);
                Some(FamilyRun {
                    starved: outcome.emitted_cuts == 0
                        && outcome.status == separate::SeparationStatus::BudgetExhausted,
                    outcome,
                })
            }
            Err(err) => {
                out.error = Some(err);
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, column, constraint, objective, value};
    use milp_core::space::{node, validity};
    use milp_core::{clock, domain};
    use milp_exact::number;
    use milp_model::kernel::{cut, cut_proof, model, structure};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::families::mir::aggr::chain;
    use crate::{exact, pool, settings};

    const ROWS: usize = 24;
    const WIDTH: usize = 12;

    // Controller for the cover model of `run_cover_round_with_ctrl`, whose loop ledger is sized by
    // `ledger_lp_work`.
    fn cover_controller(
        ledger_lp_work: u64,
        families: &[cut::SeparatorSlot],
    ) -> scheduler::CutLoopController {
        scheduler::CutLoopController::new(
            cover_policy(families),
            scheduler::ContextMode::Root,
            ROWS,
            ROWS + WIDTH,
            ledger_lp_work,
            Some(number::Rational::zero()),
        )
    }

    fn cover_settings(families: &[cut::SeparatorSlot]) -> settings::CutSettings {
        settings::CutSettings::from_policy(cover_policy(families))
    }

    fn cover_policy(families: &[cut::SeparatorSlot]) -> policy::CutsPolicy {
        let mut pol = policy::CutsPolicy::default();
        pol.family_bits = families
            .iter()
            .fold(settings::FamilyMask::new(0), |mask, &slot| mask.with(slot))
            .bits();
        pol
    }

    // Runs one opening root round over the cover model with a fresh controller.
    fn run_cover_round(
        round_work: u64,
        ledger_lp_work: u64,
        families: &[cut::SeparatorSlot],
    ) -> round::CutRoundOutcome {
        run_cover_round_with_ctrl(
            round_work,
            cover_settings(families),
            &mut cover_controller(ledger_lp_work, families),
        )
    }

    // Runs one root round over `ROWS` overlapping covers `sum 3x >= 7` on `WIDTH` binaries each,
    // with `round_work` for the round.
    fn run_cover_round_with_ctrl(
        round_work: u64,
        cfg: settings::CutSettings,
        controller: &mut scheduler::CutLoopController,
    ) -> round::CutRoundOutcome {
        let mut b = builder::Builder::new();
        let xs: Vec<_> = (0..ROWS + WIDTH)
            .map(|_| b.add_binary().expect("bin"))
            .collect();
        for (idx, window) in xs.windows(WIDTH).take(ROWS).enumerate() {
            b.add_linear_domain(
                window.iter().map(|&c| (c, 3)).collect(),
                domain::Range::AtLeast(7),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(idx).expect("tag"))),
            )
            .expect("row");
        }
        b.add_level(
            objective::Sense::Minimize,
            xs.iter().map(|&c| (c, 2)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let km = model::Model::from_problem(&prob).expect("km");
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = vec![7.0 / (3.0 * (WIDTH as f64)); xs.len()];
        round::CutRound::new(cfg.policy).run_with_controller(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(16, 4_096, round_work),
                cfg,
            ),
            &[],
            None,
            &mut pool::CutPool::with_capacity(64),
            controller,
            &mut det,
        )
    }

    const FAMILIES: [cut::SeparatorSlot; 4] = [
        cut::SeparatorSlot::Knapsack,
        cut::SeparatorSlot::Mir,
        cut::SeparatorSlot::ZeroHalf,
        cut::SeparatorSlot::StrongCg,
    ];
    const RICH_LEDGER: u64 = 1 << 30;

    #[test]
    fn row_families_read_node_sets_after_the_original_rows() {
        let row = |upper: i128| {
            let terms = vec![(column::Id::new(0), 1)];
            separate::BaseInequality::new(
                exact::Derivation::raw_exact(terms, upper).expect("derivation"),
                Vec::new(),
                validity::Validity::below(node::NodeId::new(0, 0)),
            )
        };
        let shared = [row(1)];
        for (placement, order) in [
            (chain::Placement::Ahead, [2, 1]),
            (chain::Placement::Behind, [1, 2]),
        ] {
            let conservation = super::ConservationBases {
                rows: vec![row(2)],
                placement,
            };
            let bases = super::FamilyBases {
                shared: &shared,
                cuts: &[],
                conservation: &conservation,
                derived_vubs: None,
                twins: None,
                cycles: None,
            };
            let read = bases.for_slot(cut::SeparatorSlot::Mir);
            assert!(read.iter().map(|base| base.derivation.upper()).eq(order));
        }
    }

    #[test]
    fn family_overrun_never_starves_its_siblings_across_round_budgets() {
        for wu in [8_u64, 32, 128, 512, 2_048] {
            let cap = clock::DetClock::work_units_to_sub_ticks(wu);
            let out = run_cover_round(cap, 1, &FAMILIES);
            for slot in FAMILIES {
                let ran = out.work_by_family.get(slot.bit() as usize).copied();
                assert!(ran.flatten().is_some(), "{wu}: {slot:?} never ran");
            }
            // Overruns stay visible to the loop ledger.
            let family_work: u64 = out.work_by_family.iter().copied().flatten().sum();
            assert!(out.work_spent > family_work);
        }
    }

    #[test]
    fn empty_root_round_escalates_starved_families_from_the_unspent_ledger() {
        for wu in [16_u64, 32] {
            let cap = clock::DetClock::work_units_to_sub_ticks(wu);
            let spent_out = run_cover_round(cap, 1, &FAMILIES);
            assert!(spent_out.accepted.is_empty(), "{wu}");
            let funded = run_cover_round(cap, RICH_LEDGER, &FAMILIES);
            assert!(!funded.accepted.is_empty(), "{wu}");
        }
        // A round that already yields is never escalated.
        for wu in [64_u64, 256, 1_024] {
            let cap = clock::DetClock::work_units_to_sub_ticks(wu);
            let lean = run_cover_round(cap, 1, &FAMILIES);
            let rich = run_cover_round(cap, RICH_LEDGER, &FAMILIES);
            assert!(!lean.accepted.is_empty(), "{wu}");
            assert_eq!(lean.work_spent, rich.work_spent, "{wu}");
        }
    }

    // Counts a productive round ending at dual bound `bound`; the loop opens at zero, and a round
    // that leaves the bound in place funds no family past its regular share in the next one.
    fn complete_round(controller: &mut scheduler::CutLoopController, bound: i64) {
        let decision =
            controller.record_round(1, 1, 1, Some(&number::Rational::from(bound)), None, false);
        assert!(matches!(
            decision,
            scheduler::CutLoopDecision::Continue { .. }
        ));
    }

    // Records which `families` ran dry in a round accepting `accepted`.
    fn observe(
        controller: &mut scheduler::CutLoopController,
        families: &[cut::SeparatorSlot],
        accepted: &[cut::Cut],
    ) {
        let mut generated = [None; super::FAMILY_COUNT];
        for slot in families {
            if let Some(cell) = generated.get_mut(slot.bit() as usize) {
                *cell = Some(0);
            }
        }
        controller.observe_round_families(&generated, accepted, &[None; super::FAMILY_COUNT]);
    }

    fn family_work(out: &round::CutRoundOutcome, slot: cut::SeparatorSlot) -> Option<u64> {
        out.work_by_family
            .get(slot.bit() as usize)
            .copied()
            .flatten()
    }

    fn knapsack_cut(len: u32) -> cut::Cut {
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
        let terms = (0..len).map(|c| (column::Id::new(c), 1_i64)).collect();
        cut::Cut::new(cut::SeparatorSlot::Knapsack, terms, 0, proof).expect("cut")
    }

    #[test]
    fn escalation_stops_at_the_first_family_with_an_accepted_cut() {
        let cap = clock::DetClock::work_units_to_sub_ticks(16);
        let lean = run_cover_round(cap, 1, &FAMILIES);
        let rich = run_cover_round(cap, RICH_LEDGER, &FAMILIES);
        assert!(!rich.accepted.is_empty());
        let slot = cut::SeparatorSlot::Knapsack;
        assert!(family_work(&rich, slot) > family_work(&lean, slot));
        for slot in FAMILIES.into_iter().skip(1) {
            assert_eq!(
                family_work(&rich, slot),
                family_work(&lean, slot),
                "{slot:?}"
            );
        }
    }

    #[test]
    fn candidates_that_selection_rejects_do_not_end_escalation() {
        let cap = clock::DetClock::work_units_to_sub_ticks(16);
        let lean = run_cover_round(cap, 1, &FAMILIES);
        // Separators still emit their covers, but none clears the selection efficacy floor.
        let mut cfg = cover_settings(&FAMILIES);
        cfg.structural.min_efficacy = value::Value::from(1_000);
        let mut ctrl = cover_controller(RICH_LEDGER, &FAMILIES);
        let out = run_cover_round_with_ctrl(cap, cfg, &mut ctrl);
        assert!(out.accepted.is_empty());
        let emitted = out
            .generated_by_family
            .get(cut::SeparatorSlot::Knapsack.bit() as usize)
            .copied()
            .flatten();
        assert!(emitted.is_some_and(|n| n > 0));
        assert!(
            family_work(&out, cut::SeparatorSlot::Mir)
                > family_work(&lean, cut::SeparatorSlot::Mir)
        );
    }

    #[test]
    fn later_rounds_escalate_after_sparse_rounds_but_not_after_dense_ones() {
        let cap = clock::DetClock::work_units_to_sub_ticks(16);
        for (len, escalates) in [(2_u32, true), (100, false)] {
            let mut ctrl = cover_controller(RICH_LEDGER, &FAMILIES);
            observe(&mut ctrl, &[], &[knapsack_cut(len)]);
            // A dense round only leaves the loop running when it moved the bound.
            complete_round(&mut ctrl, 1);
            let track = ctrl.state().family_track(cut::SeparatorSlot::Knapsack);
            assert_eq!(track.zero_streak, 0);
            let out = run_cover_round_with_ctrl(cap, cover_settings(&FAMILIES), &mut ctrl);
            assert_eq!(!out.accepted.is_empty(), escalates, "{len}");
        }
    }

    #[test]
    fn family_skipped_by_an_earlier_success_keeps_its_escalation() {
        let (first, second) = (cut::SeparatorSlot::Knapsack, cut::SeparatorSlot::Mir);
        let cap = clock::DetClock::work_units_to_sub_ticks(16);
        let pair = [first, second];
        let lean = run_cover_round(cap, 1, &pair);
        assert!(lean.accepted.is_empty());

        // Both starve in the opening round; the first is accepted and the second is skipped.
        let mut ctrl = cover_controller(RICH_LEDGER, &pair);
        let opening = run_cover_round_with_ctrl(cap, cover_settings(&pair), &mut ctrl);
        assert!(!opening.accepted.is_empty());
        assert!(opening.accepted.iter().all(|c| c.slot() == first));
        assert_eq!(family_work(&opening, second), family_work(&lean, second));
        assert!(ctrl.state().family_track(second).zero_streak > 0);
        complete_round(&mut ctrl, 0);

        // With the first out of escalations, both starve again and the second gets its turn.
        ctrl.note_escalated_families(settings::FamilyMask::new(0).with(first));
        let later = run_cover_round_with_ctrl(cap, cover_settings(&pair), &mut ctrl);
        assert_eq!(family_work(&later, first), family_work(&lean, first));
        assert!(family_work(&later, second) > family_work(&lean, second));
        assert!(later.accepted.iter().any(|c| c.slot() == second));
    }

    #[test]
    fn family_escalated_without_an_accepted_cut_waits_for_its_next_yield() {
        let slot = cut::SeparatorSlot::Knapsack;
        let cap = clock::DetClock::work_units_to_sub_ticks(8);
        let mut ctrl = cover_controller(RICH_LEDGER, &[slot]);
        ctrl.note_escalated_families(settings::FamilyMask::new(0).with(slot));
        observe(&mut ctrl, &[slot], &[]);
        complete_round(&mut ctrl, 0);
        let dry = run_cover_round_with_ctrl(cap, cover_settings(&[slot]), &mut ctrl);
        assert!(dry.accepted.is_empty());

        observe(&mut ctrl, &[], &[knapsack_cut(2)]);
        complete_round(&mut ctrl, 0);
        let woken = run_cover_round_with_ctrl(cap, cover_settings(&[slot]), &mut ctrl);
        assert!(!woken.accepted.is_empty());
    }
}

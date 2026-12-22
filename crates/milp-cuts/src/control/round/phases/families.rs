//! Isolated per-family separation passes and starved-family escalation for
//! [`super::super::CutRound`].

use milp_core::clock;
use milp_model::ablation;
use milp_model::kernel::cut;

use crate::control as scheduler;
use crate::env as separate;
use crate::separator;
use crate::settings;

const FAMILY_COUNT: usize = cut::SeparatorSlot::ALL.len();
/// Budget growth granted to a family that exhausted its share without emitting a cut.
const STARVED_GROWTH: u64 = 4;
/// Largest fraction (`1 / STARVED_LEDGER_DIVISOR`) of the unspent loop ledger one escalated
/// family may draw.
const STARVED_LEDGER_DIVISOR: u64 = 4;

/// Base inequalities routed to the separator families of one round.
pub(in crate::control::round) struct FamilyBases<'a> {
    pub(in crate::control::round) shared: &'a [separate::BaseInequality],
    pub(in crate::control::round) with_cuts: Option<&'a [separate::BaseInequality]>,
    pub(in crate::control::round) with_conservation: Option<&'a [separate::BaseInequality]>,
    pub(in crate::control::round) derived_vubs: Option<&'a crate::vub::DerivedVubIndex>,
}

impl<'a> FamilyBases<'a> {
    fn for_slot(&self, slot: cut::SeparatorSlot) -> &'a [separate::BaseInequality] {
        match slot {
            cut::SeparatorSlot::ZeroHalf => self.with_cuts,
            cut::SeparatorSlot::Knapsack
            | cut::SeparatorSlot::Mir
            | cut::SeparatorSlot::StrongCg => self.with_conservation,
            _ => None,
        }
        .unwrap_or(self.shared)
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
    pub(in crate::control::round) status: separate::SeparationStatus,
    pub(in crate::control::round) error: Option<separator::CutError>,
    shares: [u64; FAMILY_COUNT],
}

impl FamilyPassOutcome {
    const fn new() -> Self {
        Self {
            generated: [None; FAMILY_COUNT],
            work: [None; FAMILY_COUNT],
            work_spent: 0,
            starved: settings::FamilyMask::new(0),
            status: separate::SeparationStatus::Completed,
            error: None,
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
}

impl FamilyPass<'_, '_, '_> {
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
        sink: &mut dyn separator::CutSink,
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
        for slot in self.controller.separation_order() {
            if self.stopped(&mut out, clock) {
                break;
            }
            if !schedule.families.contains(slot) {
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
        }
        if self.input.scope.lineage.is_none() && sink.accepted_count() == 0 {
            self.escalate_starved(budget, ledger_work, sink, clock, &mut out);
        }

        out
    }

    // An empty round ends the cut loop, so families that ran out of work before finishing their
    // scan are rerun with a larger share of the unspent ledger first. Tableau rows are excluded:
    // that family already drew past its share instead of being cut short by it.
    fn escalate_starved(
        &mut self,
        budget: separator::CutPassBudget,
        ledger_work: u64,
        sink: &mut dyn separator::CutSink,
        clock: &mut clock::DetClock,
        out: &mut FamilyPassOutcome,
    ) {
        let starved = out.starved.without(cut::SeparatorSlot::Gomory);
        let mut budget = budget;
        for slot in self.controller.separation_order() {
            if out.error.is_some() || self.stopped(out, clock) {
                break;
            }
            if !starved.contains(slot) {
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
                continue;
            };
            budget.consume_cuts(ran.outcome.emitted_cuts, ran.outcome.emitted_nnz);
            out.record(slot, share, &ran);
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
            .with_certified(input.certified);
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
            Ok(outcome) => Some(FamilyRun {
                starved: outcome.emitted_cuts == 0 && outcome.raw_work >= raw_budget,
                outcome,
            }),
            Err(err) => {
                out.error = Some(err);
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{cut, model, structure};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::{exact, pool, settings};

    // Runs one root round over `rows` overlapping covers `sum 3x >= 7` on `width` binaries each,
    // with `round_work` for the round and `ledger_lp_work` sizing the loop ledger.
    fn run_cover_round(
        rows: usize,
        width: usize,
        round_work: u64,
        ledger_lp_work: u64,
        families: &[cut::SeparatorSlot],
    ) -> round::CutRoundOutcome {
        let mut b = builder::Builder::new();
        let xs: Vec<_> = (0..rows.saturating_add(width))
            .map(|_| b.add_binary().expect("bin"))
            .collect();
        for (idx, window) in xs.windows(width).take(rows).enumerate() {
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
        let point = vec![7.0 / (3.0 * (width as f64)); xs.len()];
        let mut pol = policy::CutsPolicy::default();
        pol.family_bits = families
            .iter()
            .fold(settings::FamilyMask::new(0), |mask, &slot| mask.with(slot))
            .bits();
        let mut controller = scheduler::CutLoopController::new(
            pol,
            scheduler::ContextMode::Root,
            rows,
            xs.len(),
            ledger_lp_work,
            None,
        );
        round::CutRound::new(pol).run_with_controller(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(16, 4_096, round_work),
                settings::CutSettings::from_policy(pol),
            ),
            &[],
            None,
            &mut pool::CutPool::with_capacity(64),
            &mut controller,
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
    fn family_overrun_never_starves_its_siblings_across_round_budgets() {
        for wu in [8_u64, 32, 128, 512, 2_048] {
            let cap = clock::DetClock::work_units_to_sub_ticks(wu);
            let out = run_cover_round(24, 12, cap, 1, &FAMILIES);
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
            let spent_out = run_cover_round(24, 12, cap, 1, &FAMILIES);
            assert!(spent_out.accepted.is_empty(), "{wu}");
            let funded = run_cover_round(24, 12, cap, RICH_LEDGER, &FAMILIES);
            assert!(!funded.accepted.is_empty(), "{wu}");
        }
        // A round that already yields is never escalated.
        for wu in [64_u64, 256, 1_024] {
            let cap = clock::DetClock::work_units_to_sub_ticks(wu);
            let lean = run_cover_round(24, 12, cap, 1, &FAMILIES);
            let rich = run_cover_round(24, 12, cap, RICH_LEDGER, &FAMILIES);
            assert!(!lean.accepted.is_empty(), "{wu}");
            assert_eq!(lean.work_spent, rich.work_spent, "{wu}");
        }
    }
}

//! Built-in canonical cutting-plane separator structs and dispatch helpers.

use milp_core::clock;
use milp_model::ablation;
use milp_model::kernel::enum_table;

use crate::env as separate;
use crate::families::{cglp, clique, flow, gomory, implied, knapsack, mir, strong_cg, zerohalf};

fn dispatch_separator(
    budget: &mut super::CutPassBudget,
    sink: &mut dyn super::CutSink,
    clock: &mut clock::DetClock,
    run_fn: impl FnOnce() -> separate::SeparationResult,
) -> Result<super::SeparatorOutcome, super::CutError> {
    if budget.exhausted() {
        return Ok(super::SeparatorOutcome {
            emitted_cuts: 0,
            emitted_nnz: 0,
            raw_work: 0,
            work_sub_ticks: 0,
            status: separate::SeparationStatus::Completed,
        });
    }
    let frame_cap = budget.work_cap();
    let mut fam_frame = clock.push_frame_sub_ticks(frame_cap);
    let res = run_fn();
    let f_clk = fam_frame.clock_mut();
    let raw_work = res.work;
    f_clk.record(clock::CounterFamily::Cut, raw_work);
    let work_sub_ticks = f_clk
        .weights()
        .charge_for(clock::CounterFamily::Cut, raw_work);
    let _ = fam_frame.finish();
    budget.consume_work(work_sub_ticks);

    let mut emitted_cuts = 0_usize;
    let mut emitted_nnz = 0_usize;
    for candidate in res.cuts {
        let nnz = candidate.support();
        if nnz == 0 {
            return Err(super::CutError::InvalidCut("separator emitted empty cut"));
        }
        if !budget.can_accept_cut(nnz) {
            continue;
        }
        if sink.push_cut(candidate)? {
            budget.consume_cut(nnz);
            emitted_cuts = emitted_cuts.saturating_add(1);
            emitted_nnz = emitted_nnz.saturating_add(nnz);
        }
    }

    Ok(super::SeparatorOutcome {
        emitted_cuts,
        emitted_nnz,
        raw_work,
        work_sub_ticks,
        status: res.status,
    })
}

macro_rules! define_base_separator {
    ($name:ident, $doc:literal, $family:expr, $phase:expr, $func:path) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;

        impl super::CutSeparator for $name {
            fn family(&self) -> ablation::CutFamily {
                $family
            }

            fn phase(&self) -> super::CutPhase {
                $phase
            }

            fn separate(
                &self,
                view: &mut super::SeparatorView<'_, '_, '_, '_>,
                budget: &mut super::CutPassBudget,
                sink: &mut dyn super::CutSink,
                clock: &mut clock::DetClock,
            ) -> Result<super::SeparatorOutcome, super::CutError> {
                let env = view.env;
                let bases = view.bases;
                dispatch_separator(budget, sink, clock, || $func(env, bases))
            }
        }
    };
}

define_base_separator!(
    KnapsackSeparator,
    "Lifted 0-1 knapsack cover [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::Knapsack,
    super::CutPhase::Structural,
    knapsack::separate
);
define_base_separator!(
    MirSeparator,
    "Complemented mixed-integer rounding [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::Mir,
    super::CutPhase::Aggregation,
    mir::separate
);
define_base_separator!(
    CliqueSeparator,
    "Violated binary clique [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::Clique,
    super::CutPhase::Structural,
    clique::separate
);
define_base_separator!(
    ZeroHalfSeparator,
    "Mod-2 `{0, 1/2}` Chvatal-Gomory [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::ZeroHalf,
    super::CutPhase::Aggregation,
    zerohalf::separate
);
define_base_separator!(
    FlowSeparator,
    "Lifted generalized flow cover [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::Flow,
    super::CutPhase::Structural,
    flow::separate
);
define_base_separator!(
    StrongCgSeparator,
    "Strong Chvatal-Gomory rank-1 [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::StrongCg,
    super::CutPhase::Aggregation,
    strong_cg::separate
);
define_base_separator!(
    ImpliedSeparator,
    "Implication and GUB-implied variable-bound [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::Implied,
    super::CutPhase::Structural,
    implied::separate
);
define_base_separator!(
    CglpSeparator,
    "Localized lift-and-project disjunctive CGLP [`CutSeparator`](super::CutSeparator).",
    ablation::CutFamily::Cglp,
    super::CutPhase::Disjunctive,
    cglp::separate
);

/// Gomory mixed-integer tableau [`CutSeparator`](super::CutSeparator).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GomorySeparator;

impl super::CutSeparator for GomorySeparator {
    fn family(&self) -> ablation::CutFamily {
        ablation::CutFamily::Gomory
    }

    fn phase(&self) -> super::CutPhase {
        super::CutPhase::Tableau
    }

    fn separate(
        &self,
        view: &mut super::SeparatorView<'_, '_, '_, '_>,
        budget: &mut super::CutPassBudget,
        sink: &mut dyn super::CutSink,
        clock: &mut clock::DetClock,
    ) -> Result<super::SeparatorOutcome, super::CutError> {
        if budget.exhausted() {
            return Ok(super::SeparatorOutcome {
                emitted_cuts: 0,
                emitted_nnz: 0,
                raw_work: 0,
                work_sub_ticks: 0,
                status: separate::SeparationStatus::Completed,
            });
        }
        let env = view.env;
        let before_cut_ops = clock.family_count(clock::CounterFamily::Cut);
        let res = if let Some(tab) = view.tableau.as_mut() {
            gomory::separate_session_clocked(tab.session, tab.mapping, env, Some(clock))
        } else {
            separate::SeparationResult::completed(Vec::new(), 0)
        };
        let recorded = clock
            .family_count(clock::CounterFamily::Cut)
            .saturating_sub(before_cut_ops);
        let unrecorded = res.work.saturating_sub(recorded);
        if unrecorded > 0 {
            clock.record(clock::CounterFamily::Cut, unrecorded);
        }
        let raw_work = recorded.max(res.work);
        let work_sub_ticks = clock
            .weights()
            .charge_for(clock::CounterFamily::Cut, raw_work);
        budget.consume_work(work_sub_ticks);

        let mut emitted_cuts = 0_usize;
        let mut emitted_nnz = 0_usize;
        for candidate in res.cuts {
            let nnz = candidate.support();
            if nnz == 0 {
                return Err(super::CutError::InvalidCut("separator emitted empty cut"));
            }
            if !budget.can_accept_cut(nnz) {
                continue;
            }
            if sink.push_cut(candidate)? {
                budget.consume_cut(nnz);
                emitted_cuts = emitted_cuts.saturating_add(1);
                emitted_nnz = emitted_nnz.saturating_add(nnz);
            }
        }

        Ok(super::SeparatorOutcome {
            emitted_cuts,
            emitted_nnz,
            raw_work,
            work_sub_ticks,
            status: res.status,
        })
    }
}

static KNAPSACK_SEP: KnapsackSeparator = KnapsackSeparator;
static MIR_SEP: MirSeparator = MirSeparator;
static CLIQUE_SEP: CliqueSeparator = CliqueSeparator;
static ZEROHALF_SEP: ZeroHalfSeparator = ZeroHalfSeparator;
static FLOW_SEP: FlowSeparator = FlowSeparator;
static STRONG_CG_SEP: StrongCgSeparator = StrongCgSeparator;
static GOMORY_SEP: GomorySeparator = GomorySeparator;
static IMPLIED_SEP: ImpliedSeparator = ImpliedSeparator;
static CGLP_SEP: CglpSeparator = CglpSeparator;

/// Returns the dense [`enum_table::EnumTable`] mapping every [`ablation::CutFamily`] to its
/// canonical [`CutSeparator`](super::CutSeparator) implementation in index order.
#[must_use]
pub const fn builtin_separators() -> enum_table::EnumTable<
    ablation::CutFamily,
    &'static dyn super::CutSeparator,
    { ablation::CutFamily::COUNT },
> {
    enum_table::EnumTable::new([
        &KNAPSACK_SEP,
        &MIR_SEP,
        &CLIQUE_SEP,
        &ZEROHALF_SEP,
        &FLOW_SEP,
        &STRONG_CG_SEP,
        &GOMORY_SEP,
        &IMPLIED_SEP,
        &CGLP_SEP,
    ])
}

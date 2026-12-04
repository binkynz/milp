//! Indicator-level repair guides, standings, and openness indicators.
//!
//! # References
//!
//! - A. Caprara, M. Fischetti, P. Toth (1999). A heuristic method for the set covering problem. Operations Research 47(5):730-743.
//! - P. Morris (1993). The breakout method for escaping from local minima. In Proc. AAAI-93, AAAI Press, pp. 40-45.

pub(crate) mod cover {
    //! Greedy weighted set cover for weighted-violation repair.
    //!
    //! # References
    //!
    //! - V. Chvátal (1979). A greedy heuristic for the set-covering problem. Mathematics of Operations Research 4(3):233-235.
    //! - A. Caprara, M. Fischetti, P. Toth (1999). A heuristic method for the set covering problem. Operations Research 47(5):730-743.
    //! - P. Morris (1993). The breakout method for escaping from local minima. In Proc. AAAI-93, AAAI Press, pp. 40-45.

    use std::collections::{BTreeMap, BinaryHeap};

    use milp_core::lp::structure::opening;
    use milp_core::model::{column, level, problem, row};
    use milp_core::space::{change, point};

    use crate::heur::guide::{self, build, plan, score};

    // Deterministic greedy work-cap multiplier and additive floor (entries touched, never wall clock).
    const WORK_CAP_FACTOR: u64 = 8;
    const WORK_CAP_FLOOR: u64 = 64_000;

    pub(crate) fn from_cover(
        problem: &problem::MipProblem,
        level: level::Id,
        limits: (&[(row::Id, i128)], &[(column::Id, i128)]),
        openers: &opening::Openers,
        forced: Vec<change::Change>,
    ) -> (guide::Guide, u64) {
        let (row_limits, col_limits) = limits;
        let width = problem.columns().len();
        let mut touched = u64::try_from(width)
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(row_limits.len()).unwrap_or(u64::MAX))
            .saturating_add(u64::try_from(col_limits.len()).unwrap_or(u64::MAX))
            .saturating_add(u64::try_from(forced.len()).unwrap_or(u64::MAX));

        let (costs, cost_terms) = build::level_costs(problem, level);
        touched = touched.saturating_add(cost_terms);

        let mut boxes = build::EffectiveBoxes::from_problem(problem, col_limits, &forced);
        if openers.openers().is_empty() {
            return (
                guide::Guide::new(
                    point::Relaxed::new(vec![0.0; width]),
                    forced,
                    BTreeMap::new(),
                ),
                touched,
            );
        }

        let mut setup = plan::CoverSetup::build(problem, row_limits, openers, &costs, &mut boxes);
        touched = touched.saturating_add(setup.touched);

        let mut forbidden = vec![false; width];
        for slot in 0..width {
            if boxes.is_forced_open(slot) {
                touched = touched.saturating_add(apply_indicator_exclusions(
                    slot,
                    &setup,
                    &mut forbidden,
                    None,
                ));
            }
        }

        let plan_count = setup.plans.len();
        let mut selected = vec![false; plan_count];
        let mut selected_covered = vec![0_i128; plan_count];
        let mut selected_gated_cost = vec![0_i128; plan_count];
        let mut initial_eval: Vec<(i128, i128, i128)> = vec![(0, 0, 0); plan_count];
        let mut version = vec![0_u64; plan_count];
        let mut state = GreedyState::new(plan_count);
        let mut heap: BinaryHeap<score::CoverCandidate> = BinaryHeap::with_capacity(plan_count);

        let mut scratch_taken = vec![0_i128; setup.deficits.len()];
        let mut scratch_touched: Vec<usize> = Vec::new();
        let mut scratch_gate_room: Vec<i128> = Vec::new();
        let mut changed_rows: Vec<usize> = Vec::new();
        let mut changed_mark = vec![false; setup.deficits.len()];

        for (idx, opener_plan) in setup.plans.iter().enumerate() {
            touched = touched.saturating_add(1);
            let eval = score::step_opener(
                opener_plan,
                &setup.col_deficits,
                &forbidden,
                &mut scratch_gate_room,
                score::StepMode::Score {
                    deficits: &setup.deficits,
                    taken: &mut scratch_taken,
                    touched_rows: &mut scratch_touched,
                },
            );
            touched = touched.saturating_add(eval.touched);
            if let Some(slot) = initial_eval.get_mut(idx) {
                *slot = (eval.covered, eval.eff_cost, eval.gated_cost);
            }
            let is_available = opener_plan.state == plan::OpenerState::Available
                && !forbidden
                    .get(opener_plan.column.slot())
                    .copied()
                    .unwrap_or(false);
            if is_available && eval.covered > 0 {
                state.activate(idx);
                if let Some(ver) = version.get_mut(idx) {
                    *ver = 1;
                }
                heap.push(score::CoverCandidate {
                    idx,
                    version: 1,
                    eff_cost: eval.eff_cost,
                    covered: eval.covered,
                    column: opener_plan.column,
                });
                touched = touched.saturating_add(1);
            }
        }

        let mut remaining_deficit: i128 = setup
            .deficits
            .iter()
            .copied()
            .fold(0_i128, i128::saturating_add);
        for (idx, opener_plan) in setup.plans.iter().enumerate() {
            if opener_plan.state != plan::OpenerState::PreOpened {
                continue;
            }
            if let Some(flag) = selected.get_mut(idx) {
                *flag = true;
            }
            touched = touched.saturating_add(apply_indicator_exclusions(
                opener_plan.column.slot(),
                &setup,
                &mut forbidden,
                Some(&mut state),
            ));
            let eval = score::step_opener(
                opener_plan,
                &setup.col_deficits,
                &forbidden,
                &mut scratch_gate_room,
                score::StepMode::Apply {
                    deficits: &mut setup.deficits,
                    changed: &mut changed_rows,
                    changed_mark: &mut changed_mark,
                },
            );
            touched = touched.saturating_add(eval.touched);
            remaining_deficit = remaining_deficit.saturating_sub(eval.covered);
            if let Some(slot) = selected_covered.get_mut(idx) {
                *slot = eval.covered;
            }
            if let Some(slot) = selected_gated_cost.get_mut(idx) {
                *slot = eval.gated_cost;
            }
            touched = touched.saturating_add(mark_changed_rows_dirty(
                &mut changed_rows,
                &mut changed_mark,
                &setup.deficit_to_openers,
                &mut state,
            ));
        }

        // Greedy weighted set-cover loop backed by a versioned max-heap, dirty-opener re-evaluation,
        // and a deterministic entries-touched cap so dense models stay bounded.
        let greedy_start = touched;
        let work_cap = setup
            .touched
            .saturating_mul(WORK_CAP_FACTOR)
            .saturating_add(WORK_CAP_FLOOR);

        for _ in 0..plan_count {
            if remaining_deficit <= 0 || state.active_count == 0 {
                break;
            }
            if touched.saturating_sub(greedy_start) >= work_cap {
                break;
            }

            let mut cap_hit = false;
            let mut cursor = 0_usize;
            while let Some(&idx) = state.dirty_list.get(cursor) {
                cursor += 1;
                touched = touched.saturating_add(1);
                state.clear_dirty(idx);
                if !state.is_active(idx) {
                    continue;
                }
                if touched.saturating_sub(greedy_start) >= work_cap {
                    cap_hit = true;
                    break;
                }
                let Some(opener_plan) = setup.plans.get(idx) else {
                    continue;
                };
                let eval = score::step_opener(
                    opener_plan,
                    &setup.col_deficits,
                    &forbidden,
                    &mut scratch_gate_room,
                    score::StepMode::Score {
                        deficits: &setup.deficits,
                        taken: &mut scratch_taken,
                        touched_rows: &mut scratch_touched,
                    },
                );
                touched = touched.saturating_add(eval.touched);
                if eval.covered <= 0 {
                    state.deactivate(idx);
                } else if let Some(ver) = version.get_mut(idx) {
                    *ver = ver.saturating_add(1);
                    heap.push(score::CoverCandidate {
                        idx,
                        version: *ver,
                        eff_cost: eval.eff_cost,
                        covered: eval.covered,
                        column: opener_plan.column,
                    });
                    touched = touched.saturating_add(1);
                }
            }
            state.dirty_list.clear();
            if cap_hit || state.active_count == 0 {
                break;
            }

            let mut picked: Option<usize> = None;
            while let Some(cand) = heap.pop() {
                touched = touched.saturating_add(1);
                if !state.is_active(cand.idx) {
                    continue;
                }
                if version.get(cand.idx).copied().unwrap_or(0) != cand.version {
                    continue;
                }
                picked = Some(cand.idx);
                break;
            }

            let Some(best_idx) = picked else {
                break;
            };
            let Some(opener_plan) = setup.plans.get(best_idx) else {
                break;
            };
            if let Some(flag) = selected.get_mut(best_idx) {
                *flag = true;
            }
            state.deactivate(best_idx);

            touched = touched.saturating_add(apply_indicator_exclusions(
                opener_plan.column.slot(),
                &setup,
                &mut forbidden,
                Some(&mut state),
            ));
            let eval = score::step_opener(
                opener_plan,
                &setup.col_deficits,
                &forbidden,
                &mut scratch_gate_room,
                score::StepMode::Apply {
                    deficits: &mut setup.deficits,
                    changed: &mut changed_rows,
                    changed_mark: &mut changed_mark,
                },
            );
            touched = touched.saturating_add(eval.touched);
            remaining_deficit = remaining_deficit.saturating_sub(eval.covered);
            if let Some(slot) = selected_covered.get_mut(best_idx) {
                *slot = eval.covered;
            }
            if let Some(slot) = selected_gated_cost.get_mut(best_idx) {
                *slot = eval.gated_cost;
            }
            touched = touched.saturating_add(mark_changed_rows_dirty(
                &mut changed_rows,
                &mut changed_mark,
                &setup.deficit_to_openers,
                &mut state,
            ));
        }

        let (point_values, standings, final_touched) = score::finalize_cover_guide(
            width,
            &setup.plans,
            &forbidden,
            &selected,
            &selected_covered,
            &selected_gated_cost,
            &initial_eval,
        );
        touched = touched.saturating_add(final_touched);

        (
            guide::Guide::new(point::Relaxed::new(point_values), forced, standings),
            touched,
        )
    }

    struct GreedyState {
        active: Vec<bool>,
        active_count: usize,
        dirty: Vec<bool>,
        dirty_list: Vec<usize>,
        dirty_active_count: usize,
    }

    impl GreedyState {
        fn new(len: usize) -> GreedyState {
            GreedyState {
                active: vec![false; len],
                active_count: 0,
                dirty: vec![false; len],
                dirty_list: Vec::new(),
                dirty_active_count: 0,
            }
        }

        fn activate(&mut self, idx: usize) {
            if let Some(flag) = self.active.get_mut(idx)
                && !*flag
            {
                *flag = true;
                self.active_count = self.active_count.saturating_add(1);
            }
        }

        fn deactivate(&mut self, idx: usize) {
            if let Some(flag) = self.active.get_mut(idx)
                && *flag
            {
                *flag = false;
                self.active_count = self.active_count.saturating_sub(1);
                if self.dirty.get(idx).copied().unwrap_or(false) {
                    self.dirty_active_count = self.dirty_active_count.saturating_sub(1);
                }
            }
        }

        fn is_active(&self, idx: usize) -> bool {
            self.active.get(idx).copied().unwrap_or(false)
        }

        fn mark_dirty(&mut self, idx: usize) {
            if self.is_active(idx)
                && let Some(flag) = self.dirty.get_mut(idx)
                && !*flag
            {
                *flag = true;
                self.dirty_list.push(idx);
                self.dirty_active_count = self.dirty_active_count.saturating_add(1);
            }
        }

        fn clear_dirty(&mut self, idx: usize) {
            if let Some(flag) = self.dirty.get_mut(idx)
                && *flag
            {
                *flag = false;
                if self.is_active(idx) {
                    self.dirty_active_count = self.dirty_active_count.saturating_sub(1);
                }
            }
        }

        fn all_active_dirty(&self) -> bool {
            self.dirty_active_count >= self.active_count
        }
    }

    fn mark_changed_rows_dirty(
        changed_rows: &mut Vec<usize>,
        changed_mark: &mut [bool],
        deficit_to_openers: &[Vec<usize>],
        state: &mut GreedyState,
    ) -> u64 {
        let mut work = 0_u64;
        for d_idx in changed_rows.drain(..) {
            work = work.saturating_add(1);
            if let Some(mark) = changed_mark.get_mut(d_idx) {
                *mark = false;
            }
            if state.all_active_dirty() {
                continue;
            }
            if let Some(affected) = deficit_to_openers.get(d_idx) {
                for &o_idx in affected {
                    work = work.saturating_add(1);
                    state.mark_dirty(o_idx);
                    if state.all_active_dirty() {
                        break;
                    }
                }
            }
        }

        work
    }

    fn apply_indicator_exclusions(
        col_slot: usize,
        setup: &plan::CoverSetup,
        forbidden: &mut [bool],
        mut state: Option<&mut GreedyState>,
    ) -> u64 {
        let mut work = 0_u64;
        let forward = setup.forces.get(col_slot).map_or(&[][..], Vec::as_slice);
        let reverse = setup.forced_by.get(col_slot).map_or(&[][..], Vec::as_slice);

        for &target in forward.iter().chain(reverse.iter()) {
            work = work.saturating_add(1);
            if let Some(flag) = forbidden.get_mut(target)
                && !*flag
            {
                *flag = true;
                if let Some(greedy) = state.as_deref_mut() {
                    if let Some(Some(o_idx)) = setup.opener_of_slot.get(target).copied() {
                        greedy.deactivate(o_idx);
                    }
                    if !greedy.all_active_dirty()
                        && let Some(openers) = setup.gated_to_openers.get(target)
                    {
                        for &o_idx in openers {
                            work = work.saturating_add(1);
                            greedy.mark_dirty(o_idx);
                            if greedy.all_active_dirty() {
                                break;
                            }
                        }
                    }
                }
            }
        }

        work
    }
}
pub(crate) mod plan {
    //! Pre-index lowest-box row deficits, shared multi-column gating capacities, and indicator exclusions once per cover-guide build, because greedy weighted set-cover selection queries affected openers repeatedly and benefits from exact O(nnz) setup.

    use std::collections::BTreeMap;

    use milp_core::lp::structure::opening;
    use milp_core::model::{column, problem, row};
    use milp_simplex::row as engine_row;

    use crate::heur::guide::build;

    pub(crate) struct CoverSetup {
        pub(crate) deficits: Vec<i128>,
        pub(crate) col_deficits: Vec<Vec<(usize, u64)>>,
        pub(crate) forces: Vec<Vec<usize>>,
        pub(crate) forced_by: Vec<Vec<usize>>,
        pub(crate) opener_of_slot: Vec<Option<usize>>,
        pub(crate) plans: Vec<OpenerPlan>,
        pub(crate) deficit_to_openers: Vec<Vec<usize>>,
        pub(crate) gated_to_openers: Vec<Vec<usize>>,
        pub(crate) touched: u64,
    }

    impl CoverSetup {
        pub(crate) fn build(
            problem: &problem::MipProblem,
            row_limits: &[(row::Id, i128)],
            openers: &opening::Openers,
            costs: &[i64],
            boxes: &mut build::EffectiveBoxes,
        ) -> CoverSetup {
            let width = problem.columns().len();
            let row_caps = build_row_caps(row_limits, problem.rows().len());
            let (deficits, col_deficits, row_touched) = build_deficits(problem, &row_caps, boxes);
            let (forces, forced_by, ind_touched) = build_indicator_forces(problem, width);
            let built = build_opener_plans(&PlanTables {
                problem,
                row_caps: &row_caps,
                openers,
                costs,
                boxes,
                col_deficits: &col_deficits,
                forces: &forces,
                forced_by: &forced_by,
                deficit_count: deficits.len(),
            });
            let touched = row_touched
                .saturating_add(ind_touched)
                .saturating_add(built.touched);

            CoverSetup {
                deficits,
                col_deficits,
                forces,
                forced_by,
                opener_of_slot: built.opener_of_slot,
                plans: built.plans,
                deficit_to_openers: built.deficit_to_openers,
                gated_to_openers: built.gated_to_openers,
                touched,
            }
        }
    }

    #[derive(Clone, Debug)]
    pub(crate) struct OpenerPlan {
        pub(crate) column: column::Id,
        pub(crate) opener_cost: i128,
        pub(crate) state: OpenerState,
        pub(crate) direct_rows: Vec<(usize, i128)>,
        pub(crate) shared_gates: Vec<i128>,
        pub(crate) gated_entries: Vec<GatedEntry>,
        pub(crate) total_capacity: i128,
        pub(crate) neg_potential: i128,
    }

    #[derive(Clone, Debug)]
    pub(crate) struct GatedEntry {
        pub(crate) slot: usize,
        pub(crate) cost: i64,
        pub(crate) rise: i128,
        pub(crate) gate_refs: Vec<(usize, i64)>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum OpenerState {
        ForcedClosed,
        PreOpened,
        Available,
    }

    fn build_row_caps(row_limits: &[(row::Id, i128)], height: usize) -> Vec<Option<i128>> {
        row_limits
            .iter()
            .fold(vec![None; height], |mut caps, &(id, cap)| {
                if let Some(entry) = caps.get_mut(id.slot()) {
                    *entry = Some(entry.map_or(cap, |held: i128| held.min(cap)));
                }
                caps
            })
    }

    fn effective_upper_cap(row_range: engine_row::Range, limit: Option<i128>) -> Option<i128> {
        let range_upper = match row_range {
            engine_row::Range::AtMost(upper) | engine_row::Range::Equal(upper) => {
                Some(i128::from(upper))
            }
            engine_row::Range::Between(between) => Some(i128::from(between.upper())),
            engine_row::Range::AtLeast(_) => None,
        };

        match (range_upper, limit) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    fn build_deficits(
        problem: &problem::MipProblem,
        row_caps: &[Option<i128>],
        boxes: &mut build::EffectiveBoxes,
    ) -> (Vec<i128>, Vec<Vec<(usize, u64)>>, u64) {
        let width = problem.columns().len();
        let mut deficits = Vec::new();
        let mut col_deficits: Vec<Vec<(usize, u64)>> = vec![Vec::new(); width];
        let mut touched = 0_u64;

        for (row_id, row) in problem.rows().iter() {
            let terms = row.terms();
            touched = touched.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX).max(1));

            let cap =
                effective_upper_cap(row.range(), row_caps.get(row_id.slot()).copied().flatten());
            if let Some(upper_cap) = cap
                && terms
                    .iter()
                    .all(|&(col, a)| a >= 0 && boxes.is_valid(col.slot()))
                && let Some(low_act) = lowest_activity(terms, boxes)
                && upper_cap >= low_act
            {
                let room = upper_cap.saturating_sub(low_act);
                for &(col, a) in terms {
                    if a > 0 {
                        let slot = col.slot();
                        let implied = boxes.lowest(slot).saturating_add(room / i128::from(a));
                        boxes.tighten_upper(slot, implied);
                    }
                }
            }
        }

        for (row_id, row) in problem.rows().iter() {
            let req_lower = match row.range() {
                engine_row::Range::AtLeast(lo) | engine_row::Range::Equal(lo) => {
                    Some(i128::from(lo))
                }
                engine_row::Range::Between(between) => Some(i128::from(between.lower())),
                engine_row::Range::AtMost(_) => None,
            };
            let upper_cap =
                effective_upper_cap(row.range(), row_caps.get(row_id.slot()).copied().flatten());
            if req_lower.is_none() && upper_cap.is_none() {
                continue;
            }
            let terms = row.terms();
            let term_work = u64::try_from(terms.len()).unwrap_or(u64::MAX).max(1);
            touched = touched.saturating_add(term_work);

            let Some(low_act) = lowest_activity(terms, boxes) else {
                continue;
            };
            if let Some(lo) = req_lower {
                let deficit = lo.saturating_sub(low_act);
                if deficit > 0 {
                    let d_idx = deficits.len();
                    deficits.push(deficit);
                    touched = touched.saturating_add(term_work);
                    for &(col, a) in terms {
                        if a > 0
                            && let Some(list) = col_deficits.get_mut(col.slot())
                        {
                            list.push((d_idx, a.unsigned_abs()));
                        }
                    }
                }
            }
            if let Some(hi) = upper_cap {
                let deficit = low_act.saturating_sub(hi);
                if deficit > 0 {
                    let d_idx = deficits.len();
                    deficits.push(deficit);
                    touched = touched.saturating_add(term_work);
                    for &(col, a) in terms {
                        if a < 0
                            && let Some(list) = col_deficits.get_mut(col.slot())
                        {
                            list.push((d_idx, a.unsigned_abs()));
                        }
                    }
                }
            }
        }

        (deficits, col_deficits, touched)
    }

    fn lowest_activity(terms: &[(column::Id, i64)], boxes: &build::EffectiveBoxes) -> Option<i128> {
        let mut sum = 0_i128;
        for &(col, a) in terms {
            let term = i128::from(a).checked_mul(boxes.lowest(col.slot()))?;
            sum = sum.checked_add(term)?;
        }

        Some(sum)
    }

    fn build_indicator_forces(
        problem: &problem::MipProblem,
        width: usize,
    ) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, u64) {
        let records = problem.indicators().records();
        let mut forces: Vec<Vec<usize>> = vec![Vec::new(); width];
        let mut forced_by: Vec<Vec<usize>> = vec![Vec::new(); width];
        for record in records {
            let lit = record.literal().slot();
            let target = record.forced().slot();
            if let Some(list) = forces.get_mut(lit) {
                list.push(target);
            }
            if let Some(list) = forced_by.get_mut(target) {
                list.push(lit);
            }
        }
        for list in forces.iter_mut().chain(forced_by.iter_mut()) {
            if list.len() > 1 {
                list.sort_unstable();
                list.dedup();
            }
        }
        let touched = u64::try_from(records.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(2);

        (forces, forced_by, touched)
    }

    struct PlanTables<'a> {
        problem: &'a problem::MipProblem,
        row_caps: &'a [Option<i128>],
        openers: &'a opening::Openers,
        costs: &'a [i64],
        boxes: &'a build::EffectiveBoxes,
        col_deficits: &'a [Vec<(usize, u64)>],
        forces: &'a [Vec<usize>],
        forced_by: &'a [Vec<usize>],
        deficit_count: usize,
    }

    struct BuiltPlans {
        opener_of_slot: Vec<Option<usize>>,
        plans: Vec<OpenerPlan>,
        deficit_to_openers: Vec<Vec<usize>>,
        gated_to_openers: Vec<Vec<usize>>,
        touched: u64,
    }

    fn build_opener_plans(tables: &PlanTables<'_>) -> BuiltPlans {
        let PlanTables {
            problem,
            row_caps,
            openers,
            costs,
            boxes,
            col_deficits,
            forces,
            forced_by,
            deficit_count,
        } = *tables;
        let width = problem.columns().len();
        let mut opener_of_slot = vec![None; width];
        for (o_idx, opener) in openers.openers().iter().enumerate() {
            if let Some(entry) = opener_of_slot.get_mut(opener.column().slot()) {
                *entry = Some(o_idx);
            }
        }

        let mut plans = Vec::with_capacity(openers.openers().len());
        let mut deficit_to_openers: Vec<Vec<usize>> = vec![Vec::new(); deficit_count];
        let mut gated_to_openers: Vec<Vec<usize>> = vec![Vec::new(); width];
        let mut touched = u64::try_from(openers.openers().len()).unwrap_or(u64::MAX);

        for (o_idx, opener) in openers.openers().iter().enumerate() {
            let col = opener.column();
            let slot = col.slot();
            let opener_cost = i128::from(costs.get(slot).copied().unwrap_or(0));
            let self_forced = forces.get(slot).map_or(&[][..], Vec::as_slice);
            let self_forced_by = forced_by.get(slot).map_or(&[][..], Vec::as_slice);
            touched = touched
                .saturating_add(u64::try_from(self_forced.len()).unwrap_or(u64::MAX))
                .saturating_add(u64::try_from(self_forced_by.len()).unwrap_or(u64::MAX));

            let indicator_closed = self_forced.binary_search(&slot).is_ok()
                || self_forced.iter().any(|&t| boxes.is_forced_open(t))
                || self_forced_by.iter().any(|&l| boxes.is_forced_open(l));
            let state = if boxes.is_forced_closed(slot) {
                OpenerState::ForcedClosed
            } else if boxes.is_forced_open(slot) {
                OpenerState::PreOpened
            } else if indicator_closed {
                OpenerState::ForcedClosed
            } else {
                OpenerState::Available
            };

            let mut shared_gates: Vec<i128> = Vec::new();
            let mut shared_refs: BTreeMap<usize, Vec<(usize, i64)>> = BTreeMap::new();
            for &(row_id, gate_coeff) in opener.rows() {
                touched = touched.saturating_add(1);
                let Some(row) = problem.rows().get(row_id) else {
                    continue;
                };
                if row.terms().len() <= 2 || gate_coeff <= 0 {
                    continue;
                }
                let row_rhs = effective_upper_cap(
                    row.range(),
                    row_caps.get(row_id.slot()).copied().flatten(),
                )
                .map_or(0_i128, |cap| cap.min(0));
                let sg_idx = shared_gates.len();
                touched =
                    touched.saturating_add(u64::try_from(row.terms().len()).unwrap_or(u64::MAX));
                let mut base_used = 0_i128;
                for &(term_col, a) in row.terms() {
                    if term_col != col && a > 0 {
                        base_used = base_used.saturating_add(
                            i128::from(a).saturating_mul(boxes.lowest(term_col.slot())),
                        );
                        shared_refs
                            .entry(term_col.slot())
                            .or_default()
                            .push((sg_idx, a));
                    }
                }
                let room = i128::from(gate_coeff)
                    .saturating_add(row_rhs)
                    .saturating_sub(base_used)
                    .max(0);
                shared_gates.push(room);
            }

            let delta = 1_i128.saturating_sub(boxes.lowest(slot)).max(0);
            let mut direct_rows: Vec<(usize, i128)> = Vec::new();
            if delta > 0
                && let Some(rows) = col_deficits.get(slot)
            {
                touched = touched.saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
                for &(d_idx, mag) in rows {
                    let contrib = i128::from(mag).saturating_mul(delta);
                    if contrib > 0 {
                        direct_rows.push((d_idx, contrib));
                        if let Some(list) = deficit_to_openers.get_mut(d_idx)
                            && list.last().copied() != Some(o_idx)
                        {
                            list.push(o_idx);
                        }
                    }
                }
            }

            let mut gated_entries: Vec<GatedEntry> = Vec::new();
            let mut total_capacity = delta;
            let mut neg_potential = 0_i128;
            touched =
                touched.saturating_add(u64::try_from(opener.gated().len()).unwrap_or(u64::MAX));
            for &(g_col, cap) in opener.gated() {
                let g_slot = g_col.slot();
                if self_forced.binary_search(&g_slot).is_ok()
                    || self_forced_by.binary_search(&g_slot).is_ok()
                {
                    continue;
                }
                let rise = boxes
                    .highest(g_slot)
                    .min(cap)
                    .saturating_sub(boxes.lowest(g_slot))
                    .max(0);
                if rise <= 0 {
                    continue;
                }
                let g_cost = costs.get(g_slot).copied().unwrap_or(0);
                total_capacity = total_capacity.saturating_add(rise);
                if g_cost < 0 {
                    neg_potential =
                        neg_potential.saturating_add(i128::from(g_cost).saturating_mul(rise));
                }
                let rows = col_deficits.get(g_slot).map_or(&[][..], Vec::as_slice);
                if rows.is_empty() {
                    continue;
                }
                if let Some(list) = gated_to_openers.get_mut(g_slot)
                    && list.last().copied() != Some(o_idx)
                {
                    list.push(o_idx);
                }
                touched = touched.saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
                for &(d_idx, _) in rows {
                    if let Some(list) = deficit_to_openers.get_mut(d_idx)
                        && list.last().copied() != Some(o_idx)
                    {
                        list.push(o_idx);
                    }
                }
                let gate_refs = shared_refs.remove(&g_slot).unwrap_or_default();
                gated_entries.push(GatedEntry {
                    slot: g_slot,
                    cost: g_cost,
                    rise,
                    gate_refs,
                });
            }
            gated_entries.sort_by(|a, b| a.cost.cmp(&b.cost).then_with(|| a.slot.cmp(&b.slot)));

            plans.push(OpenerPlan {
                column: col,
                opener_cost,
                state,
                direct_rows,
                shared_gates,
                gated_entries,
                total_capacity,
                neg_potential,
            });
        }

        BuiltPlans {
            opener_of_slot,
            plans,
            deficit_to_openers,
            gated_to_openers,
            touched,
        }
    }
}
pub(crate) mod score {
    //! Greedy weighted set-cover scoring and exact ratio ordering.
    //!
    //! # References
    //!
    //! - V. Chvátal (1979). A greedy heuristic for the set-covering problem. Mathematics of Operations Research 4(3):233-235.
    //! - A. Caprara, M. Fischetti, P. Toth (1999). A heuristic method for the set covering problem. Operations Research 47(5):730-743.

    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use milp_core::model::column;

    use crate::heur::guide::{self, plan};

    // Smooth steering ceiling for unselected available openers: strictly below `Start::THRESHOLD`
    // (0.05) so `Start` keeps them closed while `Breakout` can still rank them by cost-effectiveness.
    const UNSELECTED_CEILING: f64 = 0.04;

    // Heap entry ordered so `BinaryHeap::pop` yields the best candidate under `compare_cover_candidates`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct CoverCandidate {
        pub(crate) idx: usize,
        pub(crate) version: u64,
        pub(crate) eff_cost: i128,
        pub(crate) covered: i128,
        pub(crate) column: column::Id,
    }

    impl Ord for CoverCandidate {
        fn cmp(&self, other: &Self) -> Ordering {
            compare_cover_candidates(
                other.eff_cost,
                other.covered,
                other.column,
                self.eff_cost,
                self.covered,
                self.column,
            )
            .then_with(|| self.version.cmp(&other.version))
            .then_with(|| other.idx.cmp(&self.idx))
        }
    }

    impl PartialOrd for CoverCandidate {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    pub(crate) struct StepResult {
        pub(crate) covered: i128,
        pub(crate) eff_cost: i128,
        pub(crate) gated_cost: i128,
        pub(crate) touched: u64,
    }

    pub(crate) enum StepMode<'a> {
        Score {
            deficits: &'a [i128],
            taken: &'a mut [i128],
            touched_rows: &'a mut Vec<usize>,
        },
        Apply {
            deficits: &'a mut [i128],
            changed: &'a mut Vec<usize>,
            changed_mark: &'a mut [bool],
        },
    }

    impl StepMode<'_> {
        fn need(&self, d_idx: usize) -> i128 {
            match self {
                StepMode::Score {
                    deficits, taken, ..
                } => deficits
                    .get(d_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(taken.get(d_idx).copied().unwrap_or(0)),
                StepMode::Apply { deficits, .. } => deficits.get(d_idx).copied().unwrap_or(0),
            }
        }

        fn take(&mut self, d_idx: usize, amount: i128) -> i128 {
            match self {
                StepMode::Score {
                    deficits,
                    taken,
                    touched_rows,
                } => {
                    let need = deficits
                        .get(d_idx)
                        .copied()
                        .unwrap_or(0)
                        .saturating_sub(taken.get(d_idx).copied().unwrap_or(0));
                    let delta = amount.min(need);
                    if delta > 0
                        && let Some(slot) = taken.get_mut(d_idx)
                    {
                        if *slot == 0 {
                            touched_rows.push(d_idx);
                        }
                        *slot = slot.saturating_add(delta);
                    }

                    delta
                }
                StepMode::Apply {
                    deficits,
                    changed,
                    changed_mark,
                } => {
                    let Some(need) = deficits.get_mut(d_idx) else {
                        return 0;
                    };
                    let delta = amount.min(*need);
                    if delta > 0 {
                        *need = need.saturating_sub(delta);
                        if let Some(mark) = changed_mark.get_mut(d_idx)
                            && !*mark
                        {
                            *mark = true;
                            changed.push(d_idx);
                        }
                    }

                    delta
                }
            }
        }

        fn reset_scratch(&mut self) -> u64 {
            if let StepMode::Score {
                taken,
                touched_rows,
                ..
            } = self
            {
                let count = u64::try_from(touched_rows.len()).unwrap_or(u64::MAX);
                for d_idx in touched_rows.drain(..) {
                    if let Some(slot) = taken.get_mut(d_idx) {
                        *slot = 0;
                    }
                }

                return count;
            }

            0
        }
    }

    pub(crate) fn step_opener(
        opener_plan: &plan::OpenerPlan,
        col_deficits: &[Vec<(usize, u64)>],
        forbidden: &[bool],
        gate_room: &mut Vec<i128>,
        mut mode: StepMode<'_>,
    ) -> StepResult {
        let mut covered = 0_i128;
        let mut gated_cost = 0_i128;
        let mut touched = u64::try_from(opener_plan.shared_gates.len()).unwrap_or(u64::MAX);
        gate_room.clear();
        gate_room.extend_from_slice(&opener_plan.shared_gates);

        for &(d_idx, contrib) in &opener_plan.direct_rows {
            touched = touched.saturating_add(1);
            covered = covered.saturating_add(mode.take(d_idx, contrib));
        }

        for entry in &opener_plan.gated_entries {
            touched = touched.saturating_add(1);
            if forbidden.get(entry.slot).copied().unwrap_or(false) {
                continue;
            }
            let gate_work = u64::try_from(entry.gate_refs.len()).unwrap_or(u64::MAX);
            touched = touched.saturating_add(gate_work);
            let mut max_units = entry.rise;
            for &(sg_idx, gate_a) in &entry.gate_refs {
                if gate_a > 0 {
                    let room = gate_room.get(sg_idx).copied().unwrap_or(0);
                    max_units = max_units.min(room / i128::from(gate_a));
                }
            }
            if max_units <= 0 {
                continue;
            }
            let rows = col_deficits.get(entry.slot).map_or(&[][..], Vec::as_slice);
            let row_work = u64::try_from(rows.len()).unwrap_or(u64::MAX);
            touched = touched.saturating_add(row_work);
            let mut needed_units = 0_i128;
            for &(d_idx, mag) in rows {
                let need = mode.need(d_idx);
                if need > 0 && mag > 0 {
                    let a128 = i128::from(mag);
                    let units = (need.saturating_sub(1) / a128).saturating_add(1);
                    needed_units = needed_units.max(units);
                }
            }
            let units = needed_units.min(max_units);
            if units <= 0 {
                continue;
            }
            touched = touched.saturating_add(row_work);
            for &(d_idx, mag) in rows {
                let amount = i128::from(mag).saturating_mul(units);
                covered = covered.saturating_add(mode.take(d_idx, amount));
            }
            touched = touched.saturating_add(gate_work);
            for &(sg_idx, gate_a) in &entry.gate_refs {
                if let Some(room) = gate_room.get_mut(sg_idx) {
                    *room = room.saturating_sub(i128::from(gate_a).saturating_mul(units));
                }
            }
            gated_cost = gated_cost.saturating_add(i128::from(entry.cost).saturating_mul(units));
        }

        touched = touched.saturating_add(mode.reset_scratch());

        StepResult {
            covered,
            eff_cost: opener_plan.opener_cost.saturating_add(gated_cost),
            gated_cost,
            touched,
        }
    }

    pub(crate) fn finalize_cover_guide(
        width: usize,
        plans: &[plan::OpenerPlan],
        forbidden: &[bool],
        selected: &[bool],
        selected_covered: &[i128],
        selected_gated_cost: &[i128],
        initial_eval: &[(i128, i128, i128)],
    ) -> (Vec<f64>, BTreeMap<column::Id, guide::Standing>, u64) {
        let mut unselected_available: Vec<(usize, i128, i128, i128, i128, column::Id)> = plans
            .iter()
            .enumerate()
            .filter(|(idx, opener_plan)| {
                opener_plan.state == plan::OpenerState::Available
                    && !selected.get(*idx).copied().unwrap_or(false)
                    && !forbidden
                        .get(opener_plan.column.slot())
                        .copied()
                        .unwrap_or(false)
            })
            .map(|(idx, opener_plan)| {
                let (init_cov, init_cost, _) = initial_eval.get(idx).copied().unwrap_or((0, 0, 0));
                (
                    idx,
                    init_cov,
                    init_cost,
                    opener_plan.opener_cost,
                    opener_plan.total_capacity,
                    opener_plan.column,
                )
            })
            .collect();
        unselected_available.sort_by(|left, right| {
            compare_unselected(
                (left.1, left.2, left.3, left.4, left.5),
                (right.1, right.2, right.3, right.4, right.5),
            )
        });

        let count = unselected_available.len();
        let mut smooth_scores = vec![0.0_f64; plans.len()];
        for (rank, &(idx, _, _, _, _, _)) in unselected_available.iter().enumerate() {
            let numer = count.saturating_sub(rank) as f64;
            let denom = count.max(1) as f64;
            let score =
                (UNSELECTED_CEILING * numer / denom).clamp(f64::MIN_POSITIVE, UNSELECTED_CEILING);
            if let Some(slot) = smooth_scores.get_mut(idx) {
                *slot = score;
            }
        }

        let mut point_values = vec![0.0_f64; width];
        let mut standings = BTreeMap::new();

        for (idx, opener_plan) in plans.iter().enumerate() {
            let is_selected = selected.get(idx).copied().unwrap_or(false);
            let is_forbidden = forbidden
                .get(opener_plan.column.slot())
                .copied()
                .unwrap_or(false);
            let (opened, average) = if is_selected {
                (guide::Openness::Open, 1.0)
            } else if opener_plan.state == plan::OpenerState::Available && !is_forbidden {
                (
                    guide::Openness::Closed,
                    smooth_scores.get(idx).copied().unwrap_or(0.0),
                )
            } else {
                (guide::Openness::Closed, 0.0)
            };

            if let Some(entry) = point_values.get_mut(opener_plan.column.slot()) {
                *entry = average;
            }

            let saving = if is_selected {
                let sel_cov = selected_covered.get(idx).copied().unwrap_or(0);
                let g_cost = selected_gated_cost.get(idx).copied().unwrap_or(0);
                if sel_cov > 0 {
                    opener_plan.opener_cost.saturating_add(g_cost)
                } else {
                    opener_plan
                        .opener_cost
                        .saturating_add(opener_plan.neg_potential)
                }
            } else {
                let (init_cov, _, init_g_cost) =
                    initial_eval.get(idx).copied().unwrap_or((0, 0, 0));
                if init_cov > 0 {
                    opener_plan.opener_cost.saturating_add(init_g_cost)
                } else {
                    opener_plan
                        .opener_cost
                        .saturating_add(opener_plan.neg_potential)
                }
            };

            standings.insert(
                opener_plan.column,
                guide::Standing::new(opener_plan.opener_cost, saving, opened, average),
            );
        }

        let touched = u64::try_from(plans.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(2)
            .saturating_add(u64::try_from(count).unwrap_or(u64::MAX));

        (point_values, standings, touched)
    }

    pub(crate) fn compare_cover_candidates(
        cost_a: i128,
        cov_a: i128,
        col_a: column::Id,
        cost_b: i128,
        cov_b: i128,
        col_b: column::Id,
    ) -> Ordering {
        match (cost_a <= 0, cost_b <= 0) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (true, true) => cost_a
                .cmp(&cost_b)
                .then_with(|| cov_b.cmp(&cov_a))
                .then_with(|| col_a.cmp(&col_b)),
            (false, false) => match (cov_a > 0, cov_b > 0) {
                (true, true) => mul_u128_wide(cost_a.unsigned_abs(), cov_b.unsigned_abs())
                    .cmp(&mul_u128_wide(cost_b.unsigned_abs(), cov_a.unsigned_abs()))
                    .then_with(|| cov_b.cmp(&cov_a))
                    .then_with(|| col_a.cmp(&col_b)),
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => cost_a
                    .cmp(&cost_b)
                    .then_with(|| cov_b.cmp(&cov_a))
                    .then_with(|| col_a.cmp(&col_b)),
            },
        }
    }

    fn compare_unselected(
        left: (i128, i128, i128, i128, column::Id),
        right: (i128, i128, i128, i128, column::Id),
    ) -> Ordering {
        let (cov_a, cost_a, opener_cost_a, cap_a, col_a) = left;
        let (cov_b, cost_b, opener_cost_b, cap_b, col_b) = right;

        match (cov_a > 0, cov_b > 0) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (true, true) => compare_cover_candidates(cost_a, cov_a, col_a, cost_b, cov_b, col_b),
            (false, false) => opener_cost_a
                .cmp(&opener_cost_b)
                .then_with(|| cap_b.cmp(&cap_a))
                .then_with(|| col_a.cmp(&col_b)),
        }
    }

    // Exact 256-bit product `(hi, lo)` of two `u128` factors, giving a strict total order on positive
    // `cost / cov` ratios across the entire `i128` range without floats or overflow.
    fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
        const LO_MASK: u128 = 0xFFFF_FFFF_FFFF_FFFF;

        let a_lo = a & LO_MASK;
        let a_hi = a >> 64;
        let b_lo = b & LO_MASK;
        let b_hi = b >> 64;

        let p0 = a_lo * b_lo;
        let p1 = a_lo * b_hi;
        let p2 = a_hi * b_lo;
        let p3 = a_hi * b_hi;

        let mid = (p0 >> 64) + (p1 & LO_MASK) + (p2 & LO_MASK);
        let lo = (p0 & LO_MASK) | (mid << 64);
        let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);

        (hi, lo)
    }
}

use std::collections::BTreeMap;

use milp_core::lp::structure::opening;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{change, point};

/// Steering guide combining a relaxed reference point, active bound fixings, and per-indicator
/// opening standings.
#[derive(Clone, Debug, PartialEq)]
pub struct Guide {
    point: point::Relaxed,
    forced: Vec<change::Change>,
    standings: BTreeMap<column::Id, Standing>,
}

/// Estimated cost, saving, openness, and averaged relaxation value of forcing one indicator column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Standing {
    cost: i128,
    saving: i128,
    opened: Openness,
    average: f64,
}

/// Whether an indicator column is open (at one or more) or closed in a guide's solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Openness {
    /// Indicator is active (`>= 1`).
    Open,
    /// Indicator is inactive (`0`).
    Closed,
}

impl Standing {
    /// Creates an indicator standing from its opening `cost`, closing `saving`, `opened` status,
    /// and ordering `average`.
    pub fn new(cost: i128, saving: i128, opened: Openness, average: f64) -> Standing {
        Standing {
            cost,
            saving,
            opened,
            average,
        }
    }

    /// Returns the estimated cost of forcing the indicator open.
    pub fn cost(&self) -> i128 {
        self.cost
    }

    /// Returns the estimated saving of keeping the indicator open relative to closing it.
    pub fn saving(&self) -> i128 {
        self.saving
    }

    /// Returns whether the guide's reference solution opened the indicator.
    pub fn opened(&self) -> Openness {
        self.opened
    }

    /// Returns the averaged relaxed value used only to break ties and order indicators.
    pub fn average(&self) -> f64 {
        self.average
    }
}

impl Guide {
    /// Constructs a guide directly from its relaxed `point`, `forced` bound changes, and
    /// `standings` map.
    pub fn new(
        point: point::Relaxed,
        forced: Vec<change::Change>,
        standings: BTreeMap<column::Id, Standing>,
    ) -> Guide {
        Guide {
            point,
            forced,
            standings,
        }
    }

    /// Builds a deterministic repair guide from a relaxed (LP) point and optional reduced costs
    /// for rooted levels, returning the guide and the exact entries-touched count for metering.
    pub fn from_relaxed(
        problem: &problem::MipProblem,
        level: level::Id,
        openers: &opening::Openers,
        relaxed: &point::Relaxed,
        reduced_costs: Option<&[f64]>,
        forced: Vec<change::Change>,
    ) -> (Guide, u64) {
        build::from_relaxed(problem, level, openers, relaxed, reduced_costs, forced)
    }

    /// Builds a deterministic cover/cost-guided start repair guide for unrooted levels without any
    /// LP or Lagrangian relaxation, returning the guide and the exact entries-touched count.
    pub fn from_cover(
        problem: &problem::MipProblem,
        level: level::Id,
        limits: (&[(row::Id, i128)], &[(column::Id, i128)]),
        openers: &opening::Openers,
        forced: Vec<change::Change>,
    ) -> (Guide, u64) {
        cover::from_cover(problem, level, limits, openers, forced)
    }

    /// Returns the guide's relaxed steering point.
    pub fn point(&self) -> &point::Relaxed {
        &self.point
    }

    /// Returns bound changes in force when the guide was constructed.
    pub fn forced(&self) -> &[change::Change] {
        &self.forced
    }

    /// Returns the standing recorded for `column`, if any.
    pub fn standing(&self, column: column::Id) -> Option<Standing> {
        self.standings.get(&column).copied()
    }

    /// Returns every indicator's standing indexed by column identifier.
    pub fn standings(&self) -> &BTreeMap<column::Id, Standing> {
        &self.standings
    }
}

pub(crate) mod build {
    use std::collections::BTreeMap;

    use milp_core::lp::structure::opening;
    use milp_core::model::{column, level, problem};
    use milp_core::space::{change, point};
    use milp_simplex::bound;

    use crate::heur::guide;
    use crate::heur::improvement;
    use crate::heur::repair::start;

    // Upper bound on finite reduced-cost penalties converted to `i128` so additions never saturate
    // prematurely on ordinary inputs while remaining overflow-safe for extreme finite floats.
    const MAX_RC_PENALTY: f64 = i64::MAX as f64;

    pub(crate) fn from_relaxed(
        problem: &problem::MipProblem,
        level: level::Id,
        openers: &opening::Openers,
        relaxed: &point::Relaxed,
        reduced_costs: Option<&[f64]>,
        forced: Vec<change::Change>,
    ) -> (guide::Guide, u64) {
        let width = problem.columns().len();
        let mut touched = u64::try_from(width).unwrap_or(u64::MAX);

        let (costs, cost_terms) = level_costs(problem, level);
        touched = touched.saturating_add(cost_terms);

        let (mut point_values, valid_relaxed) = sanitize_relaxed(problem, relaxed);
        let rc_slice = reduced_costs.filter(|slice| slice.len() == width);

        let boxes = EffectiveBoxes::from_problem(problem, &[], &forced);
        touched = touched.saturating_add(u64::try_from(forced.len()).unwrap_or(u64::MAX));

        let mut standings = BTreeMap::new();
        for opener in openers.openers() {
            let col = opener.column();
            let slot = col.slot();
            touched = touched.saturating_add(1);

            let obj_cost = i128::from(costs.get(slot).copied().unwrap_or(0));
            let rc_penalty = rc_slice
                .and_then(|slice| slice.get(slot).copied())
                .map_or(0_i128, positive_rc_penalty);
            let cost = obj_cost.saturating_add(rc_penalty);

            let lp_val = if valid_relaxed {
                point_values.get(slot).copied().unwrap_or(0.0)
            } else {
                0.0
            };

            let forced_open = boxes.is_forced_open(slot);
            let forced_closed = boxes.is_forced_closed(slot);
            let (opened, average) = if forced_closed {
                if let Some(entry) = point_values.get_mut(slot) {
                    *entry = 0.0;
                }
                (guide::Openness::Closed, 0.0)
            } else if forced_open {
                if let Some(entry) = point_values.get_mut(slot) {
                    *entry = entry.max(1.0);
                }
                (guide::Openness::Open, 1.0)
            } else {
                let clamped = lp_val.clamp(0.0, 1.0);
                let average = if clamped == 0.0 { 0.0 } else { clamped };
                let opened = if lp_val > start::Start::THRESHOLD {
                    guide::Openness::Open
                } else {
                    guide::Openness::Closed
                };
                (opened, average)
            };

            let mut gated_contrib = 0_i128;
            let mut any_usage = false;
            let mut neg_potential = 0_i128;
            touched =
                touched.saturating_add(u64::try_from(opener.gated().len()).unwrap_or(u64::MAX));
            for &(gated_col, cap) in opener.gated() {
                let g_slot = gated_col.slot();
                let g_cost = i128::from(costs.get(g_slot).copied().unwrap_or(0));
                let eff_cap = boxes.highest(g_slot).min(cap).max(0);
                if g_cost < 0 && eff_cap > 0 {
                    neg_potential = neg_potential.saturating_add(g_cost.saturating_mul(eff_cap));
                }
                let g_lp = if valid_relaxed {
                    point_values.get(g_slot).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                let usage = clamped_round_units(g_lp, eff_cap);
                if usage > 0 {
                    any_usage = true;
                    gated_contrib = gated_contrib.saturating_add(g_cost.saturating_mul(usage));
                }
            }
            let saving = if any_usage {
                obj_cost.saturating_add(gated_contrib)
            } else {
                obj_cost.saturating_add(neg_potential)
            };

            standings.insert(col, guide::Standing::new(cost, saving, opened, average));
        }

        (
            guide::Guide::new(point::Relaxed::new(point_values), forced, standings),
            touched,
        )
    }

    #[derive(Clone, Debug)]
    pub(crate) struct EffectiveBoxes {
        base_lower: Vec<i128>,
        eff_lower: Vec<i128>,
        eff_upper: Vec<i128>,
    }

    impl EffectiveBoxes {
        pub(crate) fn from_problem(
            problem: &problem::MipProblem,
            col_limits: &[(column::Id, i128)],
            forced: &[change::Change],
        ) -> EffectiveBoxes {
            let width = problem.columns().len();
            let mut base_lower = Vec::with_capacity(width);
            let mut eff_upper = Vec::with_capacity(width);
            for (_, listed) in problem.columns().iter() {
                base_lower.push(i128::from(listed.bounds().lower()));
                eff_upper.push(i128::from(listed.bounds().upper()));
            }
            for &(col, cap) in col_limits {
                if let Some(upper) = eff_upper.get_mut(col.slot()) {
                    *upper = (*upper).min(cap);
                }
            }
            let mut eff_lower = base_lower.clone();
            for change in forced {
                let slot = change.column().slot();
                let val = i128::from(change.value());
                match change.side() {
                    bound::Side::Lower => {
                        if let Some(lower) = eff_lower.get_mut(slot) {
                            *lower = (*lower).max(val);
                        }
                    }
                    bound::Side::Upper => {
                        if let Some(upper) = eff_upper.get_mut(slot) {
                            *upper = (*upper).min(val);
                        }
                    }
                }
            }

            EffectiveBoxes {
                base_lower,
                eff_lower,
                eff_upper,
            }
        }

        pub(crate) fn lowest(&self, slot: usize) -> i128 {
            let lo = self.eff_lower.get(slot).copied().unwrap_or(0);
            let hi = self.eff_upper.get(slot).copied().unwrap_or(0);
            if lo <= hi {
                lo
            } else {
                self.base_lower.get(slot).copied().unwrap_or(0)
            }
        }

        pub(crate) fn highest(&self, slot: usize) -> i128 {
            let lo = self.lowest(slot);
            self.eff_upper.get(slot).copied().unwrap_or(lo).max(lo)
        }

        pub(crate) fn is_forced_closed(&self, slot: usize) -> bool {
            self.eff_upper.get(slot).copied().unwrap_or(0) <= 0
        }

        pub(crate) fn is_forced_open(&self, slot: usize) -> bool {
            self.eff_lower.get(slot).copied().unwrap_or(0) >= 1
                && self.eff_upper.get(slot).copied().unwrap_or(0) >= 1
        }

        pub(crate) fn is_valid(&self, slot: usize) -> bool {
            self.eff_lower.get(slot).copied().unwrap_or(0)
                <= self.eff_upper.get(slot).copied().unwrap_or(-1)
        }

        pub(crate) fn tighten_upper(&mut self, slot: usize, cap: i128) {
            if let Some(upper) = self.eff_upper.get_mut(slot) {
                *upper = (*upper).min(cap);
            }
        }
    }

    pub(crate) fn level_costs(problem: &problem::MipProblem, level: level::Id) -> (Vec<i64>, u64) {
        let terms = problem
            .objectives()
            .level(level)
            .and_then(|listed| problem.objectives().objective(listed.objective()))
            .map_or(&[][..], |objective| objective.terms());
        let costs = improvement::Improvement::costs(problem, level);

        (costs, u64::try_from(terms.len()).unwrap_or(u64::MAX))
    }

    fn sanitize_relaxed(
        problem: &problem::MipProblem,
        relaxed: &point::Relaxed,
    ) -> (Vec<f64>, bool) {
        let width = problem.columns().len();
        if relaxed.width() != width {
            return (vec![0.0; width], false);
        }
        let values = problem
            .columns()
            .iter()
            .map(|(id, _)| {
                relaxed
                    .value(id)
                    .filter(|v| v.is_finite())
                    .map_or(0.0, |v| if v == 0.0 { 0.0 } else { v })
            })
            .collect();

        (values, true)
    }

    fn positive_rc_penalty(rc: f64) -> i128 {
        if !rc.is_finite() || rc <= 0.0 {
            return 0;
        }
        let capped = rc.ceil().min(MAX_RC_PENALTY);

        capped as i128
    }

    fn clamped_round_units(value: f64, eff_cap: i128) -> i128 {
        if !value.is_finite() || value <= 0.0 || eff_cap <= 0 {
            return 0;
        }
        let cap_f64 = eff_cap.min(i128::from(i64::MAX)) as f64;
        let rounded = value.round().clamp(0.0, cap_f64) as i128;

        rounded.min(eff_cap)
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use milp_core::lp::structure::opening;
    use milp_core::model::row as core_row;
    use milp_core::model::{builder, column, level, problem};
    use milp_core::space::{change, point};
    use milp_simplex::{bound, column as engine_column, row};

    use crate::heur::coverdrop;
    use crate::heur::guide;
    use crate::heur::guide::score;
    use crate::heur::repair::start;

    fn col(slot: u32) -> column::Id {
        column::Id::new(slot)
    }

    // Builds a simple 3-opener, 2-demand-row covering problem:
    // openers 0, 1, 2 (binary); gated 3 (op0->d0), 4 (op0->d1), 5 (op1->d0), 6 (op2->d1).
    fn simple_covering(opener_costs: [i64; 3], gated_costs: [i64; 4]) -> problem::MipProblem {
        let mut b = builder::Builder::new();
        for _ in 0..3 {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        for _ in 0..4 {
            b.column(
                engine_column::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        let mut t = 0_u32;
        let mut add = |b: &mut builder::Builder, terms: Vec<(column::Id, i64)>, r: row::Range| {
            let id = b
                .row(terms, r, core_row::Origin::Model(core_row::Tag::new(t)))
                .unwrap();
            t += 1;
            id
        };
        // Gating rows: op0 gates cols 3 and 4 with separate VUBs of 4; op1 gates 5; op2 gates 6.
        add(
            &mut b,
            vec![(col(3), 1), (col(0), -4)],
            row::Range::AtMost(0),
        );
        add(
            &mut b,
            vec![(col(4), 1), (col(0), -4)],
            row::Range::AtMost(0),
        );
        add(
            &mut b,
            vec![(col(5), 1), (col(1), -4)],
            row::Range::AtMost(0),
        );
        add(
            &mut b,
            vec![(col(6), 1), (col(2), -4)],
            row::Range::AtMost(0),
        );
        // Demand rows: d0 >= 3, d1 >= 3.
        add(
            &mut b,
            vec![(col(3), 1), (col(5), 1)],
            row::Range::AtLeast(3),
        );
        add(
            &mut b,
            vec![(col(4), 1), (col(6), 1)],
            row::Range::AtLeast(3),
        );

        let mut terms = Vec::new();
        for (i, &c) in opener_costs.iter().enumerate() {
            if c != 0 {
                terms.push((col(i as u32), c));
            }
        }
        for (i, &c) in gated_costs.iter().enumerate() {
            if c != 0 {
                terms.push((col((3 + i) as u32), c));
            }
        }
        let obj = b.objective(terms).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

        b.build()
    }

    #[test]
    fn empty_openers_returns_zero_point_and_empty_standings() {
        let prob = simple_covering([10, 5, 5], [0, 0, 0, 0]);
        let empty = opening::Openers::default();
        let lvl = level::Id::new(0);

        let (cover_guide, cover_touched) =
            guide::Guide::from_cover(&prob, lvl, (&[], &[]), &empty, Vec::new());
        assert_eq!(cover_guide.point().width(), prob.columns().len());
        assert!(cover_guide.standings().is_empty());
        assert!(cover_touched > 0);
        for (id, _) in prob.columns().iter() {
            assert_eq!(cover_guide.point().value(id), Some(0.0));
        }

        let rel = point::Relaxed::new(vec![0.5; prob.columns().len()]);
        let (rel_guide, rel_touched) =
            guide::Guide::from_relaxed(&prob, lvl, &empty, &rel, None, Vec::new());
        assert_eq!(rel_guide.point().width(), prob.columns().len());
        assert!(rel_guide.standings().is_empty());
        assert!(rel_touched > 0);
    }

    #[test]
    fn from_relaxed_handles_mismatched_width_and_non_finite_values() {
        let prob = simple_covering([10, 4, 8], [1, 2, -3, 0]);
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        // Mismatched relaxed width falls back cleanly to zero-filled vector.
        let bad_rel = point::Relaxed::new(vec![0.9; 2]);
        let (g_bad, _) =
            guide::Guide::from_relaxed(&prob, lvl, &openers, &bad_rel, None, Vec::new());
        assert_eq!(g_bad.point().width(), prob.columns().len());
        for (id, _) in prob.columns().iter() {
            assert_eq!(g_bad.point().value(id), Some(0.0));
        }
        for st in g_bad.standings().values() {
            assert_eq!(st.opened(), guide::Openness::Closed);
            assert_eq!(st.average(), 0.0);
        }

        // Non-finite LP values and reduced costs never panic or leak NaN/Inf.
        let weird_rel = point::Relaxed::new(vec![
            f64::NAN,
            0.5,
            f64::INFINITY,
            2.0,
            f64::NEG_INFINITY,
            3.0,
            0.0,
        ]);
        let weird_rc = vec![
            f64::NAN,
            -5.0,
            12.25,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
        ];
        let (g_weird, _) = guide::Guide::from_relaxed(
            &prob,
            lvl,
            &openers,
            &weird_rel,
            Some(&weird_rc),
            Vec::new(),
        );
        for (id, _) in prob.columns().iter() {
            let v = g_weird.point().value(id).unwrap();
            assert!(v.is_finite(), "non-finite point value at {id:?}: {v}");
        }
        assert_eq!(
            g_weird.standing(col(0)).unwrap().opened(),
            guide::Openness::Closed
        );
        assert_eq!(g_weird.standing(col(0)).unwrap().cost(), 10);
        assert_eq!(
            g_weird.standing(col(1)).unwrap().opened(),
            guide::Openness::Open
        );
        assert_eq!(g_weird.standing(col(1)).unwrap().cost(), 4);
        assert_eq!(g_weird.standing(col(1)).unwrap().average(), 0.5);
        // Gated col 5 has cost -3 and LP value 3.0 -> saving = 4 + (-3 * 3) = -5.
        assert_eq!(g_weird.standing(col(1)).unwrap().saving(), -5);
        // Opener 2 had +Inf LP (sanitized to 0.0) and rc = 12.25 -> cost = 8 + ceil(12.25) = 21.
        assert_eq!(
            g_weird.standing(col(2)).unwrap().opened(),
            guide::Openness::Closed
        );
        assert_eq!(g_weird.standing(col(2)).unwrap().cost(), 21);

        // Mismatched reduced_costs slice length is safely ignored.
        let (g_short_rc, _) = guide::Guide::from_relaxed(
            &prob,
            lvl,
            &openers,
            &weird_rel,
            Some(&[100.0, 200.0]),
            Vec::new(),
        );
        assert_eq!(g_short_rc.standing(col(2)).unwrap().cost(), 8);
    }

    #[test]
    fn from_relaxed_respects_threshold_and_forced_bounds() {
        let prob = simple_covering([1, 1, 1], [0, 0, 0, 0]);
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        // col(0) at exact threshold (0.05) stays closed unless forced open;
        // col(1) at 0.06 opens; col(2) at 0.9 forced closed stays closed.
        let rel = point::Relaxed::new(vec![start::Start::THRESHOLD, 0.06, 0.9, 0.0, 0.0, 0.0, 0.0]);
        let forced = vec![change::Change::new(col(2), bound::Side::Upper, 0)];
        let (g, _) = guide::Guide::from_relaxed(&prob, lvl, &openers, &rel, None, forced);
        assert_eq!(
            g.standing(col(0)).unwrap().opened(),
            guide::Openness::Closed
        );
        assert_eq!(g.standing(col(1)).unwrap().opened(), guide::Openness::Open);
        assert_eq!(
            g.standing(col(2)).unwrap().opened(),
            guide::Openness::Closed
        );

        // Forcing col(0) lower >= 1 opens it even at LP 0.0.
        let rel_zero = point::Relaxed::new(vec![0.0; prob.columns().len()]);
        let forced_open = vec![change::Change::new(col(0), bound::Side::Lower, 1)];
        let (g2, _) =
            guide::Guide::from_relaxed(&prob, lvl, &openers, &rel_zero, None, forced_open);
        assert_eq!(g2.standing(col(0)).unwrap().opened(), guide::Openness::Open);
    }

    #[test]
    fn from_cover_all_forced_closed_and_all_forced_open() {
        let prob = simple_covering([5, 5, 5], [0, 0, 0, 0]);
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        // All openers forced closed via forced changes and column limits.
        let forced_closed = vec![
            change::Change::new(col(0), bound::Side::Upper, 0),
            change::Change::new(col(1), bound::Side::Upper, 0),
        ];
        let col_limits = [(col(2), 0_i128)];
        let (g_closed, _) =
            guide::Guide::from_cover(&prob, lvl, (&[], &col_limits), &openers, forced_closed);
        for i in 0..3 {
            let st = g_closed.standing(col(i)).unwrap();
            assert_eq!(st.opened(), guide::Openness::Closed);
            assert_eq!(st.average(), 0.0);
            assert_eq!(g_closed.point().value(col(i)), Some(0.0));
        }

        // All openers forced open.
        let forced_open = vec![
            change::Change::new(col(0), bound::Side::Lower, 1),
            change::Change::new(col(1), bound::Side::Lower, 1),
            change::Change::new(col(2), bound::Side::Lower, 1),
        ];
        let (g_open, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, forced_open);
        for i in 0..3 {
            let st = g_open.standing(col(i)).unwrap();
            assert_eq!(st.opened(), guide::Openness::Open);
            assert_eq!(st.average(), 1.0);
            assert_eq!(g_open.point().value(col(i)), Some(1.0));
        }
    }

    #[test]
    fn from_cover_prioritizes_negative_then_zero_then_best_ratio_and_smooth_scores() {
        // op0 covers both d0 and d1 (6 units) at cost 10 -> ratio 10/6 = 1.67
        // op1 covers d0 (3 units) at cost -5 -> negative cost, picked first!
        // op2 covers d1 (3 units) at cost 0 -> zero cost, picked second!
        // op0 is unselected available and gets a smooth score strictly in (0.0, 0.04].
        let prob = simple_covering([10, -5, 0], [0, 0, 0, 0]);
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        let (g, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        assert_eq!(g.standing(col(1)).unwrap().opened(), guide::Openness::Open);
        assert_eq!(g.standing(col(2)).unwrap().opened(), guide::Openness::Open);
        assert_eq!(
            g.standing(col(0)).unwrap().opened(),
            guide::Openness::Closed
        );

        let score0 = g.point().value(col(0)).unwrap();
        assert!(
            score0 > 0.0 && score0 <= 0.04 && score0 < start::Start::THRESHOLD,
            "unselected smooth score out of range: {score0}"
        );
        assert_eq!(g.standing(col(0)).unwrap().average(), score0);
        for i in 3..7 {
            assert_eq!(g.point().value(col(i)), Some(0.0));
        }
    }

    #[test]
    fn from_cover_breaks_ties_deterministically_by_column_id() {
        // op0 covers 6 at cost 6 (ratio 1.0); op1 covers 3 at cost 3 (ratio 1.0);
        // op2 covers 3 at cost 3 (ratio 1.0). On equal ratio, larger coverage (op0) wins,
        // leaving op1 and op2 unselected with op1 ranked strictly above op2 by canonical id!
        let prob = simple_covering([6, 3, 3], [0, 0, 0, 0]);
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        let (g1, t1) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        let (g2, t2) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        assert_eq!(g1, g2);
        assert_eq!(t1, t2);

        assert_eq!(g1.standing(col(0)).unwrap().opened(), guide::Openness::Open);
        assert_eq!(
            g1.standing(col(1)).unwrap().opened(),
            guide::Openness::Closed
        );
        assert_eq!(
            g1.standing(col(2)).unwrap().opened(),
            guide::Openness::Closed
        );
        let s1 = g1.point().value(col(1)).unwrap();
        let s2 = g1.point().value(col(2)).unwrap();
        assert!(s1 > s2 && s2 > 0.0 && s1 <= 0.04);
    }

    #[test]
    fn from_cover_handles_extreme_i64_bounds_and_coefficients_without_overflow() {
        let lim = engine_column::Bounds::LIMIT;
        let mut b = builder::Builder::new();
        // Binary openers 0 and 1; gated cols 2 and 3 at max Bounds::LIMIT with extreme i64 coeffs/costs.
        b.column(
            engine_column::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
        b.column(
            engine_column::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
        b.column(
            engine_column::Bounds::new(0, lim).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
        b.column(
            engine_column::Bounds::new(-lim, lim).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();

        b.row(
            vec![(col(2), 1), (col(0), -lim)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(0)),
        )
        .unwrap();
        // Equal row with i64::MAX coefficients and negative-lower column (tests i128 overflow guards).
        b.row(
            vec![(col(2), i64::MAX), (col(3), i64::MAX)],
            row::Range::Equal(i64::MAX),
            core_row::Origin::Model(core_row::Tag::new(1)),
        )
        .unwrap();
        // Between row with extreme positive coefficients directly on openers.
        b.row(
            vec![(col(0), i64::MAX), (col(1), i64::MAX)],
            row::Range::Between(row::Between::new(i64::MAX / 2, i64::MAX).unwrap()),
            core_row::Origin::Model(core_row::Tag::new(2)),
        )
        .unwrap();

        let obj = b
            .objective(vec![
                (col(0), i64::MAX),
                (col(1), i64::MIN),
                (col(2), i64::MAX),
            ])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        // Also pass extreme Change values and i128 limits to exercise every checked/saturating path.
        let extreme_forced = vec![change::Change::new(col(3), bound::Side::Lower, i64::MIN)];
        let (g_cover, touched_cover) = guide::Guide::from_cover(
            &prob,
            lvl,
            (&[], &[(col(2), i128::MAX)]),
            &openers,
            extreme_forced.clone(),
        );
        assert!(touched_cover > 0);
        assert_eq!(g_cover.point().width(), prob.columns().len());

        let rel = point::Relaxed::new(vec![1.0, 0.5, lim as f64, 0.0]);
        let rc = vec![1e300, -1e300, 1e300, 0.0];
        let (g_rel, touched_rel) =
            guide::Guide::from_relaxed(&prob, lvl, &openers, &rel, Some(&rc), extreme_forced);
        assert!(touched_rel > 0);
        assert_eq!(g_rel.point().width(), prob.columns().len());
    }

    #[test]
    fn from_cover_respects_row_limits_and_shared_gating_capacity() {
        // Opener 0 has a single shared gating row of capacity 2 serving both d0 (need 2) and d1 (need 2).
        // Opener 1 serves d1 with capacity 2. Because op0's shared capacity is 2 (not 4), greedy cover
        // must select BOTH op0 and op1!
        let mut b = builder::Builder::new();
        for _ in 0..2 {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        for _ in 0..3 {
            b.column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        // Shared gating row for op0: x2 + x3 - 2 * y0 <= 0.
        b.row(
            vec![(col(2), 1), (col(3), 1), (col(0), -2)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(0)),
        )
        .unwrap();
        // Gating row for op1: x4 - 2 * y1 <= 0.
        b.row(
            vec![(col(4), 1), (col(1), -2)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(1)),
        )
        .unwrap();
        // Demand rows: d0 = x2 >= 2, d1 = x3 + x4 >= 2.
        let r_d0 = b
            .row(
                vec![(col(2), 1)],
                row::Range::AtLeast(2),
                core_row::Origin::Model(core_row::Tag::new(2)),
            )
            .unwrap();
        b.row(
            vec![(col(3), 1), (col(4), 1)],
            row::Range::AtLeast(2),
            core_row::Origin::Model(core_row::Tag::new(3)),
        )
        .unwrap();
        // Extra row capping x4 when row_limits binds it to 0.
        let r_cap = b
            .row(
                vec![(col(4), 1)],
                row::Range::AtMost(2),
                core_row::Origin::Model(core_row::Tag::new(4)),
            )
            .unwrap();

        let obj = b.objective(vec![(col(0), 1), (col(1), 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        let (g, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        assert_eq!(g.standing(col(0)).unwrap().opened(), guide::Openness::Open);
        assert_eq!(g.standing(col(1)).unwrap().opened(), guide::Openness::Open);

        // When row_limits caps r_cap (x4) at 0, op1 can no longer cover any deficit and stays closed!
        let (g_capped, _) = guide::Guide::from_cover(
            &prob,
            lvl,
            (&[(r_d0, 2), (r_cap, 0)], &[]),
            &openers,
            Vec::new(),
        );
        assert_eq!(
            g_capped.standing(col(0)).unwrap().opened(),
            guide::Openness::Open
        );
        assert_eq!(
            g_capped.standing(col(1)).unwrap().opened(),
            guide::Openness::Closed
        );
    }

    #[test]
    fn from_cover_handles_self_and_cross_indicators_and_direct_opener_cover() {
        // Opener 0 gates x2 (for d0), but an indicator record (op0 -> x2) forbids x2 when op0 opens!
        // Opener 1 gates x3 (for d0) and also appears directly in d1 (op1 + op2 >= 1).
        // Opener 2 is cheaper directly for d1, while op1 covers both d0 (via x3) and d1 (directly).
        let mut b = builder::Builder::new();
        for _ in 0..3 {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        for _ in 0..2 {
            b.column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        b.row(
            vec![(col(3), 1), (col(0), -3)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(0)),
        )
        .unwrap();
        b.row(
            vec![(col(4), 1), (col(1), -3)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(1)),
        )
        .unwrap();
        // Self-forbidding indicator: op0 >= 1 => col(3) <= 0.
        let stated = b
            .row(
                vec![(col(3), 1), (col(0), 3)],
                row::Range::AtMost(3),
                core_row::Origin::Model(core_row::Tag::new(2)),
            )
            .unwrap();
        b.indicator(col(0), col(3), stated).unwrap();
        // Demand rows: d0 via gated cols (x3 + x4 >= 2), d1 directly via openers (op1 + op2 >= 1).
        b.row(
            vec![(col(3), 1), (col(4), 1)],
            row::Range::AtLeast(2),
            core_row::Origin::Model(core_row::Tag::new(3)),
        )
        .unwrap();
        b.row(
            vec![(col(1), 1), (col(2), 1)],
            row::Range::AtLeast(1),
            core_row::Origin::Model(core_row::Tag::new(4)),
        )
        .unwrap();
        // Make op0 very cheap (cost 1) vs op1 (cost 10) to verify op0 is NOT picked (self-forbidden!).
        let obj = b
            .objective(vec![(col(0), 1), (col(1), 10), (col(2), 5)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        let (g, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        // op0 cannot actually cover d0 due to self-forbidding indicator, so op1 opens (covering both
        // d0 via x4 and d1 directly!) and op0 stays closed.
        assert_eq!(
            g.standing(col(0)).unwrap().opened(),
            guide::Openness::Closed
        );
        assert_eq!(g.standing(col(1)).unwrap().opened(), guide::Openness::Open);

        // Conflicting forced changes (Lower(1) and Upper(0) on op1) keep op1 closed cleanly.
        let conflicting = vec![
            change::Change::new(col(1), bound::Side::Lower, 1),
            change::Change::new(col(1), bound::Side::Upper, 0),
        ];
        let (g_conf, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, conflicting);
        assert_eq!(
            g_conf.standing(col(1)).unwrap().opened(),
            guide::Openness::Closed
        );
    }

    #[test]
    fn compare_cover_candidates_is_strict_total_order_across_i128_overflow() {
        // Exact counterexample that broke transitivity under an f64 overflow fallback:
        // A = (10^20, 10^20, col 2), B = (10^20 + 1, 10^20, col 1), C = (1, 1, col 0).
        let ten_20: i128 = 100_000_000_000_000_000_000;
        let items = [
            (ten_20, ten_20, col(2)),
            (ten_20 + 1, ten_20, col(1)),
            (1, 1, col(0)),
            (i128::MAX, i128::MAX, col(3)),
            (i128::MAX, i128::MAX - 1, col(4)),
            (i128::MAX - 1, i128::MAX, col(5)),
            (0, ten_20, col(6)),
            (-5, 1, col(7)),
        ];

        // Verify reflexivity, antisymmetry, and transitivity across every triple.
        for &a in &items {
            assert_eq!(
                score::compare_cover_candidates(a.0, a.1, a.2, a.0, a.1, a.2),
                Ordering::Equal
            );
            for &b in &items {
                let ab = score::compare_cover_candidates(a.0, a.1, a.2, b.0, b.1, b.2);
                let ba = score::compare_cover_candidates(b.0, b.1, b.2, a.0, a.1, a.2);
                assert_eq!(ab, ba.reverse());
                for &c in &items {
                    let bc = score::compare_cover_candidates(b.0, b.1, b.2, c.0, c.1, c.2);
                    let ac = score::compare_cover_candidates(a.0, a.1, a.2, c.0, c.1, c.2);
                    if ab != Ordering::Greater && bc != Ordering::Greater {
                        assert_ne!(
                            ac,
                            Ordering::Greater,
                            "transitivity broken for {a:?}, {b:?}, {c:?}"
                        );
                    }
                }
            }
        }

        // Exact order for the A, B, C triple: A < C < B.
        assert_eq!(
            score::compare_cover_candidates(ten_20, ten_20, col(2), 1, 1, col(0)),
            Ordering::Less
        );
        assert_eq!(
            score::compare_cover_candidates(1, 1, col(0), ten_20 + 1, ten_20, col(1)),
            Ordering::Less
        );
        assert_eq!(
            score::compare_cover_candidates(ten_20, ten_20, col(2), ten_20 + 1, ten_20, col(1)),
            Ordering::Less
        );

        let mut sorted = items.to_vec();
        sorted.sort_by(|a, b| score::compare_cover_candidates(a.0, a.1, a.2, b.0, b.1, b.2));
        let mut rev_sorted = items.to_vec();
        rev_sorted.reverse();
        rev_sorted.sort_by(|a, b| score::compare_cover_candidates(a.0, a.1, a.2, b.0, b.1, b.2));
        assert_eq!(sorted, rev_sorted);
    }

    #[test]
    fn from_relaxed_aligns_forced_bounds_and_canonicalizes_negative_zero() {
        let prob = simple_covering([1, 1, 1], [0, 0, 0, 0]);
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        // col(0) is -0.0 (must become +0.0); col(1) is 0.0 forced open (must become 1.0);
        // col(2) is 0.9 forced closed (must become 0.0).
        let rel = point::Relaxed::new(vec![-0.0, 0.0, 0.9, -0.0, 0.0, 0.0, 0.0]);
        let forced = vec![
            change::Change::new(col(1), bound::Side::Lower, 1),
            change::Change::new(col(2), bound::Side::Upper, 0),
        ];
        let (g, _) = guide::Guide::from_relaxed(&prob, lvl, &openers, &rel, None, forced);

        let p0 = g.point().value(col(0)).unwrap();
        assert_eq!(p0, 0.0);
        assert!(!p0.is_sign_negative(), "negative zero leaked in point[0]");
        let avg0 = g.standing(col(0)).unwrap().average();
        assert_eq!(avg0, 0.0);
        assert!(!avg0.is_sign_negative(), "negative zero leaked in avg[0]");
        assert!(!g.point().value(col(3)).unwrap().is_sign_negative());

        assert_eq!(g.standing(col(1)).unwrap().opened(), guide::Openness::Open);
        assert_eq!(g.standing(col(1)).unwrap().average(), 1.0);
        assert_eq!(g.point().value(col(1)), Some(1.0));

        assert_eq!(
            g.standing(col(2)).unwrap().opened(),
            guide::Openness::Closed
        );
        assert_eq!(g.standing(col(2)).unwrap().average(), 0.0);
        assert_eq!(g.point().value(col(2)), Some(0.0));
    }

    #[test]
    fn from_cover_enforces_opener_targeting_forward_and_reverse_indicators() {
        // Openers 0..=5; gated columns 6..=11; auxiliary binary column 12 (forced open).
        // - op0 -> op1 (forward indicator: selecting cheap op0 forbids op1)
        // - op2 -> op0 (reverse indicator: selecting op0 forbids op2)
        // - col(12) -> op3 (forced-open forward indicator: forced col(12) forbids op3)
        // - op4 -> col(12) (forced-open reverse indicator: forced col(12) forbids op4)
        // - op5 is clean fallback for the remaining demand.
        let mut b = builder::Builder::new();
        for _ in 0..6 {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        for _ in 0..6 {
            b.column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        b.column(
            engine_column::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
        let mut t = 0_u32;
        let mut add = |b: &mut builder::Builder, terms: Vec<(column::Id, i64)>, r: row::Range| {
            let id = b
                .row(terms, r, core_row::Origin::Model(core_row::Tag::new(t)))
                .unwrap();
            t += 1;
            id
        };
        for i in 0..6_u32 {
            add(
                &mut b,
                vec![(col(6 + i), 1), (col(i), -2)],
                row::Range::AtMost(0),
            );
        }
        // d0 served only by op0 (x6 >= 2).
        add(&mut b, vec![(col(6), 1)], row::Range::AtLeast(2));
        // d1 served by op1, op2, op3, op4, op5.
        add(
            &mut b,
            vec![
                (col(7), 1),
                (col(8), 1),
                (col(9), 1),
                (col(10), 1),
                (col(11), 1),
            ],
            row::Range::AtLeast(2),
        );
        // Forward indicator: op0 >= 1 => op1 <= 0.
        let r_fwd = add(
            &mut b,
            vec![(col(0), 1), (col(1), 1)],
            row::Range::AtMost(1),
        );
        b.indicator(col(0), col(1), r_fwd).unwrap();
        // Reverse indicator: op2 >= 1 => op0 <= 0.
        let r_rev = add(
            &mut b,
            vec![(col(2), 1), (col(0), 1)],
            row::Range::AtMost(1),
        );
        b.indicator(col(2), col(0), r_rev).unwrap();
        // Forced-open forward indicator: col(12) >= 1 => op3 <= 0.
        let r_ffwd = add(
            &mut b,
            vec![(col(12), 1), (col(3), 1)],
            row::Range::AtMost(1),
        );
        b.indicator(col(12), col(3), r_ffwd).unwrap();
        // Forced-open reverse indicator: op4 >= 1 => col(12) <= 0.
        let r_frev = add(
            &mut b,
            vec![(col(4), 1), (col(12), 1)],
            row::Range::AtMost(1),
        );
        b.indicator(col(4), col(12), r_frev).unwrap();

        // Costs: op0=1 (picked first for d0), op1..=4 cheap (2..=5) but all forbidden, op5=50.
        let obj = b
            .objective(vec![
                (col(0), 1),
                (col(1), 2),
                (col(2), 3),
                (col(3), 4),
                (col(4), 5),
                (col(5), 50),
            ])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        let forced = vec![change::Change::new(col(12), bound::Side::Lower, 1)];
        let (g, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, forced);
        assert_eq!(g.standing(col(0)).unwrap().opened(), guide::Openness::Open);
        assert_eq!(g.standing(col(5)).unwrap().opened(), guide::Openness::Open);
        for forbidden_op in [1_u32, 2, 3, 4] {
            let st = g.standing(col(forbidden_op)).unwrap();
            assert_eq!(
                st.opened(),
                guide::Openness::Closed,
                "opener {forbidden_op} must stay closed"
            );
            assert_eq!(
                st.average(),
                0.0,
                "forbidden opener {forbidden_op} must have zero score"
            );
            assert_eq!(g.point().value(col(forbidden_op)), Some(0.0));
        }
    }

    #[test]
    fn from_cover_accounts_for_shared_gate_lower_bounds_and_negative_row_limits() {
        // Shared gating row: x2 + x3 + x4 - 4*y0 <= 0.
        // x4 has no deficit rows, but is forced to >= 2 via `forced`, consuming 2 of y0's 4 room!
        // x2 serves d0 (need 2), x3 serves d1 (need 2), and y1 gates x5 serving d1 (need 2).
        // With x4 >= 2 consuming 2 units of y0's shared gate, y0 only has room 2 left and cannot cover
        // both d0 and d1, so BOTH y0 and y1 must open.
        let mut b = builder::Builder::new();
        for _ in 0..2 {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        for _ in 0..4 {
            b.column(
                engine_column::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        let r_shared = b
            .row(
                vec![(col(2), 1), (col(3), 1), (col(4), 1), (col(0), -4)],
                row::Range::AtMost(0),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        b.row(
            vec![(col(5), 1), (col(1), -4)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(1)),
        )
        .unwrap();
        b.row(
            vec![(col(2), 1)],
            row::Range::AtLeast(2),
            core_row::Origin::Model(core_row::Tag::new(2)),
        )
        .unwrap();
        b.row(
            vec![(col(3), 1), (col(5), 1)],
            row::Range::AtLeast(2),
            core_row::Origin::Model(core_row::Tag::new(3)),
        )
        .unwrap();
        let obj = b.objective(vec![(col(0), 1), (col(1), 10)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        // Without forced lower bound or negative row limit, y0 alone covers both d0 and d1.
        let (g_free, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        assert_eq!(
            g_free.standing(col(0)).unwrap().opened(),
            guide::Openness::Open
        );
        assert_eq!(
            g_free.standing(col(1)).unwrap().opened(),
            guide::Openness::Closed
        );

        // With x4 >= 2 forced, y0's remaining room is 4 - 2 = 2, so y1 must also open.
        let forced = vec![change::Change::new(col(4), bound::Side::Lower, 2)];
        let (g_forced, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, forced);
        assert_eq!(
            g_forced.standing(col(0)).unwrap().opened(),
            guide::Openness::Open
        );
        assert_eq!(
            g_forced.standing(col(1)).unwrap().opened(),
            guide::Openness::Open
        );

        // With negative row limit on r_shared (-2), y0's room is 4 - 2 = 2, so y1 must also open.
        let (g_lim, _) =
            guide::Guide::from_cover(&prob, lvl, (&[(r_shared, -2)], &[]), &openers, Vec::new());
        assert_eq!(
            g_lim.standing(col(0)).unwrap().opened(),
            guide::Openness::Open
        );
        assert_eq!(
            g_lim.standing(col(1)).unwrap().opened(),
            guide::Openness::Open
        );
    }

    #[test]
    fn from_cover_handles_negated_at_most_covering_and_zero_cost_selected_saving() {
        // Negated covering constraint: -x2 - x3 <= -3 (AtMost(-3)).
        // op0 gates x2 (cost 0) and also gates unused negative-cost x4 (cost -100, no deficit rows).
        // Because op0 covers the negated AtMost deficit with zero-cost x2, op0 opens and its saving
        // must be opener_cost + 0 (not opener_cost + neg_potential = opener_cost - 400)!
        let mut b = builder::Builder::new();
        for _ in 0..2 {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        for _ in 0..3 {
            b.column(
                engine_column::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        b.row(
            vec![(col(2), 1), (col(0), -4)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(0)),
        )
        .unwrap();
        b.row(
            vec![(col(4), 1), (col(0), -4)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(1)),
        )
        .unwrap();
        b.row(
            vec![(col(3), 1), (col(1), -4)],
            row::Range::AtMost(0),
            core_row::Origin::Model(core_row::Tag::new(2)),
        )
        .unwrap();
        // Negated covering row: -x2 - x3 <= -3.
        b.row(
            vec![(col(2), -1), (col(3), -1)],
            row::Range::AtMost(-3),
            core_row::Origin::Model(core_row::Tag::new(3)),
        )
        .unwrap();

        let obj = b
            .objective(vec![(col(0), 5), (col(1), 50), (col(4), -100)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        let (g, _) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        let st0 = g.standing(col(0)).unwrap();
        assert_eq!(st0.opened(), guide::Openness::Open);
        assert_eq!(
            st0.saving(),
            5,
            "selected opener covering with zero-cost gated col should not fall back to neg_potential"
        );
        assert_eq!(
            g.standing(col(1)).unwrap().opened(),
            guide::Openness::Closed
        );
    }

    #[test]
    fn from_cover_dense_500x1000_is_bounded_and_deterministic() {
        // Dense 500-opener x 1,000-row covering instance exercising the deterministic entries-touched cap.
        const NUM_OPENERS: usize = 500;
        const NUM_ROWS: usize = 1_000;

        let mut b = builder::Builder::new();
        for _ in 0..NUM_OPENERS {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        for _ in 0..NUM_OPENERS {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        }
        let mut tag_id = 0_u32;
        for op in 0..NUM_OPENERS {
            b.row(
                vec![(col((NUM_OPENERS + op) as u32), 1), (col(op as u32), -1)],
                row::Range::AtMost(0),
                core_row::Origin::Model(core_row::Tag::new(tag_id)),
            )
            .unwrap();
            tag_id += 1;
        }
        // Each of the 1,000 rows includes 100 gated columns (100,000 nonzeros) with demand 50.
        for r in 0..NUM_ROWS {
            let start = (r * 7) % NUM_OPENERS;
            let terms: Vec<(column::Id, i64)> = (0..100)
                .map(|k| (col((NUM_OPENERS + (start + k) % NUM_OPENERS) as u32), 1))
                .collect();
            b.row(
                terms,
                row::Range::AtLeast(50),
                core_row::Origin::Model(core_row::Tag::new(tag_id)),
            )
            .unwrap();
            tag_id += 1;
        }
        let obj_terms: Vec<(column::Id, i64)> = (0..NUM_OPENERS)
            .map(|op| (col(op as u32), (op as i64 % 37) + 1))
            .collect();
        let obj = b.objective(obj_terms).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();
        let openers = coverdrop::CoverDrop::openers(&prob, &[]);
        let lvl = level::Id::new(0);

        let (g1, t1) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        let (g2, t2) = guide::Guide::from_cover(&prob, lvl, (&[], &[]), &openers, Vec::new());
        assert_eq!(g1, g2);
        assert_eq!(t1, t2);
        assert!(
            t1 > 100_000,
            "touched should reflect dense setup and greedy work: {t1}"
        );
        assert!(
            t1 < 20_000_000,
            "work cap failed to bound dense greedy work: {t1}"
        );
        let opened = g1
            .standings()
            .values()
            .filter(|st| st.opened() == guide::Openness::Open)
            .count();
        assert!(
            opened > 0,
            "expected at least one opener selected on dense cover"
        );
    }
}

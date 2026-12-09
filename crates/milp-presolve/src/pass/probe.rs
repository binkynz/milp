//! Deterministic binary variable probing pass with indicator activation and disjunctive
//! covering refutation.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - P. Bonami, A. Lodi, A. Tramontani, S. Wiese (2015). On mathematical programming with
//!   indicator constraints. Mathematical Programming 151(1):191-223.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};

use crate::clique;
use crate::clique::graph;
use crate::implied;
use crate::outcome;
use crate::pass::indicator as pass_indicator;
use crate::record;
use crate::replay::probe as replay_probe;
use crate::scheduler;
use crate::working;
use crate::working::{probe as working_probe, rewrite, row as working_row, strengthen};

const MAX_PROBE_COLUMNS: usize = 512;
const PROBE_BRANCH_STEP_CAP: u64 = 512;
const REPLAY_PROBE_STEP_CAP: u64 = 1_024;
const MAX_PROBE_WORK: u64 = 128_000;
const MAX_PROBE_ROW_LEN: usize = 1_024;
const MAX_DISJ_CARD_LEN: usize = 1_024;
const MAX_DISJ_CHAIN_STEPS: usize = 64;
const MAX_INDICATOR_PRIORITY_COUNT: usize = 64;
const MAX_BIG_M_SWITCH_COUNT: usize = 16;

/// Outcome of probing a single binary branch value in [`ProbeObservation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeBranchVerdict {
    Feasible,
    Infeasible,
}

/// Single bound tightening implied by fixing a binary probe branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbeImplication {
    pub(crate) column: u32,
    pub(crate) side: domain::Side,
    pub(crate) value: i64,
}

/// One learned branch deduction collected during probing for [`milp_lp::structure::Structure`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProbeObservation {
    pub(crate) column: u32,
    pub(crate) value: i64,
    pub(crate) verdict: ProbeBranchVerdict,
    pub(crate) implied: Vec<ProbeImplication>,
}

/// Output summary from one probing sweep: learned implications and structured deductions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProbeReport {
    pub(crate) observations: Vec<ProbeObservation>,
}

/// Read-only working state view passed from replay verification helpers.
#[derive(Clone, Copy)]
pub(crate) struct ReplayView<'a> {
    pub(crate) rows: &'a [working_row::Row],
    pub(crate) by_column: &'a [Vec<(u32, i64)>],
    pub(crate) boxes: &'a [domain::Bounds],
    pub(crate) opens: &'a [working_row::Open],
    pub(crate) kinds: &'a [column::Integrality],
    pub(crate) indicators: &'a [working::WorkingIndicator],
}

/// Pre-indexed live `WorkingIndicator` triggers by literal column slot.
struct IndicatorIndex {
    by_literal: Vec<Vec<(u32, u32)>>,
    already_active: Vec<(u32, u32)>,
    is_forced_col: Vec<bool>,
    big_m_switches: Vec<bool>,
    live_count: usize,
    has_big_m_switches: bool,
}

impl IndicatorIndex {
    fn build(
        rows: &[working_row::Row],
        (boxes, opens, kinds): (
            &[domain::Bounds],
            &[working_row::Open],
            &[column::Integrality],
        ),
        indicators: &[working::WorkingIndicator],
        is_eliminated: impl Fn(u32) -> bool,
    ) -> Self {
        let num_cols = boxes.len();
        let mut by_literal = vec![Vec::new(); num_cols];
        let mut already_active = Vec::new();
        let mut is_forced_col = vec![false; num_cols];
        let mut big_m_switches = vec![false; num_cols];
        let mut live_count = 0_usize;
        let mut has_big_m_switches = false;

        for &ind in indicators {
            if ind.liveness != working_row::Liveness::Live
                || is_eliminated(ind.literal)
                || is_eliminated(ind.forced)
            {
                continue;
            }
            let (Ok(lit_idx), Ok(forced_idx), Ok(row_idx)) = (
                usize::try_from(ind.literal),
                usize::try_from(ind.forced),
                usize::try_from(ind.row),
            ) else {
                continue;
            };
            if rows
                .get(row_idx)
                .is_none_or(|r| r.liveness() != working_row::Liveness::Live)
            {
                continue;
            }
            if let Some(bucket) = by_literal.get_mut(lit_idx) {
                bucket.push((ind.forced, ind.row));
            }
            if let Some(flag) = is_forced_col.get_mut(forced_idx) {
                *flag = true;
            }
            live_count = live_count.saturating_add(1);
            if opens.get(lit_idx).is_some_and(|o| o.both_bounded())
                && boxes
                    .get(lit_idx)
                    .is_some_and(|b| b.is_fixed() && b.lower() == 1)
            {
                already_active.push((ind.forced, ind.row));
            }
        }
        for bucket in &mut by_literal {
            bucket.sort_unstable();
            bucket.dedup();
        }
        already_active.sort_unstable();
        already_active.dedup();

        let mut trial_boxes: Vec<domain::Bounds> = Vec::new();
        let mut trial_opens: Vec<working_row::Open> = Vec::new();
        let mut big_m_switch_count = 0_usize;
        for (row_idx, listed) in rows.iter().enumerate() {
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
                || listed.terms().len() < 3
                || listed.terms().len() > MAX_PROBE_ROW_LEN
            {
                continue;
            }
            let Some(row_slot) = u32::try_from(row_idx).ok() else {
                break;
            };
            if let Some(switch_slot) = detect_row_big_m_switch(
                row_slot,
                listed,
                (boxes, opens, kinds),
                &is_eliminated,
                &mut trial_boxes,
                &mut trial_opens,
            ) && let Ok(sw_idx) = usize::try_from(switch_slot)
                && let Some(flag) = big_m_switches.get_mut(sw_idx)
                && !*flag
            {
                *flag = true;
                has_big_m_switches = true;
                big_m_switch_count = big_m_switch_count.saturating_add(1);
                if big_m_switch_count > MAX_BIG_M_SWITCH_COUNT {
                    big_m_switches.fill(false);
                    has_big_m_switches = false;
                    break;
                }
            }
        }

        Self {
            by_literal,
            already_active,
            is_forced_col,
            big_m_switches,
            live_count,
            has_big_m_switches,
        }
    }

    fn by_literal(&self, col_slot: u32) -> &[(u32, u32)] {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.by_literal.get(idx))
            .map_or(&[], Vec::as_slice)
    }

    fn is_forced(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.is_forced_col.get(idx).copied())
            .unwrap_or(false)
    }

    fn is_big_m_switch(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.big_m_switches.get(idx).copied())
            .unwrap_or(false)
    }
}

fn detect_row_big_m_switch(
    row_slot: u32,
    listed: &working_row::Row,
    (boxes, opens, kinds): (
        &[domain::Bounds],
        &[working_row::Open],
        &[column::Integrality],
    ),
    is_eliminated: &impl Fn(u32) -> bool,
    trial_boxes: &mut Vec<domain::Bounds>,
    trial_opens: &mut Vec<working_row::Open>,
) -> Option<u32> {
    if listed.lower().is_some() == listed.upper().is_some() {
        return None;
    }
    let mut unfixed_unit_count = 0_usize;
    let mut top1_slot = 0_u32;
    let mut top1_abs = 0_u128;
    let mut second_abs = 0_u128;
    let mut pos_count = 0_usize;
    let mut pos_slot = 0_u32;
    let mut neg_count = 0_usize;
    let mut neg_slot = 0_u32;

    for &(slot, coeff) in listed.terms() {
        if coeff == 0 {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let (&b, &o) = (boxes.get(idx)?, opens.get(idx)?);
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        if is_eliminated(slot)
            || !strengthen::RowMath::is_unit_span_integer(idx, boxes, opens, kinds)
        {
            return None;
        }
        unfixed_unit_count = unfixed_unit_count.saturating_add(1);
        let mag = i128::from(coeff).unsigned_abs();
        if mag > top1_abs {
            second_abs = top1_abs;
            top1_abs = mag;
            top1_slot = slot;
        } else if mag > second_abs {
            second_abs = mag;
        }
        if coeff > 0 {
            pos_count = pos_count.saturating_add(1);
            pos_slot = slot;
        } else {
            neg_count = neg_count.saturating_add(1);
            neg_slot = slot;
        }
    }

    if unfixed_unit_count < 3 {
        return None;
    }
    let cand_slot = if top1_abs > second_abs {
        top1_slot
    } else if neg_count == 1 && pos_count >= 2 {
        neg_slot
    } else if pos_count == 1 && neg_count >= 2 {
        pos_slot
    } else {
        return None;
    };

    if has_duplicate_slots(listed.terms())
        || extract_probe_at_most_one(row_slot, listed, boxes, opens, kinds).is_some()
    {
        return None;
    }

    let cand_idx = usize::try_from(cand_slot).ok()?;
    let (&cand_bounds, &cand_open) = (boxes.get(cand_idx)?, opens.get(cand_idx)?);
    if trial_boxes.is_empty() {
        trial_boxes.extend_from_slice(boxes);
        trial_opens.extend_from_slice(opens);
    }

    let lo_val = cand_bounds.lower();
    let hi_val = cand_bounds.upper();
    let set_trial =
        |tb: &mut Vec<domain::Bounds>, to: &mut Vec<working_row::Open>, v: i64| -> bool {
            let Ok(fixed_b) = domain::Bounds::fixed(v) else {
                return false;
            };
            if let Some(dst) = tb.get_mut(cand_idx) {
                *dst = fixed_b;
            }
            if let Some(dst) = to.get_mut(cand_idx) {
                *dst = working_row::Open::new(
                    working_row::SideFreedom::Bounded,
                    working_row::SideFreedom::Bounded,
                );
            }
            true
        };
    let is_redundant = |tb: &[domain::Bounds], to: &[working_row::Open]| -> bool {
        let Some(span) = working_row::Span::over(listed.terms(), tb, to) else {
            return false;
        };
        let (open_lo, open_hi) = span.open();
        let lo_ok = listed
            .lower()
            .is_none_or(|lo| open_lo == 0 && span.least() >= lo);
        let hi_ok = listed
            .upper()
            .is_none_or(|hi| open_hi == 0 && span.most() <= hi);
        lo_ok && hi_ok
    };

    let lo_amo = set_trial(trial_boxes, trial_opens, lo_val)
        && extract_probe_at_most_one(row_slot, listed, trial_boxes, trial_opens, kinds).is_some();
    let hi_amo = set_trial(trial_boxes, trial_opens, hi_val)
        && extract_probe_at_most_one(row_slot, listed, trial_boxes, trial_opens, kinds).is_some();
    let matched = if lo_amo && !hi_amo {
        set_trial(trial_boxes, trial_opens, hi_val) && is_redundant(trial_boxes, trial_opens)
    } else if hi_amo && !lo_amo {
        set_trial(trial_boxes, trial_opens, lo_val) && is_redundant(trial_boxes, trial_opens)
    } else {
        false
    };
    if let Some(dst) = trial_boxes.get_mut(cand_idx) {
        *dst = cand_bounds;
    }
    if let Some(dst) = trial_opens.get_mut(cand_idx) {
        *dst = cand_open;
    }

    matched.then_some(cand_slot)
}

#[derive(Clone, Copy)]
struct ActiveTightening {
    col_slot: u32,
    lo: Option<i128>,
    hi: Option<i128>,
}

type BranchDelta = (u32, domain::Bounds, working_row::Open);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ProbeCandidate {
    prio: Reverse<u8>,
    deg: Reverse<usize>,
    col_slot: u32,
}

struct ProbeModel<'a> {
    rows: &'a [working_row::Row],
    by_column: &'a [Vec<(u32, i64)>],
    base_boxes: &'a [domain::Bounds],
    base_opens: &'a [working_row::Open],
    kinds: &'a [column::Integrality],
    indicators: &'a IndicatorIndex,
    implications: Option<&'a graph::ImplicationGraph>,
}

impl<'a> ProbeModel<'a> {
    fn base_column_view(&self) -> working_row::ColumnView<'a> {
        working_row::ColumnView::new(self.base_boxes, self.base_opens, self.kinds)
    }
}

#[derive(Clone, Copy, Default)]
struct ColDisjSummary {
    best_lo: Option<(i128, usize)>,
    second_lo: Option<i128>,
    best_hi: Option<(i128, usize)>,
    second_hi: Option<i128>,
}

impl ColDisjSummary {
    fn record_lower(&mut self, val: i128, m: usize) {
        match self.best_lo {
            None => self.best_lo = Some((val, m)),
            Some((cur_v, cur_m)) => {
                if m == cur_m {
                    if val > cur_v {
                        self.best_lo = Some((val, m));
                    }
                } else if val > cur_v {
                    self.second_lo = Some(cur_v);
                    self.best_lo = Some((val, m));
                } else {
                    self.second_lo = Some(self.second_lo.map_or(val, |s| s.max(val)));
                }
            }
        }
    }

    fn record_upper(&mut self, val: i128, m: usize) {
        match self.best_hi {
            None => self.best_hi = Some((val, m)),
            Some((cur_v, cur_m)) => {
                if m == cur_m {
                    if val < cur_v {
                        self.best_hi = Some((val, m));
                    }
                } else if val < cur_v {
                    self.second_hi = Some(cur_v);
                    self.best_hi = Some((val, m));
                } else {
                    self.second_hi = Some(self.second_hi.map_or(val, |s| s.min(val)));
                }
            }
        }
    }

    fn lower_without(&self, j: usize) -> Option<i128> {
        match self.best_lo {
            Some((_, owner)) if owner == j => self.second_lo,
            Some((v, _)) => Some(v),
            None => None,
        }
    }

    fn upper_without(&self, j: usize) -> Option<i128> {
        match self.best_hi {
            Some((_, owner)) if owner == j => self.second_hi,
            Some((v, _)) => Some(v),
            None => None,
        }
    }
}

struct DisjunctiveScratch {
    m_stamp: Vec<u32>,
    cur_m_stamp: u32,
    m_lo: Vec<Option<i128>>,
    m_hi: Vec<Option<i128>>,
    m_touched: Vec<u32>,
    m_queued: Vec<u32>,
    m_queue: Vec<u32>,
    col_summary_idx: Vec<u32>,
    col_touched: Vec<u32>,
    col_summaries: Vec<ColDisjSummary>,
    col_crossed: Vec<u8>,
    row_stamp: Vec<u32>,
    cur_row_stamp: u32,
    touched_rows: Vec<u32>,
    r_j_stamp: Vec<u32>,
    cur_rj_stamp: u32,
    r_delta_least: Vec<i128>,
    r_delta_open_least: Vec<i32>,
    r_delta_most: Vec<i128>,
    r_delta_open_most: Vec<i32>,
    r_j_overflow: Vec<u8>,
    r_touched_j: Vec<usize>,
    inactive_self_infeasible: Vec<bool>,
    active_self_infeasible: Vec<bool>,
    survives_crossed_count: Vec<usize>,
    bad_delta: Vec<isize>,
    active_tightenings: Vec<Vec<ActiveTightening>>,
}

impl DisjunctiveScratch {
    fn new(num_cols: usize, num_rows: usize) -> Self {
        Self {
            m_stamp: vec![0; num_cols],
            cur_m_stamp: 0,
            m_lo: vec![None; num_cols],
            m_hi: vec![None; num_cols],
            m_touched: Vec::new(),
            m_queued: vec![0; num_cols],
            m_queue: Vec::new(),
            col_summary_idx: vec![u32::MAX; num_cols],
            col_touched: Vec::new(),
            col_summaries: Vec::new(),
            col_crossed: Vec::new(),
            row_stamp: vec![0; num_rows],
            cur_row_stamp: 0,
            touched_rows: Vec::new(),
            r_j_stamp: Vec::new(),
            cur_rj_stamp: 0,
            r_delta_least: Vec::new(),
            r_delta_open_least: Vec::new(),
            r_delta_most: Vec::new(),
            r_delta_open_most: Vec::new(),
            r_j_overflow: Vec::new(),
            r_touched_j: Vec::new(),
            inactive_self_infeasible: Vec::new(),
            active_self_infeasible: Vec::new(),
            survives_crossed_count: Vec::new(),
            bad_delta: Vec::new(),
            active_tightenings: Vec::new(),
        }
    }

    fn next_m_stamp(&mut self) -> u32 {
        if self.cur_m_stamp >= u32::MAX - 2 {
            self.m_stamp.fill(0);
            self.m_queued.fill(0);
            self.cur_m_stamp = 0;
        }
        self.cur_m_stamp = self.cur_m_stamp.saturating_add(1);
        self.m_touched.clear();
        self.m_queue.clear();

        self.cur_m_stamp
    }

    fn next_row_stamp(&mut self) -> u32 {
        if self.cur_row_stamp >= u32::MAX - 2 {
            self.row_stamp.fill(0);
            self.cur_row_stamp = 0;
        }
        self.cur_row_stamp = self.cur_row_stamp.saturating_add(1);
        self.touched_rows.clear();

        self.cur_row_stamp
    }

    fn prepare_k(&mut self, k: usize) {
        self.inactive_self_infeasible.clear();
        self.inactive_self_infeasible.resize(k, false);
        self.active_self_infeasible.clear();
        self.active_self_infeasible.resize(k, false);
        self.survives_crossed_count.clear();
        self.survives_crossed_count.resize(k, 0);
        self.bad_delta.clear();
        self.bad_delta.resize(k, 0);
        for v in &mut self.active_tightenings {
            v.clear();
        }
        if self.active_tightenings.len() < k {
            self.active_tightenings.resize_with(k, Vec::new);
        }
        if self.r_j_stamp.len() < k {
            self.r_j_stamp.resize(k, 0);
            self.r_delta_least.resize(k, 0);
            self.r_delta_open_least.resize(k, 0);
            self.r_delta_most.resize(k, 0);
            self.r_delta_open_most.resize(k, 0);
            self.r_j_overflow.resize(k, 0);
        }
        self.col_summaries.clear();
        self.col_crossed.clear();
    }

    fn reset_col_summaries(&mut self) {
        for &slot in &self.col_touched {
            if let Ok(idx) = usize::try_from(slot)
                && let Some(dst) = self.col_summary_idx.get_mut(idx)
            {
                *dst = u32::MAX;
            }
        }
        self.col_touched.clear();
        self.col_summaries.clear();
        self.col_crossed.clear();
    }

    fn next_rj_stamp(&mut self) -> u32 {
        if self.cur_rj_stamp >= u32::MAX - 2 {
            self.r_j_stamp.fill(0);
            self.cur_rj_stamp = 0;
        }
        self.cur_rj_stamp = self.cur_rj_stamp.saturating_add(1);
        self.r_touched_j.clear();

        self.cur_rj_stamp
    }
}

struct ProbeScratch {
    boxes: Vec<domain::Bounds>,
    opens: Vec<working_row::Open>,
    changed_mark: Vec<u8>,
    changed_list: Vec<u32>,
    dirty_mark: Vec<u8>,
    dirty_heap: BinaryHeap<Reverse<u32>>,
    impl_queued: Vec<u8>,
    impl_marked: Vec<u32>,
    impl_queue: Vec<u32>,
    indicator_activated: bool,
    disj: DisjunctiveScratch,
}

impl ProbeScratch {
    fn from_base(
        base_boxes: &[domain::Bounds],
        base_opens: &[working_row::Open],
        num_rows: usize,
    ) -> Self {
        let n = base_boxes.len();
        Self {
            boxes: base_boxes.to_vec(),
            opens: base_opens.to_vec(),
            changed_mark: vec![0; n],
            changed_list: Vec::new(),
            dirty_mark: vec![0; num_rows],
            dirty_heap: BinaryHeap::new(),
            impl_queued: vec![0; n],
            impl_marked: Vec::new(),
            impl_queue: Vec::new(),
            indicator_activated: false,
            disj: DisjunctiveScratch::new(n, num_rows),
        }
    }

    fn mark_changed(&mut self, slot: u32) {
        let Ok(idx) = usize::try_from(slot) else {
            return;
        };
        if let Some(flag) = self.changed_mark.get_mut(idx)
            && *flag == 0
        {
            *flag = 1;
            self.changed_list.push(slot);
        }
    }

    fn push_impl_col(&mut self, slot: u32) {
        let Ok(idx) = usize::try_from(slot) else {
            return;
        };
        if let Some(flag) = self.impl_queued.get_mut(idx)
            && *flag == 0
        {
            *flag = 1;
            self.impl_marked.push(slot);
            self.impl_queue.push(slot);
        }
    }

    fn push_dirty_row(&mut self, row_slot: u32) {
        let Ok(idx) = usize::try_from(row_slot) else {
            return;
        };
        if idx >= self.dirty_mark.len() {
            self.dirty_mark.resize(idx.saturating_add(1), 0);
        }
        if let Some(flag) = self.dirty_mark.get_mut(idx)
            && *flag == 0
        {
            *flag = 1;
            self.dirty_heap.push(Reverse(row_slot));
        }
    }

    fn pop_dirty_row(&mut self) -> Option<u32> {
        let Reverse(row_slot) = self.dirty_heap.pop()?;
        if let Ok(idx) = usize::try_from(row_slot)
            && let Some(flag) = self.dirty_mark.get_mut(idx)
        {
            *flag = 0;
        }
        Some(row_slot)
    }

    fn reset_dirty(&mut self) {
        while let Some(Reverse(r)) = self.dirty_heap.pop() {
            if let Ok(idx) = usize::try_from(r)
                && let Some(flag) = self.dirty_mark.get_mut(idx)
            {
                *flag = 0;
            }
        }
    }

    fn sync_column(
        &mut self,
        col_slot: u32,
        base_boxes: &[domain::Bounds],
        base_opens: &[working_row::Open],
    ) {
        let Ok(idx) = usize::try_from(col_slot) else {
            return;
        };
        if let (Some(dst), Some(&src)) = (self.boxes.get_mut(idx), base_boxes.get(idx)) {
            *dst = src;
        }
        if let (Some(dst), Some(&src)) = (self.opens.get_mut(idx), base_opens.get(idx)) {
            *dst = src;
        }
        if let Some(flag) = self.changed_mark.get_mut(idx) {
            *flag = 0;
        }
    }

    fn reset_from_changed(
        &mut self,
        base_boxes: &[domain::Bounds],
        base_opens: &[working_row::Open],
    ) {
        self.reset_dirty();
        for i in 0..self.changed_list.len() {
            if let Some(&slot) = self.changed_list.get(i) {
                self.sync_column(slot, base_boxes, base_opens);
            }
        }
        self.changed_list.clear();
        for &slot in &self.impl_marked {
            if let Ok(idx) = usize::try_from(slot)
                && let Some(flag) = self.impl_queued.get_mut(idx)
            {
                *flag = 0;
            }
        }
        self.impl_marked.clear();
        self.impl_queue.clear();
    }
}

struct AtMostOnePayload {
    row: u32,
    literals: Vec<clique::Literal>,
    case0_violates_row: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SenseUpper {
    Upper,
    LowerNegated,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundUpdateState {
    Unchanged,
    Updated,
    Infeasible,
}

/// Performs binary probing over unit-span integer columns, activating triggered indicators and
/// conditional-cardinality disjunctive covering refutations.
pub(crate) struct Probe;

impl Probe {
    pub(crate) fn run(
        working: &mut working::Working,
        implications: &mut graph::ImplicationGraph,
        report: &mut ProbeReport,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        let mut ind_index = IndicatorIndex::build(
            &working.matrix.rows,
            (
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            ),
            &working.matrix.indicators,
            |slot| working.is_eliminated(slot),
        );
        if ind_index.live_count == 0 {
            if ind_index.has_big_m_switches
                && !probe_big_m_disjunctive_switches(
                    working,
                    (implications, report),
                    &ind_index,
                    (scheduler, cancel),
                )?
            {
                return Ok(false);
            }
            let Some(candidates) = collect_baseline_candidates(working, cancel) else {
                return Ok(false);
            };
            let mut scratch = working_probe::ProbeScratch::from_base(
                &working.columns.boxes,
                &working.columns.opens,
            );
            let done = run_probe_loop(
                working,
                (implications, report),
                &candidates,
                &mut scratch,
                false,
                (scheduler, cancel),
                |w, _impls, s, (col_slot, lo_val, hi_val), sched, stop| {
                    let engine = working_probe::ProbeEngine::new(
                        &w.matrix.rows,
                        &w.matrix.by_column,
                        &w.columns.boxes,
                        &w.columns.opens,
                        &w.columns.kinds,
                    );
                    let o_lo = engine.probe_branch_with_scratch(
                        s,
                        col_slot,
                        lo_val,
                        PROBE_BRANCH_STEP_CAP,
                        sched,
                        stop,
                    );
                    let o_hi = engine.probe_branch_with_scratch(
                        s,
                        col_slot,
                        hi_val,
                        PROBE_BRANCH_STEP_CAP,
                        sched,
                        stop,
                    );
                    (o_lo, o_hi)
                },
            )?;
            if done {
                implications.normalize();
            }

            return Ok(done);
        }

        let Some(candidates) = collect_candidates(working, &ind_index, cancel) else {
            return Ok(false);
        };
        let cand_slots: Vec<u32> = candidates.into_iter().map(|c| c.col_slot).collect();
        let mut scratch = ProbeScratch::from_base(
            &working.columns.boxes,
            &working.columns.opens,
            working.matrix.rows.len(),
        );
        let mut ind_dirty = false;
        let done = run_probe_loop(
            working,
            (implications, report),
            &cand_slots,
            &mut scratch,
            ind_index.live_count > 0,
            (scheduler, cancel),
            |w, impls, s, (col_slot, lo_val, hi_val), sched, stop| {
                if ind_dirty {
                    ind_index = IndicatorIndex::build(
                        &w.matrix.rows,
                        (&w.columns.boxes, &w.columns.opens, &w.columns.kinds),
                        &w.matrix.indicators,
                        |slot| w.is_eliminated(slot),
                    );
                    ind_dirty = false;
                }
                let model = ProbeModel {
                    rows: &w.matrix.rows,
                    by_column: &w.matrix.by_column,
                    base_boxes: &w.columns.boxes,
                    base_opens: &w.columns.opens,
                    kinds: &w.columns.kinds,
                    indicators: &ind_index,
                    implications: Some(impls),
                };
                let o_lo = probe_branch_with_scratch(
                    &model,
                    s,
                    (col_slot, lo_val, PROBE_BRANCH_STEP_CAP),
                    sched,
                    stop,
                );
                let o_hi = probe_branch_with_scratch(
                    &model,
                    s,
                    (col_slot, hi_val, PROBE_BRANCH_STEP_CAP),
                    sched,
                    stop,
                );
                let fixed_either = matches!(
                    (&o_lo, &o_hi),
                    (working_probe::BranchOutcome::Infeasible { .. }, _)
                        | (_, working_probe::BranchOutcome::Infeasible { .. })
                );
                ind_dirty = fixed_either;
                (o_lo, o_hi)
            },
        )?;
        if done {
            implications.normalize();
        }

        Ok(done)
    }

    fn record_branch_learning(
        working: &working::Working,
        implications: &mut graph::ImplicationGraph,
        report: &mut ProbeReport,
        (probe_slot, branch_val, changes): (u32, i64, &[BranchDelta]),
    ) {
        let Some(from_pol) = clique::unit_polarity(working.column_view(), probe_slot, branch_val)
        else {
            return;
        };
        let Some(from_lit) = clique::Literal::new(probe_slot, from_pol) else {
            return;
        };
        let mut implied_list = Vec::new();
        for &(col_slot, new_b, new_o) in changes {
            if col_slot == probe_slot {
                continue;
            }
            let Ok(idx) = usize::try_from(col_slot) else {
                continue;
            };
            let (Some(&old_b), Some(&old_o)) = (
                working.columns.boxes.get(idx),
                working.columns.opens.get(idx),
            ) else {
                continue;
            };
            if new_o.both_bounded()
                && new_b.is_fixed()
                && strengthen::RowMath::is_unit_span_integer(
                    idx,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                )
                && let Some(to_pol) =
                    clique::unit_polarity(working.column_view(), col_slot, new_b.lower())
                && let Some(to_lit) = clique::Literal::new(col_slot, to_pol)
            {
                implications.add_implication(from_lit, to_lit, graph::Witness::Probing);
            }
            if !new_o.is_lower_open() && (old_o.is_lower_open() || new_b.lower() > old_b.lower()) {
                implications.add_implied_bound(
                    from_lit,
                    graph::ImpliedBound {
                        column: col_slot,
                        side: domain::Side::Lower,
                        value: new_b.lower(),
                        witness: graph::Witness::Probing,
                    },
                );
                implied_list.push(ProbeImplication {
                    column: col_slot,
                    side: domain::Side::Lower,
                    value: new_b.lower(),
                });
            }
            if !new_o.is_upper_open() && (old_o.is_upper_open() || new_b.upper() < old_b.upper()) {
                implications.add_implied_bound(
                    from_lit,
                    graph::ImpliedBound {
                        column: col_slot,
                        side: domain::Side::Upper,
                        value: new_b.upper(),
                        witness: graph::Witness::Probing,
                    },
                );
                implied_list.push(ProbeImplication {
                    column: col_slot,
                    side: domain::Side::Upper,
                    value: new_b.upper(),
                });
            }
        }
        if !implied_list.is_empty() {
            report.observations.push(ProbeObservation {
                column: probe_slot,
                value: branch_val,
                verdict: ProbeBranchVerdict::Feasible,
                implied: implied_list,
            });
        }
    }
}

trait ScratchSync {
    fn sync(&mut self, col_slot: u32, boxes: &[domain::Bounds], opens: &[working_row::Open]);
}

impl ScratchSync for working_probe::ProbeScratch {
    fn sync(&mut self, col_slot: u32, boxes: &[domain::Bounds], opens: &[working_row::Open]) {
        self.sync_column(col_slot, boxes, opens);
    }
}

impl ScratchSync for ProbeScratch {
    fn sync(&mut self, col_slot: u32, boxes: &[domain::Bounds], opens: &[working_row::Open]) {
        self.sync_column(col_slot, boxes, opens);
    }
}

fn probe_big_m_disjunctive_switches(
    working: &mut working::Working,
    (implications, report): (&graph::ImplicationGraph, &mut ProbeReport),
    ind_index: &IndicatorIndex,
    (scheduler, cancel): (&mut scheduler::PresolveScheduler<'_>, Option<&AtomicBool>),
) -> Result<bool, outcome::Contradiction> {
    let probe_start_raw = scheduler.elapsed_raw();
    let mut switches = Vec::new();
    for (col_idx, &is_sw) in ind_index.big_m_switches.iter().enumerate() {
        if !is_sw {
            continue;
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        if working.is_eliminated(col_slot)
            || !strengthen::RowMath::is_unit_span_integer(
                col_idx,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            )
        {
            continue;
        }
        switches.push(col_slot);
    }
    if switches.is_empty() {
        return Ok(true);
    }

    let mut scratch = ProbeScratch::from_base(
        &working.columns.boxes,
        &working.columns.opens,
        working.matrix.rows.len(),
    );
    for col_slot in switches {
        if scheduler::PresolveScheduler::flag_cancelled(cancel) || !scheduler.poll().is_continue() {
            return Ok(false);
        }
        if scheduler.elapsed_raw().saturating_sub(probe_start_raw) >= MAX_PROBE_WORK {
            break;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        if working.is_eliminated(col_slot)
            || !strengthen::RowMath::is_unit_span_integer(
                col_idx,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            )
        {
            continue;
        }
        let Some(&bounds) = working.columns.boxes.get(col_idx) else {
            continue;
        };
        let lo_val = bounds.lower();
        let hi_val = bounds.upper();
        if lo_val.checked_add(1) != Some(hi_val) {
            continue;
        }

        let model = ProbeModel {
            rows: &working.matrix.rows,
            by_column: &working.matrix.by_column,
            base_boxes: &working.columns.boxes,
            base_opens: &working.columns.opens,
            kinds: &working.columns.kinds,
            indicators: ind_index,
            implications: Some(implications),
        };
        let o_lo = probe_branch_with_scratch(
            &model,
            &mut scratch,
            (col_slot, lo_val, PROBE_BRANCH_STEP_CAP),
            scheduler,
            cancel,
        );
        let o_hi = probe_branch_with_scratch(
            &model,
            &mut scratch,
            (col_slot, hi_val, PROBE_BRANCH_STEP_CAP),
            scheduler,
            cancel,
        );
        match (o_lo, o_hi) {
            (working_probe::BranchOutcome::Interrupted, _)
            | (_, working_probe::BranchOutcome::Interrupted) => return Ok(false),
            (
                working_probe::BranchOutcome::Infeasible { witness_row },
                working_probe::BranchOutcome::Infeasible { .. },
            ) => {
                let c = outcome::Contradiction::Column {
                    column: column::Id::new(col_slot),
                    row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                };
                working.record_contradiction(c);
                return Err(c);
            }
            (working_probe::BranchOutcome::Infeasible { witness_row }, _) => {
                apply_refuted_branch_fix(
                    working,
                    &mut scratch,
                    report,
                    false,
                    (col_slot, lo_val, hi_val, witness_row),
                    scheduler,
                )?;
            }
            (_, working_probe::BranchOutcome::Infeasible { witness_row }) => {
                apply_refuted_branch_fix(
                    working,
                    &mut scratch,
                    report,
                    false,
                    (col_slot, hi_val, lo_val, witness_row),
                    scheduler,
                )?;
            }
            _ => {}
        }
    }

    Ok(true)
}

fn collect_baseline_candidates(
    working: &working::Working,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<u32>> {
    let mut candidates: Vec<(Reverse<usize>, u32)> = Vec::new();
    for col_idx in 0..working.columns.boxes.len() {
        if (col_idx & 63) == 0 && scheduler::PresolveScheduler::flag_cancelled(cancel) {
            return None;
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        if working.is_eliminated(col_slot)
            || !strengthen::RowMath::is_unit_span_integer(
                col_idx,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            )
        {
            continue;
        }
        let deg = working.live_column_degree(col_slot);
        if deg >= 2 {
            candidates.push((Reverse(deg), col_slot));
        }
    }
    candidates.sort_unstable();
    candidates.truncate(MAX_PROBE_COLUMNS);

    Some(candidates.into_iter().map(|(_, col)| col).collect())
}

fn run_probe_loop<S, F>(
    working: &mut working::Working,
    (implications, report): (&mut graph::ImplicationGraph, &mut ProbeReport),
    candidates: &[u32],
    scratch: &mut S,
    has_indicators: bool,
    (scheduler, cancel): (&mut scheduler::PresolveScheduler<'_>, Option<&AtomicBool>),
    mut probe_pair: F,
) -> Result<bool, outcome::Contradiction>
where
    S: ScratchSync,
    F: FnMut(
        &working::Working,
        &graph::ImplicationGraph,
        &mut S,
        (u32, i64, i64),
        &mut scheduler::PresolveScheduler<'_>,
        Option<&AtomicBool>,
    ) -> (working_probe::BranchOutcome, working_probe::BranchOutcome),
{
    let probe_start_raw = scheduler.elapsed_raw();

    for &col_slot in candidates {
        if scheduler::PresolveScheduler::flag_cancelled(cancel) || !scheduler.poll().is_continue() {
            return Ok(false);
        }
        if scheduler.elapsed_raw().saturating_sub(probe_start_raw) >= MAX_PROBE_WORK {
            break;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        if working.is_eliminated(col_slot)
            || !strengthen::RowMath::is_unit_span_integer(
                col_idx,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            )
        {
            continue;
        }
        let Some(&bounds) = working.columns.boxes.get(col_idx) else {
            continue;
        };
        let lo_val = bounds.lower();
        let hi_val = bounds.upper();
        if lo_val.checked_add(1) != Some(hi_val) {
            continue;
        }

        let (out_lo, out_hi) = probe_pair(
            working,
            implications,
            scratch,
            (col_slot, lo_val, hi_val),
            scheduler,
            cancel,
        );
        match (out_lo, out_hi) {
            (working_probe::BranchOutcome::Interrupted, _)
            | (_, working_probe::BranchOutcome::Interrupted) => return Ok(false),
            (
                working_probe::BranchOutcome::Infeasible { witness_row },
                working_probe::BranchOutcome::Infeasible { .. },
            ) => {
                let c = outcome::Contradiction::Column {
                    column: column::Id::new(col_slot),
                    row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                };
                working.record_contradiction(c);
                return Err(c);
            }
            (working_probe::BranchOutcome::Infeasible { witness_row }, _) => {
                apply_refuted_branch_fix(
                    working,
                    scratch,
                    report,
                    has_indicators,
                    (col_slot, lo_val, hi_val, witness_row),
                    scheduler,
                )?;
            }
            (_, working_probe::BranchOutcome::Infeasible { witness_row }) => {
                apply_refuted_branch_fix(
                    working,
                    scratch,
                    report,
                    has_indicators,
                    (col_slot, hi_val, lo_val, witness_row),
                    scheduler,
                )?;
            }
            (
                working_probe::BranchOutcome::Feasible { changes: c_lo, .. },
                working_probe::BranchOutcome::Feasible { changes: c_hi, .. },
            ) => {
                Probe::record_branch_learning(
                    working,
                    implications,
                    report,
                    (col_slot, lo_val, &c_lo),
                );
                Probe::record_branch_learning(
                    working,
                    implications,
                    report,
                    (col_slot, hi_val, &c_hi),
                );
                apply_common_tightenings(working, scratch, (col_slot, &c_lo, &c_hi), scheduler)?;
            }
        }
    }

    Ok(true)
}

fn apply_refuted_branch_fix<S: ScratchSync>(
    working: &mut working::Working,
    scratch: &mut S,
    report: &mut ProbeReport,
    has_indicators: bool,
    (col_slot, refuted_val, surviving_val, witness_row): (u32, i64, i64, Option<row::Id>),
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Result<(), outcome::Contradiction> {
    report.observations.push(ProbeObservation {
        column: col_slot,
        value: refuted_val,
        verdict: ProbeBranchVerdict::Infeasible,
        implied: Vec::new(),
    });
    if working.fix_column(col_slot, surviving_val, record::Fixing::Probed, witness_row)
        == rewrite::BoundUpdate::Infeasible
    {
        return Err(working
            .journal
            .log
            .contradiction
            .unwrap_or(outcome::Contradiction::Column {
                column: column::Id::new(col_slot),
                row: witness_row.unwrap_or_else(|| row::Id::new(0)),
            }));
    }
    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
    scratch.sync(col_slot, &working.columns.boxes, &working.columns.opens);
    if has_indicators && surviving_val == 1 {
        let updated_forced =
            pass_indicator::promote_triggered_for_literal(working, col_slot, scheduler)?;
        for f_slot in updated_forced {
            scratch.sync(f_slot, &working.columns.boxes, &working.columns.opens);
        }
    }

    Ok(())
}

fn apply_common_tightenings<S: ScratchSync>(
    working: &mut working::Working,
    scratch: &mut S,
    (col_slot, c_lo, c_hi): (u32, &[BranchDelta], &[BranchDelta]),
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Result<(), outcome::Contradiction> {
    let common = working_probe::common_branch_tightenings(
        col_slot,
        c_lo,
        c_hi,
        &working.columns.boxes,
        &working.columns.opens,
    );
    let probe_id = column::Id::new(col_slot);
    for (other_slot, new_bounds, new_open) in common {
        let Ok(o_idx) = usize::try_from(other_slot) else {
            continue;
        };
        let (Some(&old_b), Some(&old_o)) = (
            working.columns.boxes.get(o_idx),
            working.columns.opens.get(o_idx),
        ) else {
            continue;
        };
        if !new_open.is_lower_open()
            && (old_o.is_lower_open() || new_bounds.lower() > old_b.lower())
        {
            let rec = record::Record::ProbedTightened {
                column: column::Id::new(other_slot),
                side: domain::Side::Lower,
                value: new_bounds.lower(),
                probe: probe_id,
            };
            if working.apply_bound(
                other_slot,
                domain::Side::Lower,
                new_bounds.lower(),
                Some(rec),
                None,
            ) == rewrite::BoundUpdate::Infeasible
            {
                return Err(working.journal.log.contradiction.unwrap_or(
                    outcome::Contradiction::Column {
                        column: column::Id::new(other_slot),
                        row: row::Id::new(0),
                    },
                ));
            }
            scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
            scratch.sync(other_slot, &working.columns.boxes, &working.columns.opens);
        }
        if !new_open.is_upper_open()
            && (old_o.is_upper_open() || new_bounds.upper() < old_b.upper())
        {
            let rec = record::Record::ProbedTightened {
                column: column::Id::new(other_slot),
                side: domain::Side::Upper,
                value: new_bounds.upper(),
                probe: probe_id,
            };
            if working.apply_bound(
                other_slot,
                domain::Side::Upper,
                new_bounds.upper(),
                Some(rec),
                None,
            ) == rewrite::BoundUpdate::Infeasible
            {
                return Err(working.journal.log.contradiction.unwrap_or(
                    outcome::Contradiction::Column {
                        column: column::Id::new(other_slot),
                        row: row::Id::new(0),
                    },
                ));
            }
            scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
            scratch.sync(other_slot, &working.columns.boxes, &working.columns.opens);
        }
    }

    Ok(())
}

fn collect_candidates(
    working: &working::Working,
    ind_index: &IndicatorIndex,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<ProbeCandidate>> {
    let num_cols = working.columns.boxes.len();
    let mut priority = vec![0_u8; num_cols];
    let mut trial_boxes: Vec<domain::Bounds> = Vec::new();
    let mut trial_opens: Vec<working_row::Open> = Vec::new();

    for (row_idx, listed) in working.matrix.rows.iter().enumerate() {
        if (row_idx & 63) == 0 && scheduler::PresolveScheduler::flag_cancelled(cancel) {
            return None;
        }
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
            || listed.terms().len() < 3
            || listed.terms().len() > MAX_PROBE_ROW_LEN
            || has_duplicate_slots(listed.terms())
        {
            continue;
        }
        let Some(row_slot) = u32::try_from(row_idx).ok() else {
            break;
        };
        if extract_probe_at_most_one(
            row_slot,
            listed,
            &working.columns.boxes,
            &working.columns.opens,
            &working.columns.kinds,
        )
        .is_some()
        {
            continue;
        }
        if ind_index.live_count > 0 {
            mark_row_switch_priorities(
                row_slot,
                listed,
                working,
                ind_index,
                &mut trial_boxes,
                &mut trial_opens,
                &mut priority,
            );
        }
    }

    if ind_index.live_count > 0 && ind_index.live_count <= MAX_INDICATOR_PRIORITY_COUNT {
        for ind in &working.matrix.indicators {
            if ind.liveness == working_row::Liveness::Live
                && !working.is_eliminated(ind.literal)
                && !working.is_eliminated(ind.forced)
                && let Ok(lit_idx) = usize::try_from(ind.literal)
                && let Some(slot) = priority.get_mut(lit_idx)
            {
                *slot = (*slot).max(1);
            }
        }
    }
    for ind in &working.matrix.indicators {
        if ind.liveness == working_row::Liveness::Live
            && !working.is_eliminated(ind.literal)
            && !working.is_eliminated(ind.forced)
            && working.live_column_degree(ind.literal) == 1
            && let Ok(lit_idx) = usize::try_from(ind.literal)
            && let Some(slot) = priority.get_mut(lit_idx)
        {
            *slot = (*slot).max(1);
        }
    }
    if ind_index.has_big_m_switches {
        for (idx, &is_sw) in ind_index.big_m_switches.iter().enumerate() {
            if is_sw && let Some(slot) = priority.get_mut(idx) {
                *slot = (*slot).max(2);
            }
        }
    }

    // Propagate priority-2 across two-unfixed-variable rows (such as `v + v_off == 1`).
    for listed in &working.matrix.rows {
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
            || listed.terms().len() < 2
            || listed.terms().len() > 64
        {
            continue;
        }
        let mut unfixed = [0_u32; 2];
        let mut count = 0_usize;
        for &(col_slot, coeff) in listed.terms() {
            if coeff == 0 {
                continue;
            }
            let Ok(ci) = usize::try_from(col_slot) else {
                count = 3;
                break;
            };
            let (Some(&b), Some(&o)) =
                (working.columns.boxes.get(ci), working.columns.opens.get(ci))
            else {
                count = 3;
                break;
            };
            if o.both_bounded() && b.is_fixed() {
                continue;
            }
            if count >= 2 {
                count = 3;
                break;
            }
            if let Some(dst) = unfixed.get_mut(count) {
                *dst = col_slot;
            }
            count = count.saturating_add(1);
        }
        if count != 2 {
            continue;
        }
        let [c0, c1] = unfixed;
        let (Ok(i0), Ok(i1)) = (usize::try_from(c0), usize::try_from(c1)) else {
            continue;
        };
        let p0 = priority.get(i0).copied().unwrap_or(0);
        let p1 = priority.get(i1).copied().unwrap_or(0);
        if p0 == 2
            && p1 < 2
            && strengthen::RowMath::is_unit_span_integer(
                i1,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            )
            && let Some(dst) = priority.get_mut(i1)
        {
            *dst = 2;
        } else if p1 == 2
            && p0 < 2
            && strengthen::RowMath::is_unit_span_integer(
                i0,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            )
            && let Some(dst) = priority.get_mut(i0)
        {
            *dst = 2;
        }
    }

    let mut candidates: Vec<ProbeCandidate> = Vec::new();
    for col_idx in 0..num_cols {
        if (col_idx & 63) == 0 && scheduler::PresolveScheduler::flag_cancelled(cancel) {
            return None;
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        if working.is_eliminated(col_slot)
            || !strengthen::RowMath::is_unit_span_integer(
                col_idx,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            )
        {
            continue;
        }
        let prio = priority.get(col_idx).copied().unwrap_or(0);
        let deg = working.live_column_degree(col_slot);
        if deg >= 2 || (prio > 0 && deg >= 1) {
            candidates.push(ProbeCandidate {
                prio: Reverse(prio),
                deg: Reverse(deg),
                col_slot,
            });
        }
    }
    candidates.sort_unstable();
    candidates.truncate(MAX_PROBE_COLUMNS);

    Some(candidates)
}

fn mark_row_switch_priorities(
    row_slot: u32,
    listed: &working_row::Row,
    working: &working::Working,
    ind_index: &IndicatorIndex,
    trial_boxes: &mut Vec<domain::Bounds>,
    trial_opens: &mut Vec<working_row::Open>,
    priority: &mut [u8],
) {
    let mut forced_cols: Vec<u32> = Vec::new();
    let mut unfixed_bin_count = 0_usize;

    for &(slot, coeff) in listed.terms() {
        if coeff == 0 {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return;
        };
        let (Some(&b), Some(&o)) = (
            working.columns.boxes.get(idx),
            working.columns.opens.get(idx),
        ) else {
            return;
        };
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        if ind_index.is_forced(slot) {
            forced_cols.push(slot);
        }
        if strengthen::RowMath::is_unit_span_integer(
            idx,
            &working.columns.boxes,
            &working.columns.opens,
            &working.columns.kinds,
        ) {
            unfixed_bin_count = unfixed_bin_count.saturating_add(1);
        }
    }

    if !forced_cols.is_empty() && unfixed_bin_count >= 2 {
        if trial_boxes.is_empty() {
            trial_boxes.clone_from(&working.columns.boxes);
            trial_opens.clone_from(&working.columns.opens);
        }
        let mut changed_forced = false;
        for &f_slot in &forced_cols {
            if let Ok(fi) = usize::try_from(f_slot)
                && let (Some(&fb), Some(&fo)) =
                    (working.columns.boxes.get(fi), working.columns.opens.get(fi))
                && let rewrite::CheckedBound::Apply(v) =
                    rewrite::check_side_bound(fb, fo, domain::Side::Upper, 0)
                && let Some((nb, no)) = rewrite::narrow_box(fb, fo, domain::Side::Upper, v)
            {
                if let Some(dst) = trial_boxes.get_mut(fi) {
                    *dst = nb;
                }
                if let Some(dst) = trial_opens.get_mut(fi) {
                    *dst = no;
                }
                changed_forced = true;
            }
        }
        let activates = changed_forced
            && extract_probe_at_most_one(
                row_slot,
                listed,
                trial_boxes,
                trial_opens,
                &working.columns.kinds,
            )
            .is_some();
        for &f_slot in &forced_cols {
            if let Ok(fi) = usize::try_from(f_slot) {
                if let (Some(dst), Some(&src)) =
                    (trial_boxes.get_mut(fi), working.columns.boxes.get(fi))
                {
                    *dst = src;
                }
                if let (Some(dst), Some(&src)) =
                    (trial_opens.get_mut(fi), working.columns.opens.get(fi))
                {
                    *dst = src;
                }
            }
        }
        if activates {
            for ind in &working.matrix.indicators {
                if ind.liveness == working_row::Liveness::Live
                    && !working.is_eliminated(ind.literal)
                    && forced_cols.contains(&ind.forced)
                    && let Ok(lit_idx) = usize::try_from(ind.literal)
                    && let Some(slot) = priority.get_mut(lit_idx)
                {
                    *slot = (*slot).max(2);
                }
            }
        }
    }
}

fn mark_indicator_activated(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    forced_slot: u32,
    state: BoundUpdateState,
) {
    if state == BoundUpdateState::Updated {
        scratch.indicator_activated = true;
        return;
    }
    if let Ok(idx) = usize::try_from(forced_slot)
        && let (Some(&b), Some(&o)) = (model.base_boxes.get(idx), model.base_opens.get(idx))
        && (o.is_upper_open() || b.upper() > 0)
    {
        scratch.indicator_activated = true;
    }
}

fn probe_branch_with_scratch(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    (target, value, step_cap): (u32, i64, u64),
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> working_probe::BranchOutcome {
    let Ok(target_idx) = usize::try_from(target) else {
        return working_probe::BranchOutcome::Feasible {
            changes: Vec::new(),
            propagated_rows: 0,
        };
    };
    let Some(&orig_target_bounds) = model.base_boxes.get(target_idx) else {
        return working_probe::BranchOutcome::Feasible {
            changes: Vec::new(),
            propagated_rows: 0,
        };
    };
    if !orig_target_bounds.contains(value) {
        return working_probe::BranchOutcome::Infeasible { witness_row: None };
    }
    let Ok(fixed_bounds) = domain::Bounds::fixed(value) else {
        return working_probe::BranchOutcome::Infeasible { witness_row: None };
    };

    scratch.changed_list.clear();
    scratch.dirty_heap.clear();
    scratch.impl_queue.clear();
    scratch.impl_marked.clear();
    scratch.indicator_activated = false;

    if let Some(b) = scratch.boxes.get_mut(target_idx) {
        *b = fixed_bounds;
    }
    if let Some(o) = scratch.opens.get_mut(target_idx) {
        o.close(domain::Side::Lower);
        o.close(domain::Side::Upper);
    }
    scratch.mark_changed(target);
    scratch.push_impl_col(target);
    if let Some(inc) = model.by_column.get(target_idx) {
        for &(row_slot, _) in inc {
            scratch.push_dirty_row(row_slot);
        }
    }

    let mut early_outcome: Option<working_probe::BranchOutcome> = None;
    for &(forced_slot, ind_row) in &model.indicators.already_active {
        let ind_row_id = row::Id::new(ind_row);
        let state = apply_scratch_bound_i128(
            model,
            scratch,
            forced_slot,
            domain::Side::Upper,
            0,
            Some(ind_row_id),
        );
        match state {
            BoundUpdateState::Infeasible => {
                early_outcome = Some(working_probe::BranchOutcome::Infeasible {
                    witness_row: Some(ind_row_id),
                });
                break;
            }
            BoundUpdateState::Updated => {
                mark_indicator_activated(model, scratch, forced_slot, state);
                scratch.push_dirty_row(ind_row);
            }
            BoundUpdateState::Unchanged => {
                mark_indicator_activated(model, scratch, forced_slot, state);
            }
        }
    }

    let mut steps = 0_u64;
    while early_outcome.is_none()
        && (!scratch.impl_queue.is_empty() || !scratch.dirty_heap.is_empty())
    {
        if !drain_impl_queue(model, scratch, &mut early_outcome) {
            break;
        }
        let Some(row_slot) = scratch.pop_dirty_row() else {
            continue;
        };
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            early_outcome = Some(working_probe::BranchOutcome::Interrupted);
            break;
        }
        if steps >= step_cap {
            break;
        }
        steps = steps.saturating_add(1);
        let Ok(row_idx) = usize::try_from(row_slot) else {
            continue;
        };
        let Some(listed) = model.rows.get(row_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() == working_row::Guard::Protected
            || listed.terms().len() > MAX_PROBE_ROW_LEN
        {
            continue;
        }
        let row_work = u64::try_from(listed.terms().len() / 8 + 1).unwrap_or(1);
        if !scheduler.record_work(row_work).is_running() {
            early_outcome = Some(working_probe::BranchOutcome::Interrupted);
            break;
        }
        propagate_scratch_row(model, scratch, row_slot, listed, &mut early_outcome);
    }

    if early_outcome.is_none() {
        if !scratch.indicator_activated
            && model.indicators.has_big_m_switches
            && scratch
                .changed_list
                .iter()
                .any(|&c| model.indicators.is_big_m_switch(c))
        {
            scratch.indicator_activated = true;
        }
        match check_disjunctive_covering(model, scratch, scheduler, cancel) {
            Ok(Some(wit_row)) => {
                early_outcome = Some(working_probe::BranchOutcome::Infeasible {
                    witness_row: Some(wit_row),
                });
            }
            Ok(None) => {}
            Err(()) => {
                early_outcome = Some(working_probe::BranchOutcome::Interrupted);
            }
        }
    }

    let outcome = match early_outcome {
        Some(early) => early,
        None => {
            scratch.changed_list.sort_unstable();
            let changes = scratch
                .changed_list
                .iter()
                .copied()
                .filter_map(|slot| {
                    let idx = usize::try_from(slot).ok()?;
                    let new_b = *scratch.boxes.get(idx)?;
                    let new_o = *scratch.opens.get(idx)?;
                    let orig_b = *model.base_boxes.get(idx)?;
                    let orig_o = *model.base_opens.get(idx)?;
                    (new_b != orig_b || new_o != orig_o || slot == target)
                        .then_some((slot, new_b, new_o))
                })
                .collect();

            working_probe::BranchOutcome::Feasible {
                changes,
                propagated_rows: steps,
            }
        }
    };

    scratch.reset_from_changed(model.base_boxes, model.base_opens);

    outcome
}

fn drain_impl_queue(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    early_outcome: &mut Option<working_probe::BranchOutcome>,
) -> bool {
    let base_view = model.base_column_view();
    while let Some(c_slot) = scratch.impl_queue.pop() {
        let Ok(c_idx) = usize::try_from(c_slot) else {
            continue;
        };
        let (Some(&cur_b), Some(&cur_o)) = (scratch.boxes.get(c_idx), scratch.opens.get(c_idx))
        else {
            continue;
        };
        if !(cur_o.both_bounded() && cur_b.is_fixed()) {
            continue;
        }
        let fixed_val = cur_b.lower();
        if fixed_val == 1 {
            for &(forced_slot, ind_row) in model.indicators.by_literal(c_slot) {
                let ind_row_id = row::Id::new(ind_row);
                let state = apply_scratch_bound_i128(
                    model,
                    scratch,
                    forced_slot,
                    domain::Side::Upper,
                    0,
                    Some(ind_row_id),
                );
                match state {
                    BoundUpdateState::Infeasible => {
                        *early_outcome = Some(working_probe::BranchOutcome::Infeasible {
                            witness_row: Some(ind_row_id),
                        });
                        return false;
                    }
                    BoundUpdateState::Updated => {
                        mark_indicator_activated(model, scratch, forced_slot, state);
                        scratch.push_dirty_row(ind_row);
                    }
                    BoundUpdateState::Unchanged => {
                        mark_indicator_activated(model, scratch, forced_slot, state);
                    }
                }
            }
        }

        if let Some(impls) = model.implications
            && let Some(pol) = clique::unit_polarity(base_view, c_slot, fixed_val)
            && let Some(lit) = clique::Literal::new(c_slot, pol)
        {
            for &(to_lit, witness) in impls.edges_of(lit) {
                let graph::Witness::Row(wit_row) = witness else {
                    continue;
                };
                let Some(to_val) = clique::unit_literal_value(base_view, to_lit) else {
                    continue;
                };
                let to_val_128 = i128::from(to_val);
                for side in [domain::Side::Lower, domain::Side::Upper] {
                    if apply_scratch_bound_i128(
                        model,
                        scratch,
                        to_lit.column(),
                        side,
                        to_val_128,
                        Some(wit_row),
                    ) == BoundUpdateState::Infeasible
                    {
                        *early_outcome = Some(working_probe::BranchOutcome::Infeasible {
                            witness_row: Some(wit_row),
                        });
                        return false;
                    }
                }
            }
            for imp_b in impls.bounds_of(lit) {
                let graph::Witness::Row(wit_row) = imp_b.witness else {
                    continue;
                };
                if apply_scratch_bound_i128(
                    model,
                    scratch,
                    imp_b.column,
                    imp_b.side,
                    i128::from(imp_b.value),
                    Some(wit_row),
                ) == BoundUpdateState::Infeasible
                {
                    *early_outcome = Some(working_probe::BranchOutcome::Infeasible {
                        witness_row: Some(wit_row),
                    });
                    return false;
                }
            }
        }
    }

    true
}

fn propagate_scratch_row(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    row_slot: u32,
    listed: &working_row::Row,
    early_outcome: &mut Option<working_probe::BranchOutcome>,
) {
    let Some(mut span) = working_row::Span::over(listed.terms(), &scratch.boxes, &scratch.opens)
    else {
        return;
    };
    let (open_least, open_most) = span.open();
    if let Some(lo) = listed.lower()
        && open_most == 0
        && span.most() < lo
    {
        *early_outcome = Some(working_probe::BranchOutcome::Infeasible {
            witness_row: Some(row::Id::new(row_slot)),
        });
        return;
    }
    if let Some(hi) = listed.upper()
        && open_least == 0
        && span.least() > hi
    {
        *early_outcome = Some(working_probe::BranchOutcome::Infeasible {
            witness_row: Some(row::Id::new(row_slot)),
        });
        return;
    }
    for &(col_slot, coeff) in listed.terms() {
        if coeff == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        let (Some(&col_bounds), Some(&col_open), Some(&col_kind)) = (
            scratch.boxes.get(col_idx),
            scratch.opens.get(col_idx),
            model.kinds.get(col_idx),
        ) else {
            continue;
        };
        let sides = implied::Implied::of(
            &span,
            (listed.lower(), listed.upper()),
            coeff,
            (col_bounds, col_open),
            col_kind,
        );
        let mut cur_bounds = col_bounds;
        let mut cur_open = col_open;
        let mut updated = false;
        for (side, val) in sides.into_iter().flatten() {
            let v = match rewrite::check_side_bound(cur_bounds, cur_open, side, val) {
                rewrite::CheckedBound::Infeasible => {
                    *early_outcome = Some(working_probe::BranchOutcome::Infeasible {
                        witness_row: Some(row::Id::new(row_slot)),
                    });
                    return;
                }
                rewrite::CheckedBound::Skip => continue,
                rewrite::CheckedBound::Apply(v) => v,
            };
            if let Some((next_b, next_o)) = rewrite::narrow_box(cur_bounds, cur_open, side, v) {
                cur_bounds = next_b;
                cur_open = next_o;
                updated = true;
            }
        }
        if updated {
            if let Some(b) = scratch.boxes.get_mut(col_idx) {
                *b = cur_bounds;
            }
            if let Some(o) = scratch.opens.get_mut(col_idx) {
                *o = cur_open;
            }
            scratch.mark_changed(col_slot);
            if cur_open.both_bounded() && cur_bounds.is_fixed() {
                scratch.push_impl_col(col_slot);
            }
            if span
                .update_term(coeff, col_bounds, col_open, cur_bounds, cur_open)
                .is_none()
                && let Some(recomputed) =
                    working_row::Span::over(listed.terms(), &scratch.boxes, &scratch.opens)
            {
                span = recomputed;
            }
            if let Some(inc) = model.by_column.get(col_idx) {
                for &(r, _) in inc {
                    if r != row_slot {
                        scratch.push_dirty_row(r);
                    }
                }
            }
        }
    }
}

fn apply_scratch_bound_i128(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    col_slot: u32,
    side: domain::Side,
    val: i128,
    _witness: Option<row::Id>,
) -> BoundUpdateState {
    let Ok(col_idx) = usize::try_from(col_slot) else {
        return BoundUpdateState::Unchanged;
    };
    let (Some(&cur_b), Some(&cur_o)) = (scratch.boxes.get(col_idx), scratch.opens.get(col_idx))
    else {
        return BoundUpdateState::Unchanged;
    };
    let v = match rewrite::check_side_bound(cur_b, cur_o, side, val) {
        rewrite::CheckedBound::Infeasible => return BoundUpdateState::Infeasible,
        rewrite::CheckedBound::Skip => return BoundUpdateState::Unchanged,
        rewrite::CheckedBound::Apply(v) => v,
    };
    let Some((next_b, next_o)) = rewrite::narrow_box(cur_b, cur_o, side, v) else {
        return BoundUpdateState::Unchanged;
    };
    if let Some(b) = scratch.boxes.get_mut(col_idx) {
        *b = next_b;
    }
    if let Some(o) = scratch.opens.get_mut(col_idx) {
        *o = next_o;
    }
    scratch.mark_changed(col_slot);
    if next_o.both_bounded() && next_b.is_fixed() {
        scratch.push_impl_col(col_slot);
    }
    if let Some(inc) = model.by_column.get(col_idx) {
        for &(r, _) in inc {
            scratch.push_dirty_row(r);
        }
    }

    BoundUpdateState::Updated
}

fn check_disjunctive_covering(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<Option<row::Id>, ()> {
    if !scratch.indicator_activated || scratch.changed_list.is_empty() {
        return Ok(None);
    }
    let stamp = scratch.disj.next_row_stamp();
    for &c_slot in &scratch.changed_list {
        let Ok(c_idx) = usize::try_from(c_slot) else {
            continue;
        };
        let Some(inc) = model.by_column.get(c_idx) else {
            continue;
        };
        for &(r_slot, coeff) in inc {
            if coeff == 0 {
                continue;
            }
            let Ok(r_idx) = usize::try_from(r_slot) else {
                continue;
            };
            if scratch.disj.row_stamp.get(r_idx).copied() == Some(stamp) {
                continue;
            }
            let Some(listed) = model.rows.get(r_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
                || listed.terms().len() < 2
                || listed.terms().len() > MAX_DISJ_CARD_LEN
            {
                continue;
            }
            if let Some(dst) = scratch.disj.row_stamp.get_mut(r_idx) {
                *dst = stamp;
            }
            scratch.disj.touched_rows.push(r_slot);
        }
    }
    if scratch.disj.touched_rows.is_empty() {
        return Ok(None);
    }
    let mut candidate_rows = std::mem::take(&mut scratch.disj.touched_rows);
    candidate_rows.sort_unstable();

    let mut result = Ok(None);
    for r_slot in candidate_rows {
        if scheduler::PresolveScheduler::flag_cancelled(cancel) || !scheduler.poll().is_continue() {
            result = Err(());
            break;
        }
        let Ok(r_idx) = usize::try_from(r_slot) else {
            continue;
        };
        let Some(listed) = model.rows.get(r_idx) else {
            continue;
        };
        if extract_probe_at_most_one(
            r_slot,
            listed,
            model.base_boxes,
            model.base_opens,
            model.kinds,
        )
        .is_some()
        {
            continue;
        }
        let Some(payload) =
            extract_probe_at_most_one(r_slot, listed, &scratch.boxes, &scratch.opens, model.kinds)
        else {
            continue;
        };
        match disjunctive_covering_refutes(model, scratch, &payload, scheduler, cancel) {
            Ok(true) => {
                result = Ok(Some(row::Id::new(r_slot)));
                break;
            }
            Ok(false) => {}
            Err(()) => {
                result = Err(());
                break;
            }
        }
    }

    result
}

fn extract_probe_at_most_one(
    row_slot: u32,
    listed: &working_row::Row,
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
    kinds: &[column::Integrality],
) -> Option<AtMostOnePayload> {
    if listed.liveness() != working_row::Liveness::Live
        || listed.guard() != working_row::Guard::Open
        || has_duplicate_slots(listed.terms())
    {
        return None;
    }
    let mut fixed_sum = 0_i128;
    let mut live_count = 0_usize;
    for &(slot, a) in listed.terms() {
        if a == 0 {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let b = *boxes.get(idx)?;
        let o = *opens.get(idx)?;
        if o.both_bounded() && b.is_fixed() {
            fixed_sum = fixed_sum.checked_add(i128::from(a).checked_mul(i128::from(b.lower()))?)?;
            continue;
        }
        if !strengthen::RowMath::is_unit_span_integer(idx, boxes, opens, kinds) {
            return None;
        }
        live_count = live_count.saturating_add(1);
    }
    if live_count < 2 {
        return None;
    }
    let adj_lo = match listed.lower() {
        Some(l) => Some(l.checked_sub(fixed_sum)?),
        None => None,
    };
    let adj_hi = match listed.upper() {
        Some(u) => Some(u.checked_sub(fixed_sum)?),
        None => None,
    };
    let mut live: Vec<(u32, i64)> = Vec::with_capacity(live_count);
    for &(slot, a) in listed.terms() {
        if a == 0 {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let b = *boxes.get(idx)?;
        let o = *opens.get(idx)?;
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        live.push((slot, a));
    }

    if let Some(hi) = adj_hi
        && let Some(payload) =
            try_at_most_one_sense(row_slot, &live, hi, SenseUpper::Upper, adj_lo, boxes)
    {
        return Some(payload);
    }
    if let Some(lo) = adj_lo
        && let Some(neg_lo) = lo.checked_neg()
        && let Some(payload) = try_at_most_one_sense(
            row_slot,
            &live,
            neg_lo,
            SenseUpper::LowerNegated,
            adj_hi,
            boxes,
        )
    {
        return Some(payload);
    }

    None
}

fn try_at_most_one_sense(
    row_slot: u32,
    live: &[(u32, i64)],
    rhs: i128,
    sense: SenseUpper,
    other_side: Option<i128>,
    boxes: &[domain::Bounds],
) -> Option<AtMostOnePayload> {
    let mut inactive_sum = 0_i128;
    let mut max_w = 0_u128;
    let mut min1 = u128::MAX;
    let mut min2 = u128::MAX;
    let mut lits = Vec::with_capacity(live.len());

    for &(slot, raw_a) in live {
        let idx = usize::try_from(slot).ok()?;
        let b = *boxes.get(idx)?;
        let a = match sense {
            SenseUpper::Upper => raw_a,
            SenseUpper::LowerNegated => raw_a.checked_neg()?,
        };
        let inactive_val = if a > 0 { b.lower() } else { b.upper() };
        inactive_sum =
            inactive_sum.checked_add(i128::from(a).checked_mul(i128::from(inactive_val))?)?;
        let w = i128::from(a).unsigned_abs();
        if w == 0 {
            return None;
        }
        max_w = max_w.max(w);
        if w < min1 {
            min2 = min1;
            min1 = w;
        } else if w < min2 {
            min2 = w;
        }
        lits.push(clique::Literal::new(
            slot,
            clique::Polarity::from_coeff(i128::from(a)),
        )?);
    }

    let cap = rhs.checked_sub(inactive_sum)?;
    if cap < 0 {
        return None;
    }
    let cap_u128 = u128::try_from(cap).ok()?;
    if max_w > cap_u128 || min1.saturating_add(min2) <= cap_u128 {
        return None;
    }

    let case0_violates_row = match sense {
        SenseUpper::Upper => other_side.is_some_and(|lo| inactive_sum < lo),
        SenseUpper::LowerNegated => {
            other_side.is_some_and(|hi| inactive_sum.checked_neg().is_some_and(|act| act > hi))
        }
    };
    lits.sort_unstable();

    Some(AtMostOnePayload {
        row: row_slot,
        literals: lits,
        case0_violates_row,
    })
}

fn disjunctive_covering_refutes(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    payload: &AtMostOnePayload,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, ()> {
    let k = payload.literals.len();
    if k < 2 {
        return Ok(false);
    }
    scratch.disj.prepare_k(k);
    scratch.disj.reset_col_summaries();

    for (m, &lit) in payload.literals.iter().enumerate() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel) || !scheduler.poll().is_continue() {
            scratch.disj.reset_col_summaries();
            return Err(());
        }
        let u_slot = lit.column();
        let Ok(u_idx) = usize::try_from(u_slot) else {
            continue;
        };
        let Some(&u_bounds) = scratch.boxes.get(u_idx) else {
            continue;
        };
        let (inactive_val, active_val) = match lit.polarity() {
            clique::Polarity::Positive => (u_bounds.lower(), u_bounds.upper()),
            clique::Polarity::Negated => (u_bounds.upper(), u_bounds.lower()),
        };

        let m_infeasible = collect_m_inactive_consequences(
            model,
            scratch,
            payload.row,
            (u_slot, inactive_val),
            scheduler,
            cancel,
        )?;
        if m_infeasible {
            if let Some(flag) = scratch.disj.inactive_self_infeasible.get_mut(m) {
                *flag = true;
            }
        } else {
            merge_m_into_summaries(scratch, m);
        }

        let active_infeasible = collect_m_active_consequences(
            model,
            scratch,
            payload.row,
            (m, u_slot, active_val),
            scheduler,
            cancel,
        )?;
        if active_infeasible && let Some(flag) = scratch.disj.active_self_infeasible.get_mut(m) {
            *flag = true;
        }
    }

    let inactive_infeasible_count = scratch
        .disj
        .inactive_self_infeasible
        .iter()
        .filter(|&&f| f)
        .count();
    if inactive_infeasible_count >= 2 {
        scratch.disj.reset_col_summaries();
        return Ok(true);
    }

    let (crossed_count, row_list) =
        collect_crossed_and_touched_rows(model, scratch, payload.row, scheduler, cancel)?;

    let mut pure_case0_bad_rows = 0_usize;

    for r_slot in row_list {
        if scheduler::PresolveScheduler::flag_cancelled(cancel) || !scheduler.poll().is_continue() {
            scratch.disj.reset_col_summaries();
            return Err(());
        }
        let Ok(r_idx) = usize::try_from(r_slot) else {
            continue;
        };
        let Some(listed) = model.rows.get(r_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
            || has_duplicate_slots(listed.terms())
        {
            continue;
        }
        let work = u64::try_from(listed.terms().len() / 8 + 1).unwrap_or(1);
        if !scheduler.record_work(work).is_running() {
            scratch.disj.reset_col_summaries();
            return Err(());
        }
        evaluate_disjunctive_row(scratch, listed, &mut pure_case0_bad_rows);
    }

    let case0_refuted = payload.case0_violates_row
        || inactive_infeasible_count > 0
        || crossed_count > 0
        || pure_case0_bad_rows > 0;
    if !case0_refuted {
        scratch.disj.reset_col_summaries();
        return Ok(false);
    }

    let mut all_refuted = true;
    for j in 0..k {
        let inactive_other_bad = if inactive_infeasible_count == 1 {
            !scratch
                .disj
                .inactive_self_infeasible
                .get(j)
                .copied()
                .unwrap_or(false)
        } else {
            false
        };
        let active_bad = scratch
            .disj
            .active_self_infeasible
            .get(j)
            .copied()
            .unwrap_or(false);
        let crossed_bad = scratch
            .disj
            .survives_crossed_count
            .get(j)
            .copied()
            .unwrap_or(0)
            < crossed_count;
        let row_bad = isize::try_from(pure_case0_bad_rows)
            .ok()
            .and_then(|c0| c0.checked_add(scratch.disj.bad_delta.get(j).copied().unwrap_or(0)))
            .is_some_and(|tot| tot > 0);

        if inactive_other_bad || active_bad || crossed_bad || row_bad {
            continue;
        }
        if active_j_refutes_surviving(model, scratch, j, scheduler, cancel)? {
            continue;
        }
        all_refuted = false;
        break;
    }

    scratch.disj.reset_col_summaries();
    Ok(all_refuted)
}

fn collect_m_inactive_consequences(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    skip_row: u32,
    (u_slot, inactive_val): (u32, i64),
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, ()> {
    let stamp = scratch.disj.next_m_stamp();
    let val_128 = i128::from(inactive_val);
    if !apply_m_bound(scratch, stamp, u_slot, domain::Side::Lower, val_128)
        || !apply_m_bound(scratch, stamp, u_slot, domain::Side::Upper, val_128)
    {
        reset_m_queued(scratch);
        return Ok(true);
    }

    let mut chain_steps = 0_usize;
    let base_view = model.base_column_view();
    while let Some(c_slot) = scratch.disj.m_queue.pop() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel) {
            reset_m_queued(scratch);
            return Err(());
        }
        let is_seed = c_slot == u_slot;
        if !is_seed && chain_steps >= MAX_DISJ_CHAIN_STEPS {
            continue;
        }
        let (c_lo, c_hi) = m_bounds_of(scratch, stamp, c_slot);
        let c_fixed = match (c_lo, c_hi) {
            (Some(l), Some(h)) if l == h => Some(l),
            _ => None,
        };
        if let Some(1) = c_fixed {
            for &(forced_slot, _) in model.indicators.by_literal(c_slot) {
                if !apply_m_bound(scratch, stamp, forced_slot, domain::Side::Upper, 0) {
                    reset_m_queued(scratch);
                    return Ok(true);
                }
            }
        }
        if let Some(fixed_i128) = c_fixed
            && let Ok(fixed_i64) = i64::try_from(fixed_i128)
            && let Some(impls) = model.implications
            && let Some(pol) = clique::unit_polarity(base_view, c_slot, fixed_i64)
            && let Some(lit) = clique::Literal::new(c_slot, pol)
        {
            for &(to_lit, witness) in impls.edges_of(lit) {
                if !matches!(witness, graph::Witness::Row(_)) {
                    continue;
                }
                let Some(to_val) = clique::unit_literal_value(base_view, to_lit) else {
                    continue;
                };
                let tv = i128::from(to_val);
                if !apply_m_bound(scratch, stamp, to_lit.column(), domain::Side::Lower, tv)
                    || !apply_m_bound(scratch, stamp, to_lit.column(), domain::Side::Upper, tv)
                {
                    reset_m_queued(scratch);
                    return Ok(true);
                }
            }
            for imp_b in impls.bounds_of(lit) {
                if !matches!(imp_b.witness, graph::Witness::Row(_)) {
                    continue;
                }
                if !apply_m_bound(
                    scratch,
                    stamp,
                    imp_b.column,
                    imp_b.side,
                    i128::from(imp_b.value),
                ) {
                    reset_m_queued(scratch);
                    return Ok(true);
                }
            }
        }

        let Ok(c_idx) = usize::try_from(c_slot) else {
            continue;
        };
        let Some(inc) = model.by_column.get(c_idx) else {
            continue;
        };
        for &(r_slot, coeff) in inc {
            if coeff == 0 || r_slot == skip_row {
                continue;
            }
            let Ok(r_idx) = usize::try_from(r_slot) else {
                continue;
            };
            let Some(listed) = model.rows.get(r_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
                || listed.terms().len() > MAX_PROBE_ROW_LEN
            {
                continue;
            }
            if !is_seed {
                if listed.terms().len() > 8 {
                    continue;
                }
                let unfixed = count_unfixed_in_scratch(listed.terms(), scratch);
                if unfixed > 2 {
                    continue;
                }
                chain_steps = chain_steps.saturating_add(1);
                if chain_steps > MAX_DISJ_CHAIN_STEPS {
                    break;
                }
            }
            let row_w = u64::try_from(listed.terms().len() / 8 + 1).unwrap_or(1);
            if !scheduler.record_work(row_w).is_running() {
                reset_m_queued(scratch);
                return Err(());
            }
            if propagate_m_row(model, scratch, stamp, listed) {
                reset_m_queued(scratch);
                return Ok(true);
            }
        }
    }

    reset_m_queued(scratch);
    Ok(false)
}

fn reset_m_queued(scratch: &mut ProbeScratch) {
    for &slot in &scratch.disj.m_touched {
        if let Ok(idx) = usize::try_from(slot)
            && let Some(q) = scratch.disj.m_queued.get_mut(idx)
        {
            *q = 0;
        }
    }
    scratch.disj.m_queue.clear();
}

fn count_unfixed_in_scratch(terms: &[(u32, i64)], scratch: &ProbeScratch) -> usize {
    let mut count = 0_usize;
    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return usize::MAX;
        };
        let (Some(&b), Some(&o)) = (scratch.boxes.get(idx), scratch.opens.get(idx)) else {
            return usize::MAX;
        };
        if !(o.both_bounded() && b.is_fixed()) {
            count = count.saturating_add(1);
        }
    }

    count
}

fn m_bounds_of(scratch: &ProbeScratch, stamp: u32, col_slot: u32) -> (Option<i128>, Option<i128>) {
    let Ok(idx) = usize::try_from(col_slot) else {
        return (None, None);
    };
    if scratch.disj.m_stamp.get(idx).copied() == Some(stamp) {
        return (
            scratch.disj.m_lo.get(idx).copied().flatten(),
            scratch.disj.m_hi.get(idx).copied().flatten(),
        );
    }
    let (Some(&b), Some(&o)) = (scratch.boxes.get(idx), scratch.opens.get(idx)) else {
        return (None, None);
    };

    (
        (!o.is_lower_open()).then(|| i128::from(b.lower())),
        (!o.is_upper_open()).then(|| i128::from(b.upper())),
    )
}

fn apply_m_bound(
    scratch: &mut ProbeScratch,
    stamp: u32,
    col_slot: u32,
    side: domain::Side,
    val: i128,
) -> bool {
    let Ok(idx) = usize::try_from(col_slot) else {
        return true;
    };
    let (mut cur_lo, mut cur_hi) = m_bounds_of(scratch, stamp, col_slot);
    let narrowed = match side {
        domain::Side::Lower => {
            if cur_hi.is_some_and(|h| val > h) {
                return false;
            }
            if cur_lo.is_none_or(|l| val > l) {
                cur_lo = Some(val);
                true
            } else {
                false
            }
        }
        domain::Side::Upper => {
            if cur_lo.is_some_and(|l| val < l) {
                return false;
            }
            if cur_hi.is_none_or(|h| val < h) {
                cur_hi = Some(val);
                true
            } else {
                false
            }
        }
    };
    if !narrowed {
        return true;
    }
    let first_touch = scratch.disj.m_stamp.get(idx).copied() != Some(stamp);
    if let Some(st) = scratch.disj.m_stamp.get_mut(idx) {
        *st = stamp;
    }
    if let Some(dst) = scratch.disj.m_lo.get_mut(idx) {
        *dst = cur_lo;
    }
    if let Some(dst) = scratch.disj.m_hi.get_mut(idx) {
        *dst = cur_hi;
    }
    if first_touch {
        scratch.disj.m_touched.push(col_slot);
    }
    if let Some(q) = scratch.disj.m_queued.get_mut(idx)
        && *q == 0
    {
        *q = 1;
        scratch.disj.m_queue.push(col_slot);
    }

    true
}

fn propagate_m_row(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    stamp: u32,
    listed: &working_row::Row,
) -> bool {
    let Some((least, open_least, most, open_most)) = compute_m_span(listed.terms(), scratch, stamp)
    else {
        return false;
    };
    if listed.lower().is_some_and(|l| open_most == 0 && most < l)
        || listed.upper().is_some_and(|u| open_least == 0 && least > u)
    {
        return true;
    }
    for &(col_slot, coeff) in listed.terms() {
        if coeff == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        let Some(&kind) = model.kinds.get(col_idx) else {
            continue;
        };
        let (c_lo, c_hi) = m_bounds_of(scratch, stamp, col_slot);
        let Some((own_least, own_most)) = reach_opt(coeff, c_lo, c_hi) else {
            continue;
        };
        let rest_least = match own_least {
            Some(own) if open_least == 0 => least.checked_sub(own),
            Some(_) => None,
            None => (open_least == 1).then_some(least),
        };
        let rest_most = match own_most {
            Some(own) if open_most == 0 => most.checked_sub(own),
            Some(_) => None,
            None => (open_most == 1).then_some(most),
        };
        let ded = implied::Implied::from_rest(
            (rest_least, rest_most),
            (listed.lower(), listed.upper()),
            coeff,
            kind,
        );
        for (side, val) in ded.into_iter().flatten() {
            if !apply_m_bound(scratch, stamp, col_slot, side, val) {
                return true;
            }
        }
    }

    false
}

fn compute_m_span(
    terms: &[(u32, i64)],
    scratch: &ProbeScratch,
    stamp: u32,
) -> Option<(i128, u32, i128, u32)> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;
    for &(slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let (lo, hi) = m_bounds_of(scratch, stamp, slot);
        let (t_least, t_most) = reach_opt(coeff, lo, hi)?;
        match t_least {
            Some(v) => least = least.checked_add(v)?,
            None => open_least = open_least.saturating_add(1),
        }
        match t_most {
            Some(v) => most = most.checked_add(v)?,
            None => open_most = open_most.saturating_add(1),
        }
    }

    Some((least, open_least, most, open_most))
}

fn merge_m_into_summaries(scratch: &mut ProbeScratch, m: usize) {
    let touched = std::mem::take(&mut scratch.disj.m_touched);
    for col_slot in touched {
        let Ok(c_idx) = usize::try_from(col_slot) else {
            continue;
        };
        let (Some(&base_b), Some(&base_o)) = (scratch.boxes.get(c_idx), scratch.opens.get(c_idx))
        else {
            continue;
        };
        let m_lo = scratch.disj.m_lo.get(c_idx).copied().flatten();
        let m_hi = scratch.disj.m_hi.get(c_idx).copied().flatten();
        let tighter_lo = m_lo.filter(|&v| base_o.is_lower_open() || v > i128::from(base_b.lower()));
        let tighter_hi = m_hi.filter(|&v| base_o.is_upper_open() || v < i128::from(base_b.upper()));
        if tighter_lo.is_none() && tighter_hi.is_none() {
            continue;
        }
        let s_idx = match scratch.disj.col_summary_idx.get(c_idx).copied() {
            Some(idx) if idx != u32::MAX => usize::try_from(idx).unwrap_or(0),
            _ => {
                let next_idx = scratch.disj.col_summaries.len();
                if let Ok(idx_u32) = u32::try_from(next_idx)
                    && let Some(dst) = scratch.disj.col_summary_idx.get_mut(c_idx)
                {
                    *dst = idx_u32;
                    scratch.disj.col_touched.push(col_slot);
                    scratch.disj.col_summaries.push(ColDisjSummary::default());
                    next_idx
                } else {
                    continue;
                }
            }
        };
        if let Some(summary) = scratch.disj.col_summaries.get_mut(s_idx) {
            if let Some(v) = tighter_lo {
                summary.record_lower(v, m);
            }
            if let Some(v) = tighter_hi {
                summary.record_upper(v, m);
            }
        }
    }
}

fn collect_m_active_consequences(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    skip_row: u32,
    (m, u_slot, active_val): (usize, u32, i64),
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, ()> {
    let stamp = scratch.disj.next_m_stamp();
    let val_128 = i128::from(active_val);
    if !apply_m_bound(scratch, stamp, u_slot, domain::Side::Lower, val_128)
        || !apply_m_bound(scratch, stamp, u_slot, domain::Side::Upper, val_128)
    {
        reset_m_queued(scratch);
        return Ok(true);
    }

    if active_val == 1 {
        for &(forced_slot, _) in model.indicators.by_literal(u_slot) {
            if !apply_m_bound(scratch, stamp, forced_slot, domain::Side::Upper, 0) {
                reset_m_queued(scratch);
                return Ok(true);
            }
        }
    }
    let base_view = model.base_column_view();
    if let Some(impls) = model.implications
        && let Some(pol) = clique::unit_polarity(base_view, u_slot, active_val)
        && let Some(lit) = clique::Literal::new(u_slot, pol)
    {
        for &(to_lit, witness) in impls.edges_of(lit) {
            if !matches!(witness, graph::Witness::Row(_)) {
                continue;
            }
            let Some(to_val) = clique::unit_literal_value(base_view, to_lit) else {
                continue;
            };
            let tv = i128::from(to_val);
            if !apply_m_bound(scratch, stamp, to_lit.column(), domain::Side::Lower, tv)
                || !apply_m_bound(scratch, stamp, to_lit.column(), domain::Side::Upper, tv)
            {
                reset_m_queued(scratch);
                return Ok(true);
            }
        }
        for imp_b in impls.bounds_of(lit) {
            if !matches!(imp_b.witness, graph::Witness::Row(_)) {
                continue;
            }
            if !apply_m_bound(
                scratch,
                stamp,
                imp_b.column,
                imp_b.side,
                i128::from(imp_b.value),
            ) {
                reset_m_queued(scratch);
                return Ok(true);
            }
        }
    }

    let Ok(u_idx) = usize::try_from(u_slot) else {
        reset_m_queued(scratch);
        return Ok(false);
    };
    if let Some(inc) = model.by_column.get(u_idx) {
        for &(r_slot, coeff) in inc {
            if coeff == 0 || r_slot == skip_row {
                continue;
            }
            if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                reset_m_queued(scratch);
                return Err(());
            }
            let Ok(r_idx) = usize::try_from(r_slot) else {
                continue;
            };
            let Some(listed) = model.rows.get(r_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
                || listed.terms().len() > MAX_PROBE_ROW_LEN
            {
                continue;
            }
            let row_w = u64::try_from(listed.terms().len() / 8 + 1).unwrap_or(1);
            if !scheduler.record_work(row_w).is_running() {
                reset_m_queued(scratch);
                return Err(());
            }
            if propagate_m_row(model, scratch, stamp, listed) {
                reset_m_queued(scratch);
                return Ok(true);
            }
        }
    }

    if let Some(dst) = scratch.disj.active_tightenings.get_mut(m) {
        for &c_slot in &scratch.disj.m_touched {
            if let Ok(ci) = usize::try_from(c_slot) {
                let lo = scratch.disj.m_lo.get(ci).copied().flatten();
                let hi = scratch.disj.m_hi.get(ci).copied().flatten();
                dst.push(ActiveTightening {
                    col_slot: c_slot,
                    lo,
                    hi,
                });
            }
        }
    }

    reset_m_queued(scratch);
    Ok(false)
}

fn collect_crossed_and_touched_rows(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    skip_row: u32,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<(usize, Vec<u32>), ()> {
    let mut crossed_count = 0_usize;
    let num_summaries = scratch.disj.col_summaries.len();
    scratch.disj.col_crossed.resize(num_summaries, 0);

    for pos in 0..scratch.disj.col_touched.len() {
        let Some(&c_slot) = scratch.disj.col_touched.get(pos) else {
            continue;
        };
        let Ok(c_idx) = usize::try_from(c_slot) else {
            continue;
        };
        let (Some(&base_b), Some(&base_o)) = (scratch.boxes.get(c_idx), scratch.opens.get(c_idx))
        else {
            continue;
        };
        let Some(&summary) = scratch.disj.col_summaries.get(pos) else {
            continue;
        };
        let base_lo = (!base_o.is_lower_open()).then(|| i128::from(base_b.lower()));
        let base_hi = (!base_o.is_upper_open()).then(|| i128::from(base_b.upper()));
        let lo_0 = merge_lo(base_lo, summary.best_lo.map(|(v, _)| v));
        let hi_0 = merge_hi(base_hi, summary.best_hi.map(|(v, _)| v));
        if matches!((lo_0, hi_0), (Some(l), Some(h)) if l > h) {
            crossed_count = crossed_count.saturating_add(1);
            if let Some(flag) = scratch.disj.col_crossed.get_mut(pos) {
                *flag = 1;
            }
            let owner_lo = summary.best_lo.map(|(_, m)| m);
            let owner_hi = summary.best_hi.map(|(_, m)| m);
            let owners = [owner_lo, owner_hi.filter(|&hi| Some(hi) != owner_lo)];
            for owner in owners.into_iter().flatten() {
                let lo_j = merge_lo(base_lo, summary.lower_without(owner));
                let hi_j = merge_hi(base_hi, summary.upper_without(owner));
                if !matches!((lo_j, hi_j), (Some(l), Some(h)) if l > h)
                    && let Some(cnt) = scratch.disj.survives_crossed_count.get_mut(owner)
                {
                    *cnt = cnt.saturating_add(1);
                }
            }
        }
    }

    let r_stamp = scratch.disj.next_row_stamp();
    for pos in 0..scratch.disj.col_touched.len() {
        if scratch.disj.col_crossed.get(pos).copied() == Some(1) {
            continue;
        }
        let Some(&c_slot) = scratch.disj.col_touched.get(pos) else {
            continue;
        };
        let Ok(c_idx) = usize::try_from(c_slot) else {
            continue;
        };
        let Some(inc) = model.by_column.get(c_idx) else {
            continue;
        };
        let inc_w = u64::try_from(inc.len() / 8 + 1).unwrap_or(1);
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(inc_w).is_running()
        {
            return Err(());
        }
        for &(r_slot, coeff) in inc {
            if coeff == 0 || r_slot == skip_row {
                continue;
            }
            let Ok(r_idx) = usize::try_from(r_slot) else {
                continue;
            };
            if scratch.disj.row_stamp.get(r_idx).copied() == Some(r_stamp) {
                continue;
            }
            let Some(listed) = model.rows.get(r_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
                || listed.terms().len() > MAX_PROBE_ROW_LEN
            {
                continue;
            }
            if let Some(dst) = scratch.disj.row_stamp.get_mut(r_idx) {
                *dst = r_stamp;
            }
            scratch.disj.touched_rows.push(r_slot);
        }
    }

    let mut rows = std::mem::take(&mut scratch.disj.touched_rows);
    rows.sort_unstable();
    Ok((crossed_count, rows))
}

fn evaluate_disjunctive_row(
    scratch: &mut ProbeScratch,
    listed: &working_row::Row,
    case0_bad_rows: &mut usize,
) {
    let rj_stamp = scratch.disj.next_rj_stamp();
    let mut least_0 = 0_i128;
    let mut open_least_0 = 0_u32;
    let mut most_0 = 0_i128;
    let mut open_most_0 = 0_u32;

    for &(c_slot, coeff) in listed.terms() {
        if coeff == 0 {
            continue;
        }
        let Ok(c_idx) = usize::try_from(c_slot) else {
            return;
        };
        let (Some(&base_b), Some(&base_o)) = (scratch.boxes.get(c_idx), scratch.opens.get(c_idx))
        else {
            return;
        };
        let base_lo = (!base_o.is_lower_open()).then(|| i128::from(base_b.lower()));
        let base_hi = (!base_o.is_upper_open()).then(|| i128::from(base_b.upper()));
        let s_idx_opt = scratch
            .disj
            .col_summary_idx
            .get(c_idx)
            .copied()
            .filter(|&idx| idx != u32::MAX)
            .and_then(|idx| usize::try_from(idx).ok());

        let (lo_0, hi_0, summary_opt) = match s_idx_opt {
            Some(s_idx) if scratch.disj.col_crossed.get(s_idx).copied() != Some(1) => {
                if let Some(&summary) = scratch.disj.col_summaries.get(s_idx) {
                    (
                        merge_lo(base_lo, summary.best_lo.map(|(v, _)| v)),
                        merge_hi(base_hi, summary.best_hi.map(|(v, _)| v)),
                        Some(summary),
                    )
                } else {
                    (base_lo, base_hi, None)
                }
            }
            _ => (base_lo, base_hi, None),
        };

        let Some((term_least_0, term_most_0)) = reach_opt(coeff, lo_0, hi_0) else {
            return;
        };
        match term_least_0 {
            Some(v) => {
                let Some(next) = least_0.checked_add(v) else {
                    return;
                };
                least_0 = next;
            }
            None => open_least_0 = open_least_0.saturating_add(1),
        }
        match term_most_0 {
            Some(v) => {
                let Some(next) = most_0.checked_add(v) else {
                    return;
                };
                most_0 = next;
            }
            None => open_most_0 = open_most_0.saturating_add(1),
        }

        if let Some(summary) = summary_opt {
            let owner_lo = summary.best_lo.map(|(_, m)| m);
            let owner_hi = summary.best_hi.map(|(_, m)| m);
            let mut owners: [Option<usize>; 2] = [owner_lo, None];
            if owner_hi.is_some() && owner_hi != owner_lo {
                owners[1] = owner_hi;
            }
            for j in owners.into_iter().flatten() {
                let lo_j = merge_lo(base_lo, summary.lower_without(j));
                let hi_j = merge_hi(base_hi, summary.upper_without(j));
                let Some((term_least_j, term_most_j)) = reach_opt(coeff, lo_j, hi_j) else {
                    mark_rj_overflow(&mut scratch.disj, rj_stamp, j);
                    continue;
                };
                if term_least_j == term_least_0 && term_most_j == term_most_0 {
                    continue;
                }
                accumulate_rj_delta(
                    &mut scratch.disj,
                    rj_stamp,
                    j,
                    (term_least_0, term_least_j),
                    (term_most_0, term_most_j),
                );
            }
        }
    }

    let r_bad_0 = listed
        .lower()
        .is_some_and(|l| open_most_0 == 0 && most_0 < l)
        || listed
            .upper()
            .is_some_and(|u| open_least_0 == 0 && least_0 > u);
    if !r_bad_0 {
        return;
    }

    *case0_bad_rows = case0_bad_rows.saturating_add(1);
    for &j in &scratch.disj.r_touched_j {
        let overflow = scratch.disj.r_j_overflow.get(j).copied().unwrap_or(0) != 0;
        let still_bad = if overflow {
            false
        } else {
            let d_least = scratch.disj.r_delta_least.get(j).copied().unwrap_or(0);
            let d_o_least = scratch.disj.r_delta_open_least.get(j).copied().unwrap_or(0);
            let d_most = scratch.disj.r_delta_most.get(j).copied().unwrap_or(0);
            let d_o_most = scratch.disj.r_delta_open_most.get(j).copied().unwrap_or(0);
            let o_least_j = i32::try_from(open_least_0)
                .ok()
                .and_then(|o| o.checked_add(d_o_least));
            let o_most_j = i32::try_from(open_most_0)
                .ok()
                .and_then(|o| o.checked_add(d_o_most));
            let least_j = least_0.checked_add(d_least);
            let most_j = most_0.checked_add(d_most);
            let lo_bad = listed
                .lower()
                .zip(most_j)
                .zip(o_most_j)
                .is_some_and(|((l, m), om)| om == 0 && m < l);
            let hi_bad = listed
                .upper()
                .zip(least_j)
                .zip(o_least_j)
                .is_some_and(|((u, l), ol)| ol == 0 && l > u);
            lo_bad || hi_bad
        };
        if !still_bad && let Some(bd) = scratch.disj.bad_delta.get_mut(j) {
            *bd = bd.saturating_sub(1);
        }
    }
}

fn ensure_rj_slot(disj: &mut DisjunctiveScratch, rj_stamp: u32, j: usize) {
    if disj.r_j_stamp.get(j).copied() != Some(rj_stamp) {
        if let Some(st) = disj.r_j_stamp.get_mut(j) {
            *st = rj_stamp;
        }
        if let Some(d) = disj.r_delta_least.get_mut(j) {
            *d = 0;
        }
        if let Some(d) = disj.r_delta_open_least.get_mut(j) {
            *d = 0;
        }
        if let Some(d) = disj.r_delta_most.get_mut(j) {
            *d = 0;
        }
        if let Some(d) = disj.r_delta_open_most.get_mut(j) {
            *d = 0;
        }
        if let Some(d) = disj.r_j_overflow.get_mut(j) {
            *d = 0;
        }
        disj.r_touched_j.push(j);
    }
}

fn mark_rj_overflow(disj: &mut DisjunctiveScratch, rj_stamp: u32, j: usize) {
    ensure_rj_slot(disj, rj_stamp, j);
    if let Some(d) = disj.r_j_overflow.get_mut(j) {
        *d = 1;
    }
}

fn accumulate_rj_delta(
    disj: &mut DisjunctiveScratch,
    rj_stamp: u32,
    j: usize,
    (least_0, least_j): (Option<i128>, Option<i128>),
    (most_0, most_j): (Option<i128>, Option<i128>),
) {
    ensure_rj_slot(disj, rj_stamp, j);
    if disj.r_j_overflow.get(j).copied() == Some(1) {
        return;
    }
    let apply_side = |val_0: Option<i128>,
                      val_j: Option<i128>,
                      acc_val: Option<&mut i128>,
                      acc_open: Option<&mut i32>|
     -> bool {
        let (delta_v, delta_o) = match (val_0, val_j) {
            (Some(v0), Some(vj)) => match vj.checked_sub(v0) {
                Some(d) => (d, 0_i32),
                None => return false,
            },
            (Some(v0), None) => match v0.checked_neg() {
                Some(d) => (d, 1_i32),
                None => return false,
            },
            (None, Some(vj)) => (vj, -1_i32),
            (None, None) => (0_i128, 0_i32),
        };
        if let Some(dst) = acc_val {
            let Some(next) = dst.checked_add(delta_v) else {
                return false;
            };
            *dst = next;
        }
        if let Some(dst) = acc_open {
            let Some(next) = dst.checked_add(delta_o) else {
                return false;
            };
            *dst = next;
        }
        true
    };
    let ok_least = apply_side(
        least_0,
        least_j,
        disj.r_delta_least.get_mut(j),
        disj.r_delta_open_least.get_mut(j),
    );
    let ok_most = apply_side(
        most_0,
        most_j,
        disj.r_delta_most.get_mut(j),
        disj.r_delta_open_most.get_mut(j),
    );
    if (!ok_least || !ok_most)
        && let Some(ov) = disj.r_j_overflow.get_mut(j)
    {
        *ov = 1;
    }
}

fn active_j_refutes_surviving(
    model: &ProbeModel<'_>,
    scratch: &mut ProbeScratch,
    j: usize,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, ()> {
    let active_len = scratch.disj.active_tightenings.get(j).map_or(0, Vec::len);
    if active_len == 0 {
        return Ok(false);
    }
    let stamp = scratch.disj.next_m_stamp();
    for k in 0..active_len {
        let Some(&ActiveTightening {
            col_slot: c_slot,
            lo: a_lo,
            hi: a_hi,
        }) = scratch
            .disj
            .active_tightenings
            .get(j)
            .and_then(|v| v.get(k))
        else {
            continue;
        };
        if let Some(v) = a_lo
            && !apply_m_bound(scratch, stamp, c_slot, domain::Side::Lower, v)
        {
            reset_m_queued(scratch);
            return Ok(true);
        }
        if let Some(v) = a_hi
            && !apply_m_bound(scratch, stamp, c_slot, domain::Side::Upper, v)
        {
            reset_m_queued(scratch);
            return Ok(true);
        }
    }

    let r_stamp = scratch.disj.next_row_stamp();
    for k in 0..active_len {
        let Some(&ActiveTightening {
            col_slot: c_slot, ..
        }) = scratch
            .disj
            .active_tightenings
            .get(j)
            .and_then(|v| v.get(k))
        else {
            continue;
        };
        let Ok(c_idx) = usize::try_from(c_slot) else {
            continue;
        };
        let Some(inc) = model.by_column.get(c_idx) else {
            continue;
        };
        for &(r_slot, coeff) in inc {
            if coeff == 0 {
                continue;
            }
            let Ok(r_idx) = usize::try_from(r_slot) else {
                continue;
            };
            if scratch.disj.row_stamp.get(r_idx).copied() == Some(r_stamp) {
                continue;
            }
            if let Some(dst) = scratch.disj.row_stamp.get_mut(r_idx) {
                *dst = r_stamp;
            }
            scratch.disj.touched_rows.push(r_slot);
        }
    }
    let candidate_rows = std::mem::take(&mut scratch.disj.touched_rows);
    let mut refuted = false;
    for r_slot in candidate_rows {
        if scheduler::PresolveScheduler::flag_cancelled(cancel) {
            reset_m_queued(scratch);
            return Err(());
        }
        let Ok(r_idx) = usize::try_from(r_slot) else {
            continue;
        };
        let Some(listed) = model.rows.get(r_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
            || listed.terms().len() > MAX_PROBE_ROW_LEN
        {
            continue;
        }
        let work = u64::try_from(listed.terms().len() / 8 + 1).unwrap_or(1);
        if !scheduler.record_work(work).is_running() {
            reset_m_queued(scratch);
            return Err(());
        }
        let mut least = 0_i128;
        let mut open_least = 0_u32;
        let mut most = 0_i128;
        let mut open_most = 0_u32;
        let mut ok = true;
        for &(c_slot, coeff) in listed.terms() {
            if coeff == 0 {
                continue;
            }
            let Ok(c_idx) = usize::try_from(c_slot) else {
                ok = false;
                break;
            };
            let (Some(&base_b), Some(&base_o)) =
                (scratch.boxes.get(c_idx), scratch.opens.get(c_idx))
            else {
                ok = false;
                break;
            };
            let mut lo = (!base_o.is_lower_open()).then(|| i128::from(base_b.lower()));
            let mut hi = (!base_o.is_upper_open()).then(|| i128::from(base_b.upper()));
            if let Some(&s_idx_u32) = scratch.disj.col_summary_idx.get(c_idx)
                && s_idx_u32 != u32::MAX
                && let Ok(s_idx) = usize::try_from(s_idx_u32)
                && scratch.disj.col_crossed.get(s_idx).copied() != Some(1)
                && let Some(&summary) = scratch.disj.col_summaries.get(s_idx)
            {
                lo = merge_lo(lo, summary.lower_without(j));
                hi = merge_hi(hi, summary.upper_without(j));
            }
            if scratch.disj.m_stamp.get(c_idx).copied() == Some(stamp) {
                lo = merge_lo(lo, scratch.disj.m_lo.get(c_idx).copied().flatten());
                hi = merge_hi(hi, scratch.disj.m_hi.get(c_idx).copied().flatten());
            }
            if matches!((lo, hi), (Some(l), Some(h)) if l > h) {
                refuted = true;
                break;
            }
            let Some((tl, tm)) = reach_opt(coeff, lo, hi) else {
                ok = false;
                break;
            };
            match tl {
                Some(v) => match least.checked_add(v) {
                    Some(n) => least = n,
                    None => {
                        ok = false;
                        break;
                    }
                },
                None => open_least = open_least.saturating_add(1),
            }
            match tm {
                Some(v) => match most.checked_add(v) {
                    Some(n) => most = n,
                    None => {
                        ok = false;
                        break;
                    }
                },
                None => open_most = open_most.saturating_add(1),
            }
        }
        if refuted {
            break;
        }
        if ok
            && (listed.lower().is_some_and(|l| open_most == 0 && most < l)
                || listed.upper().is_some_and(|u| open_least == 0 && least > u))
        {
            refuted = true;
            break;
        }
    }

    reset_m_queued(scratch);
    Ok(refuted)
}

fn reach_opt(
    coeff: i64,
    lo: Option<i128>,
    hi: Option<i128>,
) -> Option<(Option<i128>, Option<i128>)> {
    let a = i128::from(coeff);
    if coeff > 0 {
        let least = match lo {
            Some(l) => Some(a.checked_mul(l)?),
            None => None,
        };
        let most = match hi {
            Some(h) => Some(a.checked_mul(h)?),
            None => None,
        };
        Some((least, most))
    } else if coeff < 0 {
        let least = match hi {
            Some(h) => Some(a.checked_mul(h)?),
            None => None,
        };
        let most = match lo {
            Some(l) => Some(a.checked_mul(l)?),
            None => None,
        };
        Some((least, most))
    } else {
        Some((Some(0), Some(0)))
    }
}

fn merge_lo(base: Option<i128>, tighter: Option<i128>) -> Option<i128> {
    match (base, tighter) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn merge_hi(base: Option<i128>, tighter: Option<i128>) -> Option<i128> {
    match (base, tighter) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn has_duplicate_slots(terms: &[(u32, i64)]) -> bool {
    let mut prev: Option<u32> = None;
    let mut sorted = true;
    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        if let Some(p) = prev {
            if p == slot {
                return true;
            }
            if p > slot {
                sorted = false;
                break;
            }
        }
        prev = Some(slot);
    }
    if sorted {
        return false;
    }

    let mut seen: Vec<u32> = terms
        .iter()
        .filter(|&&(_, a)| a != 0)
        .map(|&(slot, _)| slot)
        .collect();
    seen.sort_unstable();

    seen.windows(2).any(|w| w.first() == w.get(1))
}

fn build_replay_impls(
    view: ReplayView<'_>,
    cliques_idx: &mut replay_probe::ReplayCliqueIndex,
) -> Option<graph::ImplicationGraph> {
    let col_view = working_row::ColumnView::new(view.boxes, view.opens, view.kinds);
    let cliques = cliques_idx.get_or_update(view.rows, col_view)?;
    let mut impls = graph::ImplicationGraph::new(view.boxes.len());
    impls.populate_from(
        replay_probe::live_row_slices(view.rows),
        cliques,
        col_view,
        None,
        None,
    );

    Some(impls)
}

fn run_replay_branch(
    view: ReplayView<'_>,
    ind_index: &IndicatorIndex,
    impls: Option<&graph::ImplicationGraph>,
    target_col: u32,
    trial_val: i64,
) -> working_probe::BranchOutcome {
    let mut work_clock = milp_core::clock::WorkClock::new(
        milp_core::clock::WorkerId::new(0),
        milp_core::clock::FamilyWeights::uniform(),
    );
    let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
    let mut scratch = ProbeScratch::from_base(view.boxes, view.opens, view.rows.len());
    let model = ProbeModel {
        rows: view.rows,
        by_column: view.by_column,
        base_boxes: view.boxes,
        base_opens: view.opens,
        kinds: view.kinds,
        indicators: ind_index,
        implications: impls,
    };

    probe_branch_with_scratch(
        &model,
        &mut scratch,
        (target_col, trial_val, REPLAY_PROBE_STEP_CAP),
        &mut dummy_sched,
        None,
    )
}

fn add_indicator_probing_edges(
    view: ReplayView<'_>,
    ind_index: &IndicatorIndex,
    impls: &mut graph::ImplicationGraph,
) {
    let col_view = working_row::ColumnView::new(view.boxes, view.opens, view.kinds);
    let mut candidates: Vec<(Reverse<usize>, u32)> = Vec::new();
    for (col_idx, inc) in view.by_column.iter().enumerate() {
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        if !strengthen::RowMath::is_unit_span_integer(col_idx, view.boxes, view.opens, view.kinds) {
            continue;
        }
        let deg = inc
            .iter()
            .filter(|&&(r, a)| {
                a != 0
                    && usize::try_from(r)
                        .ok()
                        .and_then(|ri| view.rows.get(ri))
                        .is_some_and(|listed| listed.liveness() == working_row::Liveness::Live)
            })
            .count();
        if deg >= 2
            || ((!ind_index.by_literal(col_slot).is_empty() || ind_index.is_big_m_switch(col_slot))
                && deg >= 1)
        {
            candidates.push((Reverse(deg), col_slot));
        }
    }
    candidates.sort_unstable();
    candidates.truncate(MAX_PROBE_COLUMNS);

    let mut work_clock = milp_core::clock::WorkClock::new(
        milp_core::clock::WorkerId::new(0),
        milp_core::clock::FamilyWeights::uniform(),
    );
    let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
    let mut scratch = ProbeScratch::from_base(view.boxes, view.opens, view.rows.len());
    let model = ProbeModel {
        rows: view.rows,
        by_column: view.by_column,
        base_boxes: view.boxes,
        base_opens: view.opens,
        kinds: view.kinds,
        indicators: ind_index,
        implications: None,
    };

    for (_, col_slot) in candidates {
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        let Some(&bounds) = view.boxes.get(col_idx) else {
            continue;
        };
        for branch_val in [bounds.lower(), bounds.upper()] {
            let working_probe::BranchOutcome::Feasible { changes, .. } = probe_branch_with_scratch(
                &model,
                &mut scratch,
                (col_slot, branch_val, REPLAY_PROBE_STEP_CAP),
                &mut sched,
                None,
            ) else {
                continue;
            };
            let Some(from_pol) = clique::unit_polarity(col_view, col_slot, branch_val) else {
                continue;
            };
            let Some(from_lit) = clique::Literal::new(col_slot, from_pol) else {
                continue;
            };
            for (other_slot, new_b, new_o) in changes {
                if other_slot == col_slot {
                    continue;
                }
                let Ok(o_idx) = usize::try_from(other_slot) else {
                    continue;
                };
                if new_o.both_bounded()
                    && new_b.is_fixed()
                    && strengthen::RowMath::is_unit_span_integer(
                        o_idx, view.boxes, view.opens, view.kinds,
                    )
                    && let Some(to_pol) = clique::unit_polarity(col_view, other_slot, new_b.lower())
                    && let Some(to_lit) = clique::Literal::new(other_slot, to_pol)
                {
                    impls.add_implication(from_lit, to_lit, graph::Witness::Probing);
                }
            }
        }
    }
    impls.normalize();
}

/// Replay verifier fallback for indicator-aware [`record::Fixing::Probed`] fixings.
pub(crate) fn replay_verify_probed_fix(
    view: ReplayView<'_>,
    cliques_idx: &mut replay_probe::ReplayCliqueIndex,
    (col_id, value): (column::Id, i64),
) -> bool {
    let idx = col_id.slot();
    if !strengthen::RowMath::is_unit_span_integer(idx, view.boxes, view.opens, view.kinds) {
        return false;
    }
    let Some(&bounds) = view.boxes.get(idx) else {
        return false;
    };
    let other_val = if value == bounds.lower() {
        bounds.upper()
    } else if value == bounds.upper() {
        bounds.lower()
    } else {
        return false;
    };

    let ind_index = IndicatorIndex::build(
        view.rows,
        (view.boxes, view.opens, view.kinds),
        view.indicators,
        |_| false,
    );
    if matches!(
        run_replay_branch(view, &ind_index, None, col_id.get(), other_val),
        working_probe::BranchOutcome::Infeasible { .. }
    ) {
        return true;
    }
    let Some(mut impls) = build_replay_impls(view, cliques_idx) else {
        return false;
    };
    if matches!(
        run_replay_branch(view, &ind_index, Some(&impls), col_id.get(), other_val),
        working_probe::BranchOutcome::Infeasible { .. }
    ) {
        return true;
    }
    add_indicator_probing_edges(view, &ind_index, &mut impls);
    let Some(scc) = impls.analyze(|_| true, None) else {
        return false;
    };
    let expected_pol = if value == bounds.upper() {
        clique::Polarity::Positive
    } else {
        clique::Polarity::Negated
    };

    scc.forced
        .iter()
        .any(|&(c, pol)| c == col_id.get() && pol == expected_pol)
}

/// Replay verifier fallback for indicator-aware [`record::Record::ProbedTightened`] updates.
pub(crate) fn replay_verify_probed_tightened(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    (boxes, opens, kinds, indicators): (
        &mut [domain::Bounds],
        &mut [working_row::Open],
        &[column::Integrality],
        &[working::WorkingIndicator],
    ),
    cliques_idx: &mut replay_probe::ReplayCliqueIndex,
    (col_id, side, value, probe_id): (column::Id, domain::Side, i64, column::Id),
) -> bool {
    if !domain::Bounds::admits(i128::from(value)) {
        return false;
    }
    let Some(&cur) = boxes.get(col_id.slot()) else {
        return false;
    };
    let Some(&open) = opens.get(col_id.slot()) else {
        return false;
    };
    let strictly_narrower = match side {
        domain::Side::Lower => open.is_lower_open() || value > cur.lower(),
        domain::Side::Upper => open.is_upper_open() || value < cur.upper(),
    };
    if !strictly_narrower {
        return false;
    }
    let (next_lo, next_hi, next_o_lo, next_o_hi) = match side {
        domain::Side::Lower => (value, cur.upper(), false, open.is_upper_open()),
        domain::Side::Upper => (cur.lower(), value, open.is_lower_open(), false),
    };
    let Ok(next_bounds) = domain::Bounds::new(next_lo, next_hi) else {
        return false;
    };
    let Some(&probe_bounds) = boxes.get(probe_id.slot()) else {
        return false;
    };
    if !strengthen::RowMath::is_unit_span_integer(probe_id.slot(), boxes, opens, kinds) {
        return false;
    }

    let check_with_impls = |impls: Option<&graph::ImplicationGraph>| -> bool {
        let view = ReplayView {
            rows,
            by_column,
            boxes,
            opens,
            kinds,
            indicators,
        };
        let ind_index = IndicatorIndex::build(rows, (boxes, opens, kinds), indicators, |_| false);
        for branch_val in [probe_bounds.lower(), probe_bounds.upper()] {
            let out = run_replay_branch(view, &ind_index, impls, probe_id.get(), branch_val);
            let implied_ok = match out {
                working_probe::BranchOutcome::Infeasible { .. } => true,
                working_probe::BranchOutcome::Feasible { changes, .. } => {
                    changes.iter().any(|&(c, b, o)| {
                        c == col_id.get()
                            && match side {
                                domain::Side::Lower => !o.is_lower_open() && b.lower() >= value,
                                domain::Side::Upper => !o.is_upper_open() && b.upper() <= value,
                            }
                    })
                }
                working_probe::BranchOutcome::Interrupted => false,
            };
            if !implied_ok {
                return false;
            }
        }
        true
    };

    let mut verified = check_with_impls(None);
    if !verified {
        let view = ReplayView {
            rows,
            by_column,
            boxes,
            opens,
            kinds,
            indicators,
        };
        if let Some(impls) = build_replay_impls(view, cliques_idx) {
            verified = check_with_impls(Some(&impls));
        }
    }
    if !verified {
        return false;
    }
    if let Some(slot) = boxes.get_mut(col_id.slot()) {
        *slot = next_bounds;
    }
    if let Some(slot) = opens.get_mut(col_id.slot()) {
        *slot = working_row::Open::new(
            working_row::SideFreedom::from_open(next_o_lo),
            working_row::SideFreedom::from_open(next_o_hi),
        );
    }

    true
}

/// Replay verifier fallback for indicator-aware [`record::Record::ProbedSubstituted`] reductions.
pub(crate) fn replay_verify_probed_substituted(
    view: ReplayView<'_>,
    cliques_idx: &mut replay_probe::ReplayCliqueIndex,
    (col_id, target_id, relation): (column::Id, column::Id, record::Relation),
) -> bool {
    if col_id == target_id
        || !strengthen::RowMath::is_unit_span_integer(
            col_id.slot(),
            view.boxes,
            view.opens,
            view.kinds,
        )
        || !strengthen::RowMath::is_unit_span_integer(
            target_id.slot(),
            view.boxes,
            view.opens,
            view.kinds,
        )
    {
        return false;
    }
    let (Some(&cb), Some(&rb)) = (
        view.boxes.get(col_id.slot()),
        view.boxes.get(target_id.slot()),
    ) else {
        return false;
    };
    if cb.is_fixed() || rb.is_fixed() {
        return false;
    }

    let ind_index = IndicatorIndex::build(
        view.rows,
        (view.boxes, view.opens, view.kinds),
        view.indicators,
        |_| false,
    );
    let Some(mut impls) = build_replay_impls(view, cliques_idx) else {
        return false;
    };
    let (exp_on_lo, exp_on_hi) = match relation {
        record::Relation::Direct => (cb.lower(), cb.upper()),
        record::Relation::Complemented => (cb.upper(), cb.lower()),
    };
    let implies = |target_val: i64, expected_col: i64| -> bool {
        match run_replay_branch(view, &ind_index, Some(&impls), target_id.get(), target_val) {
            working_probe::BranchOutcome::Infeasible { .. } => true,
            working_probe::BranchOutcome::Feasible { changes, .. } => {
                changes.iter().any(|&(c, b, o)| {
                    c == col_id.get()
                        && o.both_bounded()
                        && b.is_fixed()
                        && b.lower() == expected_col
                })
            }
            working_probe::BranchOutcome::Interrupted => false,
        }
    };
    if implies(rb.lower(), exp_on_lo) && implies(rb.upper(), exp_on_hi) {
        return true;
    }

    add_indicator_probing_edges(view, &ind_index, &mut impls);
    let Some(scc) = impls.analyze(|_| true, None) else {
        return false;
    };
    let expected_pol = match relation {
        record::Relation::Direct => clique::Polarity::Positive,
        record::Relation::Complemented => clique::Polarity::Negated,
    };

    scc.equivalences.iter().any(|equiv| {
        equiv.polarity == expected_pol
            && ((equiv.column == col_id.get() && equiv.representative == target_id.get())
                || (equiv.column == target_id.get() && equiv.representative == col_id.get()))
    })
}

/// Replay verifier fallback for terminal two-branch probing contradictions.
pub(crate) fn replay_verify_contradiction_column(
    view: ReplayView<'_>,
    cliques_idx: &mut replay_probe::ReplayCliqueIndex,
    col_id: column::Id,
) -> bool {
    if !strengthen::RowMath::is_unit_span_integer(col_id.slot(), view.boxes, view.opens, view.kinds)
    {
        return false;
    }
    let Some(&bounds) = view.boxes.get(col_id.slot()) else {
        return false;
    };
    let ind_index = IndicatorIndex::build(
        view.rows,
        (view.boxes, view.opens, view.kinds),
        view.indicators,
        |_| false,
    );
    let check_both = |impls: Option<&graph::ImplicationGraph>| -> bool {
        let o_lo = run_replay_branch(view, &ind_index, impls, col_id.get(), bounds.lower());
        let o_hi = run_replay_branch(view, &ind_index, impls, col_id.get(), bounds.upper());
        matches!(
            (o_lo, o_hi),
            (
                working_probe::BranchOutcome::Infeasible { .. },
                working_probe::BranchOutcome::Infeasible { .. }
            )
        )
    };
    if check_both(None) {
        return true;
    }
    let Some(impls) = build_replay_impls(view, cliques_idx) else {
        return false;
    };

    check_both(Some(&impls))
}

#[cfg(test)]
mod tests {
    use milp_core::model::{builder, column, row};
    use milp_core::space::acceptor;
    use milp_core::{clock, domain};

    use crate::outcome;
    use crate::primal;
    use crate::record;
    use crate::replay;
    use crate::scheduler;
    use crate::settings;

    #[test]
    fn probe_activates_triggered_working_indicator_and_proves_refutation() {
        // `b in {0, 1}` triggers `WorkingIndicator(b, forced, ind_row)` (`b == 1 => forced <= 0`).
        // `forced in [0, 4]` has coupling `forced + y >= 1` (`y == 0` fixed by `2*y <= 0` when `b == 1`:
        // `b + y <= 1`, so `b == 1` forces `y = 0` AND `forced <= 0`, contradicting `forced + y >= 1`).
        // Linear rows alone on `b = 1` have `forced + 4*b <= 4` and `b + y <= 1`, which also checks
        // indicator activation; add `b == 0 => u0 + u1 <= 1` covering refutation as well.
        let mut pb = builder::Builder::new();
        let b = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let f = pb
            .column_domain(
                domain::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let tag = row::Tag::new(1);
        let ind_row = pb
            .row_domain(
                vec![(f, 1), (b, 4)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.indicator(b, f, ind_row).unwrap();
        pb.row_domain(
            vec![(b, 1), (y, 1)],
            domain::Range::AtMost(1),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.row_domain(
            vec![(f, 1), (y, 1)],
            domain::Range::AtLeast(1),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.objective(vec![(b, -3), (f, 1), (y, 2)]).unwrap();
        let mip = pb.build();

        let out = primal::Presolve::run(
            &mip,
            settings::Settings::strengthened(),
            &primal::NoHold::new(),
            acceptor::Acceptance::Every,
        );
        let outcome::Outcome::Reduced(red) = out else {
            panic!("expected Reduced outcome, got {out:?}");
        };
        assert_eq!(
            red.postsolve().status(b),
            Some(crate::postsolve::Fate::Fixed {
                value: 0,
                fixing: record::Fixing::Probed,
            })
        );
    }

    #[test]
    fn probe_refutes_both_branches_and_passes_replay_check() {
        // `b == 0 => u0 + u1 <= 1`, `b == 1 => f <= 0` where `f >= 1` via `f + w >= 2, w <= 1`.
        // `u0` covers `p0`, misses `p1`; `u1` covers `p1`, misses `p0` -> `b == 0` infeasible;
        // `b == 1` triggers indicator `f <= 0` -> `w >= 2` contradicts `w <= 1`.
        let mut pb = builder::Builder::new();
        let b = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let u0 = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let u1 = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x00 = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x11 = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let f = pb
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let w = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let tag = row::Tag::new(2);
        // `u0 + u1 - b <= 1` -> `b == 0 => u0 + u1 <= 1`.
        pb.row_domain(
            vec![(u0, 1), (u1, 1), (b, -1)],
            domain::Range::AtMost(1),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.row_domain(
            vec![(x00, 1), (u0, -1)],
            domain::Range::AtMost(0),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.row_domain(
            vec![(x11, 1), (u1, -1)],
            domain::Range::AtMost(0),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.row_domain(
            vec![(x00, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.row_domain(
            vec![(x11, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )
        .unwrap();
        let ind_row = pb
            .row_domain(
                vec![(f, 1), (b, 3)],
                domain::Range::AtMost(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.indicator(b, f, ind_row).unwrap();
        pb.row_domain(
            vec![(f, 1), (w, 1)],
            domain::Range::AtLeast(2),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.objective(vec![(b, 1)]).unwrap();
        let mip = pb.build();

        let mut wc =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut wc, None);
        let out = primal::Presolve::run_scheduled(
            &mip,
            settings::Settings::strengthened(),
            &primal::NoHold::new(),
            acceptor::Acceptance::Every,
            &mut sched,
        );
        let outcome::Outcome::Infeasible(inf) = out else {
            panic!("expected Infeasible outcome, got {out:?}");
        };
        assert!(replay::check(&mip, inf.records(), &inf.contradiction()));
        assert!(replay::check(&mip, inf.chain(), &inf.contradiction()));
    }
}

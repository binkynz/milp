//! Sparse `i128` row min/max activity maintenance and deterministic domain
//! propagation over linear rows, native indicators, cardinalities, cliques,
//! and binary implications.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::Arc;

use num_traits::ToPrimitive as _;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::kernel::{model, structure, trail};

/// Exact `i128` minimum/maximum row activity accumulator paired with free-term counts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowActivity {
    /// Sum of finite minimum-activity term contributions.
    pub min_finite: i128,
    /// Sum of finite maximum-activity term contributions.
    pub max_finite: i128,
    /// Number of terms contributing `-infinity` to minimum activity.
    pub free_min: u32,
    /// Number of terms contributing `+infinity` to maximum activity.
    pub free_max: u32,
    /// Number of terms whose `i128` product or sum overflowed.
    pub overflow_terms: u32,
}

impl RowActivity {
    /// Computes exact min/max activity over `terms` and active `boxes`.
    #[must_use]
    pub fn compute(terms: &[model::CsrTerm], boxes: &[trail::ColBox]) -> Self {
        let mut act = Self::default();
        for term in terms {
            let Some(&cbox) = boxes.get(term.column.slot()) else {
                act.overflow_terms = act.overflow_terms.saturating_add(1);
                continue;
            };
            act.add_term(term.coeff, cbox);
        }

        act
    }

    fn term_ends(coeff: i64, cbox: trail::ColBox) -> (Option<i128>, Option<i128>) {
        if coeff == 0 {
            return (Some(0), Some(0));
        }
        let a = i128::from(coeff);
        let mul = |ep: domain::Endpoint| ep.finite().and_then(|v| a.checked_mul(i128::from(v)));
        if coeff > 0 {
            (mul(cbox.lower), mul(cbox.upper))
        } else {
            (mul(cbox.upper), mul(cbox.lower))
        }
    }

    fn add_term(&mut self, coeff: i64, cbox: trail::ColBox) {
        let (lo, hi) = Self::term_ends(coeff, cbox);
        match lo {
            Some(v) => match self.min_finite.checked_add(v) {
                Some(sum) => self.min_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_min = self.free_min.saturating_add(1),
        }
        match hi {
            Some(v) => match self.max_finite.checked_add(v) {
                Some(sum) => self.max_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_max = self.free_max.saturating_add(1),
        }
    }

    /// Incrementally updates activity in `O(1)` when a column interval changes,
    /// returning `false` if a full recomputation is needed (e.g. overflow recovery).
    fn try_adjust_term(
        &mut self,
        coeff: i64,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
    ) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (old_lo, old_hi) = Self::term_ends(coeff, old_box);
        let (new_lo, new_hi) = Self::term_ends(coeff, new_box);

        match (old_lo, new_lo) {
            (Some(ov), Some(nv)) => {
                let Some(next) = self
                    .min_finite
                    .checked_sub(ov)
                    .and_then(|x| x.checked_add(nv))
                else {
                    return false;
                };
                self.min_finite = next;
            }
            (None, Some(nv)) => {
                self.free_min = self.free_min.saturating_sub(1);
                let Some(next) = self.min_finite.checked_add(nv) else {
                    return false;
                };
                self.min_finite = next;
            }
            (Some(ov), None) => {
                self.free_min = self.free_min.saturating_add(1);
                let Some(next) = self.min_finite.checked_sub(ov) else {
                    return false;
                };
                self.min_finite = next;
            }
            (None, None) => {}
        }

        match (old_hi, new_hi) {
            (Some(ov), Some(nv)) => {
                let Some(next) = self
                    .max_finite
                    .checked_sub(ov)
                    .and_then(|x| x.checked_add(nv))
                else {
                    return false;
                };
                self.max_finite = next;
            }
            (None, Some(nv)) => {
                self.free_max = self.free_max.saturating_sub(1);
                let Some(next) = self.max_finite.checked_add(nv) else {
                    return false;
                };
                self.max_finite = next;
            }
            (Some(ov), None) => {
                self.free_max = self.free_max.saturating_add(1);
                let Some(next) = self.max_finite.checked_sub(ov) else {
                    return false;
                };
                self.max_finite = next;
            }
            (None, None) => {}
        }

        true
    }

    fn is_infeasible(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && self.free_max == 0
            && self.max_finite < i128::from(min_req)
        {
            return true;
        }
        if let Some(max_req) = hi
            && self.free_min == 0
            && self.min_finite > i128::from(max_req)
        {
            return true;
        }

        false
    }

    fn always_satisfied(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && (self.free_min > 0 || self.min_finite < i128::from(min_req))
        {
            return false;
        }
        if let Some(max_req) = hi
            && (self.free_max > 0 || self.max_finite > i128::from(max_req))
        {
            return false;
        }

        true
    }

    fn residual_min(self, term_coeff: i64, cbox: trail::ColBox) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        let (t_min, _) = Self::term_ends(term_coeff, cbox);
        match (self.free_min, t_min) {
            (0, Some(v)) => self.min_finite.checked_sub(v),
            (1, None) => Some(self.min_finite),
            _ => None,
        }
    }

    fn residual_max(self, term_coeff: i64, cbox: trail::ColBox) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        let (_, t_max) = Self::term_ends(term_coeff, cbox);
        match (self.free_max, t_max) {
            (0, Some(v)) => self.max_finite.checked_sub(v),
            (1, None) => Some(self.max_finite),
            _ => None,
        }
    }
}

/// Residual count summary for a native binary cardinality constraint.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardActivity {
    /// Count of member variables fixed to `1`.
    pub fixed_ones: u32,
    /// Count of member variables that can still take `1` (`upper >= 1`).
    pub max_possible_ones: u32,
}

impl CardActivity {
    fn compute(cols: &[column::Id], boxes: &[trail::ColBox]) -> Self {
        let mut fixed_ones = 0_u32;
        let mut max_possible_ones = 0_u32;
        for &col in cols {
            if let Some(&cbox) = boxes.get(col.slot()) {
                if Self::is_one(cbox) {
                    fixed_ones = fixed_ones.saturating_add(1);
                }
                if Self::can_be_one(cbox) {
                    max_possible_ones = max_possible_ones.saturating_add(1);
                }
            }
        }

        Self {
            fixed_ones,
            max_possible_ones,
        }
    }

    fn is_one(cbox: trail::ColBox) -> bool {
        matches!(cbox.lower, domain::Endpoint::Finite(v) if v >= 1)
    }

    fn can_be_one(cbox: trail::ColBox) -> bool {
        !matches!(cbox.upper, domain::Endpoint::Finite(v) if v <= 0)
    }
}

/// Specific constraint or structural witness that detected a propagation conflict.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictWitness {
    /// Model constraint (`Linear`, `Indicator`, or `Cardinality`) identified by `id`.
    Constraint {
        /// Conflicting constraint identifier.
        id: constraint::Id,
    },
    /// Structural binary implication edge in [`structure::ImplicationTable`].
    Implication {
        /// Edge index in [`structure::ImplicationTable::edges`].
        edge_index: usize,
    },
    /// Structural binary clique in [`structure::CliqueTable`].
    Clique {
        /// Clique index in [`structure::CliqueTable::records`].
        clique_index: usize,
    },
}

/// Outcome of running deterministic constraint propagation on [`trail::Trail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropagateOutcome {
    /// All active linear, indicator, cardinality, clique, and implication
    /// constraints reached a consistent fixpoint.
    Consistent {
        /// Number of bound tightenings added to the trail.
        applied: usize,
    },
    /// Domain contradiction detected by `constraint` or a structural `witness`.
    Conflict {
        /// Constraint identifier witnessing emptiness, if directly attributable.
        constraint: Option<constraint::Id>,
        /// Direct constraint or structural witness for conflict explanation.
        witness: Option<ConflictWitness>,
    },
    /// Propagation stopped cleanly upon reaching the active [`clock::DetClock`] frame limit.
    BudgetExpired {
        /// Number of bound tightenings applied before yielding.
        applied: usize,
    },
}

#[derive(Clone, Debug)]
struct ObjectiveCutoffCache {
    level_slot: usize,
    terms: Vec<model::CsrTerm>,
    col_to_term: Vec<u32>,
    act: RowActivity,
    /// Active non-fixed terms sorted by descending spread (`None` = infinite first, then `Reverse(sp > 0)`).
    active_spreads: BTreeSet<(Option<Reverse<i128>>, u32)>,
    coalesce_overflow: bool,
    last_checked: Option<(number::Rational, bool)>,
    obj_dirty: bool,
}

impl ObjectiveCutoffCache {
    fn build(model: &model::Model, level_slot: usize, boxes_cache: &[trail::ColBox]) -> Self {
        let Some(terms) = coalesce_objective_terms(model.level_terms(level_slot)) else {
            return Self {
                level_slot,
                terms: Vec::new(),
                col_to_term: Vec::new(),
                act: RowActivity::default(),
                active_spreads: BTreeSet::new(),
                coalesce_overflow: true,
                last_checked: None,
                obj_dirty: false,
            };
        };
        let act = RowActivity::compute(&terms, boxes_cache);
        let mut col_to_term = vec![u32::MAX; model.num_cols()];
        let mut spread_entries = Vec::with_capacity(terms.len());
        for (idx, term) in terms.iter().enumerate() {
            if let (Ok(idx_u32), Some(slot_cell)) =
                (u32::try_from(idx), col_to_term.get_mut(term.column.slot()))
                && idx_u32 != u32::MAX
            {
                *slot_cell = idx_u32;
                if let Some(&cbox) = boxes_cache.get(term.column.slot()) {
                    let sp = term_spread(term.coeff, cbox);
                    if sp != Some(0) {
                        spread_entries.push((sp.map(Reverse), idx_u32));
                    }
                }
            }
        }
        let active_spreads: BTreeSet<(Option<Reverse<i128>>, u32)> =
            spread_entries.into_iter().collect();

        Self {
            level_slot,
            terms,
            col_to_term,
            act,
            active_spreads,
            coalesce_overflow: false,
            last_checked: None,
            obj_dirty: true,
        }
    }

    fn update_term_spread(
        &mut self,
        term_idx: u32,
        coeff: i64,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
    ) {
        let old_sp = term_spread(coeff, old_box);
        let new_sp = term_spread(coeff, new_box);
        if old_sp == new_sp {
            return;
        }
        if old_sp != Some(0) {
            self.active_spreads.remove(&(old_sp.map(Reverse), term_idx));
        }
        if new_sp != Some(0) {
            self.active_spreads.insert((new_sp.map(Reverse), term_idx));
        }
    }
}

/// Two-level bitset priority queue yielding the smallest queued `usize` slot in `O(1)` amortized time.
///
/// Invariant: bit `b` of `summary[s]` is `1` iff `words[s * 64 + b] != 0`, `len` equals the exact
/// number of set bits across `words`, and `summary[..min_summary]` are all zero.
#[derive(Clone, Debug)]
struct BitQueue {
    words: Vec<u64>,
    summary: Vec<u64>,
    len: usize,
    min_summary: usize,
}

impl BitQueue {
    fn new_empty(slots: usize) -> Self {
        let num_words = slots.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        Self {
            words: vec![0; num_words],
            summary: vec![0; num_summary],
            len: 0,
            min_summary: num_summary,
        }
    }

    fn fill_prefix(&mut self, slots: usize) {
        self.clear();
        if slots == 0 {
            return;
        }
        let needed_words = slots.div_ceil(64);
        let needed_summary = needed_words.div_ceil(64);
        if self.words.len() < needed_words {
            self.words.resize(needed_words, 0);
        }
        if self.summary.len() < needed_summary {
            self.summary.resize(needed_summary, 0);
        }
        let full_words = slots / 64;
        let rem_bits = slots % 64;
        for w in self.words.get_mut(..full_words).unwrap_or_default() {
            *w = u64::MAX;
        }
        if rem_bits > 0
            && let Some(w) = self.words.get_mut(full_words)
        {
            *w = (1_u64 << rem_bits).wrapping_sub(1);
        }
        let full_sum = needed_words / 64;
        let rem_sum = needed_words % 64;
        for s in self.summary.get_mut(..full_sum).unwrap_or_default() {
            *s = u64::MAX;
        }
        if rem_sum > 0
            && let Some(s) = self.summary.get_mut(full_sum)
        {
            *s = (1_u64 << rem_sum).wrapping_sub(1);
        }
        self.len = slots;
        self.min_summary = 0;
    }

    const fn len(&self) -> usize {
        self.len
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn insert(&mut self, slot: usize) {
        let word_idx = slot / 64;
        let bit_idx = slot % 64;
        let sum_idx = word_idx / 64;
        let sum_bit = word_idx % 64;
        if word_idx >= self.words.len() {
            let new_words = word_idx.saturating_add(1);
            self.words.resize(new_words, 0);
            let new_summary = new_words.div_ceil(64);
            if self.summary.len() < new_summary {
                self.summary.resize(new_summary, 0);
            }
        }
        let Some(word) = self.words.get_mut(word_idx) else {
            return;
        };
        let mask = 1_u64 << bit_idx;
        if (*word & mask) != 0 {
            return;
        }
        *word |= mask;
        self.len = self.len.saturating_add(1);
        if let Some(sum_cell) = self.summary.get_mut(sum_idx) {
            *sum_cell |= 1_u64 << sum_bit;
        }
        if sum_idx < self.min_summary {
            self.min_summary = sum_idx;
        }
    }

    fn pop_first(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let tail = self.summary.get(self.min_summary..)?;
        let rel = tail.iter().position(|&w| w != 0)?;
        let sum_idx = self.min_summary.saturating_add(rel);
        self.min_summary = sum_idx;
        let sum_word = *self.summary.get(sum_idx)?;
        let sum_bit = usize::from(u8::try_from(sum_word.trailing_zeros()).ok()?);
        let word_idx = sum_idx.saturating_mul(64).saturating_add(sum_bit);
        let word_cell = self.words.get_mut(word_idx)?;
        let word = *word_cell;
        debug_assert_ne!(word, 0);
        let bit_idx = usize::from(u8::try_from(word.trailing_zeros()).ok()?);
        let new_word = word & word.wrapping_sub(1);
        *word_cell = new_word;
        self.len = self.len.saturating_sub(1);
        if new_word == 0
            && let Some(sum_cell) = self.summary.get_mut(sum_idx)
        {
            *sum_cell &= !(1_u64 << sum_bit);
            if *sum_cell == 0 {
                self.min_summary = sum_idx.saturating_add(1);
            }
        }
        Some(word_idx.saturating_mul(64).saturating_add(bit_idx))
    }

    fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        for sum_idx in self.min_summary..self.summary.len() {
            let Some(sum_cell) = self.summary.get_mut(sum_idx) else {
                break;
            };
            let mut sw = *sum_cell;
            if sw == 0 {
                continue;
            }
            *sum_cell = 0;
            let base_word = sum_idx.saturating_mul(64);
            while sw != 0 {
                let bit = usize::from(u8::try_from(sw.trailing_zeros()).unwrap_or(0));
                sw &= sw.wrapping_sub(1);
                if let Some(w) = self.words.get_mut(base_word.saturating_add(bit)) {
                    *w = 0;
                }
            }
        }
        self.len = 0;
        self.min_summary = self.summary.len();
    }
}

impl PartialEq for BitQueue {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        if self.len == 0 {
            return true;
        }
        if self.words.len() == other.words.len() {
            return self.words == other.words;
        }
        let max_words = self.words.len().max(other.words.len());
        (0..max_words).all(|i| {
            self.words.get(i).copied().unwrap_or(0) == other.words.get(i).copied().unwrap_or(0)
        })
    }
}

impl Eq for BitQueue {}

/// A cached column box replaced at or after trail position `tag`.
#[derive(Clone, Copy, Debug)]
struct UndoEntry {
    col: column::Id,
    old_box: trail::ColBox,
    tag: usize,
}

/// Rollback point of a [`Propagation`] cache: its undo-log length and the trail history it
/// had synchronized, which may lag the paired trail mark.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    undo_len: usize,
    synced_len: usize,
    serial: Option<trail::Serial>,
}

impl Checkpoint {
    /// The state of a freshly built propagator: no undo entries and no trail entries synced.
    pub const ORIGIN: Self = Self {
        undo_len: 0,
        synced_len: 0,
        serial: None,
    };
}

/// Incremental sparse `i128` activity and residual propagator.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Propagation {
    model: Arc<model::Model>,
    boxes_cache: Vec<trail::ColBox>,
    synced_trail_len: usize,
    /// Serial of trail entry `synced_trail_len - 1` when it was synchronized.
    synced_serial: Option<trail::Serial>,
    /// Cached-box changes for rollback, each tagged with a trail position at or after the entry
    /// that caused it; tags never decrease along the log.
    undo_log: Vec<UndoEntry>,
    /// Trail length the cache last matched with an empty log; a shrink below it sweeps.
    log_base_len: usize,
    linear_act: Vec<RowActivity>,
    /// Upper bound on each linear row's largest current term spread (`None`: unbounded);
    /// a row whose slack is at least this bound cannot tighten any term and is not scanned.
    linear_max_spreads: Vec<Option<i128>>,
    ind_act: Vec<RowActivity>,
    card_act: Vec<CardActivity>,
    linear_queue: BitQueue,
    ind_queue: BitQueue,
    card_queue: BitQueue,
    col_struct_queue: BitQueue,
    objective_cache: Option<ObjectiveCutoffCache>,
    /// Two watched member positions per exactly-one clique index; hints only.
    clique_watches: Vec<[usize; 2]>,
    setup_ops: u64,
    pending_propagation_ops: u64,
    pending_scan_ops: u64,
}

impl Propagation {
    /// Builds a propagator over `model`, precomputing initial CSR row activities
    /// and queueing all rows for an initial root sweep.
    #[must_use]
    pub fn new(model: Arc<model::Model>) -> Self {
        let mut prop = Self::new_idle(model);
        prop.linear_queue.fill_prefix(prop.model.num_linear());
        prop.ind_queue.fill_prefix(prop.model.num_indicators());
        prop.card_queue.fill_prefix(prop.model.num_cardinalities());
        debug_assert!(
            prop.model
                .columns()
                .iter()
                .enumerate()
                .all(|(i, c)| c.id.slot() == i)
        );
        prop.col_struct_queue.fill_prefix(prop.model.num_cols());
        prop.setup_ops = prop.setup_ops.saturating_add(usize_ops(prop.queued_len()));
        prop
    }

    /// Builds an incremental propagator over `model` with precomputed CSR row activities
    /// and empty dirty queues for worker-local incremental node propagation below root.
    #[must_use]
    pub fn new_idle(model: Arc<model::Model>) -> Self {
        let boxes_cache = model
            .columns()
            .iter()
            .copied()
            .map(trail::ColBox::from_spec)
            .collect::<Vec<_>>();
        // Every column box, row slot, and CSR entry read below is one setup element; linear
        // rows are swept twice (activity, then maximum spread).
        let mut touched = boxes_cache.len();
        let linear_act = (0..model.num_linear())
            .map(|slot| {
                let terms = model.linear_terms(slot);
                touched = touched.saturating_add(terms.len()).saturating_add(1);
                RowActivity::compute(terms, &boxes_cache)
            })
            .collect::<Vec<_>>();
        let linear_max_spreads = (0..model.num_linear())
            .map(|slot| {
                let terms = model.linear_terms(slot);
                touched = touched.saturating_add(terms.len()).saturating_add(1);
                compute_row_max_spread(terms, &boxes_cache)
            })
            .collect::<Vec<_>>();
        let ind_act = (0..model.num_indicators())
            .map(|slot| {
                let terms = model.indicator_terms(slot);
                touched = touched.saturating_add(terms.len()).saturating_add(1);
                RowActivity::compute(terms, &boxes_cache)
            })
            .collect::<Vec<_>>();
        let card_act = (0..model.num_cardinalities())
            .map(|slot| {
                let cols = model.cardinality_columns(slot);
                touched = touched.saturating_add(cols.len()).saturating_add(1);
                CardActivity::compute(cols, &boxes_cache)
            })
            .collect::<Vec<_>>();

        let linear_queue = BitQueue::new_empty(model.num_linear());
        let ind_queue = BitQueue::new_empty(model.num_indicators());
        let card_queue = BitQueue::new_empty(model.num_cardinalities());
        let col_struct_queue = BitQueue::new_empty(model.num_cols());

        Self {
            model,
            boxes_cache,
            synced_trail_len: 0,
            synced_serial: None,
            undo_log: Vec::new(),
            log_base_len: 0,
            linear_act,
            linear_max_spreads,
            ind_act,
            card_act,
            linear_queue,
            ind_queue,
            card_queue,
            col_struct_queue,
            objective_cache: None,
            clique_watches: Vec::new(),
            setup_ops: usize_ops(touched),
            pending_propagation_ops: 0,
            pending_scan_ops: 0,
        }
    }

    /// Returns, from model sizes alone, exactly the [`Self::setup_ops`] count that
    /// [`Self::new`] would report for `model`, so callers can price the construction (and
    /// decline it when it cannot fit their frame) before paying for it.
    ///
    /// The idle build sweeps every column box once, every linear row twice (activity, then
    /// maximum spread), and every indicator and cardinality row once, each row costing its
    /// entries plus one slot; the root sweep then queues every row and column once more.
    #[must_use]
    pub fn setup_ops_for(model: &model::Model) -> u64 {
        let rows = model
            .num_linear()
            .saturating_add(model.num_indicators())
            .saturating_add(model.num_cardinalities());
        let queued = rows.saturating_add(model.num_cols());

        Self::idle_setup_ops_for(model).saturating_add(usize_ops(queued))
    }

    /// Propagation operations of one fixpoint sweep from the full root queue on `model`
    /// (`rows + cols + 2 * nnz`), from model sizes alone.
    #[must_use]
    pub fn sweep_ops_for(model: &model::Model) -> u64 {
        Self::row_and_column_count(model)
            .saturating_add(usize_ops(model.total_nnz()).saturating_mul(2))
    }

    /// Returns, from model sizes alone, an upper estimate of the Propagation operations of one
    /// fixing pass on `model`: every column's box changes once (a fixing decision or a replayed
    /// local bound) and the consequences are propagated to fixpoint.
    ///
    /// Per nonzero the pass charges one activity update when its column moves, one requeue and
    /// one dequeue of its row, and one rescan of that row term; a refuted first value repeats
    /// those four and adds one rollback restore, and the replay of the change through
    /// [`Self::sync_from_trail`] adds one more update and one more rescan. That is
    /// [`Self::FIXING_PASS_OPS_PER_NNZ`] operations per nonzero, plus one dequeue per row and
    /// column from the initial queue.
    #[must_use]
    pub fn fixing_pass_ops_for(model: &model::Model) -> u64 {
        Self::row_and_column_count(model).saturating_add(
            usize_ops(model.total_nnz()).saturating_mul(Self::FIXING_PASS_OPS_PER_NNZ),
        )
    }

    /// Propagation operations charged per nonzero by one fixing pass (see
    /// [`Self::fixing_pass_ops_for`]): `2 * 4` for a refuted first value and its retry, `1`
    /// rollback restore, and `2` for the trail replay, rounded up to `14` to cover rows that
    /// requeue more than once.
    pub const FIXING_PASS_OPS_PER_NNZ: u64 = 14;

    fn row_and_column_count(model: &model::Model) -> u64 {
        let rows = model
            .num_linear()
            .saturating_add(model.num_indicators())
            .saturating_add(model.num_cardinalities());

        usize_ops(rows.saturating_add(model.num_cols()))
    }

    /// Returns, from model sizes alone, exactly the [`Self::setup_ops`] count that
    /// [`Self::new_idle`] would report for `model`.
    #[must_use]
    pub fn idle_setup_ops_for(model: &model::Model) -> u64 {
        let touched = model
            .num_cols()
            .saturating_add(model.total_nnz())
            .saturating_add(model.linear_nnz())
            .saturating_add(model.num_linear().saturating_mul(2))
            .saturating_add(model.num_indicators())
            .saturating_add(model.num_cardinalities());

        usize_ops(touched)
    }

    /// Returns the number of elements (column boxes, row slots, CSR entries, and initially
    /// queued rows and columns) touched while constructing this propagator.
    ///
    /// Construction takes no clock, so callers record this linear-sweep cost on their own clock
    /// right after building the propagator.
    #[must_use]
    pub const fn setup_ops(&self) -> u64 {
        self.setup_ops
    }

    /// Records work done by clock-free maintenance calls ([`Self::sync_from_trail`],
    /// [`Self::rollback_to`], and [`Self::sync_root_boxes_idle`]) on `clock` and resets the pending counters.
    ///
    /// Activity entries adjusted and queue entries cleared or dequeued are charged as
    /// [`clock::CounterFamily::Propagation`]; plain column-box comparison sweeps are charged
    /// as [`clock::CounterFamily::Scan`]. [`Self::propagate`] and
    /// [`Self::propagate_objective_cutoff`] call this themselves, so the counters only need an
    /// explicit flush where a caller holding a clock rolls back without propagating next.
    pub fn record_pending_work(&mut self, clock: &mut clock::DetClock) {
        if self.pending_propagation_ops > 0 {
            clock.record(
                clock::CounterFamily::Propagation,
                self.pending_propagation_ops,
            );
            self.pending_propagation_ops = 0;
        }
        if self.pending_scan_ops > 0 {
            clock.record(clock::CounterFamily::Scan, self.pending_scan_ops);
            self.pending_scan_ops = 0;
        }
    }

    fn add_pending_propagation(&mut self, ops: u64) {
        self.pending_propagation_ops = self.pending_propagation_ops.saturating_add(ops);
    }

    fn add_pending_scan(&mut self, ops: u64) {
        self.pending_scan_ops = self.pending_scan_ops.saturating_add(ops);
    }

    fn queued_len(&self) -> usize {
        self.linear_queue
            .len()
            .saturating_add(self.ind_queue.len())
            .saturating_add(self.card_queue.len())
            .saturating_add(self.col_struct_queue.len())
    }

    /// Captures a rollback checkpoint for the cached boxes, row activities, and synced history.
    #[must_use]
    pub fn mark(&self) -> Checkpoint {
        Checkpoint {
            undo_len: self.undo_log.len(),
            synced_len: self.synced_trail_len,
            serial: self.synced_serial,
        }
    }

    /// Returns `true` when any row, indicator, cardinality, or structure queue retains work.
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        !self.linear_queue.is_empty()
            || !self.ind_queue.is_empty()
            || !self.card_queue.is_empty()
            || !self.col_struct_queue.is_empty()
    }

    /// Synchronizes cached boxes and activities from fixed `trail` bounds without queueing rows
    /// or retaining undo entries.
    ///
    /// The column sweep and the activity entries it restores accrue to the pending work
    /// counters drained by [`Self::record_pending_work`].
    pub fn sync_root_boxes_idle(&mut self, trail: &trail::Trail) {
        let target = trail.boxes();
        let ncols = self.model.columns().len();
        let mut restore_ops = 0_u64;
        for slot in 0..ncols {
            if let (Some(spec), Some(&new_box)) =
                (self.model.columns().get(slot).copied(), target.get(slot))
            {
                let ops = self.restore_col_box_without_enqueue(spec.id, new_box);
                restore_ops = restore_ops.saturating_add(ops);
            }
        }
        self.add_pending_scan(usize_ops(ncols.saturating_add(self.queued_len())));
        self.add_pending_propagation(restore_ops);
        self.undo_log.clear();
        self.log_base_len = trail.len();
        self.linear_queue.clear();
        self.ind_queue.clear();
        self.card_queue.clear();
        self.col_struct_queue.clear();
        if let Some(cache) = self.objective_cache.as_mut() {
            cache.last_checked = None;
            cache.obj_dirty = true;
        }
        self.mark_synced(trail);
    }

    fn mark_synced(&mut self, trail: &trail::Trail) {
        self.synced_trail_len = trail.len();
        self.synced_serial = trail.len().checked_sub(1).and_then(|i| trail.serial_at(i));
    }

    /// Rolls cached column boxes and incremental row activities back to `cp` without queueing
    /// loosened rows, restoring the synced history `cp` recorded; the next sync replays any
    /// trail entries past it and undoes any it no longer shares with the trail.
    ///
    /// Every undo entry restored and every dirty queue entry dropped accrues to the pending
    /// work counters drained by [`Self::record_pending_work`].
    pub fn rollback_to(&mut self, cp: Checkpoint) {
        let mut restore_ops = 0_u64;
        while self.undo_log.len() > cp.undo_len {
            let Some(UndoEntry { col, old_box, .. }) = self.undo_log.pop() else {
                break;
            };
            restore_ops =
                restore_ops.saturating_add(self.restore_col_box_without_enqueue(col, old_box));
        }
        self.add_pending_propagation(restore_ops);
        self.add_pending_scan(usize_ops(self.queued_len()));
        self.linear_queue.clear();
        self.ind_queue.clear();
        self.card_queue.clear();
        self.col_struct_queue.clear();
        if (restore_ops > 0
            || self.synced_trail_len != cp.synced_len
            || self.synced_serial != cp.serial)
            && let Some(cache) = self.objective_cache.as_mut()
        {
            cache.last_checked = None;
            cache.obj_dirty = true;
        }
        self.synced_trail_len = cp.synced_len;
        self.synced_serial = cp.serial;
    }

    /// Length of the trail prefix the cache still shares with its synced history: all of it
    /// when the last synced entry is still in place, else a binary search on entry serials, or
    /// the empty prefix when that entry came from another trail instance.
    fn shared_prefix_len(&mut self, trail: &trail::Trail) -> usize {
        let Some(last) = self.synced_serial else {
            return 0;
        };
        let at = self.synced_trail_len.saturating_sub(1);
        if trail.serial_at(at) == Some(last) {
            return self.synced_trail_len;
        }
        self.add_pending_scan(u64::from(
            usize::BITS.saturating_sub(trail.len().leading_zeros()),
        ));
        trail.shared_prefix_len(last).unwrap_or(0)
    }

    /// Re-synchronizes cached row activities and dirty queues after trail
    /// forward steps or rollbacks without stale residuals.
    ///
    /// The cache first shrinks to the prefix it still shares with `trail` (detected by entry
    /// serials, so a trail that shrank and regrew is caught), then replays the trail's entries
    /// past that prefix. A shrink pops the undo entries tagged at or past the shared prefix
    /// (every cached change the dropped entries caused) and re-applies the trail's box on those
    /// columns only, so a backtrack costs its changes, not a column sweep; only a shrink below
    /// the log's base compares every column. Callers pair trail and checkpoint rollbacks, so the
    /// shrink is a defensive path for unpaired trail backtracks and diverged clones.
    /// Replayed entries, popped entries and their activity updates accrue to the pending work
    /// counters drained by [`Self::record_pending_work`].
    pub fn sync_from_trail(&mut self, trail: &trail::Trail) {
        let target = trail.boxes();
        let new_len = trail.len();
        // A cached change takes the trail's final box, so it is tagged with the batch end.
        let tag = new_len.saturating_sub(1);
        let shared = self.shared_prefix_len(trail);
        let mut adjust_ops = 0_u64;
        if shared < self.synced_trail_len {
            let mut popped = Vec::new();
            while let Some(&UndoEntry { col, old_box, tag }) = self.undo_log.last()
                && tag >= shared
            {
                self.undo_log.pop();
                adjust_ops =
                    adjust_ops.saturating_add(self.restore_col_box_without_enqueue(col, old_box));
                popped.push(col);
            }
            if shared < self.log_base_len {
                // The log does not reach below its base: compare every column instead.
                popped = self.model.columns().iter().map(|spec| spec.id).collect();
                self.log_base_len = shared;
            } else {
                popped.sort_unstable();
                popped.dedup();
            }
            self.add_pending_scan(usize_ops(popped.len()));
            for &col in &popped {
                let (Some(&old_box), Some(&new_box)) =
                    (self.boxes_cache.get(col.slot()), target.get(col.slot()))
                else {
                    continue;
                };
                let widened = new_box.lower < old_box.lower || new_box.upper > old_box.upper;
                let ops = if widened {
                    // An unlogged widening: later shrinks below here compare every column.
                    self.log_base_len = self.log_base_len.max(new_len);
                    self.restore_col_box_without_enqueue(col, new_box)
                } else {
                    self.apply_col_change(col, new_box, tag)
                };
                adjust_ops = adjust_ops.saturating_add(ops);
            }
            if !popped.is_empty()
                && let Some(cache) = self.objective_cache.as_mut()
            {
                cache.last_checked = None;
                cache.obj_dirty = true;
            }
        }
        for entry in trail.entries().get(shared..).unwrap_or_default() {
            adjust_ops = adjust_ops.saturating_add(1);
            if let Some(&new_box) = target.get(entry.column.slot()) {
                adjust_ops =
                    adjust_ops.saturating_add(self.apply_col_change(entry.column, new_box, tag));
            }
        }
        self.add_pending_propagation(adjust_ops);
        self.mark_synced(trail);
    }

    /// Runs sparse fixpoint propagation over linear rows, native indicators,
    /// native cardinalities, cliques, and binary implications metered on `clock`.
    pub fn propagate(
        &mut self,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> PropagateOutcome {
        self.sync_from_trail(trail);
        debug_assert_eq!(self.synced_trail_len, trail.len());
        let outcome = self.drain_queues(trail, st, level, lineage, clock);
        self.record_pending_work(clock);

        outcome
    }

    /// Dequeues dirty rows, indicators, cardinalities, and structure columns until fixpoint,
    /// conflict, or frame expiry. Each dequeue is one Propagation op (the queue pop plus the
    /// residual test that decides whether the entry needs a term scan), recorded at the top of
    /// the next iteration so frame expiry sees it.
    fn drain_queues(
        &mut self,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> PropagateOutcome {
        let mut applied = 0_usize;

        while !self.linear_queue.is_empty()
            || !self.ind_queue.is_empty()
            || !self.card_queue.is_empty()
            || !self.col_struct_queue.is_empty()
        {
            self.record_pending_work(clock);
            if clock.is_frame_expired() {
                return PropagateOutcome::BudgetExpired { applied };
            }
            self.add_pending_propagation(1);

            if let Some(row_slot) = self.linear_queue.pop_first() {
                match self.propagate_linear_row(row_slot, trail, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                }
                continue;
            }

            if let Some(ind_slot) = self.ind_queue.pop_first() {
                match self.propagate_indicator(ind_slot, trail, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                }
                continue;
            }

            if let Some(card_slot) = self.card_queue.pop_first() {
                match self.propagate_cardinality(card_slot, trail, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                }
                continue;
            }

            if let Some(col_slot) = self.col_struct_queue.pop_first()
                && let Ok(slot_u32) = u32::try_from(col_slot)
            {
                let col = column::Id::new(slot_u32);
                match self.propagate_structure_col(col, trail, st, level, lineage, clock) {
                    StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                }
            }
        }

        PropagateOutcome::Consistent { applied }
    }

    /// Returns `true` when the cached objective cutoff state for `level_slot` is already at a
    /// clean fixpoint for `(cutoff, prune_ties)` with no objective column tightenings pending.
    #[must_use]
    pub fn is_objective_cutoff_clean(
        &self,
        level_slot: usize,
        cutoff: &number::Rational,
        prune_ties: bool,
    ) -> bool {
        self.objective_cache.as_ref().is_some_and(|cache| {
            cache.level_slot == level_slot
                && !cache.obj_dirty
                && cache
                    .last_checked
                    .as_ref()
                    .is_some_and(|(prev_cut, prev_ties)| {
                        prev_cut == cutoff && *prev_ties == prune_ties
                    })
        })
    }

    /// Propagates an active-level objective cutoff bound (`c^T x + offset <= cutoff`, or
    /// `< cutoff` when `prune_ties` is true) over `trail`, using an incrementally maintained
    /// objective [`RowActivity`] cache so no-op checks complete in `O(1)`.
    pub fn propagate_objective_cutoff(
        &mut self,
        level_slot: usize,
        cutoff: &number::Rational,
        prune_ties: bool,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> PropagateOutcome {
        self.sync_from_trail(trail);
        self.record_pending_work(clock);
        if clock.is_frame_expired() {
            return PropagateOutcome::BudgetExpired { applied: 0 };
        }
        let Some(level_spec) = self.model.levels().get(level_slot).copied() else {
            return PropagateOutcome::Consistent { applied: 0 };
        };
        let Some((int_rhs, cont_rhs)) =
            cutoff_activity_limits(cutoff, level_spec.offset, prune_ties)
        else {
            return PropagateOutcome::Consistent { applied: 0 };
        };

        let needs_rebuild = self
            .objective_cache
            .as_ref()
            .is_none_or(|c| c.level_slot != level_slot);
        if needs_rebuild {
            let cache = ObjectiveCutoffCache::build(&self.model, level_slot, &self.boxes_cache);
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(cache.terms.len().max(1)).unwrap_or(u64::MAX),
            );
            self.objective_cache = Some(cache);
        }

        let Some(cache_ref) = self.objective_cache.as_ref() else {
            return PropagateOutcome::Consistent { applied: 0 };
        };
        if cache_ref.coalesce_overflow || cache_ref.terms.is_empty() {
            return PropagateOutcome::Consistent { applied: 0 };
        }
        if !cache_ref.obj_dirty
            && cache_ref
                .last_checked
                .as_ref()
                .is_some_and(|(prev_cut, prev_ties)| prev_cut == cutoff && *prev_ties == prune_ties)
        {
            return PropagateOutcome::Consistent { applied: 0 };
        }

        let act = cache_ref.act;
        if act.overflow_terms > 0 {
            return PropagateOutcome::Consistent { applied: 0 };
        }
        if act.free_min == 0 && act.min_finite > int_rhs {
            clock.record(clock::CounterFamily::Propagation, 1);
            return PropagateOutcome::Conflict {
                constraint: None,
                witness: None,
            };
        }
        let gap_opt = int_rhs.checked_sub(act.min_finite);
        let top_entry = cache_ref.active_spreads.first().copied();
        let no_tightenable = act.free_min > 1
            || (act.free_max == 0 && act.max_finite <= int_rhs)
            || (act.free_min == 0
                && match top_entry {
                    None => true,
                    Some((Some(Reverse(top_sp)), _)) => gap_opt.is_none_or(|gap| gap >= top_sp),
                    Some((None, _)) => false,
                });
        if no_tightenable {
            clock.record(clock::CounterFamily::Propagation, 1);
            if let Some(cache_mut) = self.objective_cache.as_mut() {
                cache_mut.last_checked = Some((cutoff.clone(), prune_ties));
                cache_mut.obj_dirty = false;
            }
            return PropagateOutcome::Consistent { applied: 0 };
        }

        let mut candidates = Vec::new();
        for &(sp_opt, term_idx) in &cache_ref.active_spreads {
            let matches = if act.free_min == 1 {
                sp_opt.is_none()
            } else {
                match sp_opt {
                    None => true,
                    Some(Reverse(sp)) => gap_opt.is_some_and(|gap| sp > gap),
                }
            };
            if !matches {
                break;
            }
            candidates.push(usize::try_from(term_idx).unwrap_or(usize::MAX));
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(candidates.len().max(1)).unwrap_or(u64::MAX),
        );

        let mut applied = 0_usize;
        for idx in candidates {
            if clock.is_frame_expired() {
                if let Some(cache_mut) = self.objective_cache.as_mut() {
                    cache_mut.last_checked = None;
                    cache_mut.obj_dirty = true;
                }
                return PropagateOutcome::BudgetExpired { applied };
            }
            let Some(&term) = self.objective_cache.as_ref().and_then(|c| c.terms.get(idx)) else {
                continue;
            };
            let Some(&cbox) = self.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            let Some(cur_act) = self.objective_cache.as_ref().map(|c| c.act) else {
                continue;
            };
            let rhs = if cbox.integrality == column::Integrality::Integer {
                int_rhs
            } else {
                cont_rhs
            };
            let Some(lit) = derive_upper_cutoff_literal(term, cbox, cur_act, rhs) else {
                continue;
            };

            match self.apply_literal(
                trail,
                lit,
                trail::TrailReason::ObjectiveCutoff {
                    level: level_spec.id,
                },
                clock,
            ) {
                Ok(n) => {
                    if n > 0 {
                        applied = applied.saturating_add(n);
                        if let Some(next_act) = self.objective_cache.as_ref().map(|c| c.act)
                            && next_act.overflow_terms == 0
                            && next_act.free_min == 0
                            && next_act.min_finite > int_rhs
                        {
                            return PropagateOutcome::Conflict {
                                constraint: None,
                                witness: None,
                            };
                        }
                    }
                }
                Err(()) => {
                    return PropagateOutcome::Conflict {
                        constraint: None,
                        witness: None,
                    };
                }
            }
        }

        if let Some(cache_mut) = self.objective_cache.as_mut() {
            cache_mut.last_checked = Some((cutoff.clone(), prune_ties));
            cache_mut.obj_dirty = false;
        }

        PropagateOutcome::Consistent { applied }
    }

    /// Applies a tightened `new_box` for `col`, logging the old box for rollback under trail
    /// position `tag` (raised to keep tags monotone), and returns the number of activity entries
    /// touched (see [`Self::adjust_col_activities`]).
    fn apply_col_change(&mut self, col: column::Id, new_box: trail::ColBox, tag: usize) -> u64 {
        let slot = col.slot();
        let Some(&old_box) = self.boxes_cache.get(slot) else {
            return 0;
        };
        if old_box == new_box {
            return 0;
        }
        let tag = self.undo_log.last().map_or(tag, |last| tag.max(last.tag));
        self.undo_log.push(UndoEntry { col, old_box, tag });
        self.adjust_col_activities(col, old_box, new_box, true)
    }

    /// Restores `target_box` for `col` without queueing rows, returning the number of activity
    /// entries touched (see [`Self::adjust_col_activities`]).
    fn restore_col_box_without_enqueue(
        &mut self,
        col: column::Id,
        target_box: trail::ColBox,
    ) -> u64 {
        let slot = col.slot();
        let Some(&old_box) = self.boxes_cache.get(slot) else {
            return 0;
        };
        if old_box == target_box {
            return 0;
        }
        self.adjust_col_activities(col, old_box, target_box, false)
    }

    /// Moves `col` from `old_box` to `new_box` in every incident activity and returns the
    /// elements touched: one for the box itself, one per incident linear, indicator-literal,
    /// indicator-payload, and cardinality entry, one for the objective cache lookup, and the
    /// full row length for any activity recomputed after an `i128` overflow.
    fn adjust_col_activities(
        &mut self,
        col: column::Id,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
        enqueue: bool,
    ) -> u64 {
        let slot = col.slot();
        if let Some(cell) = self.boxes_cache.get_mut(slot) {
            *cell = new_box;
        }
        let mut touched = 1_usize;

        for entry in self.model.col_linear_entries(col) {
            touched = touched.saturating_add(1);
            if let Some(act) = self.linear_act.get_mut(entry.row_slot) {
                if !act.try_adjust_term(entry.coeff, old_box, new_box) {
                    let terms = self.model.linear_terms(entry.row_slot);
                    touched = touched.saturating_add(terms.len());
                    *act = RowActivity::compute(terms, &self.boxes_cache);
                }
                if enqueue {
                    self.linear_queue.insert(entry.row_slot);
                }
            }
            // Tightening only shrinks spreads, so only a widening can raise the bound.
            if let Some(ub) = self.linear_max_spreads.get_mut(entry.row_slot) {
                *ub = max_spread_bound(*ub, term_spread(entry.coeff, new_box));
            }
        }

        if enqueue {
            let ind_slots = self.model.literal_indicator_slots(col);
            touched = touched.saturating_add(ind_slots.len());
            for &ind_slot in ind_slots {
                self.ind_queue.insert(ind_slot);
            }
        }

        for entry in self.model.col_indicator_payload_entries(col) {
            touched = touched.saturating_add(1);
            if let Some(act) = self.ind_act.get_mut(entry.row_slot) {
                if !act.try_adjust_term(entry.coeff, old_box, new_box) {
                    let terms = self.model.indicator_terms(entry.row_slot);
                    touched = touched.saturating_add(terms.len());
                    *act = RowActivity::compute(terms, &self.boxes_cache);
                }
                if enqueue {
                    self.ind_queue.insert(entry.row_slot);
                }
            }
        }

        let card_slots = self.model.col_cardinality_slots(col);
        touched = touched.saturating_add(card_slots.len());
        for &card_slot in card_slots {
            if let Some(ca) = self.card_act.get_mut(card_slot) {
                if CardActivity::is_one(old_box) != CardActivity::is_one(new_box) {
                    if CardActivity::is_one(new_box) {
                        ca.fixed_ones = ca.fixed_ones.saturating_add(1);
                    } else {
                        ca.fixed_ones = ca.fixed_ones.saturating_sub(1);
                    }
                }
                if CardActivity::can_be_one(old_box) != CardActivity::can_be_one(new_box) {
                    if CardActivity::can_be_one(new_box) {
                        ca.max_possible_ones = ca.max_possible_ones.saturating_add(1);
                    } else {
                        ca.max_possible_ones = ca.max_possible_ones.saturating_sub(1);
                    }
                }
                if enqueue {
                    self.card_queue.insert(card_slot);
                }
            }
        }

        if enqueue {
            touched = touched.saturating_add(1);
            self.col_struct_queue.insert(slot);
        }

        if let Some(cache) = self.objective_cache.as_mut()
            && !cache.coalesce_overflow
        {
            touched = touched.saturating_add(1);
            if let Some(&term_idx) = cache.col_to_term.get(slot)
                && term_idx != u32::MAX
                && let Some(&term) = cache
                    .terms
                    .get(usize::try_from(term_idx).unwrap_or(usize::MAX))
            {
                if !cache.act.try_adjust_term(term.coeff, old_box, new_box) {
                    touched = touched.saturating_add(cache.terms.len());
                    cache.act = RowActivity::compute(&cache.terms, &self.boxes_cache);
                }
                cache.update_term_spread(term_idx, term.coeff, old_box, new_box);
                if enqueue {
                    cache.obj_dirty = true;
                }
            }
        }

        usize_ops(touched)
    }

    fn apply_literal(
        &mut self,
        trail: &mut trail::Trail,
        lit: trail::Literal,
        reason: trail::TrailReason,
        clock: &mut clock::DetClock,
    ) -> Result<usize, ()> {
        match trail.propagate(lit, reason) {
            Ok(trail::TightenOutcome::Tightened) => {
                if let Some(new_box) = trail.box_of(lit.column) {
                    let tag = trail.len().saturating_sub(1);
                    let ops = self.apply_col_change(lit.column, new_box, tag);
                    if ops > 0 {
                        clock.record(clock::CounterFamily::Propagation, ops);
                    }
                }
                self.mark_synced(trail);
                Ok(1)
            }
            Ok(trail::TightenOutcome::Unchanged) => Ok(0),
            Ok(trail::TightenOutcome::Conflict) | Err(_) => Err(()),
        }
    }

    fn propagate_linear_row(
        &mut self,
        row_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(spec) = self.model.linear_rows().get(row_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(act) = self.linear_act.get(row_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        if act.overflow_terms > 0 {
            return StepOutcome::Ok(0);
        }
        if act.is_infeasible(spec.range) {
            return StepOutcome::constraint_conflict(spec.id);
        }
        let (row_lo, row_hi) = spec.range.bounds();
        let max_sp = self.linear_max_spreads.get(row_slot).copied().flatten();
        let check_hi = row_hi.filter(|&u| {
            act.free_min <= 1
                && (act.free_max > 0 || act.max_finite > i128::from(u))
                && (act.free_min > 0
                    || max_sp.is_none_or(|ms| i128::from(u).saturating_sub(act.min_finite) < ms))
        });
        let check_lo = row_lo.filter(|&l| {
            act.free_max <= 1
                && (act.free_min > 0 || act.min_finite < i128::from(l))
                && (act.free_max > 0
                    || max_sp.is_none_or(|ms| act.max_finite.saturating_sub(i128::from(l)) < ms))
        });
        if check_hi.is_none() && check_lo.is_none() {
            return StepOutcome::Ok(0);
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(spec.len.max(1)).unwrap_or(u64::MAX),
        );
        let terms_len = spec.len;
        let mut added = 0_usize;
        // The scan also measures the row's current maximum term spread, so the gate above
        // stays exact until a fixed column or a widening makes it stale again.
        let mut scanned_spread = Some(0_i128);
        for idx in 0..terms_len {
            let Some(&term) = self.model.linear_terms(row_slot).get(idx) else {
                continue;
            };
            let Some(&cbox) = self.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            let Some(cur_act) = self.linear_act.get(row_slot).copied() else {
                continue;
            };
            if let Some(lit) = derive_bound_literal(term, cbox, cur_act, spec.range) {
                match self.apply_literal(
                    trail,
                    lit,
                    trail::TrailReason::Constraint { id: spec.id },
                    clock,
                ) {
                    Ok(n) => added = added.saturating_add(n),
                    Err(()) => return StepOutcome::constraint_conflict(spec.id),
                }
            }
            let after = self.boxes_cache.get(term.column.slot()).copied();
            scanned_spread = max_spread_bound(
                scanned_spread,
                after.and_then(|b| term_spread(term.coeff, b)),
            );
        }
        if let Some(ub) = self.linear_max_spreads.get_mut(row_slot) {
            *ub = scanned_spread;
        }

        StepOutcome::Ok(added)
    }

    fn propagate_indicator(
        &mut self,
        ind_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(ind) = self.model.indicators().get(ind_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(lit_box) = self.boxes_cache.get(ind.literal.slot()).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(act) = self.ind_act.get(ind_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(ind.len.saturating_add(1)).unwrap_or(u64::MAX),
        );

        let active_lit = trail::Literal::from_indicator(ind.literal, ind.active_on);
        let inactive_lit = trail::Literal::from_indicator(ind.literal, ind.active_on.other());
        let lit_is_active = active_lit.holds_in(lit_box);
        let lit_is_inactive = inactive_lit.holds_in(lit_box);
        let payload_infeasible = act.is_infeasible(ind.range);
        let payload_guaranteed = act.always_satisfied(ind.range);

        let mut added = 0_usize;

        if ind.mode.includes_if() && payload_infeasible {
            match self.apply_literal(
                trail,
                inactive_lit,
                trail::TrailReason::Constraint { id: ind.id },
                clock,
            ) {
                Ok(n) => added = added.saturating_add(n),
                Err(()) => return StepOutcome::constraint_conflict(ind.id),
            }
        }

        if ind.mode.includes_only_if() && payload_guaranteed {
            match self.apply_literal(
                trail,
                active_lit,
                trail::TrailReason::Constraint { id: ind.id },
                clock,
            ) {
                Ok(n) => added = added.saturating_add(n),
                Err(()) => return StepOutcome::constraint_conflict(ind.id),
            }
        }

        if lit_is_active && ind.mode.includes_if() {
            if payload_infeasible {
                return StepOutcome::constraint_conflict(ind.id);
            }
            for idx in 0..ind.len {
                let Some(&term) = self.model.indicator_terms(ind_slot).get(idx) else {
                    continue;
                };
                let Some(&cbox) = self.boxes_cache.get(term.column.slot()) else {
                    continue;
                };
                let Some(cur_act) = self.ind_act.get(ind_slot).copied() else {
                    continue;
                };
                if let Some(lit) = derive_bound_literal(term, cbox, cur_act, ind.range) {
                    match self.apply_literal(
                        trail,
                        lit,
                        trail::TrailReason::Constraint { id: ind.id },
                        clock,
                    ) {
                        Ok(n) => added = added.saturating_add(n),
                        Err(()) => return StepOutcome::constraint_conflict(ind.id),
                    }
                }
            }
        }

        if lit_is_inactive && ind.mode.includes_only_if() {
            if payload_guaranteed {
                return StepOutcome::constraint_conflict(ind.id);
            }
            let terms = self.model.indicator_terms(ind_slot);
            let all_int = terms.iter().all(|t| {
                t.coeff == 0
                    || self
                        .boxes_cache
                        .get(t.column.slot())
                        .is_some_and(|b| b.integrality == column::Integrality::Integer)
            });
            let negated_range = if all_int {
                match ind.range {
                    domain::Range::AtLeast(lo) => lo.checked_sub(1).map(domain::Range::AtMost),
                    domain::Range::AtMost(hi) => hi.checked_add(1).map(domain::Range::AtLeast),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(neg_range) = negated_range {
                for idx in 0..ind.len {
                    let Some(&term) = self.model.indicator_terms(ind_slot).get(idx) else {
                        continue;
                    };
                    let Some(&cbox) = self.boxes_cache.get(term.column.slot()) else {
                        continue;
                    };
                    let Some(cur_act) = self.ind_act.get(ind_slot).copied() else {
                        continue;
                    };
                    if let Some(lit) = derive_bound_literal(term, cbox, cur_act, neg_range) {
                        match self.apply_literal(
                            trail,
                            lit,
                            trail::TrailReason::Constraint { id: ind.id },
                            clock,
                        ) {
                            Ok(n) => added = added.saturating_add(n),
                            Err(()) => return StepOutcome::constraint_conflict(ind.id),
                        }
                    }
                }
            }
        }

        StepOutcome::Ok(added)
    }

    fn propagate_cardinality(
        &mut self,
        card_slot: usize,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(card) = self.model.cardinalities().get(card_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        let Some(ca) = self.card_act.get(card_slot).copied() else {
            return StepOutcome::Ok(0);
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(card.len.max(1)).unwrap_or(u64::MAX),
        );

        let needs_at_most = matches!(
            card.sense,
            constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal
        );
        let needs_at_least = matches!(
            card.sense,
            constraint::CardinalitySense::AtLeast | constraint::CardinalitySense::Equal
        );

        if needs_at_most && ca.fixed_ones > card.rhs {
            return StepOutcome::constraint_conflict(card.id);
        }
        if needs_at_least && ca.max_possible_ones < card.rhs {
            return StepOutcome::constraint_conflict(card.id);
        }

        let mut added = 0_usize;
        if needs_at_most && ca.fixed_ones == card.rhs {
            for idx in 0..card.len {
                let Some(&col) = self.model.cardinality_columns(card_slot).get(idx) else {
                    continue;
                };
                let Some(&cbox) = self.boxes_cache.get(col.slot()) else {
                    continue;
                };
                if !CardActivity::is_one(cbox) && CardActivity::can_be_one(cbox) {
                    match self.apply_literal(
                        trail,
                        trail::Literal::upper(col, 0),
                        trail::TrailReason::Constraint { id: card.id },
                        clock,
                    ) {
                        Ok(n) => added = added.saturating_add(n),
                        Err(()) => return StepOutcome::constraint_conflict(card.id),
                    }
                }
            }
        }

        if needs_at_least && ca.max_possible_ones == card.rhs {
            for idx in 0..card.len {
                let Some(&col) = self.model.cardinality_columns(card_slot).get(idx) else {
                    continue;
                };
                let Some(&cbox) = self.boxes_cache.get(col.slot()) else {
                    continue;
                };
                if !CardActivity::is_one(cbox) && CardActivity::can_be_one(cbox) {
                    match self.apply_literal(
                        trail,
                        trail::Literal::lower(col, 1),
                        trail::TrailReason::Constraint { id: card.id },
                        clock,
                    ) {
                        Ok(n) => added = added.saturating_add(n),
                        Err(()) => return StepOutcome::constraint_conflict(card.id),
                    }
                }
            }
        }

        StepOutcome::Ok(added)
    }

    fn propagate_structure_col(
        &mut self,
        col: column::Id,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> StepOutcome {
        let Some(&cbox) = self.boxes_cache.get(col.slot()) else {
            return StepOutcome::Ok(0);
        };
        let mut added = 0_usize;

        for &edge_idx in st.implications.edges_of(col) {
            if clock.is_frame_expired() {
                break;
            }
            let Some(&edge) = st.implications.edges().get(edge_idx) else {
                continue;
            };
            clock.record(clock::CounterFamily::Propagation, 1);
            if !structure::is_valid_at(edge.validity, level, lineage) {
                continue;
            }
            if edge.trigger.holds_in(cbox) {
                match self.apply_literal(
                    trail,
                    edge.implied,
                    trail::TrailReason::Implication { trigger: col },
                    clock,
                ) {
                    Ok(n) => added = added.saturating_add(n),
                    Err(()) => return StepOutcome::implication_conflict(edge.support, edge_idx),
                }
            }
        }

        if cbox.fixed_value().is_some() {
            for &clique_idx in st.cliques.cliques_of(col) {
                if clock.is_frame_expired() {
                    break;
                }
                let Some(rec) = st.cliques.records().get(clique_idx) else {
                    continue;
                };
                let col_holds = rec
                    .members
                    .binary_search_by_key(&col, |m| m.column)
                    .ok()
                    .is_some_and(|hit| {
                        let start = hit.saturating_sub(1);
                        let end = hit.saturating_add(2).min(rec.members.len());
                        rec.members
                            .get(start..end)
                            .unwrap_or(&[])
                            .iter()
                            .any(|m| m.column == col && m.to_trail_literal().holds_in(cbox))
                    });
                if !col_holds {
                    // A falsified member propagates nothing in an at-most-one clique, and in
                    // an exactly-one clique only once a single member is left open.
                    if rec.sense == structure::CliqueSense::AtMostOne
                        || self.exactly_one_watches_open(clique_idx, &rec.members, clock)
                    {
                        continue;
                    }
                }
                clock.record(
                    clock::CounterFamily::Propagation,
                    u64::try_from(rec.members.len()).unwrap_or(u64::MAX),
                );
                if !structure::is_valid_at(rec.validity, level, lineage) {
                    continue;
                }

                let mut true_count = 0_usize;
                let mut non_false = 0_usize;
                let mut unique_non_false = None;
                let mut first_true = None;
                let mut open_pos = [None, None];
                for (pos, &member) in rec.members.iter().enumerate() {
                    let lit = member.to_trail_literal();
                    let Some(&mbox) = self.boxes_cache.get(member.column.slot()) else {
                        non_false = non_false.saturating_add(1);
                        continue;
                    };
                    if lit.holds_in(mbox) {
                        true_count = true_count.saturating_add(1);
                        first_true = first_true.or(Some(pos));
                    }
                    if !lit.falsified_by(mbox) {
                        non_false = non_false.saturating_add(1);
                        unique_non_false = Some(member);
                        if open_pos[0].is_none() {
                            open_pos[0] = Some(pos);
                        } else if open_pos[1].is_none() {
                            open_pos[1] = Some(pos);
                        }
                    }
                }
                if rec.sense == structure::CliqueSense::ExactlyOne
                    && let Some(w0) = first_true.or(open_pos[0])
                {
                    let w1 = open_pos[1].filter(|_| first_true.is_none()).unwrap_or(w0);
                    self.set_clique_watches(clique_idx, [w0, w1]);
                }
                if true_count > 1 {
                    return StepOutcome::clique_conflict(rec.support, clique_idx);
                }
                if rec.sense == structure::CliqueSense::ExactlyOne {
                    if non_false == 0 {
                        return StepOutcome::clique_conflict(rec.support, clique_idx);
                    }
                    if non_false == 1
                        && let Some(only) = unique_non_false
                    {
                        let reason = match rec.support {
                            Some(id) => trail::TrailReason::Constraint { id },
                            None => trail::TrailReason::Clique { index: clique_idx },
                        };
                        match self.apply_literal(trail, only.to_trail_literal(), reason, clock) {
                            Ok(n) => added = added.saturating_add(n),
                            Err(()) => {
                                return StepOutcome::clique_conflict(rec.support, clique_idx);
                            }
                        }
                    }
                }
                if true_count == 1 {
                    for &member in &rec.members {
                        let lit = member.to_trail_literal();
                        let Some(&mbox) = self.boxes_cache.get(member.column.slot()) else {
                            continue;
                        };
                        if !lit.holds_in(mbox) && !lit.falsified_by(mbox) {
                            let neg = member.negated().to_trail_literal();
                            let reason = match rec.support {
                                Some(id) => trail::TrailReason::Constraint { id },
                                None => trail::TrailReason::Clique { index: clique_idx },
                            };
                            match self.apply_literal(trail, neg, reason, clock) {
                                Ok(n) => added = added.saturating_add(n),
                                Err(()) => {
                                    return StepOutcome::clique_conflict(rec.support, clique_idx);
                                }
                            }
                        }
                    }
                }
            }
        }

        StepOutcome::Ok(added)
    }

    /// Returns `true` when the watches of exactly-one clique `clique_idx` show that one more
    /// falsified member cannot propagate (a watch is true, or two distinct watches are open);
    /// `false` sends the caller to the full scan. Watches are re-verified hints, so rollback
    /// needs no undo, and a falsified watch is replaced by a cyclic scan after it.
    ///
    /// Moskewicz, Madigan, Zhao, Zhang and Malik (2001). Chaff: Engineering an Efficient SAT
    /// Solver. DAC.
    fn exactly_one_watches_open(
        &mut self,
        clique_idx: usize,
        members: &[structure::BinaryLiteral],
        clock: &mut clock::DetClock,
    ) -> bool {
        let len = members.len();
        if len < 2 {
            return false;
        }
        let state = |boxes: &[trail::ColBox], pos: usize| -> Option<WatchState> {
            let member = members.get(pos)?;
            let mbox = boxes.get(member.column.slot())?;
            let lit = member.to_trail_literal();
            Some(if lit.holds_in(*mbox) {
                WatchState::True
            } else if lit.falsified_by(*mbox) {
                WatchState::False
            } else {
                WatchState::Open
            })
        };
        let [w0, w1] = self
            .clique_watches
            .get(clique_idx)
            .copied()
            .unwrap_or([0, 1]);
        let s0 = state(&self.boxes_cache, w0);
        let s1 = state(&self.boxes_cache, w1);
        clock.record(clock::CounterFamily::Propagation, 2);
        if s0 == Some(WatchState::True) || s1 == Some(WatchState::True) {
            return true;
        }
        let (bad, good) = match (s0, s1) {
            _ if w0 == w1 => return false,
            (Some(WatchState::Open), Some(WatchState::Open)) => return true,
            (Some(WatchState::False), Some(WatchState::Open)) => (w0, w1),
            (Some(WatchState::Open), Some(WatchState::False)) => (w1, w0),
            _ => return false,
        };
        let mut scanned = 0_u64;
        let mut replacement = None;
        for step in 1..len {
            let pos = bad.saturating_add(step) % len;
            if pos == good {
                continue;
            }
            scanned = scanned.saturating_add(1);
            if matches!(
                state(&self.boxes_cache, pos),
                Some(WatchState::Open | WatchState::True)
            ) {
                replacement = Some(pos);
                break;
            }
        }
        clock.record(clock::CounterFamily::Propagation, scanned);
        match replacement {
            Some(pos) => {
                self.set_clique_watches(clique_idx, [pos, good]);
                true
            }
            None => false,
        }
    }

    /// Stores the watches of clique `clique_idx`, growing the table (charged as Scan).
    fn set_clique_watches(&mut self, clique_idx: usize, watches: [usize; 2]) {
        if clique_idx >= self.clique_watches.len()
            && let Some(len) = clique_idx.checked_add(1)
        {
            let grown = len.saturating_sub(self.clique_watches.len());
            self.clique_watches.resize(len, [0, 1]);
            self.add_pending_scan(usize_ops(grown));
        }
        if let Some(slot) = self.clique_watches.get_mut(clique_idx) {
            *slot = watches;
        }
    }
}

/// Truth state of a watched clique member under the current boxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WatchState {
    True,
    False,
    Open,
}

fn compute_row_max_spread(terms: &[model::CsrTerm], boxes: &[trail::ColBox]) -> Option<i128> {
    terms.iter().try_fold(0_i128, |acc, term| {
        let cbox = boxes.get(term.column.slot())?;
        Some(acc.max(term_spread(term.coeff, *cbox)?))
    })
}

/// `|coeff| * (upper - lower)` of one row term, `None` when unbounded or overflowing.
fn term_spread(coeff: i64, cbox: trail::ColBox) -> Option<i128> {
    if coeff == 0 {
        return Some(0);
    }
    let width = i128::from(cbox.upper.finite()?).checked_sub(i128::from(cbox.lower.finite()?))?;
    i128::from(coeff).checked_abs()?.checked_mul(width)
}

/// Maximum of two spread bounds, where `None` is an unbounded spread.
fn max_spread_bound(a: Option<i128>, b: Option<i128>) -> Option<i128> {
    Some(a?.max(b?))
}

enum StepOutcome {
    Ok(usize),
    Conflict {
        constraint: Option<constraint::Id>,
        witness: Option<ConflictWitness>,
    },
}

impl StepOutcome {
    const fn constraint_conflict(id: constraint::Id) -> Self {
        Self::Conflict {
            constraint: Some(id),
            witness: Some(ConflictWitness::Constraint { id }),
        }
    }

    const fn implication_conflict(support: Option<constraint::Id>, edge_index: usize) -> Self {
        Self::Conflict {
            constraint: support,
            witness: Some(ConflictWitness::Implication { edge_index }),
        }
    }

    const fn clique_conflict(support: Option<constraint::Id>, clique_index: usize) -> Self {
        Self::Conflict {
            constraint: support,
            witness: Some(ConflictWitness::Clique { clique_index }),
        }
    }
}

/// Converts an element count into clock ops, saturating on (theoretical) overflow.
fn usize_ops(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

fn derive_bound_literal(
    term: model::CsrTerm,
    cbox: trail::ColBox,
    act: RowActivity,
    range: domain::Range,
) -> Option<trail::Literal> {
    if term.coeff == 0 {
        return None;
    }
    let is_int = cbox.integrality == column::Integrality::Integer;
    let a = i128::from(term.coeff);
    let (lo, hi) = range.bounds();

    // Derive bound from `a * x + rest >= lo`:
    if let Some(min_req) = lo
        && let Some(rest_max) = act.residual_max(term.coeff, cbox)
    {
        let num = i128::from(min_req).checked_sub(rest_max)?;
        if a > 0 {
            let raw = if is_int {
                div_ceil_i128(num, a)?
            } else {
                div_floor_i128(num, a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::lower(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        } else {
            let neg_a = a.checked_neg()?;
            let neg_num = num.checked_neg()?;
            let raw = if is_int {
                div_floor_i128(neg_num, neg_a)?
            } else {
                div_ceil_i128(neg_num, neg_a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::upper(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        }
    }

    // Derive bound from `a * x + rest <= hi`:
    if let Some(max_req) = hi
        && let Some(rest_min) = act.residual_min(term.coeff, cbox)
    {
        let num = i128::from(max_req).checked_sub(rest_min)?;
        if a > 0 {
            let raw = if is_int {
                div_floor_i128(num, a)?
            } else {
                div_ceil_i128(num, a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::upper(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        } else {
            let neg_a = a.checked_neg()?;
            let neg_num = num.checked_neg()?;
            let raw = if is_int {
                div_ceil_i128(neg_num, neg_a)?
            } else {
                div_floor_i128(neg_num, neg_a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::lower(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        }
    }

    None
}

fn accept_candidate_bound(lit: trail::Literal, cbox: trail::ColBox) -> bool {
    if lit.holds_in(cbox) {
        return false;
    }
    if cbox.integrality == column::Integrality::Integer {
        return true;
    }

    // Continuous FBBT requires meaningful relative domain reduction to avoid slow linear cycling
    // across wide continuous bounds, while always preserving initial finite bounds, fixings, and
    // immediate conflicts.
    match lit.side {
        domain::Side::Lower => {
            if let Some(hi) = cbox.upper.finite()
                && lit.value >= hi
            {
                return true;
            }
            let Some(cur_lo) = cbox.lower.finite() else {
                return true;
            };
            let gain = i128::from(lit.value).saturating_sub(i128::from(cur_lo));
            let scale = match cbox.upper.finite() {
                Some(hi) => i128::from(hi).saturating_sub(i128::from(cur_lo)),
                None => i128::from(cur_lo).abs(),
            };
            gain.saturating_mul(1_024) >= scale.max(1_024)
        }
        domain::Side::Upper => {
            if let Some(lo) = cbox.lower.finite()
                && lit.value <= lo
            {
                return true;
            }
            let Some(cur_hi) = cbox.upper.finite() else {
                return true;
            };
            let gain = i128::from(cur_hi).saturating_sub(i128::from(lit.value));
            let scale = match cbox.lower.finite() {
                Some(lo) => i128::from(cur_hi).saturating_sub(i128::from(lo)),
                None => i128::from(cur_hi).abs(),
            };
            gain.saturating_mul(1_024) >= scale.max(1_024)
        }
    }
}

#[inline]
fn div_floor_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }
    if den == 1 {
        return Some(num);
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(den)) {
        let q = n / d;
        let r = n % d;
        return Some(i128::from(if r < 0 { q - 1 } else { q }));
    }

    Some(num.div_euclid(den))
}

#[inline]
fn div_ceil_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }
    if den == 1 {
        return Some(num);
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(den)) {
        let q = n / d;
        let r = n % d;
        return Some(i128::from(if r > 0 { q + 1 } else { q }));
    }
    let q = num.div_euclid(den);
    let r = num.rem_euclid(den);
    if r == 0 { Some(q) } else { q.checked_add(1) }
}

fn cutoff_activity_limits(
    cutoff: &number::Rational,
    offset: i128,
    prune_ties: bool,
) -> Option<(i128, i128)> {
    let (floor_inc, ceil_inc) = match cutoff.as_i128() {
        Some(whole) => (whole, whole),
        None => {
            let br = cutoff.to_big_rational();
            let fl = br.floor().to_integer().to_i128()?;
            let ce = br.ceil().to_integer().to_i128()?;
            (fl, ce)
        }
    };
    let int_global = if prune_ties {
        ceil_inc.checked_sub(1)?
    } else {
        floor_inc
    };
    let int_rhs = int_global.checked_sub(offset)?;
    let cont_rhs = ceil_inc.checked_sub(offset)?;

    Some((int_rhs, cont_rhs))
}

fn coalesce_objective_terms(terms: &[model::CsrTerm]) -> Option<Vec<model::CsrTerm>> {
    let mut merged = terms.to_vec();
    merged.sort_by_key(|t| t.column);
    let mut out: Vec<model::CsrTerm> = Vec::with_capacity(merged.len());
    for term in merged {
        if term.coeff == 0 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.column == term.column
        {
            last.coeff = last.coeff.checked_add(term.coeff)?;
            if last.coeff == 0 {
                let _ = out.pop();
            }
        } else {
            out.push(term);
        }
    }

    Some(out)
}

fn derive_upper_cutoff_literal(
    term: model::CsrTerm,
    cbox: trail::ColBox,
    act: RowActivity,
    rhs: i128,
) -> Option<trail::Literal> {
    if term.coeff == 0 {
        return None;
    }
    let rest_min = act.residual_min(term.coeff, cbox)?;
    let num = rhs.checked_sub(rest_min)?;
    let is_int = cbox.integrality == column::Integrality::Integer;
    let a = i128::from(term.coeff);

    let lit = if a > 0 {
        let raw = if is_int {
            div_floor_i128(num, a)?
        } else {
            div_ceil_i128(num, a)?
        };
        let val = i64::try_from(raw).ok()?;
        trail::Literal::upper(term.column, val)
    } else {
        let neg_a = a.checked_neg()?;
        let neg_num = num.checked_neg()?;
        let raw = if is_int {
            div_ceil_i128(neg_num, neg_a)?
        } else {
            div_floor_i128(neg_num, neg_a)?
        };
        let val = i64::try_from(raw).ok()?;
        trail::Literal::lower(term.column, val)
    };

    accept_candidate_bound(lit, cbox).then_some(lit)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_exact::number;

    use crate::kernel::{model, propagation, structure, trail};

    #[test]
    fn rounding_direction_and_indicator_cardinality_propagation_work_uniformly() {
        let mut mb = builder::Builder::new();
        let ci = mb.add_integer(-10, 10).unwrap();
        let cc = mb
            .add_column(column::Column::bounded(-10, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let sw = mb.add_binary().unwrap();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let payload = mb.add_integer(0, 10).unwrap();

        mb.add_linear_domain(
            vec![(ci, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(cc, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // When payload == 0 (invalid if >= 3), ActiveOn::One indicator must force sw == 0.
        mb.add_indicator_domain(
            sw,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(payload, 1)],
            domain::Range::AtLeast(6),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        mb.add_cardinality(
            vec![b0, b1],
            constraint::CardinalitySense::AtMost,
            1,
            constraint::Origin::Model(constraint::Tag::new(3)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(ci, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        // The size-only estimates match the counted construction sweeps exactly for linear,
        // indicator, and cardinality rows alike.
        assert_eq!(
            propagation::Propagation::setup_ops_for(&km),
            prop.setup_ops()
        );
        assert_eq!(
            propagation::Propagation::idle_setup_ops_for(&km),
            propagation::Propagation::new_idle(Arc::clone(&km)).setup_ops()
        );

        let level0 = objective::LevelId::new(0);
        let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        // Integer rounds inward (`ci <= 2`), continuous rounds outward (`cc <= 3`).
        assert_eq!(tr.box_of(ci).unwrap().upper, domain::Endpoint::Finite(2));
        assert_eq!(tr.box_of(cc).unwrap().upper, domain::Endpoint::Finite(3));

        // Fix payload <= 5 -> falsifies payload >= 6 -> forces sw == 0 via contrapositive indicator.
        let _ = tr.push_decision(trail::Literal::upper(payload, 5)).unwrap();
        let _ = tr
            .propagate(trail::Literal::lower(b0, 1), trail::TrailReason::Decision)
            .unwrap();
        let out2 = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(sw).unwrap().fixed_value(), Some(0));
        // Cardinality b0 + b1 <= 1 with b0 == 1 fixes b1 == 0!
        assert_eq!(tr.box_of(b1).unwrap().fixed_value(), Some(0));

        // Rollback clears propagated indicator/cardinality deductions cleanly.
        tr.undo_decision().unwrap();
        assert_eq!(tr.box_of(sw).unwrap().fixed_value(), None);
        assert_eq!(tr.box_of(b1).unwrap().fixed_value(), None);
    }

    /// Falsifies the members of an exactly-one clique of `n` binaries in `order`; returns the
    /// work of all but the last, the last member's box, and the outcome of falsifying all.
    fn falsify_exactly_one_members(
        n: usize,
        order: &[usize],
    ) -> (u64, trail::ColBox, propagation::PropagateOutcome) {
        let mut mb = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_linear_domain(
            cols.iter().map(|&c| (c, 1_i64)).collect(),
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        assert!(
            st.cliques
                .records()
                .iter()
                .any(|r| r.sense == structure::CliqueSense::ExactlyOne && r.members.len() == n)
        );
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let level0 = objective::LevelId::new(0);
        assert!(matches!(
            prop.propagate(&mut tr, &st, level0, None, &mut clk),
            propagation::PropagateOutcome::Consistent { .. }
        ));
        let (last, prefix) = order.split_last().unwrap();
        let t0 = clk.spent_sub_ticks();
        for &pos in prefix {
            let col = *cols.get(pos).unwrap();
            if tr.box_of(col).unwrap().fixed_value().is_some() {
                continue;
            }
            let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
            assert!(matches!(
                prop.propagate(&mut tr, &st, level0, None, &mut clk),
                propagation::PropagateOutcome::Consistent { .. }
            ));
        }
        let spent = clk.spent_sub_ticks().saturating_sub(t0);
        let last_col = *cols.get(*last).unwrap();
        let last_box = tr.box_of(last_col).unwrap();
        // Falsifying every member must conflict.
        let mut tr2 = trail::Trail::from_model(&km);
        let mut prop2 = propagation::Propagation::new(Arc::clone(&km));
        let _ = prop2.propagate(&mut tr2, &st, level0, None, &mut clk);
        for &pos in order {
            let _ = tr2
                .push_decision(trail::Literal::upper(*cols.get(pos).unwrap(), 0))
                .unwrap();
        }
        let out = prop2.propagate(&mut tr2, &st, level0, None, &mut clk);
        (spent, last_box, out)
    }

    #[test]
    fn exactly_one_clique_falsifications_cost_constant_work_per_member() {
        // Per-member falsification work must not grow with the clique size, in any order.
        let mut per_member_costs = Vec::new();
        for n in [8_usize, 32, 128, 512, 2_048] {
            let ascending: Vec<usize> = (0..n).collect();
            let descending: Vec<usize> = (0..n).rev().collect();
            let strided: Vec<usize> = (0..n).map(|i| i.saturating_mul(7) % n).collect();
            for order in [ascending, descending, strided] {
                let (spent, last_box, out) = falsify_exactly_one_members(n, &order);
                assert_eq!(last_box.fixed_value(), Some(1), "n = {n}");
                assert!(
                    matches!(out, propagation::PropagateOutcome::Conflict { .. }),
                    "n = {n}"
                );
                per_member_costs.push((n, spent / u64::try_from(n).unwrap()));
            }
        }
        let smallest = per_member_costs.iter().map(|&(_, c)| c).min().unwrap();
        for &(n, cost) in &per_member_costs {
            assert!(
                cost <= smallest.saturating_mul(4),
                "per-member work must not grow with the clique size: n = {n}, {cost} vs {smallest}"
            );
        }
    }

    #[test]
    fn exactly_one_clique_watches_stay_sound_across_rollbacks() {
        // After rollbacks move the watches, the last open member must still be forced.
        let n = 64_usize;
        let mut mb = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_linear_domain(
            cols.iter().map(|&c| (c, 1_i64)).collect(),
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let level0 = objective::LevelId::new(0);
        let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        for keep in [n - 1, 0, n / 2, 1] {
            let mark = tr.mark();
            let prop_mark = prop.mark();
            for (pos, &col) in cols.iter().enumerate() {
                if pos == keep || tr.box_of(col).unwrap().fixed_value().is_some() {
                    continue;
                }
                let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
                assert!(matches!(
                    prop.propagate(&mut tr, &st, level0, None, &mut clk),
                    propagation::PropagateOutcome::Consistent { .. }
                ));
            }
            let kept = *cols.get(keep).unwrap();
            assert_eq!(
                tr.box_of(kept).unwrap().fixed_value(),
                Some(1),
                "keep {keep}"
            );
            tr.rollback_to(mark);
            prop.rollback_to(prop_mark);
            assert_eq!(tr.box_of(kept).unwrap().fixed_value(), None);
        }
    }

    /// Full-scan clique and implication fixpoint on `tr`; `false` on a conflict.
    fn reference_structure_fixpoint(st: &structure::Structure, tr: &mut trail::Trail) -> bool {
        let level0 = objective::LevelId::new(0);
        loop {
            let before = tr.len();
            for rec in st.cliques.records() {
                if !structure::is_valid_at(rec.validity, level0, None) {
                    continue;
                }
                let boxes = tr.boxes();
                let state = |m: &structure::BinaryLiteral| {
                    let l = m.to_trail_literal();
                    let b = boxes.get(l.column.slot()).copied();
                    (
                        b.is_some_and(|b| l.holds_in(b)),
                        b.is_some_and(|b| l.falsified_by(b)),
                    )
                };
                let trues = rec.members.iter().filter(|m| state(m).0).count();
                let open: Vec<_> = rec
                    .members
                    .iter()
                    .filter(|m| state(m) == (false, false))
                    .copied()
                    .collect();
                let exactly_one = rec.sense == structure::CliqueSense::ExactlyOne;
                if trues > 1 || (exactly_one && trues == 0 && open.is_empty()) {
                    return false;
                }
                let forced: Vec<_> = if trues == 1 {
                    open.iter()
                        .map(|m| m.negated().to_trail_literal())
                        .collect()
                } else if exactly_one && open.len() == 1 {
                    open.iter().map(|m| m.to_trail_literal()).collect()
                } else {
                    Vec::new()
                };
                for lit in forced {
                    if tr.propagate(lit, trail::TrailReason::Decision)
                        == Ok(trail::TightenOutcome::Conflict)
                    {
                        return false;
                    }
                }
            }
            for edge in st.implications.edges() {
                let trig = tr
                    .box_of(edge.trigger.column)
                    .is_some_and(|b| edge.trigger.holds_in(b));
                if trig
                    && structure::is_valid_at(edge.validity, level0, None)
                    && tr.propagate(edge.implied, trail::TrailReason::Decision)
                        == Ok(trail::TightenOutcome::Conflict)
                {
                    return false;
                }
            }
            if tr.len() == before {
                return true;
            }
        }
    }

    #[test]
    fn clique_propagation_matches_a_reference_fixpoint_on_random_walks() {
        // Structure comes from the clique rows, propagation runs on a row-free copy, so only
        // clique and implication propagation act; random walks with rollbacks must match.
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
        };
        let level0 = objective::LevelId::new(0);
        let mut exactly_one_seen = 0_usize;
        for (n, cliques, max_len) in [(6_usize, 3_usize, 4_usize), (24, 8, 10), (96, 24, 40)] {
            for _ in 0..12 {
                let mut with_rows = builder::Builder::new();
                let mut bare = builder::Builder::new();
                let cols: Vec<_> = (0..n).map(|_| with_rows.add_binary().unwrap()).collect();
                for _ in 0..n {
                    let _ = bare.add_binary().unwrap();
                }
                for k in 0..u32::try_from(cliques).unwrap() {
                    let len = 2 + next(max_len - 1);
                    let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
                    members.sort_unstable();
                    members.dedup();
                    if members.len() < 2 {
                        continue;
                    }
                    let negated = usize::from(next(4) == 0);
                    let terms = members
                        .iter()
                        .enumerate()
                        .map(|(i, &c)| {
                            (*cols.get(c).unwrap(), if i < negated { -1_i64 } else { 1 })
                        })
                        .collect();
                    let rhs = 1 - i64::try_from(negated).unwrap();
                    let range = if next(3) == 0 {
                        domain::Range::AtMost(rhs)
                    } else {
                        domain::Range::Equal(rhs)
                    };
                    with_rows
                        .add_linear_domain(
                            terms,
                            range,
                            constraint::Origin::Model(constraint::Tag::new(k)),
                        )
                        .unwrap();
                }
                let km_rows = model::Model::from_problem(&with_rows.build().unwrap()).unwrap();
                let km = Arc::new(model::Model::from_problem(&bare.build().unwrap()).unwrap());
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let st = structure::Structure::extract_from_model(&km_rows, &mut clk);
                exactly_one_seen = exactly_one_seen.saturating_add(
                    st.cliques
                        .records()
                        .iter()
                        .filter(|r| r.sense == structure::CliqueSense::ExactlyOne)
                        .count(),
                );
                let mut tr = trail::Trail::from_model(&km);
                let mut prop = propagation::Propagation::new(Arc::clone(&km));
                let mut reference = trail::Trail::from_model(&km);
                let root_ok = reference_structure_fixpoint(&st, &mut reference);
                let root = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                assert_eq!(
                    root_ok,
                    matches!(root, propagation::PropagateOutcome::Consistent { .. })
                );
                if !root_ok {
                    continue;
                }
                assert_eq!(tr.boxes(), reference.boxes());
                let mut decisions: Vec<(
                    trail::TrailMark,
                    propagation::Checkpoint,
                    trail::Literal,
                )> = Vec::new();
                for _ in 0..4 * n {
                    let free: Vec<_> = cols
                        .iter()
                        .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                        .copied()
                        .collect();
                    if free.is_empty() || next(5) == 0 {
                        let keep = next(decisions.len().saturating_add(1));
                        if let Some(&(mark, prop_mark, _)) = decisions.get(keep) {
                            tr.rollback_to(mark);
                            prop.rollback_to(prop_mark);
                            decisions.truncate(keep);
                        }
                        continue;
                    }
                    let col = *free.get(next(free.len())).unwrap();
                    let lit = if next(2) == 0 {
                        trail::Literal::upper(col, 0)
                    } else {
                        trail::Literal::lower(col, 1)
                    };
                    let (mark, prop_mark) = (tr.mark(), prop.mark());
                    let _ = tr.push_decision(lit).unwrap();
                    let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                    let mut reference = trail::Trail::from_model(&km);
                    let ok = decisions.iter().map(|d| d.2).chain([lit]).all(|d| {
                        reference.propagate(d, trail::TrailReason::Decision)
                            != Ok(trail::TightenOutcome::Conflict)
                    }) && reference_structure_fixpoint(&st, &mut reference);
                    assert_eq!(
                        ok,
                        matches!(out, propagation::PropagateOutcome::Consistent { .. }),
                        "n = {n}"
                    );
                    if ok {
                        assert_eq!(tr.boxes(), reference.boxes(), "n = {n}");
                        decisions.push((mark, prop_mark, lit));
                    } else {
                        tr.rollback_to(mark);
                        prop.rollback_to(prop_mark);
                    }
                }
            }
        }
        assert!(exactly_one_seen > 0);
    }

    #[test]
    fn implied_bounds_past_the_bound_limit_leave_a_free_side_open() {
        // `x >= 2^46 * y` implies `x >= 2^46 * lo(y)`, which leaves the representable range once
        // `lo(y) > 2^7`.
        for (y_lower, implied) in [(1, Some(1_i64 << 46)), (1 << 7, Some(1 << 53))]
            .into_iter()
            .chain([(1 << 8, None), (1 << 10, None)])
        {
            let mut mb = builder::Builder::new();
            let x = mb
                .add_column(
                    column::Column::sided(
                        column::Side::Finite(0),
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let y = mb.add_integer(y_lower, 1 << 20).unwrap();
            mb.add_linear_domain(
                vec![(x, 1), (y, -domain::COEFFICIENT_LIMIT)],
                domain::Range::AtLeast(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = Arc::new(model::Model::from_problem(&prob).unwrap());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));

            let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
            assert!(matches!(
                out,
                propagation::PropagateOutcome::Consistent { .. }
            ));
            let lower = tr.box_of(x).unwrap().lower;
            assert_eq!(
                lower,
                domain::Endpoint::Finite(implied.unwrap_or(0)),
                "lo(y) = {y_lower}"
            );
        }
    }

    #[test]
    fn continuous_fbbt_cycle_converges_without_trail_explosion() {
        let mut mb = builder::Builder::new();
        let hi_bound = 1_000_000_000_i64;
        let c0 = mb
            .add_column(
                column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap(),
            )
            .unwrap();
        let c1 = mb
            .add_column(
                column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap(),
            )
            .unwrap();
        let tag = constraint::Tag::new(0);
        // Slow contraction cycle: c0 <= c1 - 1 and c1 <= c0 (takes 10^9 unit decrements without
        // relative progress hysteresis).
        mb.add_linear_domain(
            vec![(c0, 1), (c1, -1)],
            domain::Range::AtMost(-1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(c1, 1), (c0, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(c0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));

        let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert!(tr.len() < 16, "unexpected trail growth: {}", tr.len());
    }

    #[test]
    fn idle_worker_mark_and_rollback_restores_boxes_and_clears_queues() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x1, 1), (x2, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let tr_root = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr_root);
        let baseline_act = prop.linear_act.clone();
        let baseline_boxes = prop.boxes_cache.clone();

        let mut tr = trail::Trail::from_model(&km);
        let tr_mark = tr.mark();
        let prop_mark = prop.mark();

        // Node 1: fixes x0 = 1 -> propagates x1 = 0 -> propagates x2 = 1.
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let out1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out1,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));

        tr.rollback_to(tr_mark);
        prop.rollback_to(prop_mark);
        assert_eq!(prop.linear_act, baseline_act);
        assert_eq!(prop.boxes_cache, baseline_boxes);
        assert!(prop.linear_queue.is_empty());

        // Node 2: longer trail of decisions + rollback.
        let tr_mark2 = tr.mark();
        let prop_mark2 = prop.mark();
        let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let out2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        tr.rollback_to(tr_mark2);
        prop.rollback_to(prop_mark2);
        assert_eq!(prop.linear_act, baseline_act);
        assert_eq!(prop.boxes_cache, baseline_boxes);
        assert!(prop.linear_queue.is_empty());
    }

    #[test]
    fn rollback_to_preserves_mid_trail_synced_len_for_sibling_branches() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        // x0 + x1 <= 1 and x2 + x3 == 1: parent x0 = 1 leaves x2 and x3 open for child branches.
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x2, 1), (x3, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);

        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        let parent_dec = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        assert_eq!(parent_dec, trail::TightenOutcome::Tightened);
        let _ = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(!prop.has_pending_work());

        let parent_tr_mark = tr.mark();
        let parent_prop_mark = prop.mark();
        let parent_synced_len = prop.synced_trail_len;
        let parent_boxes = tr.boxes().to_vec();

        // Branch child 1 on x2 = 1 -> x3 = 0, then roll back to parent checkpoint.
        let c1_dec = tr.push_decision(trail::Literal::lower(x2, 1)).unwrap();
        assert_eq!(c1_dec, trail::TightenOutcome::Tightened);
        let out_c1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out_c1,
            propagation::PropagateOutcome::Consistent { .. }
        ));

        tr.rollback_to(parent_tr_mark);
        prop.rollback_to(parent_prop_mark);
        assert_eq!(prop.synced_trail_len, parent_synced_len);
        assert_eq!(prop.boxes_cache, parent_boxes);
        assert!(!prop.has_pending_work());

        // Sibling branch x3 = 1 -> x2 = 0 from parent checkpoint matches fresh propagation exactly.
        let c2_dec = tr.push_decision(trail::Literal::lower(x3, 1)).unwrap();
        assert_eq!(c2_dec, trail::TightenOutcome::Tightened);
        let out_c2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);

        let mut fresh_tr = trail::Trail::from_model(&km);
        let mut fresh_prop = propagation::Propagation::new_idle(Arc::clone(&km));
        fresh_prop.sync_root_boxes_idle(&fresh_tr);
        assert_eq!(
            fresh_tr
                .push_decision(trail::Literal::lower(x0, 1))
                .unwrap(),
            trail::TightenOutcome::Tightened
        );
        let _ = fresh_prop.propagate(
            &mut fresh_tr,
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        assert_eq!(
            fresh_tr
                .push_decision(trail::Literal::lower(x3, 1))
                .unwrap(),
            trail::TightenOutcome::Tightened
        );
        let out_fresh = fresh_prop.propagate(
            &mut fresh_tr,
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        assert_eq!(out_c2, out_fresh);
        assert_eq!(tr.boxes(), fresh_tr.boxes());
    }

    #[test]
    fn objective_cutoff_propagates_integer_continuous_ties_and_vub_conflicts() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 5).unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let b_vub = mb.add_binary().unwrap();
        let flow = mb.add_integer(0, 10).unwrap();
        // VUB: flow <= 5 * b_vub and demand flow >= 2 (active when b_vub == 1, impossible when b_vub == 0).
        mb.add_linear_domain(
            vec![(flow, 1), (b_vub, -5)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(flow, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // Minimize 2*x0 + y_cont + 10*b_vub + 1 (offset 1).
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (y_cont, 1), (b_vub, 10)],
            1_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);

        // Cutoff = 11/2 (5.5), prune_ties = true:
        // int_rhs = ceil(5.5) - 1 - offset(1) = 6 - 1 - 1 = 4; cont_rhs = 6 - 1 = 5.
        // b_vub >= 1 would cost 10 > 4 -> b_vub <= 0!
        // x0: 2*x0 <= 4 -> x0 <= 2!
        // y_cont: y_cont <= 5 (outer continuous bound for < 4.5)!
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);
        let mark = tr.mark();
        let prop_mark = prop.mark();

        let inc = number::Rational::new(11, 2).unwrap();
        let out = prop.propagate_objective_cutoff(0, &inc, true, &mut tr, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { applied } if applied >= 3
        ));
        assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(0));
        assert_eq!(tr.box_of(x0).unwrap().upper, domain::Endpoint::Finite(2));
        assert_eq!(
            tr.box_of(y_cont).unwrap().upper,
            domain::Endpoint::Finite(5)
        );
        // Follow-up FBBT sees b_vub == 0 -> flow <= 0 vs flow >= 2 -> conflict!
        let follow = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            follow,
            propagation::PropagateOutcome::Conflict { .. }
        ));

        // Rollback and test strict vs non-strict tie handling on exact integer boundary:
        // Cutoff = 11 (offset 1 -> linear cutoff 10 with ties allowed vs 9 with strict prune_ties).
        tr.rollback_to(mark);
        prop.rollback_to(prop_mark);
        let inc11 = number::Rational::from(11_i128);
        let out_tie = prop.propagate_objective_cutoff(0, &inc11, false, &mut tr, &mut clk);
        assert!(matches!(
            out_tie,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        // With ties allowed: 10*b_vub <= 10 -> b_vub <= 1 remains open!
        assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(1));

        // With strict prune_ties = true at inc = 11: 10*b_vub <= 9 -> b_vub <= 0!
        let out_strict = prop.propagate_objective_cutoff(0, &inc11, true, &mut tr, &mut clk);
        assert!(matches!(
            out_strict,
            propagation::PropagateOutcome::Consistent { applied } if applied >= 1
        ));
        assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(0));
    }

    #[test]
    fn objective_cutoff_respects_continuous_strict_outward_bound_and_detects_direct_conflict() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_integer(1, 5).unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
            .unwrap();
        // Minimize 2*x_int + y_cont (min_act = 2).
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 2), (y_cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Incumbent = 3, prune_ties = true: 2*x_int + y_cont < 3 with x_int >= 1 -> y_cont < 1.
        // Continuous integer outer bound for y_cont < 1 MUST remain >= 1 (y_cont <= 1, NOT 0)!
        let inc3 = number::Rational::from(3_i128);
        let out = prop.propagate_objective_cutoff(0, &inc3, true, &mut tr, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(x_int).unwrap().upper, domain::Endpoint::Finite(1));
        assert_eq!(
            tr.box_of(y_cont).unwrap().upper,
            domain::Endpoint::Finite(1)
        );

        // Incumbent = 2, prune_ties = true: min_act = 2 >= 2 -> immediate conflict!
        let inc2 = number::Rational::from(2_i128);
        let conf = prop.propagate_objective_cutoff(0, &inc2, true, &mut tr, &mut clk);
        assert!(matches!(
            conf,
            propagation::PropagateOutcome::Conflict {
                constraint: None,
                ..
            }
        ));
    }

    #[test]
    fn objective_cutoff_incremental_cache_skips_wide_cutoffs_and_clean_rounds_in_constant_work() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..16).map(|_| mb.add_binary().unwrap()).collect();
        let obj_terms: Vec<_> = vars.iter().map(|&v| (v, 1_i64)).collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Wide cutoff (100 >> max_spread = 1) builds cache once, then exits O(1) without scanning terms.
        let wide_inc = number::Rational::from(100_i128);
        let t0 = clk.spent_sub_ticks();
        let out1 = prop.propagate_objective_cutoff(0, &wide_inc, false, &mut tr, &mut clk);
        let first_cost = clk.spent_sub_ticks() - t0;
        assert!(matches!(
            out1,
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert!(prop.is_objective_cutoff_clean(0, &wide_inc, false));

        // Repeated call at the same clean cutoff consumes zero additional work.
        let t1 = clk.spent_sub_ticks();
        let out2 = prop.propagate_objective_cutoff(0, &wide_inc, false, &mut tr, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert_eq!(clk.spent_sub_ticks() - t1, 0);

        // Tighter wide cutoff (50) with cached table only pays O(1) (1 op), far less than initial build.
        let wide_inc2 = number::Rational::from(50_i128);
        let t2 = clk.spent_sub_ticks();
        let out3 = prop.propagate_objective_cutoff(0, &wide_inc2, false, &mut tr, &mut clk);
        let third_cost = clk.spent_sub_ticks() - t2;
        assert!(matches!(
            out3,
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert!(third_cost < first_cost);
    }

    /// Greatest bound-propagation fixpoint of `rows` from `tr`, recomputing every activity
    /// from scratch on each sweep; `false` on an empty box or an infeasible row.
    fn reference_linear_fixpoint(
        rows: &[(Vec<(column::Id, i64)>, domain::Range)],
        tr: &mut trail::Trail,
    ) -> bool {
        let ends = |tr: &trail::Trail, c: column::Id, k: i64| {
            let b = tr.box_of(c).unwrap();
            let (l, u) = (b.lower.finite().unwrap(), b.upper.finite().unwrap());
            let (x, y) = (i128::from(k) * i128::from(l), i128::from(k) * i128::from(u));
            (x.min(y), x.max(y))
        };
        loop {
            let before = tr.len();
            for (terms, range) in rows {
                let (row_lo, row_hi) = range.bounds();
                // Activities are recomputed from scratch after every tightening.
                'row: loop {
                    let (total_min, total_max) = terms
                        .iter()
                        .map(|&(c, k)| ends(tr, c, k))
                        .fold((0_i128, 0_i128), |acc, e| (acc.0 + e.0, acc.1 + e.1));
                    for &(col, a) in terms {
                        let (own_min, own_max) = ends(tr, col, a);
                        let a128 = i128::from(a);
                        // a * x lies in [row_lo - rest_max, row_hi - rest_min].
                        let lo_ax = row_lo.map(|l| i128::from(l) - (total_max - own_max));
                        let hi_ax = row_hi.map(|u| i128::from(u) - (total_min - own_min));
                        let ceil =
                            |v: i128, d: i128| v.div_euclid(d) + i128::from(v.rem_euclid(d) != 0);
                        let (lo_x, hi_x) = if a > 0 {
                            (
                                lo_ax.map(|v| ceil(v, a128)),
                                hi_ax.map(|v| v.div_euclid(a128)),
                            )
                        } else {
                            (
                                hi_ax.map(|v| ceil(-v, -a128)),
                                lo_ax.map(|v| (-v).div_euclid(-a128)),
                            )
                        };
                        let b = tr.box_of(col).unwrap();
                        let (l, u) = (b.lower.finite().unwrap(), b.upper.finite().unwrap());
                        let lit = match (lo_x, hi_x) {
                            (Some(v), _) if v > i128::from(l) => {
                                trail::Literal::lower(col, i64::try_from(v).unwrap())
                            }
                            (_, Some(v)) if v < i128::from(u) => {
                                trail::Literal::upper(col, i64::try_from(v).unwrap())
                            }
                            _ => continue,
                        };
                        if tr.propagate(lit, trail::TrailReason::Decision)
                            == Ok(trail::TightenOutcome::Conflict)
                        {
                            return false;
                        }
                        continue 'row;
                    }
                    break;
                }
            }
            if tr.len() == before {
                return true;
            }
        }
    }

    #[test]
    fn linear_propagation_matches_a_full_scan_fixpoint_on_random_walks() {
        // Mixed-coefficient integer rows; random bound decisions with rollbacks must reach the
        // same boxes (and the same conflicts) as a from-scratch full-scan fixpoint.
        let mut rng = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
        };
        let level0 = objective::LevelId::new(0);
        let st = structure::Structure::default();
        let mut tightened_by_rows = 0_usize;
        for (n, nrows, max_len) in [(8_usize, 4_usize, 6_usize), (32, 12, 24), (128, 24, 128)] {
            for _ in 0..10 {
                let mut b = builder::Builder::new();
                let cols: Vec<_> = (0..n)
                    .map(|_| {
                        let ub = [1_i64, 3, 7].get(next(3)).copied().unwrap();
                        b.add_integer(0, ub).unwrap()
                    })
                    .collect();
                let mut rows = Vec::new();
                for k in 0..u32::try_from(nrows).unwrap() {
                    let len = 2 + next(max_len - 1);
                    let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
                    members.sort_unstable();
                    members.dedup();
                    let terms: Vec<(column::Id, i64)> = members
                        .iter()
                        .map(|&c| {
                            let mag = 1 + i64::try_from(next(9)).unwrap();
                            let sign = if next(4) == 0 { -1 } else { 1 };
                            (*cols.get(c).unwrap(), sign * mag)
                        })
                        .collect();
                    let span: i64 = terms.iter().map(|t| t.1.abs()).sum();
                    let rhs = i64::try_from(next(usize::try_from(span).unwrap())).unwrap();
                    let range = match next(4) {
                        0 => domain::Range::AtLeast(rhs / 2),
                        1 => domain::Range::Equal(rhs / 3),
                        2 => domain::Range::between(-rhs / 4, rhs).unwrap(),
                        _ => domain::Range::AtMost(rhs),
                    };
                    // The builder rejects rows no point in the bounds can satisfy.
                    if b.add_linear_domain(
                        terms.clone(),
                        range,
                        constraint::Origin::Model(constraint::Tag::new(k)),
                    )
                    .is_ok()
                    {
                        rows.push((terms, range));
                    }
                }
                let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let mut tr = trail::Trail::from_model(&km);
                let mut prop = propagation::Propagation::new(Arc::clone(&km));
                let mut reference = trail::Trail::from_model(&km);
                let root_ok = reference_linear_fixpoint(&rows, &mut reference);
                let root = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                assert_eq!(
                    root_ok,
                    matches!(root, propagation::PropagateOutcome::Consistent { .. })
                );
                if !root_ok {
                    continue;
                }
                assert_eq!(tr.boxes(), reference.boxes(), "n = {n} root");
                let mut decisions: Vec<(
                    trail::TrailMark,
                    propagation::Checkpoint,
                    trail::Literal,
                )> = Vec::new();
                for _ in 0..3 * n {
                    let free: Vec<_> = cols
                        .iter()
                        .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                        .copied()
                        .collect();
                    if free.is_empty() || next(5) == 0 {
                        let keep = next(decisions.len().saturating_add(1));
                        if let Some(&(mark, prop_mark, _)) = decisions.get(keep) {
                            tr.rollback_to(mark);
                            prop.rollback_to(prop_mark);
                            decisions.truncate(keep);
                        }
                        continue;
                    }
                    let col = *free.get(next(free.len())).unwrap();
                    let cbox = tr.box_of(col).unwrap();
                    let (lo, hi) = (cbox.lower.finite().unwrap(), cbox.upper.finite().unwrap());
                    let cut = lo + i64::try_from(next(usize::try_from(hi - lo).unwrap())).unwrap();
                    let lit = if next(2) == 0 {
                        trail::Literal::upper(col, cut)
                    } else {
                        trail::Literal::lower(col, cut + 1)
                    };
                    let (mark, prop_mark) = (tr.mark(), prop.mark());
                    let _ = tr.push_decision(lit).unwrap();
                    let len_before = tr.len();
                    let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                    let mut reference = trail::Trail::from_model(&km);
                    let ok = decisions.iter().map(|d| d.2).chain([lit]).all(|d| {
                        reference.propagate(d, trail::TrailReason::Decision)
                            != Ok(trail::TightenOutcome::Conflict)
                    }) && reference_linear_fixpoint(&rows, &mut reference);
                    assert_eq!(
                        ok,
                        matches!(out, propagation::PropagateOutcome::Consistent { .. }),
                        "n = {n}"
                    );
                    if ok {
                        assert_eq!(tr.boxes(), reference.boxes(), "n = {n}");
                        tightened_by_rows =
                            tightened_by_rows.saturating_add(tr.len().saturating_sub(len_before));
                        decisions.push((mark, prop_mark, lit));
                    } else {
                        tr.rollback_to(mark);
                        prop.rollback_to(prop_mark);
                    }
                }
            }
        }
        assert!(
            tightened_by_rows > 0,
            "the walks must exercise row propagation"
        );
    }

    /// Random mixed-sign integer rows over `n` columns with bounds `0..=7`.
    fn random_rows_model(
        n: usize,
        nrows: usize,
        next: &mut impl FnMut(usize) -> usize,
    ) -> model::Model {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_integer(0, 7).unwrap()).collect();
        for k in 0..u32::try_from(nrows).unwrap() {
            let len = 2 + next(12);
            let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
            members.sort_unstable();
            members.dedup();
            let terms: Vec<(column::Id, i64)> = members
                .iter()
                .map(|&c| {
                    let sign = if next(4) == 0 { -1 } else { 1 };
                    (
                        *cols.get(c).unwrap(),
                        sign * (1 + i64::try_from(next(5)).unwrap()),
                    )
                })
                .collect();
            let span: i64 = terms.iter().map(|t| 7 * t.1.abs()).sum();
            let rhs = i64::try_from(next(usize::try_from(span).unwrap())).unwrap() / 2;
            let _ = b.add_linear_domain(
                terms,
                domain::Range::AtMost(rhs),
                constraint::Origin::Model(constraint::Tag::new(k)),
            );
        }
        model::Model::from_problem(&b.build().unwrap()).unwrap()
    }

    #[test]
    fn incremental_backtrack_sync_matches_the_dense_sweep_on_random_walks() {
        // Two propagators follow the same random walk of decisions, propagations, trail-only
        // backtracks (synced through the shrink path) and checkpoint rollbacks; one is forced
        // onto the full column sweep. Boxes, activities and queues must agree after every step,
        // and the cache must equal the trail's boxes.
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
        };
        let level0 = objective::LevelId::new(0);
        let st = structure::Structure::default();
        let mut shrinks = 0_usize;
        for n in [8_usize, 128, 2048] {
            for _ in 0..4 {
                let km = Arc::new(random_rows_model(n, n / 2 + 2, &mut next));
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let (mut tr_inc, mut tr_dense) =
                    (trail::Trail::from_model(&km), trail::Trail::from_model(&km));
                let mut inc = propagation::Propagation::new(Arc::clone(&km));
                let mut dense = propagation::Propagation::new(Arc::clone(&km));
                let _ = inc.propagate(&mut tr_inc, &st, level0, None, &mut clk);
                let _ = dense.propagate(&mut tr_dense, &st, level0, None, &mut clk);
                let mut marks: Vec<(
                    trail::TrailMark,
                    propagation::Checkpoint,
                    propagation::Checkpoint,
                )> = Vec::new();
                for step in 0..200 {
                    match next(6) {
                        0 | 1 if !marks.is_empty() => {
                            // Trail-only backtrack, then a sync through the shrink path.
                            let keep = next(marks.len());
                            let (mark, _, _) = *marks.get(keep).unwrap();
                            tr_inc.rollback_to(mark);
                            tr_dense.rollback_to(mark);
                            marks.truncate(keep);
                            dense.log_base_len = usize::MAX;
                            shrinks += usize::from(tr_inc.len() < inc.synced_trail_len);
                            inc.sync_from_trail(&tr_inc);
                            dense.sync_from_trail(&tr_dense);
                        }
                        2 if !marks.is_empty() => {
                            let keep = next(marks.len());
                            let (mark, inc_mark, dense_mark) = *marks.get(keep).unwrap();
                            tr_inc.rollback_to(mark);
                            tr_dense.rollback_to(mark);
                            inc.rollback_to(inc_mark);
                            dense.rollback_to(dense_mark);
                            marks.truncate(keep);
                        }
                        _ => {
                            let col = column::Id::new(u32::try_from(next(n)).unwrap());
                            let Some(cbox) = tr_inc.box_of(col) else {
                                continue;
                            };
                            let (lo, hi) =
                                (cbox.lower.finite().unwrap(), cbox.upper.finite().unwrap());
                            if lo == hi {
                                continue;
                            }
                            let cut = lo
                                + i64::try_from(next(usize::try_from(hi - lo).unwrap())).unwrap();
                            let lit = if next(2) == 0 {
                                trail::Literal::upper(col, cut)
                            } else {
                                trail::Literal::lower(col, cut + 1)
                            };
                            marks.push((tr_inc.mark(), inc.mark(), dense.mark()));
                            let _ = tr_inc.push_decision(lit);
                            let _ = tr_dense.push_decision(lit);
                            let a = inc.propagate(&mut tr_inc, &st, level0, None, &mut clk);
                            let b = dense.propagate(&mut tr_dense, &st, level0, None, &mut clk);
                            assert_eq!(
                                matches!(a, propagation::PropagateOutcome::Consistent { .. }),
                                matches!(b, propagation::PropagateOutcome::Consistent { .. }),
                                "n={n} step={step}"
                            );
                        }
                    }
                    assert_eq!(tr_inc.boxes(), tr_dense.boxes(), "n={n} step={step}");
                    assert_eq!(inc.boxes_cache, dense.boxes_cache, "n={n} step={step}");
                    assert_eq!(inc.linear_act, dense.linear_act, "n={n} step={step}");
                    assert_eq!(inc.linear_queue, dense.linear_queue, "n={n} step={step}");
                    if tr_inc.len() == inc.synced_trail_len {
                        assert_eq!(
                            inc.boxes_cache.as_slice(),
                            tr_inc.boxes(),
                            "n={n} step={step}"
                        );
                    }
                }
            }
        }
        assert!(shrinks > 0, "the walks must exercise the shrink path");
    }

    /// `chains` implication chains `x_0 <= x_1 <= .. <= x_{len-1}` over binaries.
    fn chain_model(chains: usize, len: usize) -> (Arc<model::Model>, Vec<Vec<column::Id>>) {
        let mut b = builder::Builder::new();
        let cols: Vec<Vec<column::Id>> = (0..chains)
            .map(|_| (0..len).map(|_| b.add_binary().unwrap()).collect())
            .collect();
        let mut tag = 0_u32;
        for chain in &cols {
            for pair in chain.windows(2) {
                let (&lo, &hi) = (pair.first().unwrap(), pair.last().unwrap());
                b.add_linear_domain(
                    vec![(lo, 1), (hi, -1)],
                    domain::Range::AtMost(0),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .unwrap();
                tag += 1;
            }
        }
        let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
        (km, cols)
    }

    /// Asserts `prop` is synced to `tr` with the trail's boxes and a fresh replay's activities.
    fn assert_matches_fresh(prop: &propagation::Propagation, tr: &trail::Trail, what: &str) {
        let mut fresh = propagation::Propagation::new_idle(Arc::clone(&prop.model));
        fresh.sync_from_trail(tr);
        assert_eq!(prop.synced_trail_len, tr.len(), "{what}");
        assert_eq!(prop.boxes_cache.as_slice(), tr.boxes(), "{what}");
        assert_eq!(prop.boxes_cache, fresh.boxes_cache, "{what}");
        assert_eq!(prop.linear_act, fresh.linear_act, "{what}");
    }

    /// Pushes `lits` as decisions on `tr`, each propagated by a throwaway propagator.
    fn grow_elsewhere(km: &Arc<model::Model>, tr: &mut trail::Trail, lits: &[trail::Literal]) {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::default();
        let mut helper = propagation::Propagation::new_idle(Arc::clone(km));
        for &lit in lits {
            let _ = tr.push_decision(lit).unwrap();
            let out = helper.propagate(tr, &st, objective::LevelId::new(0), None, &mut clk);
            assert!(matches!(
                out,
                propagation::PropagateOutcome::Consistent { .. }
            ));
        }
    }

    #[test]
    fn diverged_history_resyncs_on_a_depth_ladder() {
        // Chain heads at one, then chain tails at zero, at depths K = 1, 2, 3: every history
        // change the cache did not see (a trail that shrank and regrew, a lagging checkpoint,
        // a fresh propagator over local boxes, a diverged clone) must resync to the trail.
        let len = 4;
        let level0 = objective::LevelId::new(0);
        let st = structure::Structure::default();
        for k in 1..=3_usize {
            let (km, cols) = chain_model(k, len);
            let heads: Vec<_> = cols
                .iter()
                .map(|c| trail::Literal::lower(*c.first().unwrap(), 1))
                .collect();
            let tails: Vec<_> = cols
                .iter()
                .map(|c| trail::Literal::upper(*c.last().unwrap(), 0))
                .collect();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut propagate_all = |prop: &mut propagation::Propagation,
                                     tr: &mut trail::Trail,
                                     lits: &[trail::Literal]| {
                for &lit in lits {
                    let _ = tr.push_decision(lit).unwrap();
                    let out = prop.propagate(tr, &st, level0, None, &mut clk);
                    assert!(matches!(
                        out,
                        propagation::PropagateOutcome::Consistent { .. }
                    ));
                }
            };

            // Shrink then regrow past the synced length before any sync.
            let mut tr = trail::Trail::from_model(&km);
            let root = tr.mark();
            let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
            propagate_all(&mut prop, &mut tr, &heads);
            assert_eq!(prop.synced_trail_len, k * len);
            tr.rollback_to(root);
            grow_elsewhere(&km, &mut tr, &tails);
            assert!(tr.len() >= prop.synced_trail_len);
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("regrown k={k}"));

            // A checkpoint taken while the cache lags the trail, then rolled back to.
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
            prop.sync_from_trail(&tr);
            for &lit in &heads {
                let _ = tr.push_decision(lit).unwrap();
            }
            let (tr_mark, cp) = (tr.mark(), prop.mark());
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            assert_eq!(tr.len(), k * len);
            tr.rollback_to(tr_mark);
            prop.rollback_to(cp);
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("lagging k={k}"));

            // A fresh propagator rolled back to its origin over a trail with local boxes.
            let mut tr = trail::Trail::from_model(&km);
            grow_elsewhere(&km, &mut tr, &heads);
            let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
            prop.rollback_to(prop.mark());
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("fresh k={k}"));

            // A clone that diverged below the synced length, then back to the source.
            let mut clone = tr.clone();
            clone.rollback_to(root);
            grow_elsewhere(&km, &mut clone, &tails);
            assert!(clone.len() >= prop.synced_trail_len);
            prop.sync_from_trail(&clone);
            assert_matches_fresh(&prop, &clone, &format!("clone k={k}"));
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("source k={k}"));
        }
    }

    #[test]
    fn backtrack_sync_costs_its_changes_not_the_column_count() {
        // One decision on a short chain, undone by a trail-only backtrack: the shrink sync's
        // scan work is the same whatever the number of unrelated columns.
        let mut scans = Vec::new();
        for n in [1_000_usize, 8_000, 64_000] {
            let mut b = builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
            let (x, y) = (*cols.first().unwrap(), *cols.get(1).unwrap());
            b.add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::default();
            let level0 = objective::LevelId::new(0);
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            let mark = tr.mark();
            let _ = tr.push_decision(trail::Literal::lower(x, 1));
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            assert_eq!(tr.box_of(y).and_then(|b| b.fixed_value()), Some(0));
            tr.rollback_to(mark);
            prop.pending_scan_ops = 0;
            prop.sync_from_trail(&tr);
            assert_eq!(prop.boxes_cache.as_slice(), tr.boxes());
            scans.push(prop.pending_scan_ops);
        }
        assert!(scans.windows(2).all(|w| w.first() == w.last()), "{scans:?}");
    }

    #[test]
    fn slack_rows_cost_constant_work_per_decision_across_row_lengths() {
        // `sum_i i * x_i <= len / 2` over binaries: the root fixes every `x_i` with `i > len / 2`,
        // after which fixing an open column to zero leaves the slack at least every remaining
        // spread, so the row must not be rescanned whatever its length.
        let mut per_decision = Vec::new();
        for len in [16_usize, 64, 256, 1_024, 4_096] {
            let mut b = builder::Builder::new();
            let cols: Vec<_> = (0..len).map(|_| b.add_binary().unwrap()).collect();
            let cap = i64::try_from(len / 2).unwrap();
            b.add_linear_domain(
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, i64::try_from(i).unwrap() + 1))
                    .collect(),
                domain::Range::AtMost(cap),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
            let st = structure::Structure::default();
            let level0 = objective::LevelId::new(0);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            let open: Vec<_> = cols
                .iter()
                .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                .copied()
                .collect();
            assert_eq!(open.len(), len / 2);
            let t0 = clk.spent_sub_ticks();
            for &col in open.iter().rev() {
                let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
                assert!(matches!(
                    prop.propagate(&mut tr, &st, level0, None, &mut clk),
                    propagation::PropagateOutcome::Consistent { applied: 0 }
                ));
            }
            let spent = clk.spent_sub_ticks().saturating_sub(t0);
            per_decision.push(spent / u64::try_from(open.len()).unwrap());
        }
        let (first, rest) = per_decision.split_first().unwrap();
        assert!(rest.iter().all(|c| c <= first), "{per_decision:?}");
    }

    #[test]
    fn rollback_to_preserves_clean_objective_cache_when_no_box_state_changed() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 2).unwrap();
        let x1 = mb.add_integer(0, 2).unwrap();
        let x2 = mb.add_integer(0, 2).unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Push a trail tightening and run `propagate_objective_cutoff` so `linear_queue` holds
        // pending work while `objective_cache` becomes clean.
        assert_eq!(
            tr.push_decision(trail::Literal::upper(x0, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        let inc = number::Rational::from(100_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &inc, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert!(prop.has_pending_work());
        assert!(prop.is_objective_cutoff_clean(0, &inc, false));

        // No-op `rollback_to(mark)` clears dirty queues without invalidating `objective_cache`.
        let mark_after = prop.mark();
        let tr_mark = tr.mark();
        prop.rollback_to(mark_after);
        assert!(!prop.has_pending_work());
        assert!(prop.is_objective_cutoff_clean(0, &inc, false));

        // Real state rollback (undoing a later tightening) invalidates `objective_cache`.
        assert_eq!(
            tr.push_decision(trail::Literal::upper(x1, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        prop.sync_from_trail(&tr);
        assert!(!prop.is_objective_cutoff_clean(0, &inc, false));
        tr.rollback_to(tr_mark);
        prop.rollback_to(mark_after);
        assert!(!prop.has_pending_work());
        assert!(!prop.is_objective_cutoff_clean(0, &inc, false));
    }

    #[test]
    fn div_floor_and_ceil_i128_match_euclid_reference() {
        let nums = [
            0_i128,
            1,
            -1,
            6,
            -6,
            7,
            -7,
            i128::from(i64::MIN),
            i128::from(i64::MIN) + 1,
            i128::from(i64::MAX),
            i128::from(i64::MIN) - 11,
            i128::from(i64::MAX) + 11,
        ];
        for &n in &nums {
            assert_eq!(super::div_floor_i128(n, 0), None);
            assert_eq!(super::div_ceil_i128(n, -2), None);
            for d in [
                1_i128,
                2,
                3,
                9,
                i128::from(i64::MAX),
                i128::from(i64::MAX) + 5,
            ] {
                let q = n.div_euclid(d);
                let c = if n.rem_euclid(d) == 0 {
                    Some(q)
                } else {
                    q.checked_add(1)
                };
                assert_eq!(super::div_floor_i128(n, d), Some(q), "floor {n}/{d}");
                assert_eq!(super::div_ceil_i128(n, d), c, "ceil {n}/{d}");
            }
        }
    }

    #[test]
    fn bit_queue_matches_btreeset_across_word_and_summary_boundaries() {
        use std::collections::BTreeSet;

        for &cap in &[0_usize, 1, 64, 65, 4096, 4097, 8192] {
            let mut q = super::BitQueue::new_empty(cap);
            let mut ref_set = BTreeSet::new();
            assert!(q.is_empty());
            assert_eq!(q.len(), 0);
            assert_eq!(q.pop_first(), None);

            if cap > 0 {
                q.fill_prefix(cap);
                ref_set.extend(0..cap);
                assert_eq!(q.len(), ref_set.len());
                // Pop a prefix, then clear and verify empty.
                for _ in 0..cap.min(70) {
                    assert_eq!(q.pop_first(), ref_set.pop_first());
                    assert_eq!(q.len(), ref_set.len());
                }
                q.clear();
                ref_set.clear();
                assert!(q.is_empty());
                assert_eq!(q.pop_first(), None);
            }

            // Deterministic pseudo-random insert/pop/clear across boundary indices and growth.
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::try_from(cap).unwrap_or(0);
            let mut next_u64 = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                state
            };
            let probes = [
                0_usize,
                1,
                63,
                64,
                65,
                4095,
                4096,
                4097,
                8192,
                cap.saturating_add(129),
            ];
            for step in 0..400_usize {
                let r = next_u64();
                if r % 19 == 0 {
                    q.clear();
                    ref_set.clear();
                } else if r % 3 == 0 {
                    assert_eq!(q.pop_first(), ref_set.pop_first(), "cap={cap} step={step}");
                } else {
                    let r_usize = usize::try_from(r).unwrap_or(usize::MAX);
                    let slot = if r % 5 == 0 {
                        probes.get(r_usize % probes.len()).copied().unwrap_or(0)
                    } else {
                        r_usize % (cap.max(64).saturating_add(200))
                    };
                    q.insert(slot);
                    ref_set.insert(slot);
                }
                assert_eq!(q.len(), ref_set.len(), "cap={cap} step={step}");
                assert_eq!(q.is_empty(), ref_set.is_empty(), "cap={cap} step={step}");
            }
            while !ref_set.is_empty() {
                assert_eq!(q.pop_first(), ref_set.pop_first());
            }
            assert_eq!(q.pop_first(), None);
            assert!(q.is_empty());
        }
    }

    #[test]
    fn objective_cutoff_cache_col_to_term_lut_tracks_coalesced_and_absent_columns() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x2, 5), (x0, 2), (x0, 1), (x3, 4), (x3, -4)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        let cutoff = number::Rational::from(10_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        let cache = prop.objective_cache.as_ref().expect("cache built");
        assert_eq!(cache.terms.len(), 2);
        assert_eq!(cache.col_to_term.len(), km.num_cols());
        assert_eq!(cache.col_to_term.get(x0.slot()).copied(), Some(0));
        assert_eq!(cache.col_to_term.get(x1.slot()).copied(), Some(u32::MAX));
        assert_eq!(cache.col_to_term.get(x2.slot()).copied(), Some(1));
        assert_eq!(cache.col_to_term.get(x3.slot()).copied(), Some(u32::MAX));
        assert!(prop.is_objective_cutoff_clean(0, &cutoff, false));

        // Tightening absent column x1 keeps cache clean; tightening x0 marks dirty and updates min.
        assert_eq!(
            tr.push_decision(trail::Literal::lower(x1, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        prop.sync_from_trail(&tr);
        assert!(prop.is_objective_cutoff_clean(0, &cutoff, false));

        assert_eq!(
            tr.push_decision(trail::Literal::lower(x0, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        prop.sync_from_trail(&tr);
        assert!(!prop.is_objective_cutoff_clean(0, &cutoff, false));
        let updated = prop.objective_cache.as_ref().expect("cache present");
        assert_eq!(updated.act.min_finite, 3);
    }

    #[test]
    fn objective_cutoff_active_spreads_skips_narrow_terms_and_updates_on_rollback() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 100), (x1, 10), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Cutoff 50 fixes x0=0 (spread 100 > 50) while x1 (10) and x2 (1) stay untouched.
        let cutoff50 = number::Rational::from(50_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff50, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 1 }
        ));
        assert_eq!(tr.box_of(x0).unwrap().upper.finite(), Some(0));
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(1));
        assert_eq!(tr.box_of(x2).unwrap().upper.finite(), Some(1));
        let prop_after_x0 = prop.mark();
        let tr_after_x0 = tr.mark();

        // Tightening cutoff to 5 leaves spread-0 fixed x0 omitted and propagates x1=0 (10 > 5).
        let cutoff5 = number::Rational::from(5_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff5, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 1 }
        ));
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(0));
        assert_eq!(tr.box_of(x2).unwrap().upper.finite(), Some(1));

        // Rollback restores x1's active spread without leaving stale entries in active_spreads.
        tr.rollback_to(tr_after_x0);
        prop.rollback_to(prop_after_x0);
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(1));
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff5, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 1 }
        ));
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(0));
    }
}

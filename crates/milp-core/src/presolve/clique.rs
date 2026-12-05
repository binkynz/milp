//! Binary clique extraction, 2-literal implication graph, and iterative Tarjan SCC analysis for primal presolve.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - R. Tarjan (1972). Depth-first search and linear graph algorithms. SIAM Journal on Computing 1(2):146-160.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use milp_simplex::column as engine_column;

use crate::control::{job, tally};
use crate::model::{column, problem, row};
use crate::presolve::protected::guard;
use crate::presolve::working::probe as working_probe;
use crate::presolve::working::row::{self as working_row, liveness, open, span};
use crate::presolve::working::strengthen;
use crate::presolve::{budget, implied, outcome, protected, record, transaction, working};

// Per-row and per-literal complexity/overflow guards keeping individual clique queries bounded.
const MAX_IMPL_CLIQUE_LEN: usize = 64;
const MAX_CLIQUE_TIGHTEN_LEN: usize = 32;
const MAX_LOCAL_CLIQUE_REFRESHES: usize = 4;
const MAX_BUCKET_LEN: usize = 128;
const MAX_REACH_VISITS: usize = 128;
const MAX_PARTITION_CANDIDATES: usize = 64;
const MAX_STAR_CLIQUES_PER_ROW: usize = 4;
const MAX_KNAPSACK_STAR_EDGES_PER_ROW: usize = 64;
const MAX_VUB_ROW_TERMS: usize = 16;
const MAX_VUB_UNIT_SPANS_PER_ROW: usize = 4;

// Polarity of a binary literal (`Negated` = `x == 0`, `Positive` = `x == 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Polarity {
    Negated,
    Positive,
}

impl Polarity {
    pub(crate) fn from_coeff(coeff: i128) -> Polarity {
        match coeff > 0 {
            true => Polarity::Positive,
            false => Polarity::Negated,
        }
    }
}

// Polarity of any unit-span integer column `[l, l + 1]` at `value` (`Negated` = `l`, `Positive` = `l + 1`).
pub(crate) fn unit_polarity(
    columns: working_row::ColumnView<'_>,
    slot: u32,
    value: i64,
) -> Option<Polarity> {
    let idx = usize::try_from(slot).ok()?;
    if !strengthen::RowMath::is_unit_span_integer(idx, columns.boxes, columns.opens, columns.kinds)
    {
        return None;
    }
    let listed = columns.boxes.get(idx)?;
    if value == listed.lower() {
        Some(Polarity::Negated)
    } else if value == listed.upper() {
        Some(Polarity::Positive)
    } else {
        None
    }
}

// Concrete integer value (`l` or `l + 1`) corresponding to a unit-span literal.
pub(crate) fn unit_literal_value(
    columns: working_row::ColumnView<'_>,
    lit: Literal,
) -> Option<i64> {
    let idx = usize::try_from(lit.column()).ok()?;
    if !strengthen::RowMath::is_unit_span_integer(idx, columns.boxes, columns.opens, columns.kinds)
    {
        return None;
    }
    let listed = columns.boxes.get(idx)?;
    match lit.polarity() {
        Polarity::Negated => Some(listed.lower()),
        Polarity::Positive => Some(listed.upper()),
    }
}

// Compact binary literal encoding `(col_slot << 1) | polarity_bit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Literal(u32);

impl Literal {
    const MAX_COL: u32 = u32::MAX >> 1;

    pub(crate) fn new(col: u32, polarity: Polarity) -> Option<Literal> {
        if col > Literal::MAX_COL {
            return None;
        }
        let bit = match polarity {
            Polarity::Negated => 0_u32,
            Polarity::Positive => 1_u32,
        };

        Some(Literal((col << 1) | bit))
    }

    pub(crate) fn from_raw(raw: u32) -> Option<Literal> {
        Some(Literal(raw))
    }

    pub(crate) fn negated(self) -> Literal {
        Literal(self.0 ^ 1)
    }

    pub(crate) fn column(self) -> u32 {
        self.0 >> 1
    }

    pub(crate) fn polarity(self) -> Polarity {
        match self.0 & 1 {
            0 => Polarity::Negated,
            _ => Polarity::Positive,
        }
    }

    pub(crate) fn index(self) -> Option<usize> {
        usize::try_from(self.0).ok()
    }
}

// Kind of extracted binary clique (`sum l_i <= 1` or `sum l_i == 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum CliqueKind {
    AtMostOne,
    ExactlyOne,
}

// Whether an extracted clique is a pure unit-coefficient packing/partition (`coeff == rhs`)
// or a general knapsack clique.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CliqueShape {
    UnitUniform,
    General,
}

// Whether global clique table extraction completed without hitting table-wide caps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Truncation {
    #[default]
    Complete,
    Capped,
}

// One canonical sorted binary clique backed by a live non-`Aside` row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Clique {
    pub(crate) row: row::Id,
    pub(crate) kind: CliqueKind,
    pub(crate) shape: CliqueShape,
    pub(crate) literals: Vec<Literal>,
}

// Borrowed row slice passed to clique extraction and single-witness activity helpers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowSlice<'a> {
    pub(crate) terms: &'a [(u32, i64)],
    pub(crate) lower: Option<i128>,
    pub(crate) upper: Option<i128>,
}

// Witness coverage for a clique-partitioned bound (`None` = no cliques saved activity,
// `Single(row)` = one witness row suffices, `Multiple` = two or more cliques combined).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CliqueWitness {
    None,
    Single(row::Id),
    Multiple,
}

impl CliqueWitness {
    fn add(self, row: row::Id) -> CliqueWitness {
        match self {
            CliqueWitness::None => CliqueWitness::Single(row),
            CliqueWitness::Single(prev) if prev == row => CliqueWitness::Single(row),
            CliqueWitness::Single(_) | CliqueWitness::Multiple => CliqueWitness::Multiple,
        }
    }
}

// Whether clique extraction enforces table/work caps or runs uncapped during proof replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Limits {
    Enforced,
    Replay,
}

// Column budget scope for clique and implication table construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColumnScope {
    Uniform(usize),
    Live { slots: usize, live: usize },
}

impl ColumnScope {
    pub(crate) fn slots(self) -> usize {
        match self {
            ColumnScope::Uniform(slots) | ColumnScope::Live { slots, .. } => slots,
        }
    }

    #[expect(dead_code, reason = "live column count on scoped column view")]
    pub(crate) fn live(self) -> usize {
        match self {
            ColumnScope::Uniform(slots) | ColumnScope::Live { live: slots, .. } => slots,
        }
    }
}

// Outcome of computing clique-aware activity bounds over a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CliqueBounds {
    Bounded {
        least: Option<i128>,
        most: Option<i128>,
        least_witness: CliqueWitness,
        most_witness: CliqueWitness,
    },
    Infeasible,
    Unknown,
}

// Extracted binary cliques and their inverted literal index.
#[derive(Clone, Debug, Default)]
pub(crate) struct CliqueTable {
    cliques: Vec<Clique>,
    by_literal: Vec<Vec<usize>>,
    truncation: Truncation,
}

impl CliqueTable {
    // Maximum clique width expanded into pairwise implications inside `ImplicationGraph`.
    const MAX_GRAPH_CLIQUE: usize = 8;

    // Maximum clique width expanded inline per step inside speculative branch probing.
    pub(crate) const MAX_PROBE_CLIQUE: usize = MAX_IMPL_CLIQUE_LEN;

    pub(crate) fn extract<'a>(
        num_cols: usize,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        columns: working_row::ColumnView<'_>,
    ) -> (CliqueTable, u64) {
        CliqueTable::extract_with_scope(
            ColumnScope::Uniform(num_cols),
            rows,
            columns,
            Limits::Enforced,
        )
    }

    pub(crate) fn extract_scoped<'a>(
        scope: ColumnScope,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        columns: working_row::ColumnView<'_>,
    ) -> (CliqueTable, u64) {
        CliqueTable::extract_with_scope(scope, rows, columns, Limits::Enforced)
    }

    pub(crate) fn extract_scoped_auxiliary<'a>(
        scope: ColumnScope,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        columns: working_row::ColumnView<'_>,
    ) -> (CliqueTable, u64) {
        let row_items: Vec<(u32, RowSlice<'a>)> = rows.collect();
        let total_nonzeros: u64 = row_items
            .iter()
            .map(|(_, slice)| u64::try_from(slice.terms.len()).unwrap_or(u64::MAX))
            .sum();
        let mut ctrl = budget::YieldController::with_spec(
            budget::PassKind::CliqueExtract,
            (total_nonzeros / 32).min(16_384),
            budget::EffortSpec {
                min_floor: 2_048,
                nnz_multiplier: 1,
                hard_multiplier: 1,
                min_samples: 8,
                min_yield_milli: 2,
            },
        );

        CliqueTable::extract_with_controller(
            scope,
            &row_items,
            columns,
            Limits::Enforced,
            &mut ctrl,
        )
    }

    pub(crate) fn extract_with_limits<'a>(
        num_cols: usize,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        columns: working_row::ColumnView<'_>,
        limits: Limits,
    ) -> (CliqueTable, u64) {
        CliqueTable::extract_with_scope(ColumnScope::Uniform(num_cols), rows, columns, limits)
    }

    pub(crate) fn extract_with_scope<'a>(
        scope: ColumnScope,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        columns: working_row::ColumnView<'_>,
        limits: Limits,
    ) -> (CliqueTable, u64) {
        let row_items: Vec<(u32, RowSlice<'a>)> = rows.collect();
        let total_nonzeros: u64 = row_items
            .iter()
            .map(|(_, slice)| u64::try_from(slice.terms.len()).unwrap_or(u64::MAX))
            .sum();
        let mut ctrl =
            budget::YieldController::new(budget::PassKind::CliqueExtract, total_nonzeros);

        CliqueTable::extract_with_controller(scope, &row_items, columns, limits, &mut ctrl)
    }

    pub(crate) fn extract_with_controller<'a>(
        scope: ColumnScope,
        row_items: &[(u32, RowSlice<'a>)],
        columns: working_row::ColumnView<'_>,
        limits: Limits,
        ctrl: &mut budget::YieldController,
    ) -> (CliqueTable, u64) {
        let mut cliques = Vec::new();
        let mut scanned = 0_u64;
        let mut truncation = Truncation::Complete;
        if limits == Limits::Replay {
            for &(row_slot, slice) in row_items {
                let row_len = u64::try_from(slice.terms.len()).unwrap_or(u64::MAX);
                scanned = scanned.saturating_add(row_len);
                cliques.extend(CliqueTable::cliques_of_row(row_slot, slice, columns));
            }
        } else {
            let mut ordered: Vec<(usize, u32, usize)> = row_items
                .iter()
                .enumerate()
                .filter_map(|(idx, &(row_slot, slice))| {
                    let row_len = slice.terms.len();
                    (row_len >= 2).then_some((row_len, row_slot, idx))
                })
                .collect();
            ordered.sort_unstable_by_key(|&(row_len, row_slot, _)| (row_len, row_slot));

            for (_, row_slot, idx) in ordered {
                if !ctrl.status().allows_more() {
                    truncation = Truncation::Capped;
                    break;
                }
                let Some(&(_, slice)) = row_items.get(idx) else {
                    continue;
                };
                let row_len = slice.terms.len();
                let ticks = u64::try_from(row_len).unwrap_or(u64::MAX).max(1);
                scanned = scanned.saturating_add(ticks);
                ctrl.record_item(ticks);
                if row_len <= MAX_IMPL_CLIQUE_LEN {
                    let unit_cols = slice
                        .terms
                        .iter()
                        .filter(|&&(col, a)| {
                            a != 0
                                && usize::try_from(col).ok().is_some_and(|c_idx| {
                                    strengthen::RowMath::is_unit_span_integer(
                                        c_idx,
                                        columns.boxes,
                                        columns.opens,
                                        columns.kinds,
                                    )
                                })
                        })
                        .count();
                    if unit_cols < 2 {
                        continue;
                    }
                }
                let extracted = CliqueTable::cliques_of_row(row_slot, slice, columns);
                ctrl.record_yield(
                    budget::ReductionYield::EdgeOrClique,
                    u64::try_from(extracted.len()).unwrap_or(u64::MAX),
                );
                cliques.extend(extracted);
            }
            // Restore canonical row order so `Truncation::Complete` matches `Limits::Replay`
            // bit-for-bit, including `partition_side` candidate truncation order.
            cliques.sort_by_key(|clique| clique.row);
        }

        let lit_count = scope.slots().saturating_mul(2);
        let mut by_literal = vec![Vec::new(); lit_count];
        for (idx, clique) in cliques.iter().enumerate() {
            for &lit in &clique.literals {
                if let Some(pos) = lit.index()
                    && let Some(bucket) = by_literal.get_mut(pos)
                {
                    if limits == Limits::Replay || bucket.len() < MAX_BUCKET_LEN {
                        bucket.push(idx);
                    } else {
                        truncation = Truncation::Capped;
                    }
                }
            }
        }

        (
            CliqueTable {
                cliques,
                by_literal,
                truncation,
            },
            scanned,
        )
    }

    pub(crate) fn cliques(&self) -> &[Clique] {
        &self.cliques
    }

    pub(crate) fn truncation(&self) -> Truncation {
        self.truncation
    }

    pub(crate) fn by_literal(&self, lit: Literal) -> &[usize] {
        lit.index()
            .and_then(|idx| self.by_literal.get(idx))
            .map_or(&[][..], Vec::as_slice)
    }

    pub(crate) fn has_column(&self, col_slot: u32) -> bool {
        Literal::new(col_slot, Polarity::Negated).is_some_and(|l| !self.by_literal(l).is_empty())
            || Literal::new(col_slot, Polarity::Positive)
                .is_some_and(|l| !self.by_literal(l).is_empty())
    }

    pub(crate) fn get(&self, idx: usize) -> Option<&Clique> {
        self.cliques.get(idx)
    }

    // Extract canonical unit-span cliques (`AtMostOne` or `ExactlyOne`) from a single row.
    pub(crate) fn cliques_of_row(
        row_slot: u32,
        slice: RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
    ) -> Vec<Clique> {
        let Some(folded) = strengthen::RowMath::fold(
            slice.terms,
            slice.lower,
            slice.upper,
            columns.boxes,
            columns.opens,
        ) else {
            return Vec::new();
        };
        if folded.live.len() < 2 || has_duplicate_slots(&folded.live) {
            return Vec::new();
        }
        let row_id = row::Id::new(row_slot);
        let upper_cliques = folded
            .upper
            .map(|u| extract_side_clique(&folded.live, u, SideSense::Upper, columns))
            .unwrap_or_default();
        let lower_cliques = folded
            .lower
            .map(|l| extract_side_clique(&folded.live, l, SideSense::Lower, columns))
            .unwrap_or_default();

        if upper_cliques.len() == 1
            && let Some(up) = upper_cliques.first()
            && up.domain == RowDomain::PureBinary
            && let WeightKind::Uniform { weight: w, cap } = up.weights
            && w > 0
            && let Some(lo) = folded.lower
            && let Some(lo_shifted) = lo.checked_sub(up.inactive_sum)
            && lo_shifted > 0
            && u128::try_from(lo_shifted).ok().is_some_and(|v| v <= w)
        {
            let shape = match (cap, u128::try_from(lo_shifted).ok() == Some(w)) {
                (CapMatch::Exact, true) => CliqueShape::UnitUniform,
                _ => CliqueShape::General,
            };
            return vec![Clique {
                row: row_id,
                kind: CliqueKind::ExactlyOne,
                shape,
                literals: up.literals.clone(),
            }];
        }

        if lower_cliques.len() == 1
            && let Some(lo) = lower_cliques.first()
            && lo.domain == RowDomain::PureBinary
            && let WeightKind::Uniform { weight: w, cap } = lo.weights
            && w > 0
            && let Some(hi) = folded.upper
            && let Some(hi_neg) = hi.checked_neg()
            && let Some(hi_shifted) = hi_neg.checked_sub(lo.inactive_sum)
            && hi_shifted > 0
            && u128::try_from(hi_shifted).ok().is_some_and(|v| v <= w)
        {
            let shape = match (cap, u128::try_from(hi_shifted).ok() == Some(w)) {
                (CapMatch::Exact, true) => CliqueShape::UnitUniform,
                _ => CliqueShape::General,
            };
            return vec![Clique {
                row: row_id,
                kind: CliqueKind::ExactlyOne,
                shape,
                literals: lo.literals.clone(),
            }];
        }

        let mut out: Vec<Clique> = Vec::new();
        for side in upper_cliques.into_iter().chain(lower_cliques) {
            if !out
                .iter()
                .any(|existing| existing.literals == side.literals)
            {
                let shape = match (side.domain, side.weights) {
                    (
                        RowDomain::PureBinary,
                        WeightKind::Uniform {
                            cap: CapMatch::Exact,
                            ..
                        },
                    ) => CliqueShape::UnitUniform,
                    _ => CliqueShape::General,
                };
                out.push(Clique {
                    row: row_id,
                    kind: CliqueKind::AtMostOne,
                    shape,
                    literals: side.literals,
                });
            }
        }

        out
    }

    // Whether `target` is subsumed by a clique extracted from `witness` (either as a pure
    // unit-span at-most-one subset or via single-clique activity bounds).
    pub(crate) fn row_subsumed_by(
        target: RowSlice<'_>,
        witness: RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
    ) -> bool {
        let witness_cliques = CliqueTable::cliques_of_row(0, witness, columns);
        if witness_cliques.is_empty() {
            return false;
        }
        if let Some(target_lits) = pure_at_most_one_literals(target, columns) {
            return witness_cliques.iter().any(|clique| {
                target_lits.len() <= clique.literals.len()
                    && target_lits
                        .iter()
                        .all(|lit| clique.literals.binary_search(lit).is_ok())
            });
        }
        if (target.lower.is_none() && target.upper.is_none()) || has_duplicate_slots(target.terms) {
            return false;
        }

        witness_cliques.iter().any(|clique| {
            let Some((c_least, c_most)) =
                evaluate_with_single_clique(target.terms, columns, EvalColumnMode::All, clique)
            else {
                return false;
            };
            target
                .lower
                .is_none_or(|lo| c_least.is_some_and(|l| l >= lo))
                && target
                    .upper
                    .is_none_or(|hi| c_most.is_some_and(|u| u <= hi))
        })
    }

    // Compute exact clique-aware activity bounds `(least, most)` over `terms` using a single
    // `witness` row while pinning `pinned = (col_b, slack_val)` (`slack_val` within `col_b` bounds).
    pub(crate) fn single_clique_bounds(
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        pinned: (u32, i64),
        witness: RowSlice<'_>,
    ) -> Option<(Option<i128>, Option<i128>)> {
        let witness_cliques = CliqueTable::cliques_of_row(0, witness, columns);
        if witness_cliques.is_empty() {
            return None;
        }
        let mut best_least: Option<i128> = None;
        let mut best_most: Option<i128> = None;
        for clique in &witness_cliques {
            let (least, most) = evaluate_with_single_clique(
                terms,
                columns,
                EvalColumnMode::Pinned {
                    column: pinned.0,
                    value: pinned.1,
                },
                clique,
            )?;
            if let Some(lo) = least {
                best_least = Some(best_least.map_or(lo, |prev| prev.max(lo)));
            }
            if let Some(hi) = most {
                best_most = Some(best_most.map_or(hi, |prev| prev.min(hi)));
            }
        }

        Some((best_least, best_most))
    }

    // Compute exact clique-aware activity bounds `(least, most)` over `terms` (excluding
    // `exclude_col` when specified) using a single `witness` row.
    pub(crate) fn single_clique_bounds_excluding(
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        exclude_col: Option<u32>,
        witness: RowSlice<'_>,
    ) -> Option<(Option<i128>, Option<i128>)> {
        let witness_cliques = CliqueTable::cliques_of_row(0, witness, columns);
        if witness_cliques.is_empty() {
            return None;
        }
        let mode = match exclude_col {
            Some(col) => EvalColumnMode::Excluding(col),
            None => EvalColumnMode::All,
        };
        let mut best_least: Option<i128> = None;
        let mut best_most: Option<i128> = None;
        for clique in &witness_cliques {
            let (least, most) = evaluate_with_single_clique(terms, columns, mode, clique)?;
            if let Some(lo) = least {
                best_least = Some(best_least.map_or(lo, |prev| prev.max(lo)));
            }
            if let Some(hi) = most {
                best_most = Some(best_most.map_or(hi, |prev| prev.min(hi)));
            }
        }

        Some((best_least, best_most))
    }

    // Compute clique-partitioned activity bounds `(least, most)` over `terms`, optionally pinning
    // `pinned = Some((col_b, slack_val))`.
    pub(crate) fn row_clique_bounds(
        &self,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        pinned: Option<(u32, i64)>,
    ) -> CliqueBounds {
        self.row_clique_bounds_filtered(terms, columns, pinned, |_| true)
    }

    // Compute clique-partitioned activity bounds `(least, most)` over `terms`, excluding cliques
    // backed by `exclude_row`.
    pub(crate) fn row_clique_bounds_excluding(
        &self,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        pinned: Option<(u32, i64)>,
        exclude_row: u32,
    ) -> CliqueBounds {
        self.row_clique_bounds_filtered(terms, columns, pinned, |row_slot| row_slot != exclude_row)
    }

    // Compute clique-partitioned rest-of-row activity bounds over `terms` excluding `exclude_col`
    // and cliques backed by `exclude_row`.
    pub(crate) fn row_clique_bounds_for_column(
        &self,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        exclude_col: u32,
        exclude_row: u32,
    ) -> CliqueBounds {
        self.row_clique_bounds_filtered_mode(
            terms,
            columns,
            EvalColumnMode::Excluding(exclude_col),
            |_, row_slot| row_slot != exclude_row,
        )
    }

    pub(crate) fn row_clique_bounds_filtered(
        &self,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        pinned: Option<(u32, i64)>,
        allow_clique: impl Fn(u32) -> bool,
    ) -> CliqueBounds {
        let mode = match pinned {
            Some((column, value)) => EvalColumnMode::Pinned { column, value },
            None => EvalColumnMode::All,
        };
        self.row_clique_bounds_filtered_mode(terms, columns, mode, |_, row_slot| {
            allow_clique(row_slot)
        })
    }

    pub(crate) fn row_clique_bounds_filtered_mode(
        &self,
        terms: &[(u32, i64)],
        columns: working_row::ColumnView<'_>,
        mode: EvalColumnMode,
        allow_clique: impl Fn(usize, u32) -> bool,
    ) -> CliqueBounds {
        if self.cliques.is_empty() {
            return CliqueBounds::Bounded {
                least: None,
                most: None,
                least_witness: CliqueWitness::None,
                most_witness: CliqueWitness::None,
            };
        }
        let (base, forced) = match build_pinned_base(self, terms, columns, mode, &allow_clique) {
            PinnedBaseOutcome::Base(base, forced) => (base, forced),
            PinnedBaseOutcome::Infeasible => return CliqueBounds::Infeasible,
            PinnedBaseOutcome::Unknown => return CliqueBounds::Unknown,
        };
        let (most, most_witness) = match base.open_most {
            0 => partition_side(
                self,
                &base,
                columns,
                &forced,
                SideSense::Upper,
                &allow_clique,
            ),
            _ => (None, CliqueWitness::None),
        };
        let (least, least_witness) = match base.open_least {
            0 => partition_side(
                self,
                &base,
                columns,
                &forced,
                SideSense::Lower,
                &allow_clique,
            ),
            _ => (None, CliqueWitness::None),
        };

        CliqueBounds::Bounded {
            least,
            most,
            least_witness,
            most_witness,
        }
    }
}

// Provenance of a binary implication edge or implied bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Witness {
    Row(row::Id),
    Probed(column::Id),
}

// Implied bound on a column when a binary literal is fixed to `1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ImpliedBound {
    pub(crate) column: u32,
    pub(crate) side: record::Side,
    pub(crate) value: i64,
    pub(crate) witness: Witness,
}

// Results of iterative Tarjan SCC compression over `ImplicationGraph`.
#[derive(Clone, Debug, Default)]
pub(crate) struct SccAnalysis {
    pub(crate) conflict_col: Option<u32>,
    pub(crate) forced: Vec<(u32, Polarity)>,
    pub(crate) equivalences: Vec<(u32, u32, record::Relation)>,
}

// Deterministic 2-literal implication graph plus literal-to-bound implications.
#[derive(Clone, Debug, Default)]
pub(crate) struct ImplicationGraph {
    edges: Vec<Vec<(Literal, Witness)>>,
    implied_bounds: Vec<Vec<ImpliedBound>>,
    edge_count: usize,
    bound_count: usize,
}

impl ImplicationGraph {
    #[cfg(test)]
    pub(crate) fn new(num_cols: usize) -> ImplicationGraph {
        ImplicationGraph::new_with_limits(ColumnScope::Uniform(num_cols), Limits::Enforced)
    }

    pub(crate) fn new_scoped(scope: ColumnScope) -> ImplicationGraph {
        ImplicationGraph::new_with_limits(scope, Limits::Enforced)
    }

    pub(crate) fn new_with_limits(scope: ColumnScope, _limits: Limits) -> ImplicationGraph {
        let lit_count = scope.slots().saturating_mul(2);

        ImplicationGraph {
            edges: vec![Vec::new(); lit_count],
            implied_bounds: vec![Vec::new(); lit_count],
            edge_count: 0,
            bound_count: 0,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    pub(crate) fn edges_of(&self, lit: Literal) -> &[(Literal, Witness)] {
        lit.index()
            .and_then(|idx| self.edges.get(idx))
            .map_or(&[][..], Vec::as_slice)
    }

    pub(crate) fn bounds_of(&self, lit: Literal) -> &[ImpliedBound] {
        lit.index()
            .and_then(|idx| self.implied_bounds.get(idx))
            .map_or(&[][..], Vec::as_slice)
    }

    pub(crate) fn add_implication(&mut self, from: Literal, to: Literal, witness: Witness) {
        self.add_implication_with_limits(from, to, witness, Limits::Enforced);
    }

    pub(crate) fn add_implication_with_limits(
        &mut self,
        from: Literal,
        to: Literal,
        witness: Witness,
        limits: Limits,
    ) {
        if from == to {
            return;
        }
        if let Some(idx) = from.index()
            && let Some(list) = self.edges.get_mut(idx)
            && (limits == Limits::Replay || list.len() < MAX_BUCKET_LEN)
        {
            list.push((to, witness));
            self.edge_count = self.edge_count.saturating_add(1);
        }
        let contra_from = to.negated();
        let contra_to = from.negated();
        if contra_from != contra_to
            && let Some(idx) = contra_from.index()
            && let Some(list) = self.edges.get_mut(idx)
            && (limits == Limits::Replay || list.len() < MAX_BUCKET_LEN)
        {
            list.push((contra_to, witness));
            self.edge_count = self.edge_count.saturating_add(1);
        }
    }

    pub(crate) fn add_implied_bound(
        &mut self,
        lit: Literal,
        column: u32,
        side: record::Side,
        value: i64,
        witness: Witness,
    ) {
        self.add_implied_bound_with_limits(lit, column, side, value, witness, Limits::Enforced);
    }

    pub(crate) fn add_implied_bound_with_limits(
        &mut self,
        lit: Literal,
        column: u32,
        side: record::Side,
        value: i64,
        witness: Witness,
        limits: Limits,
    ) {
        if column == lit.column() {
            return;
        }
        if let Some(idx) = lit.index()
            && let Some(list) = self.implied_bounds.get_mut(idx)
            && (limits == Limits::Replay || list.len() < MAX_BUCKET_LEN)
        {
            list.push(ImpliedBound {
                column,
                side,
                value,
                witness,
            });
            self.bound_count = self.bound_count.saturating_add(1);
        }
    }

    pub(crate) fn populate_from_rows<'a>(
        &mut self,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        cliques: &CliqueTable,
        columns: working_row::ColumnView<'_>,
    ) -> u64 {
        self.populate_from_rows_with_limits(rows, cliques, columns, Limits::Enforced)
    }

    pub(crate) fn populate_from_rows_with_limits<'a>(
        &mut self,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        cliques: &CliqueTable,
        columns: working_row::ColumnView<'_>,
        limits: Limits,
    ) -> u64 {
        if self.edges.is_empty() {
            return 0;
        }
        let row_items: Vec<(u32, RowSlice<'a>)> = rows.collect();
        let mut scanned = 0_u64;
        if limits == Limits::Replay {
            for &(row_slot, slice) in &row_items {
                scanned =
                    scanned.saturating_add(u64::try_from(slice.terms.len()).unwrap_or(u64::MAX));
                self.extract_two_var_row(row_slot, slice, columns, limits);
                self.extract_vub_and_star_row(row_slot, slice, columns, limits);
            }
        } else {
            let total_nonzeros: u64 = row_items
                .iter()
                .map(|(_, slice)| u64::try_from(slice.terms.len()).unwrap_or(u64::MAX))
                .sum();
            let mut ctrl =
                budget::YieldController::new(budget::PassKind::ImplicationGraph, total_nonzeros);
            let mut ordered: Vec<(usize, u32, usize)> = row_items
                .iter()
                .enumerate()
                .filter_map(|(idx, &(row_slot, slice))| {
                    let row_len = slice.terms.len();
                    (row_len >= 2).then_some((row_len, row_slot, idx))
                })
                .collect();
            ordered.sort_unstable_by_key(|&(row_len, row_slot, _)| (row_len, row_slot));

            for (_, row_slot, idx) in ordered {
                if !ctrl.status().allows_more() {
                    break;
                }
                let Some(&(_, slice)) = row_items.get(idx) else {
                    continue;
                };
                let row_len = slice.terms.len();
                let ticks = u64::try_from(row_len).unwrap_or(u64::MAX).max(1);
                scanned = scanned.saturating_add(ticks);
                if row_len <= MAX_IMPL_CLIQUE_LEN {
                    let unit_cols = slice
                        .terms
                        .iter()
                        .filter(|&&(col, a)| {
                            a != 0
                                && usize::try_from(col).ok().is_some_and(|c_idx| {
                                    strengthen::RowMath::is_unit_span_integer(
                                        c_idx,
                                        columns.boxes,
                                        columns.opens,
                                        columns.kinds,
                                    )
                                })
                        })
                        .count();
                    if unit_cols == 0 {
                        ctrl.record_item(ticks);
                        continue;
                    }
                }
                let edges_before = self.edge_count;
                let bounds_before = self.bound_count;
                self.extract_two_var_row(row_slot, slice, columns, limits);
                self.extract_vub_and_star_row(row_slot, slice, columns, limits);
                ctrl.record_item(ticks);
                let added = self
                    .edge_count
                    .saturating_sub(edges_before)
                    .saturating_add(self.bound_count.saturating_sub(bounds_before));
                ctrl.record_yield(
                    budget::ReductionYield::EdgeOrClique,
                    u64::try_from(added).unwrap_or(u64::MAX),
                );
            }
            for clique in cliques.cliques() {
                if !ctrl.status().allows_more() {
                    break;
                }
                if clique.literals.len() > CliqueTable::MAX_GRAPH_CLIQUE {
                    continue;
                }
                let pairs = clique
                    .literals
                    .len()
                    .saturating_mul(clique.literals.len().saturating_sub(1))
                    / 2;
                let ticks = u64::try_from(pairs).unwrap_or(u64::MAX).max(1);
                let edges_before = self.edge_count;
                let witness = Witness::Row(clique.row);
                for (i, &lit_i) in clique.literals.iter().enumerate() {
                    for &lit_j in clique.literals.iter().skip(i.saturating_add(1)) {
                        self.add_implication_with_limits(lit_i, lit_j.negated(), witness, limits);
                    }
                }
                if clique.kind == CliqueKind::ExactlyOne
                    && clique.literals.len() == 2
                    && let (Some(&l0), Some(&l1)) =
                        (clique.literals.first(), clique.literals.get(1))
                {
                    self.add_implication_with_limits(l0.negated(), l1, witness, limits);
                }
                ctrl.record_item(ticks);
                let added = self.edge_count.saturating_sub(edges_before);
                ctrl.record_yield(
                    budget::ReductionYield::EdgeOrClique,
                    u64::try_from(added).unwrap_or(u64::MAX),
                );
            }
            self.normalize();

            return scanned;
        }
        for clique in cliques.cliques() {
            if clique.literals.len() > CliqueTable::MAX_GRAPH_CLIQUE {
                continue;
            }
            let witness = Witness::Row(clique.row);
            for (i, &lit_i) in clique.literals.iter().enumerate() {
                for &lit_j in clique.literals.iter().skip(i.saturating_add(1)) {
                    self.add_implication_with_limits(lit_i, lit_j.negated(), witness, limits);
                }
            }
            if clique.kind == CliqueKind::ExactlyOne
                && clique.literals.len() == 2
                && let (Some(&l0), Some(&l1)) = (clique.literals.first(), clique.literals.get(1))
            {
                self.add_implication_with_limits(l0.negated(), l1, witness, limits);
            }
        }
        self.normalize();

        scanned
    }

    pub(crate) fn normalize(&mut self) {
        let mut count = 0_usize;
        for list in &mut self.edges {
            list.sort_unstable();
            list.dedup_by(|a, b| a.0 == b.0);
            count = count.saturating_add(list.len());
        }
        self.edge_count = count;
        let mut bcount = 0_usize;
        for list in &mut self.implied_bounds {
            list.sort_unstable();
            list.dedup();
            bcount = bcount.saturating_add(list.len());
        }
        self.bound_count = bcount;
    }

    // Carry forward still-valid `Witness::Probed` implications and bounds from a previous
    // round's graph without keeping edges referencing fixed or substituted binary columns.
    pub(crate) fn merge_probed_from(
        &mut self,
        previous: &ImplicationGraph,
        columns: working_row::ColumnView<'_>,
        is_substituted: impl Fn(usize) -> bool,
    ) {
        if self.edges.is_empty() || previous.edges.is_empty() {
            return;
        }
        let max_edges = self.edges.len().saturating_mul(16).max(65_536);
        let live_unit_span = |col: u32| -> bool {
            usize::try_from(col).ok().is_some_and(|slot| {
                !is_substituted(slot) && working_probe::ProbeMath::is_unit_span(columns, slot)
            })
        };
        for (raw_idx, list) in previous.edges.iter().enumerate() {
            if self.edge_count >= max_edges {
                break;
            }
            let Some(from) = u32::try_from(raw_idx).ok().and_then(Literal::from_raw) else {
                continue;
            };
            if !live_unit_span(from.column()) {
                continue;
            }
            for &(to, witness) in list {
                let Witness::Probed(probe) = witness else {
                    continue;
                };
                if live_unit_span(probe.get()) && live_unit_span(to.column()) {
                    self.add_implication(from, to, witness);
                }
            }
        }
        for (raw_idx, list) in previous.implied_bounds.iter().enumerate() {
            let Some(lit) = u32::try_from(raw_idx).ok().and_then(Literal::from_raw) else {
                continue;
            };
            if !live_unit_span(lit.column()) {
                continue;
            }
            for &bound in list {
                let Witness::Probed(probe) = bound.witness else {
                    continue;
                };
                let ok_target = usize::try_from(bound.column)
                    .ok()
                    .is_some_and(|slot| !is_substituted(slot) && slot < columns.boxes.len());
                if live_unit_span(probe.get()) && ok_target {
                    self.add_implied_bound(
                        lit,
                        bound.column,
                        bound.side,
                        bound.value,
                        bound.witness,
                    );
                }
            }
        }
        self.normalize();
    }

    // Iterative Tarjan SCC compression detecting binary contradictions, forced fixings, and
    // equivalence/complement classes.
    pub(crate) fn analyze(&self, can_substitute: impl Fn(u32) -> bool) -> SccAnalysis {
        let n = self.edges.len();
        if n == 0 || self.edge_count == 0 {
            return SccAnalysis::default();
        }
        let num_cols = n / 2;
        let mut index = vec![u32::MAX; n];
        let mut lowlink = vec![0_u32; n];
        let mut on_stack = vec![StackMark::Off; n];
        let mut comp_id = vec![u32::MAX; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut call_stack: Vec<TarjanFrame> = Vec::new();
        let mut sccs: Vec<Vec<usize>> = Vec::new();
        let mut next_index = 0_u32;
        let mut next_comp = 0_u32;

        for start in 0..n {
            if index.get(start) != Some(&u32::MAX) {
                continue;
            }
            if self.edges.get(start).is_none_or(Vec::is_empty) {
                continue;
            }
            if let Some(slot) = index.get_mut(start) {
                *slot = next_index;
            }
            if let Some(slot) = lowlink.get_mut(start) {
                *slot = next_index;
            }
            next_index = next_index.saturating_add(1);
            stack.push(start);
            if let Some(slot) = on_stack.get_mut(start) {
                *slot = StackMark::On;
            }
            call_stack.push(TarjanFrame {
                node: start,
                edge_idx: 0,
            });

            while let Some(frame) = call_stack.last_mut() {
                let u = frame.node;
                let next_edge = self
                    .edges
                    .get(u)
                    .and_then(|list| list.get(frame.edge_idx))
                    .copied();
                if let Some((next_lit, _)) = next_edge {
                    frame.edge_idx = frame.edge_idx.saturating_add(1);
                    let Some(v) = next_lit.index() else {
                        continue;
                    };
                    if index.get(v) == Some(&u32::MAX) {
                        if let Some(slot) = index.get_mut(v) {
                            *slot = next_index;
                        }
                        if let Some(slot) = lowlink.get_mut(v) {
                            *slot = next_index;
                        }
                        next_index = next_index.saturating_add(1);
                        stack.push(v);
                        if let Some(slot) = on_stack.get_mut(v) {
                            *slot = StackMark::On;
                        }
                        call_stack.push(TarjanFrame {
                            node: v,
                            edge_idx: 0,
                        });
                    } else if on_stack.get(v) == Some(&StackMark::On) {
                        let v_idx = index.get(v).copied().unwrap_or(u32::MAX);
                        if let Some(u_low) = lowlink.get_mut(u) {
                            *u_low = (*u_low).min(v_idx);
                        }
                    }
                } else {
                    call_stack.pop();
                    let u_low = lowlink.get(u).copied().unwrap_or(0);
                    let u_idx = index.get(u).copied().unwrap_or(0);
                    if let Some(parent) = call_stack.last()
                        && let Some(p_low) = lowlink.get_mut(parent.node)
                    {
                        *p_low = (*p_low).min(u_low);
                    }
                    if u_low == u_idx {
                        let mut comp = Vec::new();
                        while let Some(w) = stack.pop() {
                            if let Some(slot) = on_stack.get_mut(w) {
                                *slot = StackMark::Off;
                            }
                            if let Some(slot) = comp_id.get_mut(w) {
                                *slot = next_comp;
                            }
                            comp.push(w);
                            if w == u {
                                break;
                            }
                        }
                        next_comp = next_comp.saturating_add(1);
                        if comp.len() >= 2 {
                            sccs.push(comp);
                        }
                    }
                }
            }
        }

        for col in 0..num_cols {
            let neg_idx = col.saturating_mul(2);
            let pos_idx = neg_idx.saturating_add(1);
            let c0 = comp_id.get(neg_idx).copied().unwrap_or(u32::MAX);
            let c1 = comp_id.get(pos_idx).copied().unwrap_or(u32::MAX);
            if c0 != u32::MAX && c0 == c1 {
                return SccAnalysis {
                    conflict_col: u32::try_from(col).ok(),
                    forced: Vec::new(),
                    equivalences: Vec::new(),
                };
            }
        }

        let mut forced = Vec::new();
        let mut scratch = ReachScratch::new(n);
        for col in 0..num_cols {
            if scratch.remaining_visits == 0 {
                break;
            }
            let neg_idx = col.saturating_mul(2);
            let pos_idx = neg_idx.saturating_add(1);
            let neg_forces_pos = !self.edges.get(neg_idx).is_none_or(Vec::is_empty)
                && self.reaches(neg_idx, pos_idx, &comp_id, &mut scratch);
            let pos_forces_neg = !self.edges.get(pos_idx).is_none_or(Vec::is_empty)
                && self.reaches(pos_idx, neg_idx, &comp_id, &mut scratch);
            let Ok(col_u32) = u32::try_from(col) else {
                continue;
            };
            match (neg_forces_pos, pos_forces_neg) {
                (true, true) => {
                    return SccAnalysis {
                        conflict_col: Some(col_u32),
                        forced: Vec::new(),
                        equivalences: Vec::new(),
                    };
                }
                (true, false) => forced.push((col_u32, Polarity::Positive)),
                (false, true) => forced.push((col_u32, Polarity::Negated)),
                (false, false) => {}
            }
        }

        let mut equivalences = Vec::new();
        let forced_cols: Vec<u32> = forced.iter().map(|&(c, _)| c).collect();
        for comp in &sccs {
            let mut cols: Vec<SccMember> = comp
                .iter()
                .filter_map(|&node| {
                    let col = u32::try_from(node >> 1).ok()?;
                    let priority = match can_substitute(col) {
                        true => RepPriority::Open,
                        false => RepPriority::Protected,
                    };
                    Some(SccMember {
                        priority,
                        col,
                        node,
                    })
                })
                .collect();
            cols.sort_unstable_by_key(|member| (member.priority, member.col));
            let Some(&rep) = cols.first() else {
                continue;
            };
            // Process only the twin SCC containing `Lit(rep.col, Positive)` so each pair emits once.
            if (rep.node & 1) == 0 || forced_cols.binary_search(&rep.col).is_ok() {
                continue;
            }
            for &member in cols.iter().skip(1) {
                if member.col == rep.col
                    || member.priority == RepPriority::Protected
                    || forced_cols.binary_search(&member.col).is_ok()
                {
                    continue;
                }
                let relation = match (member.node & 1) == 1 {
                    true => record::Relation::Direct,
                    false => record::Relation::Complemented,
                };
                equivalences.push((member.col, rep.col, relation));
            }
        }
        equivalences.sort_unstable_by_key(|&(col, target, _)| (col, target));
        equivalences.dedup_by(|a, b| a.0 == b.0);

        SccAnalysis {
            conflict_col: None,
            forced,
            equivalences,
        }
    }

    fn reaches(
        &self,
        start: usize,
        target: usize,
        comp_id: &[u32],
        scratch: &mut ReachScratch,
    ) -> bool {
        let target_comp = comp_id.get(target).copied().unwrap_or(u32::MAX);
        if target_comp == u32::MAX || scratch.remaining_visits == 0 {
            return false;
        }
        let Some(epoch) = scratch.next_epoch() else {
            return false;
        };
        let visit_cap = MAX_REACH_VISITS.min(scratch.remaining_visits);
        scratch.queue.clear();
        scratch.queue.push(start);
        if let Some(mark) = scratch.stamp.get_mut(start) {
            *mark = epoch;
        }
        let mut cursor = 0_usize;
        let mut visited_count = 1_usize;
        while let Some(&u) = scratch.queue.get(cursor) {
            cursor = cursor.saturating_add(1);
            let Some(edges) = self.edges.get(u) else {
                continue;
            };
            for &(next_lit, _) in edges {
                let Some(v) = next_lit.index() else {
                    continue;
                };
                if v == target {
                    scratch.remaining_visits =
                        scratch.remaining_visits.saturating_sub(visited_count);
                    return true;
                }
                let v_comp = comp_id.get(v).copied().unwrap_or(u32::MAX);
                if v_comp == u32::MAX || v_comp < target_comp {
                    continue;
                }
                if scratch.stamp.get(v) != Some(&epoch) {
                    if visited_count >= visit_cap {
                        scratch.remaining_visits =
                            scratch.remaining_visits.saturating_sub(visited_count);
                        return false;
                    }
                    if let Some(mark) = scratch.stamp.get_mut(v) {
                        *mark = epoch;
                    }
                    visited_count = visited_count.saturating_add(1);
                    scratch.queue.push(v);
                }
            }
        }
        scratch.remaining_visits = scratch.remaining_visits.saturating_sub(visited_count);

        false
    }

    fn extract_two_var_row(
        &mut self,
        row_slot: u32,
        slice: RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
        limits: Limits,
    ) {
        let Some(folded) = strengthen::RowMath::fold(
            slice.terms,
            slice.lower,
            slice.upper,
            columns.boxes,
            columns.opens,
        ) else {
            return;
        };
        if folded.live.len() != 2 {
            return;
        }
        let (Some(&(c0, a0)), Some(&(c1, a1))) = (folded.live.first(), folded.live.get(1)) else {
            return;
        };
        if c0 == c1 {
            return;
        }
        let (Ok(idx0), Ok(idx1)) = (usize::try_from(c0), usize::try_from(c1)) else {
            return;
        };
        if !strengthen::RowMath::is_unit_span_integer(
            idx0,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) || !strengthen::RowMath::is_unit_span_integer(
            idx1,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            return;
        }
        let (Some(b0), Some(b1)) = (columns.boxes.get(idx0), columns.boxes.get(idx1)) else {
            return;
        };
        let feasible = |v0: i128, v1: i128| -> bool {
            let Some(act) = i128::from(a0).checked_mul(v0).and_then(|lhs| {
                i128::from(a1)
                    .checked_mul(v1)
                    .and_then(|rhs| lhs.checked_add(rhs))
            }) else {
                return false;
            };
            folded.lower.is_none_or(|lo| act >= lo) && folded.upper.is_none_or(|hi| act <= hi)
        };
        let witness = Witness::Row(row::Id::new(row_slot));
        for v0 in [b0.lower(), b0.upper()] {
            let ok0 = feasible(i128::from(v0), i128::from(b1.lower()));
            let ok1 = feasible(i128::from(v0), i128::from(b1.upper()));
            let Some(from_pol) = unit_polarity(columns, c0, v0) else {
                continue;
            };
            let Some(from) = Literal::new(c0, from_pol) else {
                continue;
            };
            match (ok0, ok1) {
                (false, false) => {
                    self.add_implication_with_limits(from, from.negated(), witness, limits);
                }
                (false, true) => {
                    if let Some(to) = Literal::new(c1, Polarity::Positive) {
                        self.add_implication_with_limits(from, to, witness, limits);
                    }
                }
                (true, false) => {
                    if let Some(to) = Literal::new(c1, Polarity::Negated) {
                        self.add_implication_with_limits(from, to, witness, limits);
                    }
                }
                (true, true) => {}
            }
        }
    }

    fn extract_vub_and_star_row(
        &mut self,
        row_slot: u32,
        slice: RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
        limits: Limits,
    ) {
        let Some(folded) = strengthen::RowMath::fold(
            slice.terms,
            slice.lower,
            slice.upper,
            columns.boxes,
            columns.opens,
        ) else {
            return;
        };
        if folded.live.len() < 2 || has_duplicate_slots(&folded.live) {
            return;
        }
        let witness = Witness::Row(row::Id::new(row_slot));

        // Case A: sparse mixed/multi-term VUB/VLB and 2-literal implications.
        if folded.live.len() <= MAX_VUB_ROW_TERMS {
            let unit_spans = folded
                .live
                .iter()
                .filter(|&&(slot, _)| {
                    usize::try_from(slot).ok().is_some_and(|idx| {
                        strengthen::RowMath::is_unit_span_integer(
                            idx,
                            columns.boxes,
                            columns.opens,
                            columns.kinds,
                        )
                    })
                })
                .count();
            if (1..=MAX_VUB_UNIT_SPANS_PER_ROW).contains(&unit_spans)
                && !(folded.live.len() == 2 && unit_spans == 2)
            {
                let bound_limit = i128::from(engine_column::Bounds::LIMIT).unsigned_abs();
                for &(b_col, _) in &folded.live {
                    let Ok(b_idx) = usize::try_from(b_col) else {
                        continue;
                    };
                    if !strengthen::RowMath::is_unit_span_integer(
                        b_idx,
                        columns.boxes,
                        columns.opens,
                        columns.kinds,
                    ) {
                        continue;
                    }
                    let Some(&b_bounds) = columns.boxes.get(b_idx) else {
                        continue;
                    };
                    for (val_b, pol_b) in [
                        (b_bounds.lower(), Polarity::Negated),
                        (b_bounds.upper(), Polarity::Positive),
                    ] {
                        let Some(from_lit) = Literal::new(b_col, pol_b) else {
                            continue;
                        };
                        let Ok(fixed_b) = engine_column::Bounds::new(val_b, val_b) else {
                            continue;
                        };
                        let Some(res_span) = span::Span::over_with(&folded.live, |col_slot| {
                            if col_slot == b_col {
                                return Some((fixed_b, open::Open::NONE));
                            }
                            let idx = usize::try_from(col_slot).ok()?;
                            let listed = *columns.boxes.get(idx)?;
                            Some((listed, open::Open::at(columns.opens, idx)))
                        }) else {
                            continue;
                        };
                        if res_span.misses(folded.lower, folded.upper) {
                            self.add_implication_with_limits(
                                from_lit,
                                from_lit.negated(),
                                witness,
                                limits,
                            );
                            continue;
                        }
                        for &(y_col, a_y) in &folded.live {
                            if y_col == b_col || a_y == 0 {
                                continue;
                            }
                            let Ok(y_idx) = usize::try_from(y_col) else {
                                continue;
                            };
                            let (Some(&y_bounds), Some(&y_kind)) =
                                (columns.boxes.get(y_idx), columns.kinds.get(y_idx))
                            else {
                                continue;
                            };
                            let y_open = open::Open::at(columns.opens, y_idx);
                            let derived = implied::Implied::of(
                                &res_span,
                                (folded.lower, folded.upper),
                                a_y,
                                (y_bounds, y_open),
                                y_kind,
                            );
                            let mut tight_lo: Option<i128> =
                                (!y_open.lower).then(|| i128::from(y_bounds.lower()));
                            let mut tight_hi: Option<i128> =
                                (!y_open.upper).then(|| i128::from(y_bounds.upper()));
                            for (side, val) in derived.into_iter().flatten() {
                                match side {
                                    record::Side::Lower => {
                                        tight_lo = Some(tight_lo.map_or(val, |p| p.max(val)));
                                    }
                                    record::Side::Upper => {
                                        tight_hi = Some(tight_hi.map_or(val, |p| p.min(val)));
                                    }
                                }
                            }
                            if let (Some(lo), Some(hi)) = (tight_lo, tight_hi)
                                && lo > hi
                            {
                                self.add_implication_with_limits(
                                    from_lit,
                                    from_lit.negated(),
                                    witness,
                                    limits,
                                );
                                break;
                            }
                            if strengthen::RowMath::is_unit_span_integer(
                                y_idx,
                                columns.boxes,
                                columns.opens,
                                columns.kinds,
                            ) {
                                if let (Some(lo), Some(hi)) = (tight_lo, tight_hi)
                                    && lo == hi
                                    && let Ok(v_y) = i64::try_from(lo)
                                    && let Some(to_pol) = unit_polarity(columns, y_col, v_y)
                                    && let Some(to_lit) = Literal::new(y_col, to_pol)
                                {
                                    self.add_implication_with_limits(
                                        from_lit, to_lit, witness, limits,
                                    );
                                }
                                continue;
                            }
                            for (side, val) in derived.into_iter().flatten() {
                                let tighter = match side {
                                    record::Side::Lower => {
                                        y_open.lower || val > i128::from(y_bounds.lower())
                                    }
                                    record::Side::Upper => {
                                        y_open.upper || val < i128::from(y_bounds.upper())
                                    }
                                };
                                if tighter
                                    && val.unsigned_abs() <= bound_limit
                                    && let Ok(val_i64) = i64::try_from(val)
                                {
                                    self.add_implied_bound_with_limits(
                                        from_lit, y_col, side, val_i64, witness, limits,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Case B: varied-weight knapsack star edges for items beyond the primary prefix cutoff.
        for (sense, side_opt) in [
            (SideSense::Upper, folded.upper),
            (SideSense::Lower, folded.lower),
        ] {
            let Some(side_val) = side_opt else {
                continue;
            };
            let Some((bin_weights, cap_u128, cutoff)) =
                sorted_varied_knapsack(&folded.live, side_val, sense, columns)
            else {
                continue;
            };
            let Some(&(_, w_0)) = bin_weights.first() else {
                continue;
            };
            let mut m = cutoff;
            let mut row_edges = 0_usize;
            for &(lit_k, w_k) in bin_weights.iter().skip(cutoff.saturating_add(1)) {
                if row_edges >= MAX_KNAPSACK_STAR_EDGES_PER_ROW {
                    break;
                }
                if w_0.saturating_add(w_k) <= cap_u128 {
                    break;
                }
                while m > 0
                    && bin_weights
                        .get(m)
                        .is_none_or(|&(_, w_m)| w_m.saturating_add(w_k) <= cap_u128)
                {
                    m = m.saturating_sub(1);
                }
                if !bin_weights
                    .get(m)
                    .is_some_and(|&(_, w_m)| w_m.saturating_add(w_k) > cap_u128)
                {
                    continue;
                }
                for &(lit_i, _) in bin_weights.iter().take(m.saturating_add(1)) {
                    if row_edges >= MAX_KNAPSACK_STAR_EDGES_PER_ROW {
                        break;
                    }
                    self.add_implication_with_limits(lit_k, lit_i.negated(), witness, limits);
                    row_edges = row_edges.saturating_add(1);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CliqueMembership {
    Absent,
    Present,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CliqueValidity {
    Active,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnitFixState {
    Clean,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WitnessImpact {
    None,
    Invalidated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TightenRowOutcome {
    Done,
    NeedsRefresh,
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WitnessResolution {
    Witness(Option<row::Id>),
    NeedsRefresh,
    Unavailable,
}

struct TightenState {
    retired_cliques: Vec<CliqueValidity>,
    cliques_by_row: BTreeMap<u32, Vec<usize>>,
    unit_fix_state: UnitFixState,
    controller: budget::YieldController,
    changed_cols: Vec<u32>,
}

struct TightenRowContext<'a> {
    row_slot: u32,
    terms: &'a [(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    clique_cols: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvalColumnMode {
    All,
    Pinned { column: u32, value: i64 },
    Excluding(u32),
}

// Clique/SCC pass running inside `Presolve` to remove subsumed packing rows, tighten column
// bounds via clique-partitioned activity, and harvest 2-SAT forced fixings and binary
// equivalences/complements.
pub(crate) struct CliquePass;

impl CliquePass {
    fn build_in_clique(num_cols: usize, cliques: &CliqueTable) -> Vec<CliqueMembership> {
        let mut in_clique = vec![CliqueMembership::Absent; num_cols];
        for clique in cliques.cliques() {
            for &lit in &clique.literals {
                if let Ok(col_idx) = usize::try_from(lit.column())
                    && let Some(entry) = in_clique.get_mut(col_idx)
                {
                    *entry = CliqueMembership::Present;
                }
            }
        }

        in_clique
    }

    pub(crate) fn run(
        working: &mut working::Working,
        cliques: &CliqueTable,
        implications: &ImplicationGraph,
        limit: u64,
        pace: &mut job::Pace,
    ) -> Result<Option<Vec<u32>>, outcome::Contradiction> {
        let mut changed_cols = Vec::new();
        let in_clique = CliquePass::build_in_clique(working.boxes().len(), cliques);
        if !cliques.cliques().is_empty() && working.entries() < limit {
            let Some(tightened) =
                CliquePass::tighten_bounds(working, cliques, &in_clique, limit, pace)?
            else {
                return Ok(None);
            };
            changed_cols.extend(tightened);
        }

        if CliquePass::remove_subsumed_with(working, cliques, &in_clique, limit, 1, pace)?.is_none()
        {
            return Ok(None);
        }

        // 2. Harvest 2-SAT SCC forced fixings and binary equivalences/complements.
        if !implications.is_empty() {
            let scc = CliquePass::harvest_scc(working, (cliques, implications), limit, pace)?;
            let Some(scc_cols) = scc else {
                return Ok(None);
            };
            changed_cols.extend(scc_cols);
        }
        changed_cols.sort_unstable();
        changed_cols.dedup();

        Ok(Some(changed_cols))
    }

    pub(crate) fn remove_subsumed_auxiliary(
        working: &mut working::Working,
        cliques: &CliqueTable,
        limit: u64,
        pace: &mut job::Pace,
    ) -> Result<Option<()>, outcome::Contradiction> {
        let in_clique = CliquePass::build_in_clique(working.boxes().len(), cliques);
        CliquePass::remove_subsumed_with(working, cliques, &in_clique, limit, 32, pace)
    }

    pub(crate) fn any_subsumable_in_problem(
        problem: &problem::MipProblem,
        protected: &protected::Protected,
    ) -> bool {
        let boxes: Vec<engine_column::Bounds> = problem
            .columns()
            .iter()
            .map(|(_, col)| col.bounds())
            .collect();
        let opens = open::Open::read(problem);
        let kinds: Vec<column::Integrality> = problem
            .columns()
            .iter()
            .map(|(_, col)| col.integrality())
            .collect();
        let col_view = working_row::ColumnView {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };

        let mut ordered: Vec<(usize, u32)> = problem
            .rows()
            .iter()
            .filter_map(|(id, listed)| {
                let held = protected.row(id.slot());
                (held != guard::Guard::Aside && listed.terms().len() >= 2)
                    .then_some((listed.terms().len(), id.get()))
            })
            .collect();
        ordered.sort_unstable();

        let mut rows_buf: Vec<(u32, Vec<(u32, i64)>, Option<i128>, Option<i128>)> = Vec::new();
        let mut budget_ticks = 0_u64;
        for &(len, slot) in &ordered {
            let row_ticks = u64::try_from(len).unwrap_or(u64::MAX).max(1);
            if row_ticks > 32_768 || budget_ticks.saturating_add(row_ticks) > 32_768 {
                break;
            }
            let Some(listed) = problem.rows().get(row::Id::new(slot)) else {
                continue;
            };
            let terms: Vec<(u32, i64)> =
                listed.terms().iter().map(|&(c, a)| (c.get(), a)).collect();
            let (lower, upper) = working::Working::sides(listed.range());
            budget_ticks = budget_ticks.saturating_add(row_ticks);
            rows_buf.push((slot, terms, lower, upper));
        }

        let row_items: Vec<(u32, RowSlice<'_>)> = rows_buf
            .iter()
            .map(|(slot, terms, lower, upper)| {
                (
                    *slot,
                    RowSlice {
                        terms,
                        lower: *lower,
                        upper: *upper,
                    },
                )
            })
            .collect();
        let mut ctrl = budget::YieldController::with_spec(
            budget::PassKind::CliqueExtract,
            budget_ticks.min(16_384),
            budget::EffortSpec {
                min_floor: 2_048,
                nnz_multiplier: 1,
                hard_multiplier: 1,
                min_samples: 8,
                min_yield_milli: 2,
            },
        );
        let (cliques, _) = CliqueTable::extract_with_controller(
            ColumnScope::Uniform(boxes.len()),
            &row_items,
            col_view,
            Limits::Enforced,
            &mut ctrl,
        );
        if cliques.cliques().is_empty() {
            return false;
        }
        let mut check_ctrl = budget::YieldController::with_spec(
            budget::PassKind::CliqueExtract,
            budget_ticks.min(16_384),
            budget::EffortSpec {
                min_floor: 2_048,
                nnz_multiplier: 1,
                hard_multiplier: 1,
                min_samples: 64,
                min_yield_milli: 1,
            },
        );
        for &(row_slot, slice) in &row_items {
            if !check_ctrl.status().allows_more() {
                break;
            }
            let Ok(idx) = usize::try_from(row_slot) else {
                continue;
            };
            if protected.row(idx) != guard::Guard::Open {
                continue;
            }
            let row_work = u64::try_from(slice.terms.len()).unwrap_or(u64::MAX).max(1);
            check_ctrl.record_item(row_work);
            if let Some(target_lits) = pure_at_most_one_literals(slice, col_view) {
                let Some(&rarest_lit) = target_lits
                    .iter()
                    .min_by_key(|&&lit| (cliques.by_literal(lit).len(), lit))
                else {
                    continue;
                };
                let bucket = cliques.by_literal(rarest_lit);
                if bucket.len() > MAX_BUCKET_LEN {
                    continue;
                }
                for &c_idx in bucket {
                    if !check_ctrl.status().allows_more() {
                        break;
                    }
                    let Some(witness) = cliques.get(c_idx) else {
                        continue;
                    };
                    check_ctrl
                        .charge_work(u64::try_from(target_lits.len()).unwrap_or(u64::MAX).max(1));
                    if witness.row.get() != row_slot
                        && witness.literals.len() >= target_lits.len()
                        && target_lits
                            .iter()
                            .all(|lit| witness.literals.binary_search(lit).is_ok())
                    {
                        return true;
                    }
                }
                continue;
            }
            if (slice.lower.is_none() && slice.upper.is_none()) || has_duplicate_slots(slice.terms)
            {
                continue;
            }
            let mut unit_cols = 0_usize;
            for &(col_slot, a) in slice.terms {
                if a == 0 {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if !strengthen::RowMath::is_unit_span_integer(
                    col_idx,
                    col_view.boxes,
                    col_view.opens,
                    col_view.kinds,
                ) || !cliques.has_column(col_slot)
                {
                    continue;
                }
                unit_cols = unit_cols.saturating_add(1);
                if unit_cols >= 2 {
                    break;
                }
            }
            if unit_cols >= 2 {
                return true;
            }
        }

        false
    }

    fn remove_subsumed_with(
        working: &mut working::Working,
        cliques: &CliqueTable,
        in_clique: &[CliqueMembership],
        limit: u64,
        budget_divisor: u64,
        pace: &mut job::Pace,
    ) -> Result<Option<()>, outcome::Contradiction> {
        if cliques.cliques().is_empty() {
            return Ok(Some(()));
        }
        let nonzeros: u64 = working
            .rows()
            .iter()
            .filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() != guard::Guard::Aside
            })
            .map(working::row::Row::entries)
            .sum();
        let mut subsumed_txs = Vec::new();
        let mut removed_rows = vec![RowMark::Keep; working.rows().len()];
        let mut candidates: Vec<(usize, u32)> = (0_u32..)
            .zip(working.rows())
            .filter_map(|(row_slot, listed)| {
                (listed.liveness() == liveness::Liveness::Live
                    && listed.guard() == guard::Guard::Open
                    && listed.terms().len() >= 2)
                    .then_some((listed.terms().len(), row_slot))
            })
            .collect();
        candidates.sort_unstable();
        let mut ctrl = budget::YieldController::with_spec(
            budget::PassKind::CliqueExtract,
            nonzeros / budget_divisor.max(1),
            budget::EffortSpec {
                min_floor: 2_048,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 16,
                min_yield_milli: 2,
            },
        );

        // 1. Remove `Guard::Open` pure unit-span at-most-one rows superseded by a surviving clique
        // row over the same literal set, and general `Guard::Open` rows subsumed by one clique
        // witness row.
        for &(_, row_slot) in &candidates {
            if working.entries() >= limit || !ctrl.status().allows_more() {
                break;
            }
            let Some(listed) = usize::try_from(row_slot)
                .ok()
                .and_then(|idx| working.rows().get(idx))
            else {
                continue;
            };
            if listed.liveness() != liveness::Liveness::Live || listed.guard() != guard::Guard::Open
            {
                continue;
            }
            let has_two_cliques = listed
                .terms()
                .iter()
                .filter(|&&(col, a)| {
                    a != 0
                        && usize::try_from(col).ok().and_then(|idx| in_clique.get(idx))
                            == Some(&CliqueMembership::Present)
                })
                .take(2)
                .count()
                >= 2;
            if !has_two_cliques {
                continue;
            }
            let mut item_ticks = listed.entries().max(1);
            let slice = RowSlice {
                terms: listed.terms(),
                lower: listed.lower(),
                upper: listed.upper(),
            };
            let col_view = working.column_view();
            if let Some(target_lits) = pure_at_most_one_literals(slice, col_view) {
                let Some(&rarest_lit) = target_lits
                    .iter()
                    .min_by_key(|&&lit| (cliques.by_literal(lit).len(), lit))
                else {
                    ctrl.record_item(item_ticks);
                    continue;
                };
                let bucket = cliques.by_literal(rarest_lit);
                if bucket.len() > MAX_BUCKET_LEN {
                    ctrl.record_item(item_ticks);
                    continue;
                }
                let mut best_witness: Option<row::Id> = None;
                for &c_idx in bucket {
                    let Some(witness) = cliques.get(c_idx) else {
                        continue;
                    };
                    if witness.row.get() == row_slot
                        || removed_rows.get(witness.row.slot()) == Some(&RowMark::Subsumed)
                    {
                        continue;
                    }
                    let strictly_stronger = witness.literals.len() == target_lits.len()
                        && (witness.kind == CliqueKind::ExactlyOne || witness.row.get() < row_slot);
                    if !strictly_stronger {
                        continue;
                    }
                    item_ticks = item_ticks
                        .saturating_add(u64::try_from(target_lits.len()).unwrap_or(u64::MAX));
                    if target_lits
                        .iter()
                        .all(|lit| witness.literals.binary_search(lit).is_ok())
                    {
                        let better = best_witness.is_none_or(|prev| witness.row.get() < prev.get());
                        if better {
                            best_witness = Some(witness.row);
                        }
                    }
                }
                ctrl.record_item(item_ticks);
                if let Some(by) = best_witness {
                    let is_eq_one = CliqueTable::cliques_of_row(row_slot, slice, col_view)
                        .iter()
                        .any(|c| c.kind == CliqueKind::ExactlyOne);
                    if is_eq_one {
                        continue;
                    }
                    if let Some(mark) = usize::try_from(row_slot)
                        .ok()
                        .and_then(|idx| removed_rows.get_mut(idx))
                    {
                        *mark = RowMark::Subsumed;
                    }
                    ctrl.record_yield(budget::ReductionYield::RowElim, 1);
                    let row_id = row::Id::new(row_slot);
                    subsumed_txs.push(transaction::Transaction::new(
                        vec![
                            transaction::Condition::Live(row_id),
                            transaction::Condition::Live(by),
                        ],
                        vec![transaction::Change::CliqueSubsumedRemove { row: row_id, by }],
                        0,
                    ));
                }
                continue;
            }

            if (listed.lower().is_none() && listed.upper().is_none())
                || has_duplicate_slots(listed.terms())
            {
                ctrl.record_item(item_ticks);
                continue;
            }
            let mut candidate_cliques: Vec<usize> = Vec::new();
            let mut unit_cols_in_cliques = 0_usize;
            for &(col_slot, a) in listed.terms() {
                if a == 0 {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if !strengthen::RowMath::is_unit_span_integer(
                    col_idx,
                    col_view.boxes,
                    col_view.opens,
                    col_view.kinds,
                ) || !cliques.has_column(col_slot)
                {
                    continue;
                }
                unit_cols_in_cliques = unit_cols_in_cliques.saturating_add(1);
                for pol in [Polarity::Negated, Polarity::Positive] {
                    if let Some(lit) = Literal::new(col_slot, pol) {
                        let bucket = cliques.by_literal(lit);
                        if !bucket.is_empty() && bucket.len() <= MAX_BUCKET_LEN {
                            candidate_cliques.extend_from_slice(bucket);
                        }
                    }
                }
            }
            if unit_cols_in_cliques < 2 || candidate_cliques.is_empty() {
                ctrl.record_item(item_ticks);
                continue;
            }
            candidate_cliques.sort_unstable();
            let mut ranked_cliques: Vec<(usize, usize)> = Vec::new();
            let mut idx = 0_usize;
            while let Some(&c_idx) = candidate_cliques.get(idx) {
                let mut count = 1_usize;
                while candidate_cliques.get(idx.saturating_add(count)) == Some(&c_idx) {
                    count = count.saturating_add(1);
                }
                idx = idx.saturating_add(count);
                let is_exact = cliques
                    .get(c_idx)
                    .is_some_and(|c| c.kind == CliqueKind::ExactlyOne);
                if count >= 2 || is_exact {
                    ranked_cliques.push((c_idx, count));
                }
            }
            ranked_cliques.sort_unstable_by_key(|&(c_idx, count)| (Reverse(count), c_idx));
            let mut best_witness: Option<row::Id> = None;
            for &(c_idx, _) in ranked_cliques.iter().take(16) {
                if !ctrl.status().allows_more() {
                    break;
                }
                let Some(witness) = cliques.get(c_idx) else {
                    continue;
                };
                if witness.row.get() == row_slot
                    || removed_rows.get(witness.row.slot()) == Some(&RowMark::Subsumed)
                {
                    continue;
                }
                let Some(w_row) = working.rows().get(witness.row.slot()).filter(|r| {
                    r.liveness() == liveness::Liveness::Live && r.guard() != guard::Guard::Aside
                }) else {
                    continue;
                };
                let w_slice = RowSlice {
                    terms: w_row.terms(),
                    lower: w_row.lower(),
                    upper: w_row.upper(),
                };
                let check_ticks = listed.entries().saturating_add(w_row.entries());
                item_ticks = item_ticks.saturating_add(check_ticks);
                ctrl.charge_work(check_ticks);
                if !CliqueTable::row_subsumed_by(slice, w_slice, col_view) {
                    continue;
                }
                let ok_tie = witness.row.get() < row_slot
                    || !CliqueTable::row_subsumed_by(w_slice, slice, col_view);
                if ok_tie && best_witness.is_none_or(|prev| witness.row.get() < prev.get()) {
                    best_witness = Some(witness.row);
                }
            }
            ctrl.record_item(listed.entries().max(1));
            let _ = item_ticks;
            if let Some(by) = best_witness {
                if let Some(mark) = usize::try_from(row_slot)
                    .ok()
                    .and_then(|i| removed_rows.get_mut(i))
                {
                    *mark = RowMark::Subsumed;
                }
                ctrl.record_yield(budget::ReductionYield::RowElim, 1);
                let row_id = row::Id::new(row_slot);
                subsumed_txs.push(transaction::Transaction::new(
                    vec![
                        transaction::Condition::Live(row_id),
                        transaction::Condition::Live(by),
                    ],
                    vec![transaction::Change::CliqueSubsumedRemove { row: row_id, by }],
                    0,
                ));
            }
        }
        if !subsumed_txs.is_empty() {
            let before = working.entries();
            for tx in &subsumed_txs {
                let _ = working.apply(tx)?;
            }
            let spent = working.entries().saturating_sub(before);
            if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                return Ok(None);
            }
        }

        // 1b. Multi-clique row subsumption and ranged-row slack-side dropping when the clique
        // table is complete.
        if cliques.truncation() == Truncation::Complete
            && working.entries() < limit
            && ctrl.status().allows_more()
        {
            let mut step1b_changes = Vec::new();
            let col_view = working.column_view();
            for &(_, row_slot) in &candidates {
                if working.entries() >= limit || !ctrl.status().allows_more() {
                    break;
                }
                let row_idx = usize::try_from(row_slot).unwrap_or(usize::MAX);
                let Some(listed) = working.rows().get(row_idx) else {
                    continue;
                };
                if removed_rows.get(row_idx) != Some(&RowMark::Keep)
                    || listed.liveness() != liveness::Liveness::Live
                    || listed.guard() != guard::Guard::Open
                {
                    continue;
                }
                let has_two_cliques = listed
                    .terms()
                    .iter()
                    .filter(|&&(col, a)| {
                        a != 0
                            && usize::try_from(col).ok().and_then(|idx| in_clique.get(idx))
                                == Some(&CliqueMembership::Present)
                    })
                    .take(2)
                    .count()
                    >= 2;
                if !has_two_cliques {
                    continue;
                }
                let clique_terms = listed
                    .terms()
                    .iter()
                    .filter(|&&(col, a)| {
                        a != 0
                            && usize::try_from(col).ok().is_some_and(|i| {
                                strengthen::RowMath::is_unit_span_integer(
                                    i,
                                    col_view.boxes,
                                    col_view.opens,
                                    col_view.kinds,
                                ) && in_clique.get(i) == Some(&CliqueMembership::Present)
                            })
                    })
                    .count();
                if clique_terms < 2 {
                    continue;
                }
                ctrl.record_item(listed.entries().max(1));
                let bounds = cliques.row_clique_bounds_filtered(
                    listed.terms(),
                    col_view,
                    None,
                    |witness_row| {
                        witness_row != row_slot
                            && usize::try_from(witness_row)
                                .ok()
                                .and_then(|i| removed_rows.get(i))
                                == Some(&RowMark::Keep)
                    },
                );
                let CliqueBounds::Bounded {
                    least,
                    most,
                    least_witness,
                    most_witness,
                } = bounds
                else {
                    continue;
                };
                let lo_ok = listed
                    .lower()
                    .is_none_or(|lo| least.is_some_and(|l| l >= lo));
                let hi_ok = listed
                    .upper()
                    .is_none_or(|hi| most.is_some_and(|u| u <= hi));
                let row_id = row::Id::new(row_slot);
                if lo_ok
                    && hi_ok
                    && (least_witness != CliqueWitness::None || most_witness != CliqueWitness::None)
                {
                    if let Some(mark) = removed_rows.get_mut(row_idx) {
                        *mark = RowMark::Subsumed;
                    }
                    ctrl.record_yield(budget::ReductionYield::RowElim, 1);
                    step1b_changes.push(transaction::Change::CliqueRowRemove { row: row_id });
                } else if let (Some(lo), Some(hi)) = (listed.lower(), listed.upper())
                    && lo < hi
                {
                    if lo_ok && least_witness != CliqueWitness::None {
                        if let Some(mark) = removed_rows.get_mut(row_idx) {
                            *mark = RowMark::Subsumed;
                        }
                        ctrl.record_yield(budget::ReductionYield::Bound, 1);
                        step1b_changes.push(transaction::Change::CliqueDropSide {
                            row: row_id,
                            side: record::Side::Lower,
                        });
                    } else if hi_ok && most_witness != CliqueWitness::None {
                        if let Some(mark) = removed_rows.get_mut(row_idx) {
                            *mark = RowMark::Subsumed;
                        }
                        ctrl.record_yield(budget::ReductionYield::Bound, 1);
                        step1b_changes.push(transaction::Change::CliqueDropSide {
                            row: row_id,
                            side: record::Side::Upper,
                        });
                    }
                }
            }
            if !step1b_changes.is_empty() {
                let before = working.entries();
                let tx = transaction::Transaction::new(Vec::new(), step1b_changes, 0);
                let _ = working.apply(&tx)?;
                let spent = working.entries().saturating_sub(before);
                if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                    return Ok(None);
                }
            }
        }

        Ok(Some(()))
    }

    fn build_cliques_by_row(cliques: &CliqueTable) -> BTreeMap<u32, Vec<usize>> {
        let mut by_row: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (c_idx, clique) in cliques.cliques().iter().enumerate() {
            by_row.entry(clique.row.get()).or_default().push(c_idx);
        }

        by_row
    }

    fn retire_witnesses_of_column(
        working: &working::Working,
        col_idx: usize,
        state: &mut TightenState,
    ) -> WitnessImpact {
        let mut touched_clique = false;
        let mut has_incident_rows = false;
        if let Some(entries) = working.by_column().get(col_idx) {
            has_incident_rows = !entries.is_empty();
            for &(row_slot, _) in entries {
                if let Some(clique_indices) = state.cliques_by_row.get(&row_slot) {
                    for &c_idx in clique_indices {
                        if let Some(flag) = state.retired_cliques.get_mut(c_idx) {
                            *flag = CliqueValidity::Retired;
                            touched_clique = true;
                        }
                    }
                }
            }
        }
        // Any bound tightening on a column appearing in a row can fold into a mixed/knapsack
        // row and create a new clique in replay's table, invalidating stale multi-clique
        // `witness: None` derivations until the local clique table is refreshed.
        if touched_clique || has_incident_rows {
            state.unit_fix_state = UnitFixState::Fixed;
        }
        if touched_clique {
            return WitnessImpact::Invalidated;
        }

        WitnessImpact::None
    }

    fn tighten_bounds(
        working: &mut working::Working,
        cliques: &CliqueTable,
        in_clique: &[CliqueMembership],
        limit: u64,
        pace: &mut job::Pace,
    ) -> Result<Option<Vec<u32>>, outcome::Contradiction> {
        if cliques.cliques().is_empty() {
            return Ok(Some(Vec::new()));
        }
        let nonzeros: u64 = working
            .rows()
            .iter()
            .filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() != guard::Guard::Aside
            })
            .map(working::row::Row::entries)
            .sum();
        let mut state = TightenState {
            retired_cliques: vec![CliqueValidity::Active; cliques.cliques().len()],
            cliques_by_row: CliquePass::build_cliques_by_row(cliques),
            unit_fix_state: UnitFixState::Clean,
            controller: budget::YieldController::with_spec(
                budget::PassKind::CliqueExtract,
                nonzeros,
                budget::EffortSpec {
                    min_floor: 2_048,
                    nnz_multiplier: 1,
                    hard_multiplier: 2,
                    min_samples: 16,
                    min_yield_milli: 2,
                },
            ),
            changed_cols: Vec::new(),
        };
        let mut local_cliques: Option<CliqueTable> = None;
        let mut local_in_clique: Option<Vec<CliqueMembership>> = None;
        let mut refreshes = 0_usize;
        let num_rows = working.rows().len();
        let mut ordered_rows: Vec<(usize, Reverse<usize>, usize)> = (0..num_rows)
            .filter_map(|row_idx| {
                let listed = working.rows().get(row_idx)?;
                if listed.liveness() != liveness::Liveness::Live
                    || listed.guard() == guard::Guard::Aside
                    || listed.terms().len() < 2
                    || listed.terms().len() > MAX_CLIQUE_TIGHTEN_LEN
                    || (listed.lower().is_none() && listed.upper().is_none())
                {
                    return None;
                }
                let clique_cols = listed
                    .terms()
                    .iter()
                    .filter(|&&(col, a)| {
                        a != 0
                            && usize::try_from(col).ok().and_then(|idx| in_clique.get(idx))
                                == Some(&CliqueMembership::Present)
                    })
                    .count();
                (clique_cols >= 2).then_some((listed.terms().len(), Reverse(clique_cols), row_idx))
            })
            .collect();
        ordered_rows.sort_unstable();

        for (_, _, row_idx) in ordered_rows {
            if working.entries() >= limit || !state.controller.status().allows_more() {
                break;
            }
            let Ok(row_slot) = u32::try_from(row_idx) else {
                break;
            };
            let active_in_clique = local_in_clique.as_deref().unwrap_or(in_clique);
            let Some((terms, lower, upper, entries, clique_cols)) =
                CliquePass::eligible_tighten_row(working, row_idx, active_in_clique)
            else {
                continue;
            };
            working.charge(entries);
            state.controller.charge_work(entries);
            if pace.step(tally::Tally::read(entries), entries.max(1)) != job::Verdict::Go {
                return Ok(None);
            }

            let row_ctx = TightenRowContext {
                row_slot,
                terms: &terms,
                lower,
                upper,
                clique_cols,
            };
            let outcome = {
                let active_cliques = local_cliques.as_ref().unwrap_or(cliques);
                let active_in = local_in_clique.as_deref().unwrap_or(in_clique);
                CliquePass::tighten_row_pass(
                    working,
                    (active_cliques, active_in),
                    &mut state,
                    &row_ctx,
                    limit,
                    pace,
                )?
            };
            match outcome {
                TightenRowOutcome::Stopped => return Ok(None),
                TightenRowOutcome::Done => {}
                TightenRowOutcome::NeedsRefresh
                    if refreshes < MAX_LOCAL_CLIQUE_REFRESHES
                        && working.entries() < limit
                        && state.controller.status().allows_more() =>
                {
                    let (refreshed, scan) = CliqueTable::extract_scoped(
                        working.column_scope(),
                        (0_u32..).zip(working.rows()).filter_map(|(slot, listed)| {
                            (listed.liveness() == liveness::Liveness::Live
                                && listed.guard() != guard::Guard::Aside)
                                .then_some((
                                    slot,
                                    RowSlice {
                                        terms: listed.terms(),
                                        lower: listed.lower(),
                                        upper: listed.upper(),
                                    },
                                ))
                        }),
                        working.column_view(),
                    );
                    working.charge(scan);
                    state.controller.charge_work(scan);
                    if pace.step(tally::Tally::read(scan), scan.max(1)) != job::Verdict::Go {
                        return Ok(None);
                    }
                    let refreshed_in =
                        CliquePass::build_in_clique(working.boxes().len(), &refreshed);
                    state.retired_cliques = vec![CliqueValidity::Active; refreshed.cliques().len()];
                    state.cliques_by_row = CliquePass::build_cliques_by_row(&refreshed);
                    state.unit_fix_state = UnitFixState::Clean;
                    refreshes = refreshes.saturating_add(1);
                    local_in_clique = Some(refreshed_in);
                    local_cliques = Some(refreshed);
                    let active_cliques = local_cliques.as_ref().unwrap_or(cliques);
                    let active_in = local_in_clique.as_deref().unwrap_or(in_clique);
                    let second = CliquePass::tighten_row_pass(
                        working,
                        (active_cliques, active_in),
                        &mut state,
                        &row_ctx,
                        limit,
                        pace,
                    )?;
                    if second == TightenRowOutcome::Stopped {
                        return Ok(None);
                    }
                }
                TightenRowOutcome::NeedsRefresh => {}
            }
        }

        Ok(Some(state.changed_cols))
    }

    fn eligible_tighten_row(
        working: &working::Working,
        row_idx: usize,
        in_clique: &[CliqueMembership],
    ) -> Option<(Vec<(u32, i64)>, Option<i128>, Option<i128>, u64, usize)> {
        let listed = working.rows().get(row_idx)?;
        if listed.liveness() != liveness::Liveness::Live
            || listed.guard() == guard::Guard::Aside
            || listed.terms().len() > MAX_CLIQUE_TIGHTEN_LEN
            || (listed.lower().is_none() && listed.upper().is_none())
        {
            return None;
        }
        let clique_cols = listed
            .terms()
            .iter()
            .filter(|&&(col, a)| {
                a != 0
                    && usize::try_from(col).ok().and_then(|idx| in_clique.get(idx))
                        == Some(&CliqueMembership::Present)
            })
            .count();
        if clique_cols < 2 || has_duplicate_slots(listed.terms()) {
            return None;
        }

        Some((
            listed.terms().to_vec(),
            listed.lower(),
            listed.upper(),
            listed.entries(),
            clique_cols,
        ))
    }

    fn tighten_row_pass(
        working: &mut working::Working,
        (cliques, in_clique): (&CliqueTable, &[CliqueMembership]),
        state: &mut TightenState,
        row_ctx: &TightenRowContext<'_>,
        limit: u64,
        pace: &mut job::Pace,
    ) -> Result<TightenRowOutcome, outcome::Contradiction> {
        let row_slot = row_ctx.row_slot;
        let row_id = row::Id::new(row_slot);
        let row_bounds = cliques.row_clique_bounds_filtered_mode(
            row_ctx.terms,
            working.column_view(),
            EvalColumnMode::All,
            |c_idx, r| {
                r != row_slot && state.retired_cliques.get(c_idx) == Some(&CliqueValidity::Active)
            },
        );
        if let CliqueBounds::Bounded {
            least,
            most,
            least_witness,
            most_witness,
        } = row_bounds
        {
            if row_ctx.upper.is_some_and(|u| least.is_some_and(|l| l > u)) {
                match CliquePass::resolve_witness(
                    least_witness,
                    cliques.truncation(),
                    state.unit_fix_state,
                ) {
                    WitnessResolution::Witness(witness) => {
                        return Err(outcome::Contradiction::CliqueRow {
                            row: row_id,
                            witness,
                        });
                    }
                    WitnessResolution::NeedsRefresh => return Ok(TightenRowOutcome::NeedsRefresh),
                    WitnessResolution::Unavailable => {}
                }
            }
            if row_ctx.lower.is_some_and(|l| most.is_some_and(|u| u < l)) {
                match CliquePass::resolve_witness(
                    most_witness,
                    cliques.truncation(),
                    state.unit_fix_state,
                ) {
                    WitnessResolution::Witness(witness) => {
                        return Err(outcome::Contradiction::CliqueRow {
                            row: row_id,
                            witness,
                        });
                    }
                    WitnessResolution::NeedsRefresh => return Ok(TightenRowOutcome::NeedsRefresh),
                    WitnessResolution::Unavailable => {}
                }
            }
        }

        let term_len = u64::try_from(row_ctx.terms.len()).unwrap_or(0);
        let bound_limit = i128::from(engine_column::Bounds::LIMIT).unsigned_abs();
        for &(col_slot, a) in row_ctx.terms {
            if working.entries() >= limit || !state.controller.status().allows_more() {
                break;
            }
            if a == 0 {
                continue;
            }
            let Ok(col_idx) = usize::try_from(col_slot) else {
                continue;
            };
            let col_in_clique = in_clique.get(col_idx) == Some(&CliqueMembership::Present);
            if row_ctx
                .clique_cols
                .saturating_sub(usize::from(col_in_clique))
                < 2
            {
                continue;
            }
            let Some(&initial_box) = working.boxes().get(col_idx) else {
                continue;
            };
            let initial_free = open::Open::at(working.opens(), col_idx);
            if initial_box.lower() == initial_box.upper() && !initial_free.any() {
                continue;
            }
            let Some(&kind) = working.integrality().get(col_idx) else {
                continue;
            };
            working.charge(term_len);
            state.controller.record_item(term_len.max(1));
            if pace.step(tally::Tally::read(term_len), term_len.max(1)) != job::Verdict::Go {
                return Ok(TightenRowOutcome::Stopped);
            }
            let rest_bounds = cliques.row_clique_bounds_filtered_mode(
                row_ctx.terms,
                working.column_view(),
                EvalColumnMode::Excluding(col_slot),
                |c_idx, r| {
                    r != row_slot
                        && state.retired_cliques.get(c_idx) == Some(&CliqueValidity::Active)
                },
            );
            let CliqueBounds::Bounded {
                least,
                most,
                least_witness,
                most_witness,
            } = rest_bounds
            else {
                continue;
            };
            let [from_upper, from_lower] =
                implied::Implied::from_rest((least, most), (row_ctx.lower, row_ctx.upper), a, kind);
            let col_id = column::Id::new(col_slot);
            for (derived_opt, raw_witness) in
                [(from_upper, least_witness), (from_lower, most_witness)]
            {
                let Some((side, value_i128)) = derived_opt else {
                    continue;
                };
                let witness = match CliquePass::resolve_witness(
                    raw_witness,
                    cliques.truncation(),
                    state.unit_fix_state,
                ) {
                    WitnessResolution::Witness(w) => w,
                    WitnessResolution::NeedsRefresh => return Ok(TightenRowOutcome::NeedsRefresh),
                    WitnessResolution::Unavailable => continue,
                };
                let Some(&cur_box) = working.boxes().get(col_idx) else {
                    continue;
                };
                let cur_free = open::Open::at(working.opens(), col_idx);
                match side {
                    record::Side::Upper
                        if !cur_free.lower && value_i128 < i128::from(cur_box.lower()) =>
                    {
                        return Err(outcome::Contradiction::CliqueColumn {
                            column: col_id,
                            row: row_id,
                            witness,
                        });
                    }
                    record::Side::Lower
                        if !cur_free.upper && value_i128 > i128::from(cur_box.upper()) =>
                    {
                        return Err(outcome::Contradiction::CliqueColumn {
                            column: col_id,
                            row: row_id,
                            witness,
                        });
                    }
                    _ => {}
                }
                if cur_free.any() && value_i128.unsigned_abs() > bound_limit {
                    continue;
                }
                let narrows = match side {
                    record::Side::Upper => {
                        cur_free.upper || value_i128 < i128::from(cur_box.upper())
                    }
                    record::Side::Lower => {
                        cur_free.lower || value_i128 > i128::from(cur_box.lower())
                    }
                };
                if !narrows {
                    continue;
                }
                let Ok(value) = i64::try_from(value_i128) else {
                    continue;
                };
                let conditions = match witness {
                    Some(w) => vec![
                        transaction::Condition::Live(row_id),
                        transaction::Condition::Live(w),
                    ],
                    None => vec![transaction::Condition::Live(row_id)],
                };
                let tx = transaction::Transaction::new(
                    conditions,
                    vec![transaction::Change::CliqueTighten {
                        column: col_id,
                        side,
                        value,
                        row: row_id,
                        witness,
                    }],
                    0,
                );
                let applied = working.apply(&tx)?;
                if !applied.is_empty() {
                    state.controller.record_yield(
                        budget::ReductionYield::Bound,
                        u64::try_from(applied.len()).unwrap_or(u64::MAX),
                    );
                    state.changed_cols.extend(applied);
                    if CliquePass::retire_witnesses_of_column(working, col_idx, state)
                        == WitnessImpact::Invalidated
                    {
                        break;
                    }
                }
            }
        }

        Ok(TightenRowOutcome::Done)
    }

    fn resolve_witness(
        witness: CliqueWitness,
        truncation: Truncation,
        unit_fix_state: UnitFixState,
    ) -> WitnessResolution {
        match witness {
            CliqueWitness::None => WitnessResolution::Unavailable,
            CliqueWitness::Single(row) => WitnessResolution::Witness(Some(row)),
            CliqueWitness::Multiple => match truncation {
                Truncation::Capped => WitnessResolution::Unavailable,
                Truncation::Complete => match unit_fix_state {
                    UnitFixState::Clean => WitnessResolution::Witness(None),
                    UnitFixState::Fixed => WitnessResolution::NeedsRefresh,
                },
            },
        }
    }

    pub(crate) fn harvest_scc(
        working: &mut working::Working,
        (cliques, implications): (&CliqueTable, &ImplicationGraph),
        limit: u64,
        pace: &mut job::Pace,
    ) -> Result<Option<Vec<u32>>, outcome::Contradiction> {
        if implications.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let can_sub = |col_slot: u32| -> bool {
            let Ok(idx) = usize::try_from(col_slot) else {
                return false;
            };
            if working.is_substituted(idx)
                || working.protected().column(idx) != guard::Guard::Open
                || working.in_protected_objective(idx)
                || !working_probe::ProbeMath::is_binary(working.column_view(), idx)
            {
                return false;
            }
            working.by_column().get(idx).is_some_and(|rows| {
                rows.iter().all(|&(r, _)| {
                    usize::try_from(r)
                        .ok()
                        .and_then(|r_idx| working.rows().get(r_idx))
                        .is_none_or(|listed| {
                            listed.liveness() == liveness::Liveness::Removed
                                || listed.guard() == guard::Guard::Open
                        })
                })
            })
        };
        let analysis = implications.analyze(can_sub);
        let nonzeros: u64 = working
            .rows()
            .iter()
            .filter(|listed| {
                listed.liveness() == liveness::Liveness::Live
                    && listed.guard() != guard::Guard::Aside
            })
            .map(working::row::Row::entries)
            .sum();
        let mut ctrl = budget::YieldController::new(budget::PassKind::Scc, nonzeros);
        let mut changed = Vec::new();
        let branch_cliques = (!cliques.cliques().is_empty()).then_some(cliques);
        let branch_impls = (!implications.is_empty()).then_some(implications);
        if let Some(conflict_col) = analysis.conflict_col {
            if working.entries() < limit
                && let Ok(col_idx) = usize::try_from(conflict_col)
                && working_probe::ProbeMath::is_unit_span(working.column_view(), col_idx)
                && let Some(&bounds) = working.boxes().get(col_idx)
            {
                for (try_val, keep_val) in [
                    (bounds.lower(), bounds.upper()),
                    (bounds.upper(), bounds.lower()),
                ] {
                    let branch = working_probe::ProbeMath::propagate_with_implications(
                        &working_probe::WorkingMatrix::new(working),
                        working.column_view(),
                        conflict_col,
                        try_val,
                        working_probe::Limits::Enforced,
                        branch_cliques,
                        branch_impls,
                    );
                    let spent = branch.entries();
                    working.charge(spent);
                    ctrl.record_item(spent.max(1));
                    if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                        return Ok(None);
                    }
                    if matches!(branch, working_probe::BranchOutcome::Infeasible { .. }) {
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeFix {
                                column: column::Id::new(conflict_col),
                                value: keep_val,
                            }],
                            0,
                        );
                        let applied = working.apply(&tx)?;
                        ctrl.record_yield(
                            budget::ReductionYield::Fix,
                            u64::try_from(applied.len()).unwrap_or(1),
                        );
                        changed.extend(applied);
                        break;
                    }
                }
            }
            return Ok(Some(changed));
        }

        for (col_u32, pol) in analysis.forced {
            if working.entries() >= limit || !ctrl.status().allows_more() {
                break;
            }
            let Ok(idx) = usize::try_from(col_u32) else {
                continue;
            };
            if working.is_substituted(idx)
                || !working_probe::ProbeMath::is_unit_span(working.column_view(), idx)
            {
                continue;
            }
            let Some(lit) = Literal::new(col_u32, pol) else {
                continue;
            };
            let col_view = working.column_view();
            let (Some(value), Some(refuted)) = (
                unit_literal_value(col_view, lit),
                unit_literal_value(col_view, lit.negated()),
            ) else {
                continue;
            };
            let branch = working_probe::ProbeMath::propagate_with_implications(
                &working_probe::WorkingMatrix::new(working),
                col_view,
                col_u32,
                refuted,
                working_probe::Limits::Enforced,
                branch_cliques,
                branch_impls,
            );
            let spent = branch.entries();
            working.charge(spent);
            ctrl.record_item(spent.max(1));
            if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                return Ok(None);
            }
            if matches!(branch, working_probe::BranchOutcome::Infeasible { .. }) {
                let tx = transaction::Transaction::new(
                    Vec::new(),
                    vec![transaction::Change::ProbeFix {
                        column: column::Id::new(col_u32),
                        value,
                    }],
                    0,
                );
                let applied = working.apply(&tx)?;
                ctrl.record_yield(
                    budget::ReductionYield::Fix,
                    u64::try_from(applied.len()).unwrap_or(1),
                );
                changed.extend(applied);
            }
        }

        // Verify each SCC target once with `ProbeMath::propagate_with_implications(target = 0/1)`
        // so every emitted `ProbedSubstituted` record replays cleanly under `Replay::check`.
        let mut verified_targets: BTreeMap<
            u32,
            (working_probe::BranchOutcome, working_probe::BranchOutcome),
        > = BTreeMap::new();
        for (col_u32, target_u32, relation) in analysis.equivalences {
            if working.entries() >= limit {
                break;
            }
            let (Ok(col_idx), Ok(target_idx)) =
                (usize::try_from(col_u32), usize::try_from(target_u32))
            else {
                continue;
            };
            if working.is_substituted(col_idx)
                || working.is_substituted(target_idx)
                || !working_probe::ProbeMath::is_binary(working.column_view(), col_idx)
                || !working_probe::ProbeMath::is_binary(working.column_view(), target_idx)
            {
                continue;
            }
            if let std::collections::btree_map::Entry::Vacant(slot) =
                verified_targets.entry(target_u32)
            {
                if !ctrl.status().allows_more() {
                    continue;
                }
                let b0 = working_probe::ProbeMath::propagate_with_implications(
                    &working_probe::WorkingMatrix::new(working),
                    working.column_view(),
                    target_u32,
                    0,
                    working_probe::Limits::Enforced,
                    branch_cliques,
                    branch_impls,
                );
                let e0 = b0.entries();
                working.charge(e0);
                if pace.step(tally::Tally::read(e0), e0.max(1)) != job::Verdict::Go {
                    return Ok(None);
                }
                let b1 = working_probe::ProbeMath::propagate_with_implications(
                    &working_probe::WorkingMatrix::new(working),
                    working.column_view(),
                    target_u32,
                    1,
                    working_probe::Limits::Enforced,
                    branch_cliques,
                    branch_impls,
                );
                let e1 = b1.entries();
                working.charge(e1);
                ctrl.record_item(e0.saturating_add(e1).max(1));
                if pace.step(tally::Tally::read(e1), e1.max(1)) != job::Verdict::Go {
                    return Ok(None);
                }
                slot.insert((b0, b1));
            }
            let Some((b0, b1)) = verified_targets.get(&target_u32) else {
                continue;
            };
            match (b0, b1) {
                (
                    working_probe::BranchOutcome::Infeasible { .. },
                    working_probe::BranchOutcome::Open { .. },
                ) => {
                    let tx = transaction::Transaction::new(
                        Vec::new(),
                        vec![transaction::Change::ProbeFix {
                            column: column::Id::new(target_u32),
                            value: 1,
                        }],
                        0,
                    );
                    let applied = working.apply(&tx)?;
                    ctrl.record_yield(
                        budget::ReductionYield::Fix,
                        u64::try_from(applied.len()).unwrap_or(1),
                    );
                    changed.extend(applied);
                    verified_targets.remove(&target_u32);
                    continue;
                }
                (
                    working_probe::BranchOutcome::Open { .. },
                    working_probe::BranchOutcome::Infeasible { .. },
                ) => {
                    let tx = transaction::Transaction::new(
                        Vec::new(),
                        vec![transaction::Change::ProbeFix {
                            column: column::Id::new(target_u32),
                            value: 0,
                        }],
                        0,
                    );
                    let applied = working.apply(&tx)?;
                    ctrl.record_yield(
                        budget::ReductionYield::Fix,
                        u64::try_from(applied.len()).unwrap_or(1),
                    );
                    changed.extend(applied);
                    verified_targets.remove(&target_u32);
                    continue;
                }
                (
                    working_probe::BranchOutcome::Infeasible { .. },
                    working_probe::BranchOutcome::Infeasible { .. },
                ) => {
                    let tx = transaction::Transaction::new(
                        Vec::new(),
                        vec![transaction::Change::ProbeFix {
                            column: column::Id::new(target_u32),
                            value: 1,
                        }],
                        0,
                    );
                    let applied = working.apply(&tx)?;
                    ctrl.record_yield(
                        budget::ReductionYield::Fix,
                        u64::try_from(applied.len()).unwrap_or(1),
                    );
                    changed.extend(applied);
                    verified_targets.remove(&target_u32);
                    continue;
                }
                (
                    working_probe::BranchOutcome::Open { .. },
                    working_probe::BranchOutcome::Open { .. },
                ) => {}
            }
            let exp0 = match relation {
                record::Relation::Direct => 0_i64,
                record::Relation::Complemented => 1_i64,
            };
            let exp1 = 1 - exp0;
            let col_view = working.column_view();
            let implies0 = working_probe::ProbeMath::branch_implies(
                b0,
                col_view,
                col_u32,
                record::Side::Lower,
                exp0,
            ) && working_probe::ProbeMath::branch_implies(
                b0,
                col_view,
                col_u32,
                record::Side::Upper,
                exp0,
            );
            let implies1 = working_probe::ProbeMath::branch_implies(
                b1,
                col_view,
                col_u32,
                record::Side::Lower,
                exp1,
            ) && working_probe::ProbeMath::branch_implies(
                b1,
                col_view,
                col_u32,
                record::Side::Upper,
                exp1,
            );
            if implies0 && implies1 {
                let tx = transaction::Transaction::new(
                    Vec::new(),
                    vec![transaction::Change::ProbeSubstitute {
                        column: column::Id::new(col_u32),
                        target: column::Id::new(target_u32),
                        relation,
                    }],
                    0,
                );
                let applied = working.apply(&tx)?;
                ctrl.record_yield(
                    budget::ReductionYield::Fix,
                    u64::try_from(applied.len()).unwrap_or(1),
                );
                changed.extend(applied);
            }
        }

        Ok(Some(changed))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideSense {
    Upper,
    Lower,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowDomain {
    PureBinary,
    Mixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapMatch {
    Exact,
    Loose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightKind {
    Uniform { weight: u128, cap: CapMatch },
    Varied,
}

#[derive(Clone, Debug)]
struct ExtractedSide {
    literals: Vec<Literal>,
    domain: RowDomain,
    weights: WeightKind,
    inactive_sum: i128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackMark {
    Off,
    On,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowMark {
    Keep,
    Subsumed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RepPriority {
    Protected,
    Open,
}

#[derive(Clone, Copy, Debug)]
struct SccMember {
    priority: RepPriority,
    col: u32,
    node: usize,
}

#[derive(Clone, Copy, Debug)]
struct TarjanFrame {
    node: usize,
    edge_idx: usize,
}

struct ReachScratch {
    stamp: Vec<u32>,
    epoch: u32,
    queue: Vec<usize>,
    remaining_visits: usize,
}

impl ReachScratch {
    fn new(node_count: usize) -> ReachScratch {
        ReachScratch {
            stamp: vec![0_u32; node_count],
            epoch: 0,
            queue: Vec::new(),
            remaining_visits: node_count.saturating_mul(8).clamp(32_768, 2_000_000),
        }
    }

    fn next_epoch(&mut self) -> Option<u32> {
        self.epoch = self.epoch.checked_add(1)?;

        Some(self.epoch)
    }
}

struct PinnedBase {
    base_least: i128,
    base_most: i128,
    open_least: u32,
    open_most: u32,
    bin_terms: Vec<(u32, i64)>,
}

fn has_duplicate_slots(live: &[(u32, i64)]) -> bool {
    if live
        .windows(2)
        .all(|pair| matches!(pair, [a, b] if a.0 < b.0))
    {
        return false;
    }
    let mut slots: Vec<u32> = live.iter().map(|&(s, _)| s).collect();
    slots.sort_unstable();
    slots
        .windows(2)
        .any(|pair| matches!(pair, [a, b] if a == b))
}

struct PreparedKnapsack {
    bin_weights: Vec<(Literal, u128)>,
    domain: RowDomain,
    inactive_sum: i128,
    cap_u128: u128,
}

fn prepare_side_knapsack(
    live: &[(u32, i64)],
    side: i128,
    sense: SideSense,
    columns: working_row::ColumnView<'_>,
) -> Option<PreparedKnapsack> {
    let rhs = match sense {
        SideSense::Upper => side,
        SideSense::Lower => side.checked_neg()?,
    };
    let mut bin_weights: Vec<(Literal, u128)> = Vec::new();
    let mut non_bin_min = 0_i128;
    let mut inactive_sum = 0_i128;
    let mut domain = RowDomain::PureBinary;

    for &(slot, raw_a) in live {
        let a = match sense {
            SideSense::Upper => raw_a,
            SideSense::Lower => raw_a.checked_neg()?,
        };
        let idx = usize::try_from(slot).ok()?;
        let listed = *columns.boxes.get(idx)?;
        let free = open::Open::at(columns.opens, idx);
        if strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            let pol = Polarity::from_coeff(i128::from(a));
            let lit = Literal::new(slot, pol)?;
            let w = i128::from(a).unsigned_abs();
            let inactive_val = match a > 0 {
                true => listed.lower(),
                false => listed.upper(),
            };
            inactive_sum =
                inactive_sum.checked_add(i128::from(a).checked_mul(i128::from(inactive_val))?)?;
            bin_weights.push((lit, w));
        } else {
            domain = RowDomain::Mixed;
            let (least, _) = span::Span::reach(a, listed, free);
            non_bin_min = non_bin_min.checked_add(least?)?;
        }
    }
    if bin_weights.len() < 2 {
        return None;
    }
    let cap = rhs.checked_sub(non_bin_min)?.checked_sub(inactive_sum)?;
    if cap < 0 {
        return None;
    }
    let cap_u128 = u128::try_from(cap).ok()?;

    Some(PreparedKnapsack {
        bin_weights,
        domain,
        inactive_sum,
        cap_u128,
    })
}

fn sorted_varied_knapsack(
    live: &[(u32, i64)],
    side: i128,
    sense: SideSense,
    columns: working_row::ColumnView<'_>,
) -> Option<(Vec<(Literal, u128)>, u128, usize)> {
    let mut prepared = prepare_side_knapsack(live, side, sense, columns)?;
    let first_w = prepared.bin_weights.first()?.1;
    if prepared.bin_weights.iter().all(|&(_, w)| w == first_w) {
        return None;
    }
    prepared
        .bin_weights
        .sort_unstable_by_key(|&(lit, w)| (Reverse(w), lit));
    let mut cutoff = 0_usize;
    for idx in 1..prepared.bin_weights.len() {
        let prev = prepared.bin_weights.get(idx.saturating_sub(1))?.1;
        let curr = prepared.bin_weights.get(idx)?.1;
        if prev.saturating_add(curr) > prepared.cap_u128 {
            cutoff = idx;
        } else {
            break;
        }
    }
    if cutoff == 0 {
        return None;
    }

    Some((prepared.bin_weights, prepared.cap_u128, cutoff))
}

fn extract_side_clique(
    live: &[(u32, i64)],
    side: i128,
    sense: SideSense,
    columns: working_row::ColumnView<'_>,
) -> Vec<ExtractedSide> {
    let Some(mut prepared) = prepare_side_knapsack(live, side, sense, columns) else {
        return Vec::new();
    };
    let Some(first_w) = prepared.bin_weights.first().map(|&(_, w)| w) else {
        return Vec::new();
    };
    let uniform = prepared.bin_weights.iter().all(|&(_, w)| w == first_w);
    if uniform {
        if first_w > 0 && prepared.cap_u128 / first_w == 1 {
            let mut literals: Vec<Literal> = prepared
                .bin_weights
                .into_iter()
                .map(|(lit, _)| lit)
                .collect();
            literals.sort_unstable();
            let cap = match prepared.cap_u128 == first_w {
                true => CapMatch::Exact,
                false => CapMatch::Loose,
            };
            return vec![ExtractedSide {
                literals,
                domain: prepared.domain,
                weights: WeightKind::Uniform {
                    weight: first_w,
                    cap,
                },
                inactive_sum: prepared.inactive_sum,
            }];
        }
        return Vec::new();
    }

    prepared
        .bin_weights
        .sort_unstable_by_key(|&(lit, w)| (Reverse(w), lit));
    let mut cutoff = 0_usize;
    for idx in 1..prepared.bin_weights.len() {
        let (Some(&(_, prev)), Some(&(_, curr))) = (
            prepared.bin_weights.get(idx.saturating_sub(1)),
            prepared.bin_weights.get(idx),
        ) else {
            return Vec::new();
        };
        if prev.saturating_add(curr) > prepared.cap_u128 {
            cutoff = idx;
        } else {
            break;
        }
    }
    if cutoff == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut primary: Vec<Literal> = prepared
        .bin_weights
        .iter()
        .take(cutoff.saturating_add(1))
        .map(|&(lit, _)| lit)
        .collect();
    primary.sort_unstable();
    out.push(ExtractedSide {
        literals: primary,
        domain: prepared.domain,
        weights: WeightKind::Varied,
        inactive_sum: prepared.inactive_sum,
    });

    let Some(&(_, w_0)) = prepared.bin_weights.first() else {
        return out;
    };
    let mut m = cutoff;
    for &(lit_k, w_k) in prepared.bin_weights.iter().skip(cutoff.saturating_add(1)) {
        if out.len() > MAX_STAR_CLIQUES_PER_ROW || w_0.saturating_add(w_k) <= prepared.cap_u128 {
            break;
        }
        while m > 0
            && prepared
                .bin_weights
                .get(m)
                .is_none_or(|&(_, w_m)| w_m.saturating_add(w_k) <= prepared.cap_u128)
        {
            m = m.saturating_sub(1);
        }
        if !prepared
            .bin_weights
            .get(m)
            .is_some_and(|&(_, w_m)| w_m.saturating_add(w_k) > prepared.cap_u128)
        {
            continue;
        }
        let mut star: Vec<Literal> = prepared
            .bin_weights
            .iter()
            .take(m.saturating_add(1))
            .map(|&(lit, _)| lit)
            .collect();
        star.push(lit_k);
        star.sort_unstable();
        out.push(ExtractedSide {
            literals: star,
            domain: prepared.domain,
            weights: WeightKind::Varied,
            inactive_sum: prepared.inactive_sum,
        });
    }

    out
}

fn pure_at_most_one_literals(
    slice: RowSlice<'_>,
    columns: working_row::ColumnView<'_>,
) -> Option<Vec<Literal>> {
    let folded = strengthen::RowMath::fold(
        slice.terms,
        slice.lower,
        slice.upper,
        columns.boxes,
        columns.opens,
    )?;
    if folded.live.len() < 2 || has_duplicate_slots(&folded.live) {
        return None;
    }
    let span = span::Span::over(&folded.live, columns.boxes, columns.opens)?;
    let (sense, side) = match (folded.lower, folded.upper) {
        (None, Some(u)) => (SideSense::Upper, u),
        (Some(l), None) => (SideSense::Lower, l),
        (Some(l), Some(u)) => {
            if span.open().0 == 0 && span.least() >= l {
                (SideSense::Upper, u)
            } else if span.open().1 == 0 && span.most() <= u {
                (SideSense::Lower, l)
            } else {
                return None;
            }
        }
        (None, None) => return None,
    };
    let rhs = match sense {
        SideSense::Upper => side,
        SideSense::Lower => side.checked_neg()?,
    };
    let mut lits = Vec::with_capacity(folded.live.len());
    let mut inactive_sum = 0_i128;
    let mut max_w = 0_u128;
    let mut weights = Vec::with_capacity(folded.live.len());
    for &(slot, raw_a) in &folded.live {
        let idx = usize::try_from(slot).ok()?;
        if !strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            return None;
        }
        let listed = *columns.boxes.get(idx)?;
        let a = match sense {
            SideSense::Upper => raw_a,
            SideSense::Lower => raw_a.checked_neg()?,
        };
        let w = i128::from(a).unsigned_abs();
        let inactive_val = match a > 0 {
            true => listed.lower(),
            false => listed.upper(),
        };
        inactive_sum =
            inactive_sum.checked_add(i128::from(a).checked_mul(i128::from(inactive_val))?)?;
        max_w = max_w.max(w);
        weights.push(w);
        lits.push(Literal::new(slot, Polarity::from_coeff(i128::from(a)))?);
    }
    let cap = rhs.checked_sub(inactive_sum)?;
    if cap < 0 {
        return None;
    }
    let cap_u128 = u128::try_from(cap).ok()?;
    if max_w > cap_u128 {
        return None;
    }
    weights.sort_unstable_by_key(|&w| Reverse(w));
    let min_pair = weights
        .get(weights.len().saturating_sub(2))?
        .saturating_add(*weights.last()?);
    if min_pair <= cap_u128 {
        return None;
    }
    lits.sort_unstable();

    Some(lits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinEffect {
    ForcesZeros,
    Free,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinNegPresence {
    Present,
    Absent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExactMode {
    Full,
    Relaxed,
}

fn evaluate_with_single_clique(
    terms: &[(u32, i64)],
    columns: working_row::ColumnView<'_>,
    mode: EvalColumnMode,
    clique: &Clique,
) -> Option<(Option<i128>, Option<i128>)> {
    let pinned = match mode {
        EvalColumnMode::Pinned { column, value } => Some((column, value)),
        EvalColumnMode::All | EvalColumnMode::Excluding(_) => None,
    };
    let excluded = match mode {
        EvalColumnMode::Excluding(col) => Some(col),
        EvalColumnMode::All | EvalColumnMode::Pinned { .. } => None,
    };
    let pin_lit = pinned.and_then(|(pin_col, pin_val)| {
        unit_polarity(columns, pin_col, pin_val).and_then(|pol| Literal::new(pin_col, pol))
    });
    let pin_effect = match pin_lit.is_some_and(|lit| clique.literals.binary_search(&lit).is_ok()) {
        true => PinEffect::ForcesZeros,
        false => PinEffect::Free,
    };
    let pin_neg = match pin_lit
        .map(|lit| lit.negated())
        .is_some_and(|neg| clique.literals.binary_search(&neg).is_ok())
    {
        true => PinNegPresence::Present,
        false => PinNegPresence::Absent,
    };

    let mut prev_slot: Option<u32> = None;
    let mut all_sorted = true;
    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        if let Some(prev) = prev_slot {
            if slot == prev {
                return None;
            }
            if slot < prev {
                all_sorted = false;
            }
        }
        prev_slot = Some(slot);
    }
    if !all_sorted {
        let mut seen_cols: Vec<u32> = terms
            .iter()
            .filter_map(|&(slot, a)| (a != 0).then_some(slot))
            .collect();
        seen_cols.sort_unstable();
        if seen_cols
            .windows(2)
            .any(|pair| matches!(pair, [a, b] if a == b))
        {
            return None;
        }
    }

    let mut base_least = 0_i128;
    let mut base_most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;
    let mut clique_terms: Vec<(u32, i64, Literal)> = Vec::new();

    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        if excluded == Some(slot) {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let listed = *columns.boxes.get(idx)?;
        let free = open::Open::at(columns.opens, idx);
        if let Some((pin_col, pin_val)) = pinned
            && slot == pin_col
        {
            let term = i128::from(a).checked_mul(i128::from(pin_val))?;
            base_least = base_least.checked_add(term)?;
            base_most = base_most.checked_add(term)?;
            continue;
        }
        if listed.lower() == listed.upper() && !free.any() {
            let term = i128::from(a).checked_mul(i128::from(listed.lower()))?;
            base_least = base_least.checked_add(term)?;
            base_most = base_most.checked_add(term)?;
            continue;
        }
        if strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) && let Some(matched) = find_col_in_clique(clique, slot)
        {
            match pin_effect {
                PinEffect::ForcesZeros => {
                    let forced_val = unit_literal_value(columns, matched.negated())?;
                    let term = i128::from(a).checked_mul(i128::from(forced_val))?;
                    base_least = base_least.checked_add(term)?;
                    base_most = base_most.checked_add(term)?;
                }
                PinEffect::Free => clique_terms.push((slot, a, matched)),
            }
            continue;
        }
        let (t_min, t_max) = span::Span::reach(a, listed, free);
        match t_min {
            Some(lo) => base_least = base_least.checked_add(lo)?,
            None => open_least = open_least.saturating_add(1),
        }
        match t_max {
            Some(hi) => base_most = base_most.checked_add(hi)?,
            None => open_most = open_most.saturating_add(1),
        }
    }

    let neg_drop = match pin_neg {
        PinNegPresence::Present => 1_usize,
        PinNegPresence::Absent => 0_usize,
    };
    let expected_remaining = clique.literals.len().saturating_sub(neg_drop);
    let exact_mode = match clique.kind == CliqueKind::ExactlyOne
        && pin_effect == PinEffect::Free
        && clique_terms.len() == expected_remaining
        && expected_remaining > 0
    {
        true => ExactMode::Full,
        false => ExactMode::Relaxed,
    };

    let (clique_least, clique_most) = if clique_terms.is_empty() {
        (0_i128, 0_i128)
    } else {
        let mut zero_sum = 0_i128;
        let mut max_gain: Option<i128> = None;
        let mut min_gain: Option<i128> = None;
        for &(_, a, lit) in &clique_terms {
            let inactive_v = unit_literal_value(columns, lit.negated())?;
            let active_v = unit_literal_value(columns, lit)?;
            let val0 = i128::from(a).checked_mul(i128::from(inactive_v))?;
            let val1 = i128::from(a).checked_mul(i128::from(active_v))?;
            let gain = val1.checked_sub(val0)?;
            zero_sum = zero_sum.checked_add(val0)?;
            max_gain = Some(max_gain.map_or(gain, |prev| prev.max(gain)));
            min_gain = Some(min_gain.map_or(gain, |prev| prev.min(gain)));
        }
        let add_max = match exact_mode {
            ExactMode::Full => max_gain.unwrap_or(0),
            ExactMode::Relaxed => max_gain.unwrap_or(0).max(0),
        };
        let add_min = match exact_mode {
            ExactMode::Full => min_gain.unwrap_or(0),
            ExactMode::Relaxed => min_gain.unwrap_or(0).min(0),
        };
        (
            zero_sum.checked_add(add_min)?,
            zero_sum.checked_add(add_max)?,
        )
    };

    let least = match open_least == 0 {
        true => Some(base_least.checked_add(clique_least)?),
        false => None,
    };
    let most = match open_most == 0 {
        true => Some(base_most.checked_add(clique_most)?),
        false => None,
    };

    Some((least, most))
}

fn find_col_in_clique(clique: &Clique, col: u32) -> Option<Literal> {
    for pol in [Polarity::Negated, Polarity::Positive] {
        let lit = Literal::new(col, pol)?;
        if clique.literals.binary_search(&lit).is_ok() {
            return Some(lit);
        }
    }

    None
}

enum PinnedBaseOutcome {
    Base(PinnedBase, BTreeMap<u32, i64>),
    Infeasible,
    Unknown,
}

fn build_pinned_base(
    table: &CliqueTable,
    terms: &[(u32, i64)],
    columns: working_row::ColumnView<'_>,
    mode: EvalColumnMode,
    allow_clique: &impl Fn(usize, u32) -> bool,
) -> PinnedBaseOutcome {
    let mut forced: BTreeMap<u32, i64> = BTreeMap::new();
    if let EvalColumnMode::Pinned {
        column: pin_col,
        value: pin_val,
    } = mode
    {
        forced.insert(pin_col, pin_val);
        if let Some(pol) = unit_polarity(columns, pin_col, pin_val)
            && let Some(pin_lit) = Literal::new(pin_col, pol)
        {
            for &c_idx in table.by_literal(pin_lit) {
                let Some(clique) = table.get(c_idx) else {
                    continue;
                };
                if !allow_clique(c_idx, clique.row.get()) {
                    continue;
                }
                for &other in &clique.literals {
                    if other == pin_lit {
                        continue;
                    }
                    let Some(val) = unit_literal_value(columns, other.negated()) else {
                        continue;
                    };
                    if let Some(&prev) = forced.get(&other.column())
                        && prev != val
                    {
                        return PinnedBaseOutcome::Infeasible;
                    }
                    forced.insert(other.column(), val);
                }
            }
        }
    }

    let excluded = match mode {
        EvalColumnMode::Excluding(col) => Some(col),
        EvalColumnMode::All | EvalColumnMode::Pinned { .. } => None,
    };
    let mut base_least = 0_i128;
    let mut base_most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;
    let mut bin_terms = Vec::new();
    for &(slot, a) in terms {
        if a == 0 || excluded == Some(slot) {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return PinnedBaseOutcome::Unknown;
        };
        let Some(&listed) = columns.boxes.get(idx) else {
            return PinnedBaseOutcome::Unknown;
        };
        let free = open::Open::at(columns.opens, idx);
        if let Some(&fval) = forced.get(&slot) {
            let Some(term) = i128::from(a).checked_mul(i128::from(fval)) else {
                return PinnedBaseOutcome::Unknown;
            };
            let (Some(n_lo), Some(n_hi)) =
                (base_least.checked_add(term), base_most.checked_add(term))
            else {
                return PinnedBaseOutcome::Unknown;
            };
            base_least = n_lo;
            base_most = n_hi;
            continue;
        }
        if listed.lower() == listed.upper() && !free.any() {
            let Some(term) = i128::from(a).checked_mul(i128::from(listed.lower())) else {
                return PinnedBaseOutcome::Unknown;
            };
            let (Some(n_lo), Some(n_hi)) =
                (base_least.checked_add(term), base_most.checked_add(term))
            else {
                return PinnedBaseOutcome::Unknown;
            };
            base_least = n_lo;
            base_most = n_hi;
            continue;
        }
        if strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            bin_terms.push((slot, a));
        }
        let (t_min, t_max) = span::Span::reach(a, listed, free);
        match t_min {
            Some(lo) => {
                let Some(next) = base_least.checked_add(lo) else {
                    return PinnedBaseOutcome::Unknown;
                };
                base_least = next;
            }
            None => open_least = open_least.saturating_add(1),
        }
        match t_max {
            Some(hi) => {
                let Some(next) = base_most.checked_add(hi) else {
                    return PinnedBaseOutcome::Unknown;
                };
                base_most = next;
            }
            None => open_most = open_most.saturating_add(1),
        }
    }

    PinnedBaseOutcome::Base(
        PinnedBase {
            base_least,
            base_most,
            open_least,
            open_most,
            bin_terms,
        },
        forced,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidateState {
    Active,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExactValidity {
    Valid,
    Invalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColUsage {
    Free,
    Used,
}

struct PartitionCandidate {
    c_idx: usize,
    row: row::Id,
    kind: CliqueKind,
    overlap_members: Vec<(usize, i128)>,
    exact_penalties: Vec<(usize, i128)>,
    all_cols: Vec<usize>,
    state: CandidateState,
}

fn partition_side(
    table: &CliqueTable,
    base: &PinnedBase,
    columns: working_row::ColumnView<'_>,
    forced: &BTreeMap<u32, i64>,
    sense: SideSense,
    allow_clique: &impl Fn(usize, u32) -> bool,
) -> (Option<i128>, CliqueWitness) {
    let mut acc = match sense {
        SideSense::Upper => base.base_most,
        SideSense::Lower => base.base_least,
    };
    if base.bin_terms.is_empty() {
        return (Some(acc), CliqueWitness::None);
    }

    let mut bin_cols: Vec<(u32, i128)> = base
        .bin_terms
        .iter()
        .map(|&(slot, a)| (slot, i128::from(a)))
        .collect();
    bin_cols.sort_unstable_by_key(|&(slot, _)| slot);
    bin_cols.dedup_by(|right, left| {
        if left.0 == right.0 {
            left.1 = left.1.saturating_add(right.1);
            true
        } else {
            false
        }
    });
    let find_bin =
        |slot: u32| -> Option<usize> { bin_cols.binary_search_by_key(&slot, |(s, _)| *s).ok() };

    let mut overlap_by_clique: BTreeMap<usize, Vec<(usize, i128)>> = BTreeMap::new();
    let mut exact_candidates: Vec<usize> = Vec::new();
    for (b_idx, &(slot, coeff_sum)) in bin_cols.iter().enumerate() {
        if coeff_sum == 0 {
            continue;
        }
        let pol = match sense {
            SideSense::Upper => Polarity::from_coeff(coeff_sum),
            SideSense::Lower => Polarity::from_coeff(-coeff_sum),
        };
        if let Some(lit) = Literal::new(slot, pol) {
            let gain = coeff_sum.abs();
            for &c_idx in table.by_literal(lit) {
                if table
                    .get(c_idx)
                    .is_some_and(|c| allow_clique(c_idx, c.row.get()))
                {
                    overlap_by_clique
                        .entry(c_idx)
                        .or_default()
                        .push((b_idx, gain));
                }
            }
        }
        for all_pol in [Polarity::Negated, Polarity::Positive] {
            if let Some(lit) = Literal::new(slot, all_pol) {
                for &c_idx in table.by_literal(lit) {
                    if table.get(c_idx).is_some_and(|c| {
                        c.kind == CliqueKind::ExactlyOne && allow_clique(c_idx, c.row.get())
                    }) {
                        exact_candidates.push(c_idx);
                    }
                }
            }
        }
    }
    exact_candidates.sort_unstable();
    exact_candidates.dedup();

    let mut candidate_indices: Vec<usize> = overlap_by_clique
        .iter()
        .filter(|(_, members)| members.len() >= 2)
        .map(|(&c_idx, _)| c_idx)
        .collect();
    candidate_indices.extend(exact_candidates);
    candidate_indices.sort_unstable();
    candidate_indices.dedup();
    candidate_indices.truncate(MAX_PARTITION_CANDIDATES);

    let mut candidates: Vec<PartitionCandidate> = Vec::with_capacity(candidate_indices.len());
    for c_idx in candidate_indices {
        let Some(clique) = table.get(c_idx) else {
            continue;
        };
        let mut overlap_members = overlap_by_clique.remove(&c_idx).unwrap_or_default();
        overlap_members.sort_unstable_by_key(|&(b_idx, _)| b_idx);
        let mut exact_penalties = Vec::new();
        let mut all_cols = Vec::new();
        if clique.kind == CliqueKind::ExactlyOne {
            let mut validity = ExactValidity::Valid;
            for lit in &clique.literals {
                let (Some(active_val), Some(inactive_val)) = (
                    unit_literal_value(columns, *lit),
                    unit_literal_value(columns, lit.negated()),
                ) else {
                    validity = ExactValidity::Invalid;
                    break;
                };
                if let Some(&fval) = forced.get(&lit.column()) {
                    if fval == active_val {
                        validity = ExactValidity::Invalid;
                        break;
                    }
                    continue;
                }
                let Some(b_idx) = find_bin(lit.column()) else {
                    validity = ExactValidity::Invalid;
                    break;
                };
                let coeff = bin_cols.get(b_idx).map_or(0, |&(_, c)| c);
                let val0 = coeff.saturating_mul(i128::from(inactive_val));
                let val1 = coeff.saturating_mul(i128::from(active_val));
                let penalty = match sense {
                    SideSense::Upper => val0.max(val1).saturating_sub(val1),
                    SideSense::Lower => val1.saturating_sub(val0.min(val1)),
                };
                exact_penalties.push((b_idx, penalty));
                all_cols.push(b_idx);
            }
            if validity == ExactValidity::Invalid {
                exact_penalties.clear();
                all_cols.clear();
            }
        }
        let has_potential = overlap_members.len() >= 2 || !exact_penalties.is_empty();
        if has_potential {
            candidates.push(PartitionCandidate {
                c_idx,
                row: clique.row,
                kind: clique.kind,
                overlap_members,
                exact_penalties,
                all_cols,
                state: CandidateState::Active,
            });
        }
    }

    let mut used_cols = vec![ColUsage::Free; bin_cols.len()];
    let mut witnesses = CliqueWitness::None;
    loop {
        let mut best_idx: Option<(i128, usize, usize, usize)> = None;
        for (pos, cand) in candidates.iter_mut().enumerate() {
            if cand.state != CandidateState::Active {
                continue;
            }
            let mut sum_gains = 0_i128;
            let mut top_gain = 0_i128;
            let mut overlap = 0_usize;
            for &(b_idx, gain) in &cand.overlap_members {
                if used_cols.get(b_idx) != Some(&ColUsage::Free) {
                    continue;
                }
                sum_gains = sum_gains.saturating_add(gain);
                top_gain = top_gain.max(gain);
                overlap = overlap.saturating_add(1);
            }
            let exact_ok = cand.kind == CliqueKind::ExactlyOne
                && !cand.exact_penalties.is_empty()
                && cand
                    .all_cols
                    .iter()
                    .all(|&b_idx| used_cols.get(b_idx) == Some(&ColUsage::Free));
            if overlap < 2 && !exact_ok {
                cand.state = CandidateState::Retired;
                continue;
            }
            let saving = if overlap >= 2 {
                sum_gains.saturating_sub(top_gain)
            } else {
                let mut min_penalty = i128::MAX;
                for &(_, penalty) in &cand.exact_penalties {
                    min_penalty = min_penalty.min(penalty);
                }
                if min_penalty == i128::MAX {
                    0
                } else {
                    min_penalty
                }
            };
            if saving <= 0 {
                cand.state = CandidateState::Retired;
                continue;
            }
            let replace = match best_idx {
                None => true,
                Some((best_sav, best_ov, best_c, _)) => {
                    (saving, overlap, Reverse(cand.c_idx)) > (best_sav, best_ov, Reverse(best_c))
                }
            };
            if replace {
                best_idx = Some((saving, overlap, cand.c_idx, pos));
            }
        }
        let Some((saving, overlap, _, win_pos)) = best_idx else {
            break;
        };
        let Some(winner) = candidates.get_mut(win_pos) else {
            break;
        };
        winner.state = CandidateState::Retired;
        witnesses = witnesses.add(winner.row);
        acc = match sense {
            SideSense::Upper => acc.saturating_sub(saving),
            SideSense::Lower => acc.saturating_add(saving),
        };
        if overlap >= 2 {
            for &(b_idx, _) in &winner.overlap_members {
                if let Some(flag) = used_cols.get_mut(b_idx) {
                    *flag = ColUsage::Used;
                }
            }
        } else {
            for &b_idx in &winner.all_cols {
                if let Some(flag) = used_cols.get_mut(b_idx) {
                    *flag = ColUsage::Used;
                }
            }
        }
    }

    (Some(acc), witnesses)
}

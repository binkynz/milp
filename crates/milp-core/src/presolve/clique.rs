//! Binary clique extraction, 2-literal implication graph, and iterative Tarjan SCC analysis for primal presolve.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - R. Tarjan (1972). Depth-first search and linear graph algorithms. SIAM Journal on Computing 1(2):146-160.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use crate::control::{job, tally};
use crate::model::{column, row};
use crate::presolve::protected::guard;
use crate::presolve::working::probe as working_probe;
use crate::presolve::working::row::{self as working_row, liveness, open, span};
use crate::presolve::working::strengthen;
use crate::presolve::{outcome, record, transaction, working};

// Hard deterministic problem-size gates keeping clique construction and partitioning bounded on
// large or dense instances.
pub(crate) const MAX_PROBLEM_ROWS: usize = 8_000;
pub(crate) const MAX_PROBLEM_NONZEROS: u64 = 400_000;
pub(crate) const MAX_PROBLEM_COLS: usize = 25_000;

const MAX_ROW_TERMS: usize = 128;
const MAX_CLIQUE_LEN: usize = 64;
pub(crate) const MAX_CLIQUES: usize = 3_000;
const MAX_BUCKET_LEN: usize = 128;
const MAX_EXTRACT_WORK: u64 = 150_000;
const MAX_GRAPH_EDGES: usize = 64_000;
const MAX_IMPL_WORK: u64 = 150_000;
const MAX_REACH_VISITS: usize = 128;
const MAX_TOTAL_REACH_VISITS: usize = 32_768;
const MAX_SUBSUME_WORK: u64 = 50_000;
const MAX_SCC_PROBES: usize = 128;
const MAX_PARTITION_CANDIDATES: usize = 64;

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

    pub(crate) fn from_value(value: i64) -> Option<Polarity> {
        match value {
            0 => Some(Polarity::Negated),
            1 => Some(Polarity::Positive),
            _ => None,
        }
    }

    pub(crate) fn value(self) -> i64 {
        match self {
            Polarity::Negated => 0,
            Polarity::Positive => 1,
        }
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
    pub(crate) const MAX_PROBE_CLIQUE: usize = MAX_CLIQUE_LEN;

    pub(crate) fn extract<'a>(
        num_cols: usize,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        columns: working_row::ColumnView<'_>,
    ) -> (CliqueTable, u64) {
        CliqueTable::extract_with_limits(num_cols, rows, columns, Limits::Enforced)
    }

    pub(crate) fn extract_with_limits<'a>(
        num_cols: usize,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        columns: working_row::ColumnView<'_>,
        limits: Limits,
    ) -> (CliqueTable, u64) {
        if limits == Limits::Enforced && num_cols > MAX_PROBLEM_COLS {
            return (CliqueTable::default(), 0);
        }
        let mut cliques = Vec::new();
        let mut scanned = 0_u64;
        let mut truncation = Truncation::Complete;
        for (row_slot, slice) in rows {
            if limits == Limits::Enforced
                && (cliques.len() >= MAX_CLIQUES || scanned >= MAX_EXTRACT_WORK)
            {
                truncation = Truncation::Capped;
                break;
            }
            let row_len = u64::try_from(slice.terms.len()).unwrap_or(u64::MAX);
            scanned = scanned.saturating_add(row_len);
            if slice.terms.len() > MAX_ROW_TERMS {
                continue;
            }
            for clique in CliqueTable::cliques_of_row(row_slot, slice, columns) {
                if clique.literals.len() <= MAX_CLIQUE_LEN {
                    cliques.push(clique);
                    if limits == Limits::Enforced && cliques.len() >= MAX_CLIQUES {
                        truncation = Truncation::Capped;
                        break;
                    }
                }
            }
        }
        let lit_count = num_cols.saturating_mul(2);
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

    // Extract canonical binary cliques (`AtMostOne` or `ExactlyOne`) from a single row.
    pub(crate) fn cliques_of_row(
        row_slot: u32,
        slice: RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
    ) -> Vec<Clique> {
        if slice.terms.len() > MAX_ROW_TERMS {
            return Vec::new();
        }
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
        let upper_clique = folded
            .upper
            .and_then(|u| extract_side_clique(&folded.live, u, SideSense::Upper, columns));
        let lower_clique = folded
            .lower
            .and_then(|l| extract_side_clique(&folded.live, l, SideSense::Lower, columns));

        if let Some(ref up) = upper_clique
            && up.domain == RowDomain::PureBinary
            && let WeightKind::Uniform(w) = up.weights
            && w > 0
            && let Some(lo) = folded.lower
            && let Some(lo_shifted) = lo.checked_add(up.neg_bin_sum)
            && lo_shifted > 0
            && u128::try_from(lo_shifted).ok().is_some_and(|v| v <= w)
        {
            return vec![Clique {
                row: row_id,
                kind: CliqueKind::ExactlyOne,
                literals: up.literals.clone(),
            }];
        }

        if let Some(ref lo) = lower_clique
            && lo.domain == RowDomain::PureBinary
            && let WeightKind::Uniform(w) = lo.weights
            && w > 0
            && let Some(hi) = folded.upper
            && let Some(hi_shifted) = lo.neg_bin_sum.checked_sub(hi)
            && hi_shifted > 0
            && u128::try_from(hi_shifted).ok().is_some_and(|v| v <= w)
        {
            return vec![Clique {
                row: row_id,
                kind: CliqueKind::ExactlyOne,
                literals: lo.literals.clone(),
            }];
        }

        match (upper_clique, lower_clique) {
            (Some(up), Some(lo)) => {
                let mut out = vec![Clique {
                    row: row_id,
                    kind: CliqueKind::AtMostOne,
                    literals: up.literals,
                }];
                if lo.literals != out.first().map_or(&[][..], |c| &c.literals) {
                    out.push(Clique {
                        row: row_id,
                        kind: CliqueKind::AtMostOne,
                        literals: lo.literals,
                    });
                }
                out
            }
            (Some(up), None) => vec![Clique {
                row: row_id,
                kind: CliqueKind::AtMostOne,
                literals: up.literals,
            }],
            (None, Some(lo)) => vec![Clique {
                row: row_id,
                kind: CliqueKind::AtMostOne,
                literals: lo.literals,
            }],
            (None, None) => Vec::new(),
        }
    }

    // Whether `target` is a pure-binary at-most-one row whose literals are all contained in a
    // clique extracted from `witness`.
    pub(crate) fn row_subsumed_by(
        target: RowSlice<'_>,
        witness: RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
    ) -> bool {
        let Some(target_lits) = pure_at_most_one_literals(target, columns) else {
            return false;
        };
        let witness_cliques = CliqueTable::cliques_of_row(0, witness, columns);
        witness_cliques.iter().any(|clique| {
            target_lits.len() <= clique.literals.len()
                && target_lits
                    .iter()
                    .all(|lit| clique.literals.binary_search(lit).is_ok())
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
            let (least, most) = evaluate_with_single_clique(terms, columns, pinned, clique)?;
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
        if self.cliques.is_empty() || terms.len() > MAX_ROW_TERMS {
            return CliqueBounds::Bounded {
                least: None,
                most: None,
                least_witness: CliqueWitness::None,
                most_witness: CliqueWitness::None,
            };
        }
        let (base, forced) = match build_pinned_base(self, terms, columns, pinned) {
            PinnedBaseOutcome::Base(base, forced) => (base, forced),
            PinnedBaseOutcome::Infeasible => return CliqueBounds::Infeasible,
            PinnedBaseOutcome::Unknown => return CliqueBounds::Unknown,
        };
        let (most, most_witness) = match base.open_most {
            0 => partition_side(self, &base, &forced, SideSense::Upper),
            _ => (None, CliqueWitness::None),
        };
        let (least, least_witness) = match base.open_least {
            0 => partition_side(self, &base, &forced, SideSense::Lower),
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
    pub(crate) forced: Vec<(u32, i64)>,
    pub(crate) equivalences: Vec<(u32, u32, record::Relation)>,
}

// Deterministic 2-literal implication graph plus literal-to-bound implications.
#[derive(Clone, Debug, Default)]
pub(crate) struct ImplicationGraph {
    edges: Vec<Vec<(Literal, Witness)>>,
    implied_bounds: Vec<Vec<ImpliedBound>>,
    edge_count: usize,
}

impl ImplicationGraph {
    pub(crate) fn new(num_cols: usize) -> ImplicationGraph {
        if num_cols > MAX_PROBLEM_COLS {
            return ImplicationGraph::default();
        }
        let lit_count = num_cols.saturating_mul(2);

        ImplicationGraph {
            edges: vec![Vec::new(); lit_count],
            implied_bounds: vec![Vec::new(); lit_count],
            edge_count: 0,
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
        if from == to || self.edge_count >= MAX_GRAPH_EDGES {
            return;
        }
        if let Some(idx) = from.index()
            && let Some(list) = self.edges.get_mut(idx)
            && list.len() < MAX_BUCKET_LEN
        {
            list.push((to, witness));
            self.edge_count = self.edge_count.saturating_add(1);
        }
        let contra_from = to.negated();
        let contra_to = from.negated();
        if contra_from != contra_to
            && self.edge_count < MAX_GRAPH_EDGES
            && let Some(idx) = contra_from.index()
            && let Some(list) = self.edges.get_mut(idx)
            && list.len() < MAX_BUCKET_LEN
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
        if column == lit.column() {
            return;
        }
        if let Some(idx) = lit.index()
            && let Some(list) = self.implied_bounds.get_mut(idx)
            && list.len() < MAX_BUCKET_LEN
        {
            list.push(ImpliedBound {
                column,
                side,
                value,
                witness,
            });
        }
    }

    pub(crate) fn populate_from_rows<'a>(
        &mut self,
        rows: impl Iterator<Item = (u32, RowSlice<'a>)>,
        cliques: &CliqueTable,
        columns: working_row::ColumnView<'_>,
    ) -> u64 {
        if self.edges.is_empty() {
            return 0;
        }
        let mut scanned = 0_u64;
        for (row_slot, slice) in rows {
            if self.edge_count >= MAX_GRAPH_EDGES || scanned >= MAX_IMPL_WORK {
                break;
            }
            scanned = scanned.saturating_add(u64::try_from(slice.terms.len()).unwrap_or(u64::MAX));
            if slice.terms.len() <= MAX_ROW_TERMS {
                self.extract_two_var_row(row_slot, slice, columns);
            }
        }
        for clique in cliques.cliques() {
            if self.edge_count >= MAX_GRAPH_EDGES {
                break;
            }
            if clique.literals.len() > CliqueTable::MAX_GRAPH_CLIQUE {
                continue;
            }
            let witness = Witness::Row(clique.row);
            for (i, &lit_i) in clique.literals.iter().enumerate() {
                for &lit_j in clique.literals.iter().skip(i.saturating_add(1)) {
                    self.add_implication(lit_i, lit_j.negated(), witness);
                }
            }
            if clique.kind == CliqueKind::ExactlyOne
                && clique.literals.len() == 2
                && let (Some(&l0), Some(&l1)) = (clique.literals.first(), clique.literals.get(1))
            {
                self.add_implication(l0.negated(), l1, witness);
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
        for list in &mut self.implied_bounds {
            list.sort_unstable();
            list.dedup();
        }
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
        let live_binary = |col: u32| -> bool {
            usize::try_from(col).ok().is_some_and(|slot| {
                !is_substituted(slot) && working_probe::ProbeMath::is_binary(columns, slot)
            })
        };
        for (raw_idx, list) in previous.edges.iter().enumerate() {
            if self.edge_count >= MAX_GRAPH_EDGES {
                break;
            }
            let Some(from) = u32::try_from(raw_idx).ok().and_then(Literal::from_raw) else {
                continue;
            };
            if !live_binary(from.column()) {
                continue;
            }
            for &(to, witness) in list {
                let Witness::Probed(probe) = witness else {
                    continue;
                };
                if live_binary(probe.get()) && live_binary(to.column()) {
                    self.add_implication(from, to, witness);
                }
            }
        }
        for (raw_idx, list) in previous.implied_bounds.iter().enumerate() {
            let Some(lit) = u32::try_from(raw_idx).ok().and_then(Literal::from_raw) else {
                continue;
            };
            if !live_binary(lit.column()) {
                continue;
            }
            for &bound in list {
                let Witness::Probed(probe) = bound.witness else {
                    continue;
                };
                let ok_target = usize::try_from(bound.column)
                    .ok()
                    .is_some_and(|slot| !is_substituted(slot) && slot < columns.boxes.len());
                if live_binary(probe.get()) && ok_target {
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
                (true, false) => forced.push((col_u32, 1)),
                (false, true) => forced.push((col_u32, 0)),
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
        if !strengthen::RowMath::is_binary(idx0, columns.boxes, columns.opens, columns.kinds)
            || !strengthen::RowMath::is_binary(idx1, columns.boxes, columns.opens, columns.kinds)
        {
            return;
        }
        let feasible = |v0: i128, v1: i128| -> bool {
            let act = i128::from(a0) * v0 + i128::from(a1) * v1;
            folded.lower.is_none_or(|lo| act >= lo) && folded.upper.is_none_or(|hi| act <= hi)
        };
        let witness = Witness::Row(row::Id::new(row_slot));
        for v0 in 0_i128..=1 {
            let ok0 = feasible(v0, 0);
            let ok1 = feasible(v0, 1);
            let Some(from_pol) = Polarity::from_value(i64::try_from(v0).unwrap_or(0)) else {
                continue;
            };
            let Some(from) = Literal::new(c0, from_pol) else {
                continue;
            };
            match (ok0, ok1) {
                (false, false) => self.add_implication(from, from.negated(), witness),
                (false, true) => {
                    if let Some(to) = Literal::new(c1, Polarity::Positive) {
                        self.add_implication(from, to, witness);
                    }
                }
                (true, false) => {
                    if let Some(to) = Literal::new(c1, Polarity::Negated) {
                        self.add_implication(from, to, witness);
                    }
                }
                (true, true) => {}
            }
        }
    }
}

// Clique/SCC pass running inside `Presolve` to remove subsumed packing rows and harvest
// 2-SAT forced fixings and binary equivalences/complements.
pub(crate) struct CliquePass;

impl CliquePass {
    pub(crate) fn run(
        working: &mut working::Working,
        cliques: &CliqueTable,
        implications: &ImplicationGraph,
        limit: u64,
        pace: &mut job::Pace,
    ) -> Result<Option<Vec<u32>>, outcome::Contradiction> {
        let mut changed_cols = Vec::new();
        let mut subsumed_txs = Vec::new();
        let mut removed_rows = vec![RowMark::Keep; working.rows().len()];

        // 1. Remove `Guard::Open` pure-binary at-most-one rows superseded by a surviving clique
        // row over the same literal set (preferring `ExactlyOne` or earlier row index; keeping
        // strictly smaller packing rows preserves tight sparse structure for heuristics and cuts).
        if !cliques.cliques().is_empty() {
            let mut subsume_work = 0_u64;
            for (row_slot, listed) in (0_u32..).zip(working.rows()) {
                if working.entries() >= limit || subsume_work >= MAX_SUBSUME_WORK {
                    break;
                }
                if listed.liveness() != liveness::Liveness::Live
                    || listed.guard() != guard::Guard::Open
                    || listed.terms().len() > MAX_ROW_TERMS
                {
                    continue;
                }
                subsume_work = subsume_work.saturating_add(listed.entries());
                let slice = RowSlice {
                    terms: listed.terms(),
                    lower: listed.lower(),
                    upper: listed.upper(),
                };
                let Some(target_lits) = pure_at_most_one_literals(slice, working.column_view())
                else {
                    continue;
                };
                if target_lits.len() > MAX_CLIQUE_LEN {
                    continue;
                }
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
                let mut best_witness: Option<row::Id> = None;
                for &c_idx in bucket {
                    let Some(witness) = cliques.get(c_idx) else {
                        continue;
                    };
                    if witness.row.get() == row_slot {
                        continue;
                    }
                    if removed_rows.get(witness.row.slot()) == Some(&RowMark::Subsumed) {
                        continue;
                    }
                    let strictly_stronger = witness.literals.len() == target_lits.len()
                        && (witness.kind == CliqueKind::ExactlyOne || witness.row.get() < row_slot);
                    if !strictly_stronger {
                        continue;
                    }
                    subsume_work = subsume_work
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
                if let Some(by) = best_witness {
                    // Never subsume an `ExactlyOne` row with an `AtMostOne` witness.
                    let is_eq_one =
                        CliqueTable::cliques_of_row(row_slot, slice, working.column_view())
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

        // 2. Harvest 2-SAT SCC forced fixings and binary equivalences/complements.
        if !implications.is_empty() {
            let scc = CliquePass::harvest_scc(working, implications, limit, pace)?;
            let Some(scc_cols) = scc else {
                return Ok(None);
            };
            changed_cols.extend(scc_cols);
        }
        changed_cols.sort_unstable();
        changed_cols.dedup();

        Ok(Some(changed_cols))
    }

    pub(crate) fn harvest_scc(
        working: &mut working::Working,
        implications: &ImplicationGraph,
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
        let mut changed = Vec::new();
        let mut probe_count = 0_usize;
        if let Some(conflict_col) = analysis.conflict_col {
            if working.entries() < limit
                && let Ok(col_idx) = usize::try_from(conflict_col)
                && working_probe::ProbeMath::is_binary(working.column_view(), col_idx)
            {
                for try_val in [0_i64, 1_i64] {
                    let branch = working_probe::ProbeMath::propagate(
                        &working_probe::WorkingMatrix::new(working),
                        working.column_view(),
                        conflict_col,
                        try_val,
                        working_probe::Limits::Enforced,
                    );
                    let spent = branch.entries();
                    working.charge(spent);
                    if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                        return Ok(None);
                    }
                    if matches!(branch, working_probe::BranchOutcome::Infeasible { .. }) {
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeFix {
                                column: column::Id::new(conflict_col),
                                value: 1 - try_val,
                            }],
                            0,
                        );
                        changed.extend(working.apply(&tx)?);
                        break;
                    }
                }
            }
            return Ok(Some(changed));
        }

        for (col_u32, value) in analysis.forced {
            if working.entries() >= limit || probe_count >= MAX_SCC_PROBES {
                break;
            }
            let Ok(idx) = usize::try_from(col_u32) else {
                continue;
            };
            if working.is_substituted(idx)
                || !working_probe::ProbeMath::is_binary(working.column_view(), idx)
            {
                continue;
            }
            probe_count = probe_count.saturating_add(1);
            let refuted = 1 - value;
            let branch = working_probe::ProbeMath::propagate(
                &working_probe::WorkingMatrix::new(working),
                working.column_view(),
                col_u32,
                refuted,
                working_probe::Limits::Enforced,
            );
            let spent = branch.entries();
            working.charge(spent);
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
                changed.extend(working.apply(&tx)?);
            }
        }

        // Verify each SCC target once with `ProbeMath::propagate(target = 0/1)` so every emitted
        // `ProbedSubstituted` record replays cleanly under `Replay::check`.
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
                if probe_count >= MAX_SCC_PROBES {
                    continue;
                }
                probe_count = probe_count.saturating_add(1);
                let b0 = working_probe::ProbeMath::propagate(
                    &working_probe::WorkingMatrix::new(working),
                    working.column_view(),
                    target_u32,
                    0,
                    working_probe::Limits::Enforced,
                );
                let e0 = b0.entries();
                working.charge(e0);
                if pace.step(tally::Tally::read(e0), e0.max(1)) != job::Verdict::Go {
                    return Ok(None);
                }
                let b1 = working_probe::ProbeMath::propagate(
                    &working_probe::WorkingMatrix::new(working),
                    working.column_view(),
                    target_u32,
                    1,
                    working_probe::Limits::Enforced,
                );
                let e1 = b1.entries();
                working.charge(e1);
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
                    changed.extend(working.apply(&tx)?);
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
                    changed.extend(working.apply(&tx)?);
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
                    changed.extend(working.apply(&tx)?);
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
                changed.extend(working.apply(&tx)?);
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
enum WeightKind {
    Uniform(u128),
    Varied,
}

#[derive(Clone, Debug)]
struct ExtractedSide {
    literals: Vec<Literal>,
    domain: RowDomain,
    weights: WeightKind,
    neg_bin_sum: i128,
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
            remaining_visits: MAX_TOTAL_REACH_VISITS,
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

fn extract_side_clique(
    live: &[(u32, i64)],
    side: i128,
    sense: SideSense,
    columns: working_row::ColumnView<'_>,
) -> Option<ExtractedSide> {
    let rhs = match sense {
        SideSense::Upper => side,
        SideSense::Lower => side.checked_neg()?,
    };
    let mut bin_weights: Vec<(Literal, u128)> = Vec::new();
    let mut non_bin_min = 0_i128;
    let mut neg_bin_sum = 0_i128;
    let mut domain = RowDomain::PureBinary;

    for &(slot, raw_a) in live {
        let a = match sense {
            SideSense::Upper => raw_a,
            SideSense::Lower => raw_a.checked_neg()?,
        };
        let idx = usize::try_from(slot).ok()?;
        let listed = *columns.boxes.get(idx)?;
        let free = open::Open::at(columns.opens, idx);
        if strengthen::RowMath::is_binary(idx, columns.boxes, columns.opens, columns.kinds) {
            let pol = Polarity::from_coeff(i128::from(a));
            let lit = Literal::new(slot, pol)?;
            let w = i128::from(a).unsigned_abs();
            if a < 0 {
                neg_bin_sum = neg_bin_sum.checked_add(i128::try_from(w).ok()?)?;
            }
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
    let cap = rhs.checked_sub(non_bin_min)?.checked_add(neg_bin_sum)?;
    if cap < 0 {
        return None;
    }
    let cap_u128 = u128::try_from(cap).ok()?;

    let first_w = bin_weights.first()?.1;
    let uniform = bin_weights.iter().all(|&(_, w)| w == first_w);
    if uniform {
        if first_w > 0 && cap_u128 / first_w == 1 {
            let mut literals: Vec<Literal> = bin_weights.into_iter().map(|(lit, _)| lit).collect();
            literals.sort_unstable();
            return Some(ExtractedSide {
                literals,
                domain,
                weights: WeightKind::Uniform(first_w),
                neg_bin_sum,
            });
        }
        return None;
    }

    bin_weights.sort_unstable_by_key(|&(lit, w)| (Reverse(w), lit));
    let mut cutoff = 0_usize;
    for idx in 1..bin_weights.len() {
        let prev = bin_weights.get(idx.saturating_sub(1))?.1;
        let curr = bin_weights.get(idx)?.1;
        if prev.saturating_add(curr) > cap_u128 {
            cutoff = idx;
        } else {
            break;
        }
    }
    if cutoff == 0 {
        return None;
    }
    let mut literals: Vec<Literal> = bin_weights
        .into_iter()
        .take(cutoff.saturating_add(1))
        .map(|(lit, _)| lit)
        .collect();
    literals.sort_unstable();

    Some(ExtractedSide {
        literals,
        domain,
        weights: WeightKind::Varied,
        neg_bin_sum,
    })
}

fn pure_at_most_one_literals(
    slice: RowSlice<'_>,
    columns: working_row::ColumnView<'_>,
) -> Option<Vec<Literal>> {
    if slice.terms.len() > MAX_ROW_TERMS {
        return None;
    }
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
    let mut neg_sum = 0_i128;
    let mut max_w = 0_u128;
    let mut weights = Vec::with_capacity(folded.live.len());
    for &(slot, raw_a) in &folded.live {
        let idx = usize::try_from(slot).ok()?;
        if !strengthen::RowMath::is_binary(idx, columns.boxes, columns.opens, columns.kinds) {
            return None;
        }
        let a = match sense {
            SideSense::Upper => raw_a,
            SideSense::Lower => raw_a.checked_neg()?,
        };
        let w = i128::from(a).unsigned_abs();
        if a < 0 {
            neg_sum = neg_sum.checked_add(i128::try_from(w).ok()?)?;
        }
        max_w = max_w.max(w);
        weights.push(w);
        lits.push(Literal::new(slot, Polarity::from_coeff(i128::from(a)))?);
    }
    let cap = rhs.checked_add(neg_sum)?;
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
    pinned: (u32, i64),
    clique: &Clique,
) -> Option<(Option<i128>, Option<i128>)> {
    let (pin_col, pin_val) = pinned;
    let pin_pol = Polarity::from_value(pin_val);
    let pin_lit = pin_pol.and_then(|pol| Literal::new(pin_col, pol));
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

    let mut base_least = 0_i128;
    let mut base_most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;
    let mut clique_terms: Vec<(u32, i64, Literal)> = Vec::new();
    let mut seen_cols: Vec<u32> = Vec::new();

    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        if seen_cols.contains(&slot) {
            return None;
        }
        seen_cols.push(slot);
        let idx = usize::try_from(slot).ok()?;
        let listed = *columns.boxes.get(idx)?;
        let free = open::Open::at(columns.opens, idx);
        if slot == pin_col {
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
        if strengthen::RowMath::is_binary(idx, columns.boxes, columns.opens, columns.kinds)
            && let Some(matched) = find_col_in_clique(clique, slot)
        {
            match pin_effect {
                PinEffect::ForcesZeros => {
                    let forced_val = 1 - matched.polarity().value();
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
            let val0 = i128::from(a) * i128::from(1 - lit.polarity().value());
            let val1 = i128::from(a) * i128::from(lit.polarity().value());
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
    pinned: Option<(u32, i64)>,
) -> PinnedBaseOutcome {
    let mut forced: BTreeMap<u32, i64> = BTreeMap::new();
    if let Some((pin_col, pin_val)) = pinned {
        forced.insert(pin_col, pin_val);
        if let Some(pol) = Polarity::from_value(pin_val)
            && let Some(pin_lit) = Literal::new(pin_col, pol)
        {
            let Ok(pin_idx) = usize::try_from(pin_col) else {
                return PinnedBaseOutcome::Unknown;
            };
            if strengthen::RowMath::is_binary(pin_idx, columns.boxes, columns.opens, columns.kinds)
            {
                for &c_idx in table.by_literal(pin_lit) {
                    let Some(clique) = table.get(c_idx) else {
                        continue;
                    };
                    for &other in &clique.literals {
                        if other == pin_lit {
                            continue;
                        }
                        let val = 1 - other.polarity().value();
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
    }

    let mut base_least = 0_i128;
    let mut base_most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;
    let mut bin_terms = Vec::new();
    for &(slot, a) in terms {
        if a == 0 {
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
        if strengthen::RowMath::is_binary(idx, columns.boxes, columns.opens, columns.kinds) {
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
    forced: &BTreeMap<u32, i64>,
    sense: SideSense,
) -> (Option<i128>, CliqueWitness) {
    let mut acc = match sense {
        SideSense::Upper => base.base_most,
        SideSense::Lower => base.base_least,
    };
    if base.bin_terms.is_empty() {
        return (Some(acc), CliqueWitness::None);
    }

    let mut bin_cols: Vec<(u32, i128)> = Vec::with_capacity(base.bin_terms.len());
    for &(slot, a) in &base.bin_terms {
        match bin_cols.binary_search_by_key(&slot, |(s, _)| *s) {
            Ok(idx) => {
                if let Some(entry) = bin_cols.get_mut(idx) {
                    entry.1 = entry.1.saturating_add(i128::from(a));
                }
            }
            Err(idx) => bin_cols.insert(idx, (slot, i128::from(a))),
        }
    }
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
                overlap_by_clique
                    .entry(c_idx)
                    .or_default()
                    .push((b_idx, gain));
            }
        }
        for all_pol in [Polarity::Negated, Polarity::Positive] {
            if let Some(lit) = Literal::new(slot, all_pol) {
                for &c_idx in table.by_literal(lit) {
                    if table
                        .get(c_idx)
                        .is_some_and(|c| c.kind == CliqueKind::ExactlyOne)
                    {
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
                if let Some(&fval) = forced.get(&lit.column()) {
                    if fval == lit.polarity().value() {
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
                let val0 = coeff * i128::from(1 - lit.polarity().value());
                let val1 = coeff * i128::from(lit.polarity().value());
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

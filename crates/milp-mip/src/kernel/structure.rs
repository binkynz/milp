//! Bipartite structural tables (cliques, generalized upper bounds, binary
//! implications, variable upper bounds, and constraint lock counts) scoped by
//! [`validity::Validity`].

use std::collections::{BTreeMap, BTreeSet};

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::space::{node as space_node, validity};

use crate::kernel::{model, trail};

/// Polarity of a binary literal in structural tables.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinaryPolarity {
    /// Complemented binary variable (`x == 0`).
    Zero,
    /// Uncomplemented binary variable (`x == 1`).
    One,
}

impl BinaryPolarity {
    /// Converts from [`constraint::ActiveOn`].
    #[must_use]
    pub const fn from_active_on(active: constraint::ActiveOn) -> Self {
        match active {
            constraint::ActiveOn::Zero => Self::Zero,
            constraint::ActiveOn::One => Self::One,
        }
    }

    /// Returns the opposite binary polarity.
    #[must_use]
    pub const fn negated(self) -> Self {
        match self {
            Self::Zero => Self::One,
            Self::One => Self::Zero,
        }
    }
}

/// Binary variable literal `(column, polarity)`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BinaryLiteral {
    /// Binary variable column.
    pub column: column::Id,
    /// Binary value required to satisfy this literal.
    pub polarity: BinaryPolarity,
}

impl BinaryLiteral {
    /// Creates a [`BinaryLiteral`].
    #[must_use]
    pub const fn new(column: column::Id, polarity: BinaryPolarity) -> Self {
        Self { column, polarity }
    }

    /// Converts to a kernel [`trail::Literal`].
    #[must_use]
    pub const fn to_trail_literal(self) -> trail::Literal {
        match self.polarity {
            BinaryPolarity::Zero => trail::Literal::upper(self.column, 0),
            BinaryPolarity::One => trail::Literal::lower(self.column, 1),
        }
    }

    /// Returns the complemented literal.
    #[must_use]
    pub const fn negated(self) -> Self {
        Self {
            column: self.column,
            polarity: self.polarity.negated(),
        }
    }
}

/// Cardinality sense of a binary literal clique.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CliqueSense {
    /// At most one literal in the clique takes its positive sense (`sum <= 1`).
    AtMostOne,
    /// Exactly one literal in the clique takes its positive sense (`sum == 1`).
    ExactlyOne,
}

/// Binary literal clique tagged with optional support constraint and [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliqueRecord {
    /// Member binary literals in canonical sorted order.
    pub members: Vec<BinaryLiteral>,
    /// Cardinality sense (`AtMostOne` or `ExactlyOne`).
    pub sense: CliqueSense,
    /// Originating model constraint, if any.
    pub support: Option<constraint::Id>,
    /// Level and search-tree validity scope.
    pub validity: validity::Validity,
}

/// Bipartite index mapping columns to binary cliques.
///
/// The column side is a dense table indexed by column slot and grown on demand, so
/// [`CliqueTable::cliques_of`] is a constant-time lookup. The index is a pure function of
/// the stored records, so equality compares records only.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct CliqueTable {
    records: Vec<CliqueRecord>,
    by_col: Vec<Vec<usize>>,
}

impl PartialEq for CliqueTable {
    fn eq(&self, other: &Self) -> bool {
        self.records == other.records
    }
}

impl Eq for CliqueTable {}

impl CliqueTable {
    /// Creates an empty [`CliqueTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `record` and registers bipartite column links.
    pub fn insert(&mut self, mut record: CliqueRecord) -> usize {
        record.members.sort();
        record.members.dedup();
        let idx = self.records.len();
        for member in &record.members {
            link_column(&mut self.by_col, member.column, idx);
        }
        self.records.push(record);

        idx
    }

    /// All stored clique records.
    #[must_use]
    pub fn records(&self) -> &[CliqueRecord] {
        &self.records
    }

    /// Clique indices incident to `col`.
    #[must_use]
    pub fn cliques_of(&self, col: column::Id) -> &[usize] {
        self.by_col.get(col.slot()).map_or(&[], Vec::as_slice)
    }

    /// Retains cliques satisfying `pred` and rebuilds bipartite column links.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        self.records.retain(|rec| pred(rec.validity));
        self.by_col.clear();
        for (idx, rec) in self.records.iter().enumerate() {
            for member in &rec.members {
                link_column(&mut self.by_col, member.column, idx);
            }
        }
    }
}

/// Appends clique `idx` to the dense incidence list of `col`, growing the table on demand.
fn link_column(by_col: &mut Vec<Vec<usize>>, col: column::Id, idx: usize) {
    let slot = col.slot();
    if slot >= by_col.len()
        && let Some(len) = slot.checked_add(1)
    {
        by_col.resize_with(len, Vec::new);
    }
    if let Some(list) = by_col.get_mut(slot)
        && list.last().copied() != Some(idx)
    {
        list.push(idx);
    }
}

/// Generalized upper bound link pairing a target variable with a binary clique.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GubLink {
    /// Linked variable column.
    pub target: column::Id,
    /// Clique index in [`CliqueTable`].
    pub clique_index: usize,
    /// Support constraint identifier, if known.
    pub support: Option<constraint::Id>,
    /// Validity scope.
    pub validity: validity::Validity,
}

/// Table of generalized upper bound links indexed by target column.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GubTable {
    links: Vec<GubLink>,
}

impl GubTable {
    /// Creates an empty [`GubTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a GUB link record.
    pub fn insert(&mut self, link: GubLink) {
        self.links.push(link);
    }

    /// All stored GUB links.
    #[must_use]
    pub fn links(&self) -> &[GubLink] {
        &self.links
    }

    /// Retains entries matching `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        self.links.retain(|link| pred(link.validity));
    }
}

/// Directed binary-to-bound implication (`trigger => implied`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImplicationEdge {
    /// Condition literal that must hold.
    pub trigger: trail::Literal,
    /// Implied bound literal triggered whenever `trigger` holds.
    pub implied: trail::Literal,
    /// Originating constraint, if any.
    pub support: Option<constraint::Id>,
    /// Level and subtree validity scope.
    pub validity: validity::Validity,
}

/// Binary-to-bound implication graph indexed by `(column, side)` trigger.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImplicationTable {
    edges: Vec<ImplicationEdge>,
    by_trigger_col: BTreeMap<column::Id, Vec<usize>>,
}

impl ImplicationTable {
    /// Creates an empty [`ImplicationTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an implication edge.
    pub fn insert(&mut self, edge: ImplicationEdge) -> usize {
        let idx = self.edges.len();
        self.by_trigger_col
            .entry(edge.trigger.column)
            .or_default()
            .push(idx);
        self.edges.push(edge);

        idx
    }

    /// All stored implication edges.
    #[must_use]
    pub fn edges(&self) -> &[ImplicationEdge] {
        &self.edges
    }

    /// Implication edge indices triggered by tightening `col`.
    #[must_use]
    pub fn edges_of(&self, col: column::Id) -> &[usize] {
        self.by_trigger_col.get(&col).map_or(&[], Vec::as_slice)
    }

    /// Retains edges matching `pred` and rebuilds index lists.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        self.edges.retain(|edge| pred(edge.validity));
        self.by_trigger_col.clear();
        for (idx, edge) in self.edges.iter().enumerate() {
            self.by_trigger_col
                .entry(edge.trigger.column)
                .or_default()
                .push(idx);
        }
    }
}

/// Variable upper bound entry `variable <= factor * binary + offset`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VubEntry {
    /// Target column.
    pub variable: column::Id,
    /// Controlling binary column.
    pub binary: column::Id,
    /// Exact capacity multiplier.
    pub factor: i128,
    /// Constant base offset when `binary == 0`.
    pub offset: i128,
    /// Level and tree validity scope.
    pub validity: validity::Validity,
}

/// Table of variable upper bounds indexed by variable column.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VubTable {
    by_variable: BTreeMap<column::Id, Vec<VubEntry>>,
}

impl VubTable {
    /// Creates an empty [`VubTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a [`VubEntry`].
    pub fn insert(&mut self, entry: VubEntry) {
        self.by_variable
            .entry(entry.variable)
            .or_default()
            .push(entry);
    }

    /// VUB entries bounding `variable`.
    #[must_use]
    pub fn entries_of(&self, variable: column::Id) -> &[VubEntry] {
        self.by_variable.get(&variable).map_or(&[], Vec::as_slice)
    }

    /// Retains entries matching `pred`.
    pub fn retain_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        for list in self.by_variable.values_mut() {
            list.retain(|entry| pred(entry.validity));
        }
        self.by_variable.retain(|_, list| !list.is_empty());
    }
}

/// Upward and downward constraint lock counts for one variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LockCounts {
    /// Constraints resisting decreasing this column.
    pub down: u32,
    /// Constraints resisting increasing this column.
    pub up: u32,
}

/// Per-column constraint lock counts computed globally across linear rows,
/// indicator literals and payloads, and cardinality constraints.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockTable {
    counts: Vec<LockCounts>,
}

impl LockTable {
    /// Creates zeroed lock counts for `num_cols` columns.
    #[must_use]
    pub fn with_cols(num_cols: usize) -> Self {
        Self {
            counts: vec![LockCounts::default(); num_cols],
        }
    }

    /// Returns lock counts for `col`.
    #[must_use]
    pub fn get(&self, col: column::Id) -> LockCounts {
        self.counts.get(col.slot()).copied().unwrap_or_default()
    }

    fn lock_both(&mut self, col: column::Id) {
        if let Some(entry) = self.counts.get_mut(col.slot()) {
            entry.down = entry.down.saturating_add(1);
            entry.up = entry.up.saturating_add(1);
        }
    }

    fn lock_term(&mut self, col: column::Id, coeff: i64, range: milp_core::domain::Range) {
        if coeff == 0 {
            return;
        }
        let (has_lo, has_hi) = range.bounds();
        let Some(entry) = self.counts.get_mut(col.slot()) else {
            return;
        };
        if has_lo.is_some() {
            if coeff > 0 {
                entry.down = entry.down.saturating_add(1);
            } else {
                entry.up = entry.up.saturating_add(1);
            }
        }
        if has_hi.is_some() {
            if coeff > 0 {
                entry.up = entry.up.saturating_add(1);
            } else {
                entry.down = entry.down.saturating_add(1);
            }
        }
    }
}

/// Global structural store combining cliques, GUBs, implications, VUBs, and locks.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Structure {
    /// Binary literal cliques.
    pub cliques: CliqueTable,
    /// Generalized upper bound links.
    pub gubs: GubTable,
    /// Binary-to-bound implications.
    pub implications: ImplicationTable,
    /// Variable upper bound records.
    pub vubs: VubTable,
    /// Per-column constraint lock counts (including indicator payloads).
    pub locks: LockTable,
}

impl Structure {
    /// Creates an empty [`Structure`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Extracts initial cliques, GUBs, implications, VUBs, and global lock counts
    /// (including native indicator literals/payloads and cardinalities) while
    /// pricing extraction operations on `clock`.
    #[must_use]
    pub fn extract_from_model(km: &model::Model, clock: &mut clock::DetClock) -> Self {
        let mut out = Self {
            cliques: CliqueTable::new(),
            gubs: GubTable::new(),
            implications: ImplicationTable::new(),
            vubs: VubTable::new(),
            locks: LockTable::with_cols(km.num_cols()),
        };
        let root_validity = global_validity();
        let cols = km.columns();
        let mut seen_imps: BTreeSet<(
            column::Id,
            domain::Side,
            i64,
            column::Id,
            domain::Side,
            i64,
        )> = BTreeSet::new();

        let base_ops = u64::try_from(km.total_nnz())
            .unwrap_or(u64::MAX)
            .saturating_mul(64)
            .saturating_add(65_536);
        let cap_sub_ticks = clock
            .weights()
            .charge_for(clock::CounterFamily::Detection, base_ops)
            .max(1);
        let mut frame = clock.push_frame_sub_ticks(cap_sub_ticks);
        let clk = frame.clock_mut();

        for (slot, row) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(slot);
            // One op per term: the lock update and the unit-clique scan both touch it.
            clk.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            for term in terms {
                out.locks.lock_term(term.column, term.coeff, row.range);
            }
            if clk.is_frame_expired() {
                continue;
            }
            let is_unit_clique =
                if let Some((sense, members)) = try_extract_unit_clique(terms, row.range, cols) {
                    // Inserting sorts, dedups, and links every member into the column index.
                    let inserted = members.len();
                    let _ = out.cliques.insert(CliqueRecord {
                        members,
                        sense,
                        support: Some(row.id),
                        validity: root_validity,
                    });
                    clk.record(
                        clock::CounterFamily::Detection,
                        u64::try_from(inserted.max(1)).unwrap_or(u64::MAX),
                    );
                    true
                } else {
                    false
                };
            if terms.len() == 2 {
                extract_two_var_vubs_and_implications(
                    TwoVarRowContext {
                        terms,
                        range: row.range,
                        row_id: row.id,
                        cols,
                        is_unit_clique,
                        validity: root_validity,
                    },
                    &mut out,
                    &mut seen_imps,
                );
            }
        }

        // Indicator constraints lock both control literal and every payload term
        // so down/up-lock reductions cannot fix payload columns unsoundly.
        for (slot, ind) in km.indicators().iter().enumerate() {
            let terms = km.indicator_terms(slot);
            clk.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().saturating_add(1)).unwrap_or(u64::MAX),
            );
            out.locks.lock_both(ind.literal);
            for term in terms {
                match ind.mode {
                    constraint::IndicatorMode::If => {
                        out.locks.lock_term(term.column, term.coeff, ind.range);
                    }
                    constraint::IndicatorMode::OnlyIf | constraint::IndicatorMode::Iff | _ => {
                        out.locks.lock_both(term.column);
                    }
                }
            }
            if !clk.is_frame_expired()
                && terms.len() == 1
                && let Some(only) = terms.first()
            {
                let (lo, hi) = ind.range.bounds();
                let trig = trail::Literal::from_indicator(ind.literal, ind.active_on);
                if only.coeff == 1 && ind.mode.includes_if() {
                    if let Some(v) = lo {
                        insert_unique_implication(
                            &mut out.implications,
                            &mut seen_imps,
                            ImplicationEdge {
                                trigger: trig,
                                implied: trail::Literal::lower(only.column, v),
                                support: Some(ind.id),
                                validity: root_validity,
                            },
                        );
                    }
                    if let Some(v) = hi {
                        insert_unique_implication(
                            &mut out.implications,
                            &mut seen_imps,
                            ImplicationEdge {
                                trigger: trig,
                                implied: trail::Literal::upper(only.column, v),
                                support: Some(ind.id),
                                validity: root_validity,
                            },
                        );
                    }
                }
            }
        }

        for (slot, card) in km.cardinalities().iter().enumerate() {
            let cols_slice = km.cardinality_columns(slot);
            clk.record(
                clock::CounterFamily::Detection,
                u64::try_from(cols_slice.len().max(1)).unwrap_or(u64::MAX),
            );
            let card_range = card.sense.to_domain_range(card.rhs);
            for &col in cols_slice {
                out.locks.lock_term(col, 1, card_range);
            }
            if !clk.is_frame_expired()
                && card.rhs == 1
                && matches!(
                    card.sense,
                    constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal
                )
            {
                let members = cols_slice
                    .iter()
                    .map(|&c| BinaryLiteral::new(c, BinaryPolarity::One))
                    .collect::<Vec<_>>();
                let sense = match card.sense {
                    constraint::CardinalitySense::Equal => CliqueSense::ExactlyOne,
                    _ => CliqueSense::AtMostOne,
                };
                if members.len() >= 2 {
                    let inserted = members.len();
                    let _ = out.cliques.insert(CliqueRecord {
                        members,
                        sense,
                        support: Some(card.id),
                        validity: root_validity,
                    });
                    clk.record(
                        clock::CounterFamily::Detection,
                        u64::try_from(inserted).unwrap_or(u64::MAX),
                    );
                }
            }
        }

        // Do not expand all cliques pairwise into `implications` here: `Propagation`
        // handles cliques natively via `cliques_of(col)`, and O(|C|^2) expansion inflates
        // propagation clock work across set-partitioning and assignment models.
        extract_structure_gubs(km, &mut out, root_validity, clk);
        let _ = frame.finish();

        out
    }

    /// Drops facts that no longer hold at lexicographic `level` and `lineage`.
    pub fn retain_for_level(
        &mut self,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
    ) {
        let pred = |v| is_valid_at(v, level, lineage);
        self.cliques.retain_with(pred);
        self.gubs.retain_with(pred);
        self.implications.retain_with(pred);
        self.vubs.retain_with(pred);
    }
}

/// Returns universal root [`validity::Validity`] (`AllLevels`, `Global`).
#[must_use]
pub fn global_validity() -> validity::Validity {
    validity::Validity::below(space_node::NodeId::new(0, 0)).unscoped()
}

/// Returns `true` iff `v` holds at lexicographic `level` and search `lineage`.
#[must_use]
pub fn is_valid_at(
    v: validity::Validity,
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> bool {
    if !v.reach().holds_at(level) {
        return false;
    }

    match v.region() {
        validity::Region::Global => true,
        validity::Region::Below(node) => lineage.is_some_and(|lin| lin.holds(node)),
    }
}

fn insert_unique_implication(
    table: &mut ImplicationTable,
    seen: &mut BTreeSet<(column::Id, domain::Side, i64, column::Id, domain::Side, i64)>,
    edge: ImplicationEdge,
) {
    if edge.trigger.column == edge.implied.column {
        return;
    }
    let key = (
        edge.trigger.column,
        edge.trigger.side,
        edge.trigger.value,
        edge.implied.column,
        edge.implied.side,
        edge.implied.value,
    );
    if seen.insert(key) {
        let _ = table.insert(edge);
    }
}

fn floor_div_i128(num: i128, den: i128) -> Option<i128> {
    if den == 0 {
        return None;
    }
    if den > 0 {
        num.checked_div_euclid(den)
    } else {
        num.checked_neg()?.checked_div_euclid(den.checked_neg()?)
    }
}

fn ceil_div_i128(num: i128, den: i128) -> Option<i128> {
    if den == 0 {
        return None;
    }
    if den > 0 {
        num.checked_neg()?.checked_div_euclid(den)?.checked_neg()
    } else {
        num.checked_div_euclid(den.checked_neg()?)?.checked_neg()
    }
}

fn try_extract_unit_clique(
    terms: &[model::CsrTerm],
    range: domain::Range,
    cols: &[model::ColumnSpec],
) -> Option<(CliqueSense, Vec<BinaryLiteral>)> {
    if terms.len() < 2 {
        return None;
    }

    // First scan all +/-1 binary coefficients before testing RHS against `1 - |N|` or `|P| - 1`.
    let mut pos_count = 0_i64;
    let mut neg_count = 0_i64;
    let mut members = Vec::with_capacity(terms.len());
    for term in terms {
        let spec = cols.get(term.column.slot())?;
        if !spec.binary {
            return None;
        }
        if term.coeff == 1 {
            pos_count = pos_count.checked_add(1)?;
            members.push(BinaryLiteral::new(term.column, BinaryPolarity::One));
        } else if term.coeff == -1 {
            neg_count = neg_count.checked_add(1)?;
            members.push(BinaryLiteral::new(term.column, BinaryPolarity::Zero));
        } else {
            return None;
        }
    }

    let (lo, hi) = range.bounds();
    // Upper-side clique: `sum_{i in P} x_i - sum_{j in N} x_j <= 1 - |N|`.
    if let Some(rhs_hi) = 1_i64.checked_sub(neg_count)
        && hi == Some(rhs_hi)
    {
        let sense = if lo == Some(rhs_hi) {
            CliqueSense::ExactlyOne
        } else {
            CliqueSense::AtMostOne
        };
        return Some((sense, members));
    }

    // Lower-side clique: `sum_{i in P} x_i - sum_{j in N} x_j >= |P| - 1`
    // <=> `sum_{i in P} (1 - x_i) + sum_{j in N} x_j <= 1`.
    if let Some(rhs_lo) = pos_count.checked_sub(1)
        && lo == Some(rhs_lo)
    {
        let sense = if hi == Some(rhs_lo) {
            CliqueSense::ExactlyOne
        } else {
            CliqueSense::AtMostOne
        };
        for m in &mut members {
            *m = m.negated();
        }
        return Some((sense, members));
    }

    None
}

struct TwoVarRowContext<'a> {
    terms: &'a [model::CsrTerm],
    range: domain::Range,
    row_id: constraint::Id,
    cols: &'a [model::ColumnSpec],
    is_unit_clique: bool,
    validity: validity::Validity,
}

fn extract_two_var_vubs_and_implications(
    ctx: TwoVarRowContext<'_>,
    out: &mut Structure,
    seen_imps: &mut BTreeSet<(column::Id, domain::Side, i64, column::Id, domain::Side, i64)>,
) {
    let (Some(t0), Some(t1)) = (ctx.terms.first(), ctx.terms.get(1)) else {
        return;
    };
    if t0.column == t1.column || t0.coeff == 0 || t1.coeff == 0 {
        return;
    }
    let b0 = ctx.cols.get(t0.column.slot()).is_some_and(|c| c.binary);
    let b1 = ctx.cols.get(t1.column.slot()).is_some_and(|c| c.binary);
    if !b0 && !b1 {
        return;
    }

    if ctx.is_unit_clique {
        // Unit cliques are already tracked in `out.cliques` and handled directly
        // by propagation without duplicating binary edges.
        return;
    }

    let pairs: [(model::CsrTerm, model::CsrTerm); 2] = if b0 && b1 {
        [(*t0, *t1), (*t1, *t0)]
    } else if b0 {
        [(*t0, *t1), (*t0, *t1)]
    } else {
        [(*t1, *t0), (*t1, *t0)]
    };
    let pair_count = if b0 && b1 { 2_usize } else { 1_usize };
    let (lo, hi) = ctx.range.bounds();

    for &(bin_term, var_term) in pairs.iter().take(pair_count) {
        let Some(var_spec) = ctx.cols.get(var_term.column.slot()) else {
            continue;
        };
        let is_int = var_spec.integrality == column::Integrality::Integer;

        let extracted_vub = if let Some(vub) =
            try_extract_vub_pair(bin_term, var_term, (lo, hi), is_int, ctx.validity)
        {
            out.vubs.insert(vub);
            true
        } else {
            false
        };
        if extracted_vub && (!b0 || !b1) {
            // Pure non-binary VUB rows are already stored in `out.vubs` and linear propagation;
            // skip emitting weaker `out.implications` copies that would double-count in cuts.
            continue;
        }

        // Emit VLB and non-unit binary-binary implication edges for `bin = 0` and `bin = 1`.
        let a_bin = i128::from(bin_term.coeff);
        let a_var = i128::from(var_term.coeff);
        for bin_val in [0_i64, 1_i64] {
            let Some(shift) = a_bin.checked_mul(i128::from(bin_val)) else {
                continue;
            };
            let rem_lo = lo.map(i128::from).and_then(|l| l.checked_sub(shift));
            let rem_hi = hi.map(i128::from).and_then(|h| h.checked_sub(shift));
            let trigger = if bin_val == 1 {
                trail::Literal::lower(bin_term.column, 1)
            } else {
                trail::Literal::upper(bin_term.column, 0)
            };

            let lb_num = if a_var > 0 { rem_lo } else { rem_hi };
            if let Some(num) = lb_num
                && let Some(raw_lb) = if is_int {
                    ceil_div_i128(num, a_var)
                } else {
                    floor_div_i128(num, a_var)
                }
                && domain::Bounds::admits(raw_lb)
                && let Ok(val) = i64::try_from(raw_lb)
                && var_spec.lower.finite().is_none_or(|cur_lo| val > cur_lo)
            {
                insert_unique_implication(
                    &mut out.implications,
                    seen_imps,
                    ImplicationEdge {
                        trigger,
                        implied: trail::Literal::lower(var_term.column, val),
                        support: Some(ctx.row_id),
                        validity: ctx.validity,
                    },
                );
            }

            let ub_num = if a_var > 0 { rem_hi } else { rem_lo };
            if let Some(num) = ub_num
                && let Some(raw_ub) = if is_int {
                    floor_div_i128(num, a_var)
                } else {
                    ceil_div_i128(num, a_var)
                }
                && domain::Bounds::admits(raw_ub)
                && let Ok(val) = i64::try_from(raw_ub)
                && var_spec.upper.finite().is_none_or(|cur_hi| val < cur_hi)
            {
                insert_unique_implication(
                    &mut out.implications,
                    seen_imps,
                    ImplicationEdge {
                        trigger,
                        implied: trail::Literal::upper(var_term.column, val),
                        support: Some(ctx.row_id),
                        validity: ctx.validity,
                    },
                );
            }
        }
    }
}

fn try_extract_vub_pair(
    bin_term: model::CsrTerm,
    var_term: model::CsrTerm,
    (lo, hi): (Option<i64>, Option<i64>),
    var_is_int: bool,
    validity: validity::Validity,
) -> Option<VubEntry> {
    let a_bin = i128::from(bin_term.coeff);
    let a_var = i128::from(var_term.coeff);
    let (rhs0, eff_a_bin, pos_var) = if a_var > 0 {
        (hi.map(i128::from)?, a_bin, a_var)
    } else if a_var < 0 {
        (
            lo.map(i128::from)?.checked_neg()?,
            a_bin.checked_neg()?,
            a_var.checked_neg()?,
        )
    } else {
        return None;
    };
    let rhs1 = rhs0.checked_sub(eff_a_bin)?;
    let (u0, u1) = if var_is_int {
        (
            floor_div_i128(rhs0, pos_var)?,
            floor_div_i128(rhs1, pos_var)?,
        )
    } else {
        (ceil_div_i128(rhs0, pos_var)?, ceil_div_i128(rhs1, pos_var)?)
    };
    let factor = u1.checked_sub(u0)?;
    if factor == 0 {
        return None;
    }

    Some(VubEntry {
        variable: var_term.column,
        binary: bin_term.column,
        factor,
        offset: u0,
        validity,
    })
}

fn extract_structure_gubs(
    km: &model::Model,
    out: &mut Structure,
    validity: validity::Validity,
    clock: &mut clock::DetClock,
) {
    if out.cliques.records().is_empty() || clock.is_frame_expired() {
        return;
    }

    let mut seen_gubs: BTreeSet<(column::Id, usize)> = BTreeSet::new();
    for (c_idx, rec) in out.cliques.records().iter().enumerate() {
        if clock.is_frame_expired() {
            return;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        if rec.sense == CliqueSense::ExactlyOne
            && let Some(first) = rec.members.first()
            && seen_gubs.insert((first.column, c_idx))
        {
            out.gubs.insert(GubLink {
                target: first.column,
                clique_index: c_idx,
                support: rec.support,
                validity: rec.validity,
            });
        }
    }

    let cols = km.columns();
    let mut bin_terms: Vec<model::CsrTerm> = Vec::new();
    let mut non_bin: Vec<model::CsrTerm> = Vec::new();
    let mut gub_scratch = WeightedGubScratch::default();

    for (slot, row) in km.linear_rows().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let terms = km.linear_terms(slot);
        if terms.len() < 3 {
            clock.record(clock::CounterFamily::Detection, 1);
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        bin_terms.clear();
        non_bin.clear();
        for &t in terms {
            if t.coeff == 0 {
                continue;
            }
            let Some(spec) = cols.get(t.column.slot()) else {
                continue;
            };
            if let (Some(lo), Some(hi)) = (spec.lower.finite(), spec.upper.finite())
                && lo == hi
            {
                continue;
            }
            if spec.binary {
                bin_terms.push(t);
            } else {
                non_bin.push(t);
            }
        }
        if non_bin.len() > 1 || bin_terms.len().saturating_add(non_bin.len()) < 3 {
            continue;
        }

        if let [only_nb] = non_bin.as_slice() {
            if bin_terms.len() >= 2
                && let Some(c_idx) =
                    find_covering_clique(row.id, only_nb.column, &bin_terms, &out.cliques, clock)
                && seen_gubs.insert((only_nb.column, c_idx))
            {
                out.gubs.insert(GubLink {
                    target: only_nb.column,
                    clique_index: c_idx,
                    support: Some(row.id),
                    validity,
                });
            }
        } else if bin_terms.len() >= 3 {
            let (lo, hi) = row.range.bounds();
            let is_weighted_or_eq =
                bin_terms.iter().any(|t| t.coeff.unsigned_abs() != 1) || (lo.is_some() && lo == hi);
            if !is_weighted_or_eq {
                continue;
            }
            if let Some((target, c_idx)) =
                find_weighted_gub(row.id, &bin_terms, &out.cliques, &mut gub_scratch, clock)
                && seen_gubs.insert((target, c_idx))
            {
                out.gubs.insert(GubLink {
                    target,
                    clique_index: c_idx,
                    support: Some(row.id),
                    validity,
                });
            }
        }
    }
}

/// Reusable per-row buffers for [`find_weighted_gub`].
#[derive(Default)]
struct WeightedGubScratch {
    /// Clique degree of each binary term, in row order.
    degrees: Vec<usize>,
    /// Binary terms as `(column, term index)` sorted by column.
    sorted_terms: Vec<(column::Id, usize)>,
    /// Per-clique verdict from [`sole_uncovered_term`], memoized for the current row.
    sole_uncovered: BTreeMap<usize, Option<usize>>,
    /// Best covering clique per target term index.
    per_target: BTreeMap<usize, CoverChoice>,
}

/// Preference of a clique covering a target's remaining terms, compared field by field.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CoverRank {
    exactly_one: bool,
    /// Holds exactly the remaining terms.
    tight: bool,
    /// `usize::MAX - members`: smaller cliques rank higher.
    shortness: usize,
    row_supported: bool,
}

/// Covering clique chosen for one target: the best rank, then the lowest clique index.
#[derive(Clone, Copy)]
struct CoverChoice {
    rank: CoverRank,
    clique: usize,
}

impl CoverChoice {
    fn beats(self, other: Self) -> bool {
        self.rank > other.rank || (self.rank == other.rank && self.clique < other.clique)
    }
}

/// Selects the best `(target, clique)` GUB link for a weighted or equality row whose
/// terms are all binary.
///
/// Every binary term is a candidate target whose remaining terms must be covered by a
/// clique not supported by this row. Such a clique contains the row's rarest column
/// unless the target is that column (then the second rarest), and it covers the
/// remaining terms of exactly one target: the only term whose column it misses. One
/// sorted merge per clique of those two columns therefore finds every covering pair,
/// so the cost is the visited cliques plus one row sort, not a scan per target.
fn find_weighted_gub(
    row_id: constraint::Id,
    bin_terms: &[model::CsrTerm],
    cliques: &CliqueTable,
    scratch: &mut WeightedGubScratch,
    clock: &mut clock::DetClock,
) -> Option<(column::Id, usize)> {
    let rest_len = bin_terms.len().saturating_sub(1);
    if rest_len < 2 || clock.is_frame_expired() {
        return None;
    }
    let row_ops = u64::try_from(bin_terms.len().div_ceil(8).max(1)).unwrap_or(1);
    clock.record(clock::CounterFamily::Detection, row_ops);

    scratch.degrees.clear();
    scratch
        .degrees
        .extend(bin_terms.iter().map(|t| cliques.cliques_of(t.column).len()));
    let mut zero_count = 0_usize;
    let mut rarest: Option<(usize, usize)> = None;
    for (i, &cnt) in scratch.degrees.iter().enumerate() {
        if cnt == 0 {
            zero_count = zero_count.saturating_add(1);
        }
        if rarest.is_none_or(|(_, best_cnt)| cnt < best_cnt) {
            rarest = Some((i, cnt));
        }
    }
    let (rarest_idx, _) = rarest?;
    let mut runner_up: Option<(usize, usize)> = None;
    for (i, &cnt) in scratch.degrees.iter().enumerate() {
        if i != rarest_idx && runner_up.is_none_or(|(_, best_cnt)| cnt < best_cnt) {
            runner_up = Some((i, cnt));
        }
    }
    // A zero-degree term must be the target; two of them leave no coverable target.
    if zero_count > 1 {
        return None;
    }
    let only_rarest = zero_count == 1;

    clock.record(clock::CounterFamily::Detection, row_ops);
    scratch.sorted_terms.clear();
    scratch.sorted_terms.extend(
        bin_terms
            .iter()
            .enumerate()
            .map(|(i, term)| (term.column, i)),
    );
    scratch.sorted_terms.sort_unstable();
    scratch.sole_uncovered.clear();
    scratch.per_target.clear();

    // Cliques of the rarest column cover every other target; cliques of the runner-up
    // cover the rarest term itself.
    let passes = [
        (bin_terms.get(rarest_idx), None),
        (
            runner_up.and_then(|(i, _)| bin_terms.get(i)),
            Some(rarest_idx),
        ),
    ];
    for (pivot, required) in passes {
        let Some(pivot) = pivot else {
            continue;
        };
        if only_rarest && required.is_none() {
            continue;
        }
        for &c_idx in cliques.cliques_of(pivot.column) {
            if clock.is_frame_expired() {
                break;
            }
            let Some(rec) = cliques.records().get(c_idx) else {
                continue;
            };
            if rec.support == Some(row_id) || rec.members.len() < rest_len {
                clock.record(clock::CounterFamily::Detection, 1);
                continue;
            }
            let verdict = if let Some(&v) = scratch.sole_uncovered.get(&c_idx) {
                clock.record(clock::CounterFamily::Detection, 1);
                v
            } else {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(
                        rec.members
                            .len()
                            .saturating_add(rest_len)
                            .div_ceil(8)
                            .max(1),
                    )
                    .unwrap_or(1),
                );
                let v = sole_uncovered_term(rec, &scratch.sorted_terms);
                scratch.sole_uncovered.insert(c_idx, v);
                v
            };
            let Some(target_idx) = verdict else {
                continue;
            };
            let covers = match required {
                Some(req) => target_idx == req,
                None => target_idx != rarest_idx,
            };
            if !covers {
                continue;
            }
            let choice = CoverChoice {
                rank: CoverRank {
                    exactly_one: rec.sense == CliqueSense::ExactlyOne,
                    tight: rec.members.len() == rest_len,
                    shortness: usize::MAX.saturating_sub(rec.members.len()),
                    row_supported: rec.support.is_some(),
                },
                clique: c_idx,
            };
            let slot = scratch.per_target.entry(target_idx).or_insert(choice);
            if choice.beats(*slot) {
                *slot = choice;
            }
        }
    }

    let mut best: Option<(bool, bool, usize, u64, column::Id, usize)> = None;
    for (&target_idx, &CoverChoice { clique: c_idx, .. }) in &scratch.per_target {
        let (Some(t), Some(rec)) = (bin_terms.get(target_idx), cliques.records().get(c_idx)) else {
            continue;
        };
        let key = (
            rec.sense == CliqueSense::ExactlyOne,
            rec.members.len() == rest_len,
            usize::MAX.saturating_sub(rec.members.len()),
            t.coeff.unsigned_abs(),
            t.column,
            c_idx,
        );
        let better = best.is_none_or(|b| {
            (key.0, key.1, key.2, key.3) > (b.0, b.1, b.2, b.3)
                || ((key.0, key.1, key.2, key.3) == (b.0, b.1, b.2, b.3)
                    && (key.5, key.4) < (b.5, b.4))
        });
        if better {
            best = Some(key);
        }
    }

    best.map(|(_, _, _, _, target, c_idx)| (target, c_idx))
}

/// Returns the index of the only term in `sorted_terms` whose column `rec` misses, or
/// `None` when `rec` repeats a column (both polarities of one variable) or misses zero
/// or several terms.
///
/// `sorted_terms` is `(column, term index)` sorted by column, and `rec.members` is in
/// canonical sorted order (columns non-decreasing), so a single merge decides coverage.
fn sole_uncovered_term(rec: &CliqueRecord, sorted_terms: &[(column::Id, usize)]) -> Option<usize> {
    if rec
        .members
        .iter()
        .zip(rec.members.iter().skip(1))
        .any(|(a, b)| a.column == b.column)
    {
        return None;
    }
    let mut members = rec.members.iter().map(|m| m.column).peekable();
    let mut sole: Option<usize> = None;
    let mut uncovered = 0_usize;
    for &(col, idx) in sorted_terms {
        while members.next_if(|&m| m < col).is_some() {}
        if members.peek() != Some(&col) {
            uncovered = uncovered.saturating_add(1);
            if uncovered > 1 {
                return None;
            }
            sole = Some(idx);
        }
    }
    sole
}

/// Best clique holding every column of `bin_terms` but not `target`, no column twice, and not
/// supported by `row_id`. Members are sorted, so membership is a binary search and a repeated
/// column sits in adjacent slots.
fn find_covering_clique(
    row_id: constraint::Id,
    target: column::Id,
    bin_terms: &[model::CsrTerm],
    cliques: &CliqueTable,
    clock: &mut clock::DetClock,
) -> Option<usize> {
    if bin_terms.len() < 2 || clock.is_frame_expired() {
        return None;
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(bin_terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut rarest: Option<(column::Id, usize)> = None;
    for t in bin_terms {
        let cnt = cliques.cliques_of(t.column).len();
        if cnt == 0 {
            return None;
        }
        if rarest.is_none_or(|(_, best_cnt)| cnt < best_cnt) {
            rarest = Some((t.column, cnt));
        }
    }
    let (rarest_col, _) = rarest?;

    let mut best: Option<(bool, bool, usize, bool, usize)> = None;
    for &c_idx in cliques.cliques_of(rarest_col) {
        if clock.is_frame_expired() {
            break;
        }
        let Some(rec) = cliques.records().get(c_idx) else {
            continue;
        };
        if rec.support == Some(row_id) || rec.members.len() < bin_terms.len() {
            clock.record(clock::CounterFamily::Detection, 1);
            continue;
        }
        let probes = bin_terms.len().saturating_add(1);
        let search = probes.saturating_mul(
            usize::try_from(usize::BITS.saturating_sub(rec.members.len().leading_zeros()))
                .unwrap_or(usize::MAX),
        );
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(rec.members.len().saturating_add(search).div_ceil(8).max(1)).unwrap_or(1),
        );
        let holds = |col: column::Id| rec.members.binary_search_by_key(&col, |m| m.column).is_ok();
        if holds(target)
            || rec
                .members
                .iter()
                .zip(rec.members.iter().skip(1))
                .any(|(a, b)| a.column == b.column)
            || !bin_terms.iter().all(|t| holds(t.column))
        {
            continue;
        }
        let key = (
            rec.sense == CliqueSense::ExactlyOne,
            rec.members.len() == bin_terms.len(),
            usize::MAX.saturating_sub(rec.members.len()),
            rec.support.is_some(),
            c_idx,
        );
        let better = best.is_none_or(|b| {
            (key.0, key.1, key.2, key.3) > (b.0, b.1, b.2, b.3)
                || ((key.0, key.1, key.2, key.3) == (b.0, b.1, b.2, b.3) && key.4 < b.4)
        });
        if better {
            best = Some(key);
        }
    }

    best.map(|(_, _, _, _, c_idx)| c_idx)
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};

    use crate::kernel::{model, structure, trail};

    #[test]
    fn extract_locks_indicator_payload_columns_and_card_cliques() {
        let mut mb = builder::Builder::new();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let y = mb.add_integer(0, 10).unwrap();

        mb.add_indicator_domain(
            b0,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(y, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_cardinality(
            vec![b0, b1],
            constraint::CardinalitySense::Equal,
            1,
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        assert!(clk.spent_sub_ticks() > 0);
        // Indicator payload term `(y, 1) >= 2` locks `y` downward and binary `b0` both ways.
        assert!(st.locks.get(y).down >= 1);
        assert!(st.locks.get(b0).down >= 1 && st.locks.get(b0).up >= 1);
        // Cardinality Equal(1) over {b0, b1} registers an ExactlyOne clique and SOS1 GUB.
        assert_eq!(st.cliques.records().len(), 1);
        assert_eq!(
            st.cliques.records().first().map(|c| c.sense),
            Some(structure::CliqueSense::ExactlyOne)
        );
        assert_eq!(st.gubs.links().len(), 1);
        // Unit indicator payload `b0 == 1 => y >= 2` and clique edges are registered.
        assert!(st.implications.edges().iter().any(|e| {
            e.trigger == trail::Literal::lower(b0, 1) && e.implied == trail::Literal::lower(y, 2)
        }));
    }

    #[test]
    fn extract_populates_vubs_from_two_var_binary_coupled_rows() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut mb = builder::Builder::new();
        let y0 = mb.add_binary().unwrap();
        let y1 = mb.add_binary().unwrap();
        let x0 = mb.add_continuous(0, 1000).unwrap();
        let x1 = mb.add_continuous(0, 1000).unwrap();
        let x2 = mb.add_integer(0, 50).unwrap();

        // x0 - 250*y0 <= 0  =>  x0 <= 250*y0 + 0
        mb.add_linear_domain(vec![(x0, 1), (y0, -250)], domain::Range::AtMost(0), tag(0))
            .unwrap();
        // -2*x1 + 100*y1 >= -40  =>  x1 <= 50*y1 + 20
        mb.add_linear_domain(
            vec![(x1, -2), (y1, 100)],
            domain::Range::AtLeast(-40),
            tag(1),
        )
        .unwrap();
        // x2 + 20*y0 <= 20  =>  x2 <= -20*y0 + 20
        mb.add_linear_domain(vec![(x2, 1), (y0, 20)], domain::Range::AtMost(20), tag(2))
            .unwrap();
        // Pure binary clique y0 + y1 <= 1 must NOT pollute Structure::vubs.
        mb.add_linear_domain(vec![(y0, 1), (y1, 1)], domain::Range::AtMost(1), tag(3))
            .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(y0, 1), (y1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();

        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);

        assert!(st.vubs.entries_of(y0).is_empty());
        assert!(st.vubs.entries_of(y1).is_empty());

        let e0 = st.vubs.entries_of(x0);
        assert_eq!(e0.len(), 1);
        assert_eq!(
            e0.first().map(|v| (v.binary, v.factor, v.offset)),
            Some((y0, 250, 0))
        );

        let e1 = st.vubs.entries_of(x1);
        assert_eq!(e1.len(), 1);
        assert_eq!(
            e1.first().map(|v| (v.binary, v.factor, v.offset)),
            Some((y1, 50, 20))
        );

        let e2 = st.vubs.entries_of(x2);
        assert_eq!(e2.len(), 1);
        assert_eq!(
            e2.first().map(|v| (v.binary, v.factor, v.offset)),
            Some((y0, -20, 20))
        );
    }

    #[test]
    fn extract_handles_negated_and_lower_cliques_nondivisible_vubs_vlbs_and_gubs() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut mb = builder::Builder::new();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let b2 = mb.add_binary().unwrap();
        let y_assign = mb.add_binary().unwrap();
        let x_int = mb.add_integer(0, 100).unwrap();
        let x_cont = mb.add_continuous(0, 100).unwrap();
        let z_epi = mb.add_continuous(0, 1_000).unwrap();

        // Mixed-polarity clique: b0 - b1 <= 0 (AtMostOne over {b0=1, b1=0}).
        mb.add_linear_domain(vec![(b0, 1), (b1, -1)], domain::Range::AtMost(0), tag(0))
            .unwrap();
        // Lower-side ExactlyOne clique: b0 + b1 + b2 == 2 (ExactlyOne over {b0=0, b1=0, b2=0}).
        mb.add_linear_domain(
            vec![(b0, 1), (b1, 1), (b2, 1)],
            domain::Range::Equal(2),
            tag(1),
        )
        .unwrap();
        // Non-divisible integer VUB: 2*x_int - 3*b0 <= 1 => x_int <= 2*b0 + 0.
        mb.add_linear_domain(vec![(x_int, 2), (b0, -3)], domain::Range::AtMost(1), tag(2))
            .unwrap();
        // Non-divisible continuous VUB: 2*x_cont - 3*b0 <= 1 => x_cont <= 1*b0 + 1 (outer-rounded).
        mb.add_linear_domain(
            vec![(x_cont, 2), (b0, -3)],
            domain::Range::AtMost(1),
            tag(3),
        )
        .unwrap();
        // VLB: x_int - 10*b1 >= 5 => b1=0 => x_int >= 5, b1=1 => x_int >= 15.
        mb.add_linear_domain(
            vec![(x_int, 1), (b1, -10)],
            domain::Range::AtLeast(5),
            tag(4),
        )
        .unwrap();
        // Non-unit binary-binary VUB: 2*y_assign - 2*b2 <= 0 => y_assign <= 1*b2 + 0.
        mb.add_linear_domain(
            vec![(y_assign, 2), (b2, -2)],
            domain::Range::AtMost(0),
            tag(5),
        )
        .unwrap();
        // Epigraph GUB row over {b0, b1, b2}: z_epi - 12*b0 - 18*b1 >= 0.
        mb.add_linear_domain(
            vec![(z_epi, 1), (b0, -12), (b1, -18)],
            domain::Range::AtLeast(0),
            tag(6),
        )
        .unwrap();
        // All-binary weighted GUB row: 4*y_assign - 2*b0 - 3*b1 == 0.
        mb.add_linear_domain(
            vec![(y_assign, 4), (b0, -2), (b1, -3)],
            domain::Range::Equal(0),
            tag(7),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(z_epi, 1), (x_int, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();

        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);

        assert!(st.cliques.records().iter().any(|c| {
            c.sense == structure::CliqueSense::AtMostOne
                && c.members.len() == 2
                && c.members.contains(&structure::BinaryLiteral::new(
                    b0,
                    structure::BinaryPolarity::One,
                ))
                && c.members.contains(&structure::BinaryLiteral::new(
                    b1,
                    structure::BinaryPolarity::Zero,
                ))
        }));
        assert!(st.cliques.records().iter().any(|c| {
            c.sense == structure::CliqueSense::ExactlyOne
                && c.members.len() == 3
                && c.members
                    .iter()
                    .all(|m| m.polarity == structure::BinaryPolarity::Zero)
        }));
        assert_eq!(
            st.vubs
                .entries_of(x_int)
                .first()
                .map(|v| (v.factor, v.offset)),
            Some((2, 0))
        );
        assert_eq!(
            st.vubs
                .entries_of(x_cont)
                .first()
                .map(|v| (v.factor, v.offset)),
            Some((1, 1))
        );
        assert_eq!(
            st.vubs
                .entries_of(y_assign)
                .first()
                .map(|v| (v.binary, v.factor, v.offset)),
            Some((b2, 1, 0))
        );
        assert!(st.implications.edges().iter().any(|e| {
            e.trigger == trail::Literal::lower(b1, 1)
                && e.implied == trail::Literal::lower(x_int, 15)
        }));
        assert!(st.gubs.links().iter().any(|g| g.target == z_epi));
        assert!(st.gubs.links().iter().any(|g| g.target == y_assign));
    }

    #[test]
    fn extract_gubs_continuous_across_row_len_255_256_257_and_det_clock_bounded() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));

        for row_len in [255_usize, 256, 257, 300] {
            let n_bins = row_len - 1;
            let mut mb = builder::Builder::new();
            let mut bins = Vec::with_capacity(n_bins);
            for _ in 0..n_bins {
                bins.push(mb.add_binary().unwrap());
            }
            let z_epi = mb.add_continuous(0, 100_000).unwrap();
            let y_assign = mb.add_binary().unwrap();

            // ExactlyOne clique over `bins`.
            mb.add_cardinality(bins.clone(), constraint::CardinalitySense::Equal, 1, tag(0))
                .unwrap();

            // Epigraph GUB row with exact length `row_len` = `n_bins + 1`.
            let mut epi_terms = Vec::with_capacity(row_len);
            epi_terms.push((z_epi, 1));
            for (idx, &b) in bins.iter().enumerate() {
                let coeff = i64::try_from(idx + 2).unwrap();
                epi_terms.push((b, -coeff));
            }
            mb.add_linear_domain(epi_terms, domain::Range::AtLeast(0), tag(1))
                .unwrap();

            // All-binary weighted equality GUB row with exact length `row_len` = `n_bins + 1`.
            let mut bin_row_terms = Vec::with_capacity(row_len);
            let target_coeff = i64::try_from(row_len * 2).unwrap();
            bin_row_terms.push((y_assign, target_coeff));
            for (idx, &b) in bins.iter().enumerate() {
                let coeff = i64::try_from(idx + 1).unwrap();
                bin_row_terms.push((b, -coeff));
            }
            mb.add_linear_domain(bin_row_terms, domain::Range::Equal(0), tag(2))
                .unwrap();

            mb.add_level(
                objective::Sense::Minimize,
                vec![(z_epi, 1), (y_assign, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = model::Model::from_problem(&prob).unwrap();

            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            assert!(
                st.gubs.links().iter().any(|g| g.target == z_epi),
                "expected epigraph GUB for row_len={row_len}"
            );
            assert!(
                st.gubs.links().iter().any(|g| g.target == y_assign),
                "expected all-binary GUB for row_len={row_len}"
            );
            assert!(clk.spent_sub_ticks() > 0);
        }

        // Tight enclosing DetClock frame cleanly bounds quadratic GUB scan while preserving locks.
        let mut mb = builder::Builder::new();
        let n_bins = 320_usize;
        let mut bins = Vec::with_capacity(n_bins);
        for _ in 0..n_bins {
            bins.push(mb.add_binary().unwrap());
        }
        let y_assign = mb.add_binary().unwrap();
        mb.add_cardinality(bins.clone(), constraint::CardinalitySense::Equal, 1, tag(0))
            .unwrap();
        let mut terms = Vec::with_capacity(n_bins + 1);
        terms.push((y_assign, 1_000));
        for (idx, &b) in bins.iter().enumerate() {
            terms.push((b, -i64::try_from(idx + 1).unwrap()));
        }
        mb.add_linear_domain(terms, domain::Range::Equal(0), tag(1))
            .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(y_assign, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let tight_cap = clk
            .weights()
            .charge_for(clock::CounterFamily::Detection, 128);
        let st = {
            let mut frame = clk.push_frame_sub_ticks(tight_cap);
            let extracted = structure::Structure::extract_from_model(&km, frame.clock_mut());
            let _ = frame.finish();
            extracted
        };
        assert!(st.locks.get(y_assign).down >= 1 && st.locks.get(y_assign).up >= 1);
    }

    /// Per-target reference search: rebuilds the remaining terms for every target and
    /// scans for a covering clique from scratch.
    fn reference_weighted_gub(
        row_id: constraint::Id,
        bin_terms: &[model::CsrTerm],
        cliques: &structure::CliqueTable,
        clock: &mut clock::DetClock,
    ) -> Option<(column::Id, usize)> {
        let mut target_order: Vec<(usize, u64, column::Id)> = bin_terms
            .iter()
            .enumerate()
            .map(|(i, t)| (i, t.coeff.unsigned_abs(), t.column))
            .collect();
        target_order.sort_by(|l, r| r.1.cmp(&l.1).then_with(|| l.2.cmp(&r.2)));
        let mut rest: Vec<model::CsrTerm> = Vec::new();
        let mut best: Option<(bool, bool, usize, u64, column::Id, usize)> = None;
        for &(skip_idx, _, _) in &target_order {
            if clock.is_frame_expired() {
                break;
            }
            let Some(&t) = bin_terms.get(skip_idx) else {
                continue;
            };
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(bin_terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            rest.clear();
            for (i, &other) in bin_terms.iter().enumerate() {
                if i != skip_idx {
                    rest.push(other);
                }
            }
            if let Some(c_idx) =
                structure::find_covering_clique(row_id, t.column, &rest, cliques, clock)
                && let Some(rec) = cliques.records().get(c_idx)
            {
                let key = (
                    rec.sense == structure::CliqueSense::ExactlyOne,
                    rec.members.len() == rest.len(),
                    usize::MAX.saturating_sub(rec.members.len()),
                    t.coeff.unsigned_abs(),
                    t.column,
                    c_idx,
                );
                let better = best.is_none_or(|b| {
                    (key.0, key.1, key.2, key.3) > (b.0, b.1, b.2, b.3)
                        || ((key.0, key.1, key.2, key.3) == (b.0, b.1, b.2, b.3)
                            && (key.5, key.4) < (b.5, b.4))
                });
                if better {
                    best = Some(key);
                }
            }
        }
        best.map(|(_, _, _, _, target, c_idx)| (target, c_idx))
    }

    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, upper: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % upper.max(1)
        }
    }

    fn lit(col: u32, one: bool) -> structure::BinaryLiteral {
        let polarity = if one {
            structure::BinaryPolarity::One
        } else {
            structure::BinaryPolarity::Zero
        };
        structure::BinaryLiteral::new(column::Id::new(col), polarity)
    }

    /// Random row plus clique table mixing the row's own clique, near-covers that miss
    /// one term, full covers, duplicate-column cliques, and unrelated noise.
    fn random_instance(
        rng: &mut Lcg,
        scale: u32,
    ) -> (constraint::Id, Vec<model::CsrTerm>, structure::CliqueTable) {
        let num_cols = 4_u32.saturating_mul(scale).saturating_add(4);
        let row_id = constraint::Id::new(0);
        let b = 3_u64.saturating_add(rng.below(u64::from(2 * scale + 3)));
        let mut row_cols: Vec<u32> = Vec::new();
        while u64::try_from(row_cols.len()).unwrap() < b {
            let c = u32::try_from(rng.below(u64::from(num_cols))).unwrap();
            if !row_cols.contains(&c) || rng.below(16) == 0 {
                row_cols.push(c);
            }
        }
        let bin_terms: Vec<model::CsrTerm> = row_cols
            .iter()
            .map(|&c| model::CsrTerm {
                column: column::Id::new(c),
                coeff: i64::try_from(rng.below(3)).unwrap() + 1,
            })
            .collect();
        let mut table = structure::CliqueTable::new();
        let n_cliques = 2_u64.saturating_add(rng.below(u64::from(6 * scale)));
        for _ in 0..n_cliques {
            let mut members: Vec<structure::BinaryLiteral> = Vec::new();
            match rng.below(5) {
                0 | 1 => {
                    let drop = usize::try_from(rng.below(b)).unwrap();
                    for (i, &c) in row_cols.iter().enumerate() {
                        if i != drop {
                            members.push(lit(c, true));
                        }
                    }
                }
                2 => {
                    for &c in &row_cols {
                        members.push(lit(c, true));
                    }
                }
                _ => {}
            }
            for _ in 0..rng.below(4) {
                let c = u32::try_from(rng.below(u64::from(num_cols))).unwrap();
                members.push(lit(c, rng.below(4) != 0));
            }
            if members.is_empty() {
                members.push(lit(0, true));
            }
            let sense = if rng.below(2) == 0 {
                structure::CliqueSense::AtMostOne
            } else {
                structure::CliqueSense::ExactlyOne
            };
            let support = match rng.below(4) {
                0 => Some(row_id),
                1 => None,
                _ => Some(constraint::Id::new(
                    1 + u32::try_from(rng.below(5)).unwrap(),
                )),
            };
            table.insert(structure::CliqueRecord {
                members,
                sense,
                support,
                validity: structure::global_validity(),
            });
        }
        (row_id, bin_terms, table)
    }

    /// Returns `true` when `c_idx` covers every term of `bin_terms` except `target`'s.
    fn covers_rest(
        bin_terms: &[model::CsrTerm],
        target: column::Id,
        c_idx: usize,
        cliques: &structure::CliqueTable,
    ) -> bool {
        let Some(rec) = cliques.records().get(c_idx) else {
            return false;
        };
        let rest = bin_terms.iter().filter(|t| t.column != target);
        let mut n = 0_usize;
        for t in rest {
            n += 1;
            if !rec.members.iter().any(|m| m.column == t.column) {
                return false;
            }
        }
        n + 1 == bin_terms.len() && !rec.members.iter().any(|m| m.column == target)
    }

    /// The covering search before members were probed in place: it copied and sorted every
    /// visited clique's columns.
    fn sorting_covering_clique(
        row_id: constraint::Id,
        target: column::Id,
        bin_terms: &[model::CsrTerm],
        cliques: &structure::CliqueTable,
    ) -> Option<usize> {
        if bin_terms.len() < 2 {
            return None;
        }
        let rarest = bin_terms
            .iter()
            .map(|t| (cliques.cliques_of(t.column).len(), t.column))
            .min()?;
        type Ranked = ((bool, bool, usize, bool), std::cmp::Reverse<usize>);
        let mut best: Option<Ranked> = None;
        for &c_idx in cliques.cliques_of(rarest.1) {
            let rec = cliques.records().get(c_idx).unwrap();
            let mut cols: Vec<column::Id> = rec.members.iter().map(|m| m.column).collect();
            cols.sort_unstable();
            if rec.support == Some(row_id)
                || rec.members.len() < bin_terms.len()
                || cols.contains(&target)
                || cols.windows(2).any(|w| w.first() == w.get(1))
                || !bin_terms
                    .iter()
                    .all(|t| cols.binary_search(&t.column).is_ok())
            {
                continue;
            }
            let key = (
                rec.sense == structure::CliqueSense::ExactlyOne,
                rec.members.len() == bin_terms.len(),
                usize::MAX - rec.members.len(),
                rec.support.is_some(),
            );
            best = best.max(Some((key, std::cmp::Reverse(c_idx))));
        }
        best.map(|(_, std::cmp::Reverse(c_idx))| c_idx)
    }

    #[test]
    fn covering_search_matches_sorting_search_and_charges_member_probes() {
        let mut rng = Lcg(0xc0e5);
        let mut found = 0_usize;
        for scale in 1..=4_u32 {
            for _ in 0..300 {
                let (row_id, mut bin_terms, table) = random_instance(&mut rng, scale);
                let target = bin_terms.pop().unwrap().column;
                bin_terms.retain(|t| t.column != target);
                let Some(rarest) = bin_terms
                    .iter()
                    .map(|t| (table.cliques_of(t.column).len(), t.column))
                    .min_by_key(|&(len, _)| len)
                else {
                    continue;
                };
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let fast =
                    structure::find_covering_clique(row_id, target, &bin_terms, &table, &mut clk);
                let reference = sorting_covering_clique(row_id, target, &bin_terms, &table);
                assert_eq!(fast, reference, "scale={scale}");
                found += usize::from(fast.is_some());
                if bin_terms.len() < 2 || rarest.0 == 0 {
                    continue;
                }

                // One row scan, then per visited clique a member scan plus one binary search
                // per term and for the target.
                let probes =
                    |m: usize| (bin_terms.len() + 1) * (usize::BITS - m.leading_zeros()) as usize;
                let ops: u64 = std::iter::once(bin_terms.len().div_ceil(8).max(1))
                    .chain(table.cliques_of(rarest.1).iter().map(|&c| {
                        let rec = table.records().get(c).unwrap();
                        if rec.support == Some(row_id) || rec.members.len() < bin_terms.len() {
                            1
                        } else {
                            (rec.members.len() + probes(rec.members.len()))
                                .div_ceil(8)
                                .max(1)
                        }
                    }))
                    .map(|o| u64::try_from(o).unwrap())
                    .sum();
                let unit = u64::from(clk.weights().rate(clock::CounterFamily::Detection));
                assert_eq!(clk.spent_sub_ticks(), ops * unit, "scale={scale}");
            }
        }
        assert!(found > 0);
    }

    #[test]
    fn weighted_gub_single_pass_matches_per_target_reference() {
        let mut rng = Lcg(0x5eed);
        let mut scratch = structure::WeightedGubScratch::default();
        let mut found = 0_usize;
        for scale in 1..=3_u32 {
            for _ in 0..400 {
                let (row_id, bin_terms, table) = random_instance(&mut rng, scale);
                let weights = clock::FamilyWeights::uniform();
                let mut fast_clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
                let mut ref_clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
                let fast = structure::find_weighted_gub(
                    row_id,
                    &bin_terms,
                    &table,
                    &mut scratch,
                    &mut fast_clk,
                );
                let reference = reference_weighted_gub(row_id, &bin_terms, &table, &mut ref_clk);
                assert_eq!(fast, reference, "scale={scale}");
                assert!(fast_clk.spent_sub_ticks() <= ref_clk.spent_sub_ticks());
                if fast.is_some() {
                    found += 1;
                }
                for cap_ops in [1_u64, 2, 3, 5, 8, 13, 21, 34] {
                    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
                    let cap = weights.charge_for(clock::CounterFamily::Detection, cap_ops);
                    let mut frame = clk.push_frame_sub_ticks(cap);
                    let out = structure::find_weighted_gub(
                        row_id,
                        &bin_terms,
                        &table,
                        &mut scratch,
                        frame.clock_mut(),
                    );
                    let _ = frame.finish();
                    if let Some((target, c_idx)) = out {
                        assert!(covers_rest(&bin_terms, target, c_idx, &table));
                    }
                }
            }
        }
        assert!(found > 0);
    }

    /// Long equality rows over columns of degree `d`: GUB search work per term stays
    /// flat as the row length grows instead of scanning the row once per target.
    #[test]
    fn weighted_gub_work_per_term_is_flat_across_row_length() {
        let mut ratios = Vec::new();
        for len in [64_u32, 1_024, 16_384] {
            for degree in 1..=3_u32 {
                let row_id = constraint::Id::new(0);
                let bin_terms: Vec<model::CsrTerm> = (0..len)
                    .map(|c| model::CsrTerm {
                        column: column::Id::new(c),
                        coeff: 1,
                    })
                    .collect();
                let mut table = structure::CliqueTable::new();
                for k in 0..degree {
                    // Clique `k` covers all but term `k`, so it links target `k`.
                    table.insert(structure::CliqueRecord {
                        members: (0..len).filter(|&c| c != k).map(|c| lit(c, true)).collect(),
                        sense: structure::CliqueSense::ExactlyOne,
                        support: Some(constraint::Id::new(k + 1)),
                        validity: structure::global_validity(),
                    });
                }
                let mut scratch = structure::WeightedGubScratch::default();
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let out = structure::find_weighted_gub(
                    row_id,
                    &bin_terms,
                    &table,
                    &mut scratch,
                    &mut clk,
                );
                assert!(out.is_some());
                let per_term = clk.spent_sub_ticks() / u64::from(len * degree);
                ratios.push(per_term);
            }
        }
        let max = ratios.iter().copied().max().unwrap();
        let min = ratios.iter().copied().min().unwrap().max(1);
        assert!(max <= 2 * min, "per-term work {ratios:?}");
    }

    #[test]
    fn dense_clique_index_matches_records_after_retain() {
        let mut table = structure::CliqueTable::new();
        let keep = structure::global_validity();
        for k in 1..=3_u32 {
            table.insert(structure::CliqueRecord {
                members: vec![lit(5 * k, true), lit(k, false), lit(7, true)],
                sense: structure::CliqueSense::AtMostOne,
                support: None,
                validity: keep,
            });
        }
        assert_eq!(table.cliques_of(column::Id::new(7)), &[0, 1, 2]);
        assert_eq!(table.cliques_of(column::Id::new(15)), &[2]);
        assert!(table.cliques_of(column::Id::new(99)).is_empty());
        let mut seen = 0_usize;
        table.retain_with(|_| {
            seen += 1;
            seen != 2
        });
        assert_eq!(table.cliques_of(column::Id::new(7)), &[0, 1]);
        assert!(table.cliques_of(column::Id::new(10)).is_empty());
        assert_eq!(table.cliques_of(column::Id::new(15)), &[1]);
        let mut rebuilt = structure::CliqueTable::new();
        for rec in table.records() {
            rebuilt.insert(rec.clone());
        }
        assert_eq!(rebuilt, table);
        assert_eq!(rebuilt.by_col, table.by_col);
    }
}

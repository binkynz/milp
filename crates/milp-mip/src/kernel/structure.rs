//! Bipartite structural tables (cliques, generalized upper bounds, binary
//! implications, variable upper bounds, and constraint lock counts) scoped by
//! [`validity::Validity`].

use std::collections::BTreeMap;

use milp_core::clock;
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
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliqueTable {
    records: Vec<CliqueRecord>,
    by_col: BTreeMap<column::Id, Vec<usize>>,
}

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
            let list = self.by_col.entry(member.column).or_default();
            if list.last().copied() != Some(idx) {
                list.push(idx);
            }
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
        self.by_col.get(&col).map_or(&[], Vec::as_slice)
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
                let list = self.by_col.entry(member.column).or_default();
                if list.last().copied() != Some(idx) {
                    list.push(idx);
                }
            }
        }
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

    /// Extracts initial cliques, unit implications, and global lock counts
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

        for (slot, row) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(slot);
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            for term in terms {
                out.locks.lock_term(term.column, term.coeff, row.range);
            }
            if let Some((sense, members)) = try_extract_unit_clique(terms, row.range, cols) {
                let _ = out.cliques.insert(CliqueRecord {
                    members,
                    sense,
                    support: Some(row.id),
                    validity: root_validity,
                });
            }
            if let Some(vub) = try_extract_vub(terms, row.range, cols, root_validity) {
                out.vubs.insert(vub);
            }
        }

        // Indicator constraints lock both control literal and every payload term
        // so down/up-lock reductions cannot fix payload columns unsoundly.
        for (slot, ind) in km.indicators().iter().enumerate() {
            let terms = km.indicator_terms(slot);
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().saturating_add(1).div_ceil(8).max(1)).unwrap_or(1),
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
            if terms.len() == 1
                && let Some(only) = terms.first()
            {
                let (lo, hi) = ind.range.bounds();
                let trig = trail::Literal::from_indicator(ind.literal, ind.active_on);
                if only.coeff == 1 && ind.mode.includes_if() {
                    if let Some(v) = lo {
                        let _ = out.implications.insert(ImplicationEdge {
                            trigger: trig,
                            implied: trail::Literal::lower(only.column, v),
                            support: Some(ind.id),
                            validity: root_validity,
                        });
                    }
                    if let Some(v) = hi {
                        let _ = out.implications.insert(ImplicationEdge {
                            trigger: trig,
                            implied: trail::Literal::upper(only.column, v),
                            support: Some(ind.id),
                            validity: root_validity,
                        });
                    }
                }
            }
        }

        for (slot, card) in km.cardinalities().iter().enumerate() {
            let cols_slice = km.cardinality_columns(slot);
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(cols_slice.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let card_range = card.sense.to_domain_range(card.rhs);
            for &col in cols_slice {
                out.locks.lock_term(col, 1, card_range);
            }
            if card.rhs == 1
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
                    let _ = out.cliques.insert(CliqueRecord {
                        members,
                        sense,
                        support: Some(card.id),
                        validity: root_validity,
                    });
                }
            }
        }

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

fn try_extract_unit_clique(
    terms: &[model::CsrTerm],
    range: milp_core::domain::Range,
    cols: &[model::ColumnSpec],
) -> Option<(CliqueSense, Vec<BinaryLiteral>)> {
    if terms.len() < 2 {
        return None;
    }
    let (lo, hi) = range.bounds();
    let (sense, target_sum) = match (lo, hi) {
        (Some(1), Some(1)) => (CliqueSense::ExactlyOne, 1_i64),
        (None, Some(1)) => (CliqueSense::AtMostOne, 1_i64),
        _ => return None,
    };

    // Match `sum_{i in P} x_i + sum_{j in N} (1 - x_j) <= 1` (so `sum (+1) - sum (-1) <= 1 - |N|`).
    let mut neg_count = 0_i64;
    let mut members = Vec::with_capacity(terms.len());
    for term in terms {
        let spec = cols.get(term.column.slot())?;
        if !spec.binary {
            return None;
        }
        if term.coeff == 1 {
            members.push(BinaryLiteral::new(term.column, BinaryPolarity::One));
        } else if term.coeff == -1 {
            neg_count = neg_count.checked_add(1)?;
            members.push(BinaryLiteral::new(term.column, BinaryPolarity::Zero));
        } else {
            return None;
        }
    }
    let rhs_expected = target_sum.checked_sub(neg_count)?;
    if hi != Some(rhs_expected) {
        return None;
    }
    if sense == CliqueSense::ExactlyOne && lo != Some(rhs_expected) {
        return None;
    }

    Some((sense, members))
}

fn try_extract_vub(
    terms: &[model::CsrTerm],
    range: milp_core::domain::Range,
    cols: &[model::ColumnSpec],
    validity: validity::Validity,
) -> Option<VubEntry> {
    if terms.len() != 2 {
        return None;
    }
    let (Some(t0), Some(t1)) = (terms.first(), terms.get(1)) else {
        return None;
    };
    if t0.column == t1.column || t0.coeff == 0 || t1.coeff == 0 {
        return None;
    }
    let b0 = cols.get(t0.column.slot()).is_some_and(|c| c.binary);
    let b1 = cols.get(t1.column.slot()).is_some_and(|c| c.binary);
    if b0 == b1 {
        return None;
    }
    let ((bin_id, a_bin), (var_id, a_var)) = if b0 {
        (
            (t0.column, i128::from(t0.coeff)),
            (t1.column, i128::from(t1.coeff)),
        )
    } else {
        (
            (t1.column, i128::from(t1.coeff)),
            (t0.column, i128::from(t0.coeff)),
        )
    };
    let (lo, hi) = range.bounds();
    let upper_rhs = if a_var > 0 {
        hi.map(i128::from)
    } else if a_var < 0 {
        lo.map(i128::from)
    } else {
        None
    }?;
    if upper_rhs % a_var != 0 || a_bin % a_var != 0 {
        return None;
    }
    let factor = a_bin.checked_neg()?.checked_div(a_var)?;
    let offset = upper_rhs.checked_div(a_var)?;
    if factor == 0 {
        return None;
    }

    Some(VubEntry {
        variable: var_id,
        binary: bin_id,
        factor,
        offset,
        validity,
    })
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};

    use crate::kernel::{model, structure};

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
        // Cardinality Equal(1) over {b0, b1} registers an ExactlyOne clique.
        assert_eq!(st.cliques.records().len(), 1);
        assert_eq!(
            st.cliques.records().first().map(|c| c.sense),
            Some(structure::CliqueSense::ExactlyOne)
        );
        // Unit indicator payload `b0 == 1 => y >= 2` registers an implication edge.
        assert_eq!(st.implications.edges().len(), 1);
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
}

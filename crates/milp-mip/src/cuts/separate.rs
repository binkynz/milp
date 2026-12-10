//! Shared separation environment, exact base-inequality extraction, and provenance helpers.
//!
//! Collects canonical exact `a^T x <= rhs` inequalities from model linear constraints, cardinality
//! constraints, and verified rank-1 active cuts, while isolating binary-literal, VUB/VLB, and
//! scope-joining helpers shared across all cutting-plane families.

use std::collections::BTreeMap;

use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, row_origin};

use crate::cuts::{cut, exact, settings};
use crate::kernel::structure;

/// Problem and extracted structural graph borrowed during separation.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct ModelContext<'a> {
    /// Canonical immutable MILP formulation.
    pub problem: &'a problem::Problem,
    /// Extracted clique, GUB, implication, VUB, and lock structures.
    pub structure: &'a structure::Structure,
}

impl<'a> ModelContext<'a> {
    /// Wraps `(problem, structure)` into a [`ModelContext`].
    #[must_use]
    pub const fn new(problem: &'a problem::Problem, structure: &'a structure::Structure) -> Self {
        Self { problem, structure }
    }
}

/// Relaxation solution point, exact bound authorities, and optional incumbent reference.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RelaxationState<'a> {
    /// Column exact lower/upper bound sides indexed by `column::Id::slot()`.
    pub col_sides: &'a [exact::BoundSides],
    /// Linear row exact lower/upper bound sides indexed by `constraint::Id::slot()`.
    pub row_sides: &'a [exact::BoundSides],
    /// Current continuous LP relaxation primal iterate indexed by `column::Id::slot()`.
    pub point: &'a [f64],
    /// Optional best-known integral primal point used to penalize cuts slicing near incumbents.
    pub incumbent_point: Option<&'a [f64]>,
}

impl<'a> RelaxationState<'a> {
    /// Creates a [`RelaxationState`] from relaxation bound sides and primal point.
    #[must_use]
    pub const fn new(
        col_sides: &'a [exact::BoundSides],
        row_sides: &'a [exact::BoundSides],
        point: &'a [f64],
    ) -> Self {
        Self {
            col_sides,
            row_sides,
            point,
            incumbent_point: None,
        }
    }

    /// Attaches an optional integral incumbent point for cut scoring penalties.
    #[must_use]
    pub const fn with_incumbent(mut self, incumbent_point: Option<&'a [f64]>) -> Self {
        self.incumbent_point = incumbent_point;
        self
    }
}

/// Level and search-tree scope governing validity of separated inequalities.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SeparationScope<'a> {
    /// Target validity stamped on root/global or subtree-local inequalities.
    pub validity: validity::Validity,
    /// Active lexicographic objective level identifier.
    pub level: objective::LevelId,
    /// Optional search-tree ancestry lineage for checking ancestor-owned cuts/facts.
    pub lineage: Option<&'a space_node::Lineage>,
}

impl<'a> SeparationScope<'a> {
    /// Creates a scope with explicit `validity` and `level` (`lineage = None`).
    #[must_use]
    pub const fn root(validity: validity::Validity, level: objective::LevelId) -> Self {
        Self {
            validity,
            level,
            lineage: None,
        }
    }

    /// Attaches node ancestry lineage to this scope.
    #[must_use]
    pub const fn with_lineage(mut self, lineage: Option<&'a space_node::Lineage>) -> Self {
        self.lineage = lineage;
        self
    }
}

/// Settings, deterministic work cap, and asynchronous cancellation token for a single separator.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct PassControl<'a> {
    /// Validated cutting-plane separator configuration.
    pub settings: settings::CutSettings,
    /// Maximum deterministic work units budgeted to this separator pass.
    pub budget: u64,
    /// Cooperative cancellation flag polled periodically inside inner loops.
    pub cancel: Option<&'a clock::CancelToken>,
}

impl<'a> PassControl<'a> {
    /// Creates a [`PassControl`].
    #[must_use]
    pub const fn new(
        settings: settings::CutSettings,
        budget: u64,
        cancel: Option<&'a clock::CancelToken>,
    ) -> Self {
        Self {
            settings,
            budget,
            cancel,
        }
    }
}

/// Complete read-only environment passed into every separator implementation.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct SeparationEnv<'a> {
    /// Canonical formulation and extracted structure.
    pub model: ModelContext<'a>,
    /// Current LP primal iterate and bound authorities.
    pub relaxation: RelaxationState<'a>,
    /// Target level and search-tree validity scope.
    pub scope: SeparationScope<'a>,
    /// Per-separator budget, settings, and cancellation control.
    pub control: PassControl<'a>,
    /// Optional derived VUB table + exact premise index populated from base inequalities.
    derived_vubs: Option<&'a DerivedVubIndex>,
}

impl<'a> SeparationEnv<'a> {
    /// Builds a [`SeparationEnv`] with default settings and unbounded deterministic work limit.
    #[must_use]
    pub fn new(
        model: ModelContext<'a>,
        relaxation: RelaxationState<'a>,
        scope: SeparationScope<'a>,
    ) -> Self {
        Self {
            model,
            relaxation,
            scope,
            control: PassControl::new(settings::CutSettings::default(), u64::MAX, None),
            derived_vubs: None,
        }
    }

    /// Overrides pass budget, settings, and cancellation token.
    #[must_use]
    pub const fn with_control(mut self, control: PassControl<'a>) -> Self {
        self.control = control;
        self
    }

    /// Attaches dynamically extracted two-variable VUBs and exact row premises for O(log V) lookup.
    #[must_use]
    pub const fn with_derived_vubs(mut self, derived_vubs: &'a DerivedVubIndex) -> Self {
        self.derived_vubs = Some(derived_vubs);
        self
    }

    /// Returns the active [`structure::VubTable`] (derived base-row fallback when present, else `model.structure.vubs`).
    #[must_use]
    pub const fn vubs(&self) -> &'a structure::VubTable {
        match self.derived_vubs {
            Some(derived) => &derived.table,
            None => &self.model.structure.vubs,
        }
    }

    /// Looks up exact support premises from `derived_vubs` when populated from base inequalities.
    #[must_use]
    pub fn derived_vub_premise(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(Vec<(cut::RowPremise, i128)>, validity::Validity)> {
        self.derived_vubs
            .and_then(|derived| derived.lookup(vub))
            .map(|(rows, val)| (rows.to_vec(), val))
    }

    /// Returns `true` when cooperative cancellation has been signaled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        clock::CancelToken::any_cancelled(self.control.cancel)
    }
}

/// Execution completion status of a separator call.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SeparationStatus {
    /// Separator ran to normal completion or internal work budget exhaustion.
    Completed,
    /// Separator halted cleanly upon observing cancellation.
    Cancelled,
}

/// Inequalities, deterministic work charged, and status returned by a single separator pass.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeparationResult {
    /// Valid cutting planes generated during this pass.
    pub cuts: Vec<cut::Cut>,
    /// Deterministic work units spent during separation.
    pub work: u64,
    /// Completion or cancellation status.
    pub status: SeparationStatus,
}

impl SeparationResult {
    /// Constructs a [`SeparationResult`] ending with [`SeparationStatus::Completed`].
    #[must_use]
    pub const fn completed(cuts: Vec<cut::Cut>, work: u64) -> Self {
        Self {
            cuts,
            work,
            status: SeparationStatus::Completed,
        }
    }

    /// Constructs a [`SeparationResult`] halted early by cancellation.
    #[must_use]
    pub const fn cancelled(cuts: Vec<cut::Cut>, work: u64) -> Self {
        Self {
            cuts,
            work,
            status: SeparationStatus::Cancelled,
        }
    }
}

/// Exact normalized `a^T x <= rhs` inequality extracted from a constraint or active rank-1 cut.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseInequality {
    /// Primitive integer inequality `sum a_j x_j <= upper`.
    pub derivation: exact::Derivation,
    /// Row premises backing `derivation` (`divisor == 1` or row GCD factor).
    pub rows: Vec<(cut::RowPremise, i128)>,
    /// Mathematical validity scope of this base inequality.
    pub validity: validity::Validity,
}

impl BaseInequality {
    /// Constructs a normalized [`BaseInequality`].
    #[must_use]
    pub const fn new(
        derivation: exact::Derivation,
        rows: Vec<(cut::RowPremise, i128)>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            derivation,
            rows,
            validity,
        }
    }
}

/// Active cut metadata snapshot needed by higher-rank or tableau separators.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ActiveCutSnapshot<'a> {
    /// Pool or local reference handle in the active LP.
    pub row_ref: row_origin::RowRef,
    /// Reference to the pooled/local [`cut::Cut`], or `None` if unmapped.
    pub cut: Option<&'a cut::Cut>,
    /// Proof witness if retained in the cut pool (`None` if missing or evicted without proof).
    pub proof: Option<&'a cut::CutProof>,
    /// Validity scope of the cut row inside the relaxation.
    pub validity: validity::Validity,
}

impl<'a> ActiveCutSnapshot<'a> {
    /// Constructs an [`ActiveCutSnapshot`].
    #[must_use]
    pub const fn new(
        row_ref: row_origin::RowRef,
        cut: Option<&'a cut::Cut>,
        proof: Option<&'a cut::CutProof>,
        validity: validity::Validity,
    ) -> Self {
        Self {
            row_ref,
            cut,
            proof,
            validity,
        }
    }
}

/// Collects valid base `a^T x <= rhs` inequalities from problem linear and cardinality constraints.
#[must_use]
pub fn collect_base_inequalities(
    problem: &problem::Problem,
    row_sides: &[exact::BoundSides],
    problem_validity: validity::Validity,
) -> Vec<BaseInequality> {
    let mut bases = Vec::new();
    for (cid, con) in problem.constraints().iter() {
        let Some(sides) = row_sides.get(cid.slot()) else {
            continue;
        };
        let (terms, orig_hi, orig_lo): (Vec<(column::Id, i128)>, Option<i64>, Option<i64>) =
            match con.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    if lin.terms().is_empty() {
                        continue;
                    }
                    let t = lin
                        .terms()
                        .iter()
                        .map(|&(c, a)| (c, i128::from(a)))
                        .collect();
                    let (lo, hi) = lin.range().bounds();
                    (t, hi, lo)
                }
                constraint::ConstraintKind::Cardinality(card) => {
                    if card.columns().is_empty() {
                        continue;
                    }
                    let t = card.columns().iter().map(|&c| (c, 1_i128)).collect();
                    let (lo, hi) = card.range().bounds();
                    (t, hi, lo)
                }
                constraint::ConstraintKind::Indicator(_) | _ => continue,
            };

        if let Some(hi) = sides.exact_upper().or(orig_hi)
            && let Some(deriv) = exact::Derivation::raw_exact(terms.clone(), i128::from(hi))
        {
            bases.push(BaseInequality {
                derivation: deriv,
                rows: vec![(cut::RowPremise::problem(cid, domain::Side::Upper, 1, hi), 1)],
                validity: problem_validity,
            });
        }

        if let Some(lo) = sides.exact_lower().or(orig_lo)
            && let Some(neg_rhs) = i128::from(lo).checked_neg()
        {
            let neg_terms: Option<Vec<(column::Id, i128)>> = terms
                .iter()
                .map(|&(c, v)| v.checked_neg().map(|nv| (c, nv)))
                .collect();
            if let Some(nt) = neg_terms
                && let Some(deriv) = exact::Derivation::raw_exact(nt, neg_rhs)
            {
                bases.push(BaseInequality {
                    derivation: deriv,
                    rows: vec![(cut::RowPremise::problem(cid, domain::Side::Lower, 1, lo), 1)],
                    validity: problem_validity,
                });
            }
        }
    }

    bases
}

/// Converts strictly rank-1 active cuts (`proof.is_some_and(CutProof::is_rank_one)`) valid at
/// `(level, lineage)` into additional [`BaseInequality`] rows for multi-row/rank-2 separation.
///
/// Active cuts lacking proof metadata (`proof == None`) are rejected unconditionally so unproven
/// inequalities cannot launder higher-rank or steering cuts into rank-1 derivations.
#[must_use]
pub fn collect_cut_bases(
    active_cuts: &[ActiveCutSnapshot<'_>],
    scope: SeparationScope<'_>,
) -> Vec<BaseInequality> {
    let mut bases = Vec::new();
    for ac in active_cuts {
        if !structure::is_valid_at(ac.validity, scope.level, scope.lineage) {
            continue;
        }
        if !ac.proof.is_some_and(cut::CutProof::is_rank_one) {
            continue;
        }
        let Some(cut_ref) = ac.cut else {
            continue;
        };
        let Some(joined) = cut::join_validity(ac.validity, scope.validity, scope.lineage) else {
            continue;
        };
        let terms: Vec<(column::Id, i128)> = cut_ref
            .terms()
            .iter()
            .map(|&(c, a)| (c, i128::from(a)))
            .collect();
        if let Some(deriv) = exact::Derivation::raw_exact(terms, i128::from(cut_ref.upper())) {
            bases.push(BaseInequality {
                derivation: deriv,
                rows: vec![(cut::RowPremise::cut(ac.row_ref, cut_ref.upper()), 1)],
                validity: joined,
            });
        }
    }

    bases
}

/// O(1) lookup table mapping problem [`constraint::Id`]s to extracted [`BaseInequality`] slots.
pub struct SupportBaseLookup<'a> {
    by_upper: Vec<Option<&'a BaseInequality>>,
    by_lower: Vec<Option<&'a BaseInequality>>,
}

impl<'a> SupportBaseLookup<'a> {
    /// Builds an indexed lookup over `bases` sized to `constraint_count`.
    #[must_use]
    pub fn new(constraint_count: usize, bases: &'a [BaseInequality]) -> Self {
        let mut by_upper = vec![None; constraint_count];
        let mut by_lower = vec![None; constraint_count];
        for base in bases {
            if let [
                (
                    cut::RowPremise::Problem {
                        constraint,
                        side,
                        divisor: 1,
                        ..
                    },
                    1,
                ),
            ] = base.rows.as_slice()
            {
                let slot = constraint.slot();
                match side {
                    domain::Side::Upper => {
                        if let Some(dst) = by_upper.get_mut(slot)
                            && dst.is_none()
                        {
                            *dst = Some(base);
                        }
                    }
                    domain::Side::Lower => {
                        if let Some(dst) = by_lower.get_mut(slot)
                            && dst.is_none()
                        {
                            *dst = Some(base);
                        }
                    }
                }
            }
        }

        Self { by_upper, by_lower }
    }

    /// Resolves supporting problem row premises if `support` corresponds to a single-row base
    /// involving every column in `members`.
    #[must_use]
    pub fn row_premises_from_support(
        &self,
        env: &SeparationEnv<'_>,
        support: constraint::Id,
        members: &[structure::BinaryLiteral],
    ) -> Option<(Vec<(cut::RowPremise, i128)>, validity::Validity)> {
        let covers_base = |base: &BaseInequality| -> bool {
            members
                .iter()
                .all(|m| base.derivation.terms().any(|(c, _)| c == m.column))
        };
        let slot = support.slot();
        if let Some(base) = self.by_upper.get(slot).copied().flatten()
            && structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage)
            && covers_base(base)
        {
            return Some((base.rows.clone(), base.validity));
        }
        if let Some(base) = self.by_lower.get(slot).copied().flatten()
            && structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage)
            && covers_base(base)
        {
            return Some((base.rows.clone(), base.validity));
        }
        let con = env.model.problem.constraints().get(support)?;
        match con.kind() {
            constraint::ConstraintKind::Linear(lin) => {
                let covers_lin = members.iter().all(|m| {
                    lin.terms()
                        .iter()
                        .any(|&(c, coeff)| c == m.column && coeff != 0)
                });
                if !covers_lin {
                    return None;
                }
                match lin.range().bounds() {
                    (_, Some(hi)) => Some((
                        vec![(
                            cut::RowPremise::problem(support, domain::Side::Upper, 1, hi),
                            1,
                        )],
                        env.model.problem.validity(),
                    )),
                    (Some(lo), None) => Some((
                        vec![(
                            cut::RowPremise::problem(support, domain::Side::Lower, 1, lo),
                            1,
                        )],
                        env.model.problem.validity(),
                    )),
                    (None, None) => None,
                }
            }
            constraint::ConstraintKind::Cardinality(card) => {
                let covers_card = members.iter().all(|m| card.columns().contains(&m.column));
                if !covers_card {
                    return None;
                }
                let side = match card.sense() {
                    constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal => {
                        domain::Side::Upper
                    }
                    constraint::CardinalitySense::AtLeast => domain::Side::Lower,
                };
                Some((
                    vec![(
                        cut::RowPremise::problem(support, side, 1, i64::from(card.rhs())),
                        1,
                    )],
                    env.model.problem.validity(),
                ))
            }
            _ => None,
        }
    }
}

/// Evaluates binary literal `lit` at LP primal `point` (`1 - x` when [`structure::BinaryPolarity::Zero`]).
#[must_use]
pub fn literal_value(lit: structure::BinaryLiteral, point: &[f64]) -> f64 {
    let val = point.get(lit.column.slot()).copied().unwrap_or(0.0);
    match lit.polarity {
        structure::BinaryPolarity::One => val,
        structure::BinaryPolarity::Zero => 1.0 - val,
    }
}

/// Converts `coeff * lit` into `((column, raw_coeff), constant_offset)` such that
/// `coeff * lit = raw_coeff * x + constant_offset`.
#[must_use]
pub fn literal_restore(
    lit: structure::BinaryLiteral,
    coeff: i128,
) -> Option<((column::Id, i128), i128)> {
    match lit.polarity {
        structure::BinaryPolarity::One => Some(((lit.column, coeff), 0)),
        structure::BinaryPolarity::Zero => Some(((lit.column, coeff.checked_neg()?), coeff)),
    }
}

/// Returns `true` when `col` is an integer variable with exact `{0, 1}` relaxation bounds.
#[must_use]
pub fn is_binary_column(
    problem: &problem::Problem,
    col_sides: &[exact::BoundSides],
    col: column::Id,
) -> bool {
    let Some(cdef) = problem.columns().get(col) else {
        return false;
    };
    let Some(sides) = col_sides.get(col.slot()) else {
        return false;
    };

    cut::is_binary_domain(cdef, *sides)
}

/// Returns `true` when `col` is globally binary `{0, 1}` in the problem formulation itself.
#[must_use]
pub fn is_global_binary_column(problem: &problem::Problem, col: column::Id) -> bool {
    problem
        .columns()
        .get(col)
        .is_some_and(column::Column::is_binary)
}

/// Returns `true` if `col`'s global formulation bound on `side` equals `val`.
#[must_use]
pub fn column_bound_is_global(
    problem: &problem::Problem,
    col: column::Id,
    side: domain::Side,
    val: i64,
) -> bool {
    problem.columns().get(col).is_some_and(|c| match side {
        domain::Side::Lower => c.lower().finite() == Some(val),
        domain::Side::Upper => c.upper().finite() == Some(val),
    })
}

/// Appends [`cut::ColumnPremise`] bounds only when `col`'s `{0, 1}` binary restriction came from
/// local tightening rather than global column axioms.
pub fn push_local_binary_premises(
    problem: &problem::Problem,
    col: column::Id,
    need_upper: bool,
    weight: i128,
    out: &mut Vec<(cut::ColumnPremise, i128)>,
) {
    if weight <= 0 || is_global_binary_column(problem, col) {
        return;
    }
    if !column_bound_is_global(problem, col, domain::Side::Lower, 0) {
        out.push((cut::ColumnPremise::new(col, domain::Side::Lower, 0), weight));
    }
    if need_upper && !column_bound_is_global(problem, col, domain::Side::Upper, 1) {
        out.push((cut::ColumnPremise::new(col, domain::Side::Upper, 1), weight));
    }
}

/// Finds the first valid VUB entry `variable <= factor * binary + offset` for `col` in
/// [`structure::VubTable`].
#[must_use]
pub fn vub_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Option<&'a structure::VubEntry> {
    vubs.entries_of(col)
        .iter()
        .find(|v| structure::is_valid_at(v.validity, level, lineage))
}

/// Iterates all valid [`structure::VubEntry`] items registered across problem columns.
pub fn iter_all_vubs<'a>(
    problem: &'a problem::Problem,
    vubs: &'a structure::VubTable,
) -> impl Iterator<Item = &'a structure::VubEntry> + 'a {
    problem
        .columns()
        .iter()
        .flat_map(move |(col, _)| vubs.entries_of(col).iter())
}

type DerivedVubKey = (column::Id, column::Id, i128, i128);
type DerivedVubPremise = (Vec<(cut::RowPremise, i128)>, validity::Validity);
type DerivedVubMap = BTreeMap<DerivedVubKey, DerivedVubPremise>;

/// Dynamically derived two-variable VUB table paired with exact support row premises.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct DerivedVubIndex {
    /// Extracted VUB entries indexed by target variable column.
    pub table: structure::VubTable,
    premises: DerivedVubMap,
}

impl DerivedVubIndex {
    /// Extracts valid `var <= factor * bin + offset` entries from two-variable base inequalities.
    #[must_use]
    pub fn from_bases(
        problem: &problem::Problem,
        col_sides: &[exact::BoundSides],
        scope_validity: validity::Validity,
        lineage: Option<&space_node::Lineage>,
        bases: &[BaseInequality],
    ) -> Self {
        let mut table = structure::VubTable::new();
        let mut premises: DerivedVubMap = BTreeMap::new();

        for base in bases {
            if base.derivation.len() != 2 {
                continue;
            }
            let mut it = base.derivation.terms();
            let (Some((c0, a0)), Some((c1, a1)), None) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            if a0 == 0 || a1 == 0 {
                continue;
            }
            let b0 = is_binary_column(problem, col_sides, c0);
            let b1 = is_binary_column(problem, col_sides, c1);
            if b0 == b1 {
                continue;
            }
            let (bin, a_bin, var, a_var) = if b0 {
                (c0, a0, c1, a1)
            } else {
                (c1, a1, c0, a0)
            };
            let upper = base.derivation.upper();
            if a_var <= 0 || upper % a_var != 0 || a_bin % a_var != 0 {
                continue;
            }
            let Some(factor) = a_bin.checked_neg().and_then(|n| n.checked_div(a_var)) else {
                continue;
            };
            let Some(offset) = upper.checked_div(a_var) else {
                continue;
            };
            let Some(scaled_rows) = scale_vub_rows(&base.rows, a_var) else {
                continue;
            };
            let Some(validity) = (if is_global_binary_column(problem, bin) {
                Some(base.validity)
            } else {
                join_validity(base.validity, scope_validity, lineage)
            }) else {
                continue;
            };
            let key = (var, bin, factor, offset);
            if premises.contains_key(&key) {
                continue;
            }
            table.insert(structure::VubEntry {
                variable: var,
                binary: bin,
                factor,
                offset,
                validity,
            });
            premises.insert(key, (scaled_rows, base.validity));
        }

        Self { table, premises }
    }

    fn lookup(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(&[(cut::RowPremise, i128)], validity::Validity)> {
        self.premises
            .get(&(vub.variable, vub.binary, vub.factor, vub.offset))
            .map(|(rows, val)| (rows.as_slice(), *val))
    }
}

/// Searches `bases` for an exact single-row support inequality proving `x <= factor * b + offset`.
#[must_use]
pub fn find_vub_row_premise(
    env: &SeparationEnv<'_>,
    bases: &[BaseInequality],
    vub: structure::VubEntry,
) -> Option<(Vec<(cut::RowPremise, i128)>, validity::Validity)> {
    if let Some(found) = env.derived_vub_premise(vub) {
        return Some(found);
    }
    for base in bases {
        if base.derivation.len() != 2 {
            continue;
        }
        let mut it = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let (ax, ab) = if c0 == vub.variable && c1 == vub.binary {
            (a0, a1)
        } else if c1 == vub.variable && c0 == vub.binary {
            (a1, a0)
        } else {
            continue;
        };
        if ax <= 0 {
            continue;
        }
        let Some(expected_ab) = ax.checked_mul(vub.factor).and_then(i128::checked_neg) else {
            continue;
        };
        let Some(expected_rhs) = ax.checked_mul(vub.offset) else {
            continue;
        };
        if ab == expected_ab
            && base.derivation.upper() == expected_rhs
            && let Some(scaled) = scale_vub_rows(&base.rows, ax)
        {
            return Some((scaled, base.validity));
        }
    }

    // Fallback check against original problem linear rows (e.g., if bases was filtered).
    for (cid, con) in env.model.problem.constraints().iter() {
        let constraint::ConstraintKind::Linear(lin) = con.kind() else {
            continue;
        };
        if lin.terms().len() != 2 {
            continue;
        }
        let (Some(&(c0, a0)), Some(&(c1, a1))) = (lin.terms().first(), lin.terms().get(1)) else {
            continue;
        };
        let (ax, ab) = if c0 == vub.variable && c1 == vub.binary {
            (i128::from(a0), i128::from(a1))
        } else if c1 == vub.variable && c0 == vub.binary {
            (i128::from(a1), i128::from(a0))
        } else {
            continue;
        };
        if ax > 0
            && let (_, Some(hi)) = lin.range().bounds()
            && ab == ax.saturating_mul(vub.factor).saturating_neg()
            && i128::from(hi) == ax.saturating_mul(vub.offset)
            && let Ok(div_i64) = i64::try_from(ax)
            && let Ok(val_i64) = i64::try_from(vub.offset)
        {
            return Some((
                vec![(
                    cut::RowPremise::problem(cid, domain::Side::Upper, div_i64, val_i64),
                    1,
                )],
                env.model.problem.validity(),
            ));
        }
    }

    None
}

/// Divides exact single-row VUB premise weights by integer variable coefficient `divisor > 1`.
#[must_use]
pub fn scale_vub_rows(
    rows: &[(cut::RowPremise, i128)],
    divisor: i128,
) -> Option<Vec<(cut::RowPremise, i128)>> {
    if divisor <= 0 {
        return None;
    }
    if divisor == 1 {
        return Some(rows.to_vec());
    }
    if let [
        (
            cut::RowPremise::Problem {
                constraint,
                side,
                divisor: 1,
                value,
            },
            1,
        ),
    ] = rows
    {
        let rhs128 = i128::from(*value);
        if rhs128 % divisor == 0
            && let (Ok(div_i64), Ok(val_i64)) =
                (i64::try_from(divisor), i64::try_from(rhs128 / divisor))
        {
            return Some(vec![(
                cut::RowPremise::problem(*constraint, *side, div_i64, val_i64),
                1,
            )]);
        }
    }

    None
}

/// Converts [`exact::Derivation`] into [`cut::Cut`] using `env`'s relaxation bounds and fallback
/// coercion when exact integer ranges fit cleanly.
#[must_use]
pub fn finalize_cut_with_fallback(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    _bases: &[BaseInequality],
    proof: cut::CutProof,
) -> Option<cut::Cut> {
    deriv.into_cut(slot, env.model.problem, env.relaxation.col_sides, proof)
}

/// Converts [`exact::Derivation`] into [`cut::Cut`] bounded by `max_dynamism`.
#[must_use]
pub fn finalize_cut_bounded_dynamism_with_fallback(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    _bases: &[BaseInequality],
    proof: cut::CutProof,
    max_dynamism: u128,
) -> Option<cut::Cut> {
    deriv.into_cut_bounded_dynamism(
        slot,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
        max_dynamism,
    )
}

/// Re-exports [`cut::join_validity`] cleanly inside `separate` so downstream families share one
/// scope-reconciliation function.
#[must_use]
pub fn join_validity(
    a: validity::Validity,
    b: validity::Validity,
    lineage: Option<&space_node::Lineage>,
) -> Option<validity::Validity> {
    cut::join_validity(a, b, lineage)
}

/// Finds implied variable upper/lower bounds from structure `implications` using
/// `ImplicationEdge { trigger, implied, support, validity }`.
#[must_use]
pub fn edge_implied_binary_trigger(
    edge: &structure::ImplicationEdge,
) -> Option<(column::Id, bool)> {
    let trig = edge.trigger;
    match (trig.side, trig.value) {
        (domain::Side::Lower, 1) => Some((trig.column, true)),
        (domain::Side::Upper, 0) => Some((trig.column, false)),
        _ => None,
    }
}

/// Records row-ref generation helper paired with `BTreeMap` determinism check.
pub type RowValidityMap = BTreeMap<row_origin::RowRef, validity::Validity>;

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};

    use crate::cuts::{exact, separate};
    use crate::kernel::{model, structure};

    #[test]
    fn derived_vub_index_extracts_and_resolves_row_premises() {
        let mut b = builder::Builder::new();
        let bin = b.add_binary().expect("bin");
        let cont = b.add_continuous(0, 100).expect("cont");
        // 2*cont - 10*bin <= 20  =>  cont <= 5*bin + 10
        b.add_linear_domain(
            vec![(cont, 2), (bin, -10)],
            domain::Range::AtMost(20),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub_row");
        b.add_level(
            objective::Sense::Minimize,
            [(cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let derived =
            separate::DerivedVubIndex::from_bases(&prob, &col_sides, prob.validity(), None, &bases);
        let point = vec![0.4_f64, 5.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);

        let entries: Vec<_> = separate::iter_all_vubs(&prob, env.vubs()).collect();
        assert_eq!(entries.len(), 1);
        let entry = *entries.first().expect("entry");
        assert_eq!(entry.variable, cont);
        assert_eq!(entry.binary, bin);
        assert_eq!(entry.factor, 5);
        assert_eq!(entry.offset, 10);

        let (premises, _) = separate::find_vub_row_premise(&env, &[], *entry).expect("premise");
        assert_eq!(premises.len(), 1);
    }
}

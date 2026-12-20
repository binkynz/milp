//! Shared separation environment, exact base-inequality extraction, and provenance helpers.
//!
//! Collects canonical exact `a^T x <= rhs` inequalities from model linear constraints, cardinality
//! constraints, and verified rank-1 active cuts, while isolating binary-literal, VUB/VLB, and
//! scope-joining helpers shared across all cutting-plane families.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_model::kernel::{cut, cut_proof as cp, structure};
use milp_model::policy;

use crate::cuts::{cut as cut_pred, exact, settings};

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
    /// Certification mode controlling whether un-provable or relaxed steps are skipped.
    pub certified: policy::CertifiedMode,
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
            certified: policy::CertifiedMode::Off,
            derived_vubs: None,
        }
    }

    /// Overrides pass budget, settings, and cancellation token.
    #[must_use]
    pub const fn with_control(mut self, control: PassControl<'a>) -> Self {
        self.control = control;
        self
    }

    /// Configures certification mode for downstream cut emission.
    #[must_use]
    pub const fn with_certified(mut self, certified: policy::CertifiedMode) -> Self {
        self.certified = certified;
        self
    }

    /// Returns `true` when strict VIPR proof certification is active.
    #[must_use]
    pub const fn is_certified_vipr(&self) -> bool {
        matches!(self.certified, policy::CertifiedMode::Vipr)
    }

    /// Attaches dynamically extracted two-variable VUBs and exact row premises for O(log V) lookup.
    #[must_use]
    pub const fn with_derived_vubs(mut self, derived_vubs: &'a DerivedVubIndex) -> Self {
        self.derived_vubs = Some(derived_vubs);
        self
    }

    /// Returns the active [`structure::VubTable`] (merged derived + structure table when present, else `model.structure.vubs`).
    #[must_use]
    pub const fn vubs(&self) -> &'a structure::VubTable {
        match self.derived_vubs {
            Some(derived) => &derived.table,
            None => &self.model.structure.vubs,
        }
    }

    /// Returns the derived VLB [`structure::VubTable`] (`variable >= factor * binary + offset`) when populated.
    #[must_use]
    pub const fn vlbs(&self) -> Option<&'a structure::VubTable> {
        match self.derived_vubs {
            Some(derived) => Some(&derived.vlb_table),
            None => None,
        }
    }

    /// Looks up exact support premises from `derived_vubs` when populated from base inequalities.
    #[must_use]
    pub fn derived_vub_premise(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
        self.derived_vubs
            .and_then(|derived| derived.lookup(vub))
            .map(|(rows, val)| (rows.to_vec(), val))
    }

    /// Looks up exact VLB support premises from `derived_vubs` when populated from base inequalities.
    #[must_use]
    pub fn derived_vlb_premise(
        &self,
        vlb: structure::VubEntry,
    ) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
        self.derived_vubs
            .and_then(|derived| derived.lookup_vlb(vlb))
            .map(|(rows, val)| (rows.to_vec(), val))
    }

    /// Looks up an implication-backed VUB column premise from `derived_vubs` when populated.
    #[must_use]
    pub fn derived_vub_implication_premise(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(cp::ColumnPremise, validity::Validity)> {
        self.derived_vubs
            .and_then(|derived| derived.lookup_implication(vub))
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
    pub rows: Vec<(cp::RowPremise, i128)>,
    /// Mathematical validity scope of this base inequality.
    pub validity: validity::Validity,
}

impl BaseInequality {
    /// Constructs a normalized [`BaseInequality`].
    #[must_use]
    pub const fn new(
        derivation: exact::Derivation,
        rows: Vec<(cp::RowPremise, i128)>,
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
    pub proof: Option<&'a cp::CutProof>,
    /// Validity scope of the cut row inside the relaxation.
    pub validity: validity::Validity,
}

impl<'a> ActiveCutSnapshot<'a> {
    /// Constructs an [`ActiveCutSnapshot`].
    #[must_use]
    pub const fn new(
        row_ref: row_origin::RowRef,
        cut: Option<&'a cut::Cut>,
        proof: Option<&'a cp::CutProof>,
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
                rows: vec![(cp::RowPremise::problem(cid, domain::Side::Upper, 1, hi), 1)],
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
                    rows: vec![(cp::RowPremise::problem(cid, domain::Side::Lower, 1, lo), 1)],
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
        if !ac.proof.is_some_and(cp::CutProof::is_rank_one) {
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
                rows: vec![(cp::RowPremise::cut(ac.row_ref, cut_ref.upper()), 1)],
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
                    cp::RowPremise::Problem {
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
    ) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
        let covers_base = |base: &BaseInequality| -> bool {
            row_covers_members(members, base.derivation.terms().map(|(c, _)| c))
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
                let covers_lin = row_covers_members(
                    members,
                    lin.terms()
                        .iter()
                        .filter(|&&(_, coeff)| coeff != 0)
                        .map(|&(c, _)| c),
                );
                if !covers_lin {
                    return None;
                }
                match lin.range().bounds() {
                    (_, Some(hi)) => Some((
                        vec![(
                            cp::RowPremise::problem(support, domain::Side::Upper, 1, hi),
                            1,
                        )],
                        env.model.problem.validity(),
                    )),
                    (Some(lo), None) => Some((
                        vec![(
                            cp::RowPremise::problem(support, domain::Side::Lower, 1, lo),
                            1,
                        )],
                        env.model.problem.validity(),
                    )),
                    (None, None) => None,
                }
            }
            constraint::ConstraintKind::Cardinality(card) => {
                let covers_card = row_covers_members(members, card.columns().iter().copied());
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
                        cp::RowPremise::problem(support, side, 1, i64::from(card.rhs())),
                        1,
                    )],
                    env.model.problem.validity(),
                ))
            }
            _ => None,
        }
    }
}

/// Whether every member's column occurs in `row`, in `O((members + row) log members)`.
fn row_covers_members(
    members: &[structure::BinaryLiteral],
    mut row: impl Iterator<Item = column::Id>,
) -> bool {
    match members {
        [] => true,
        [only] => row.any(|c| c == only.column),
        _ => {
            let mut cols: Vec<column::Id> = members.iter().map(|m| m.column).collect();
            cols.sort_unstable();
            cols.dedup();
            let mut found = vec![false; cols.len()];
            let mut missing = cols.len();
            for c in row {
                if let Ok(at) = cols.binary_search(&c)
                    && let Some(seen) = found.get_mut(at)
                    && !*seen
                {
                    *seen = true;
                    missing = missing.saturating_sub(1);
                    if missing == 0 {
                        break;
                    }
                }
            }
            missing == 0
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

    cut_pred::is_binary_domain(cdef, *sides)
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

/// Appends [`cp::ColumnPremise`] bounds only when `col`'s `{0, 1}` binary restriction came from
/// local tightening rather than global column axioms.
pub fn push_local_binary_premises(
    problem: &problem::Problem,
    col: column::Id,
    need_upper: bool,
    weight: i128,
    out: &mut Vec<(cp::ColumnPremise, i128)>,
) {
    if weight <= 0 || is_global_binary_column(problem, col) {
        return;
    }
    if !column_bound_is_global(problem, col, domain::Side::Lower, 0) {
        out.push((cp::ColumnPremise::new(col, domain::Side::Lower, 0), weight));
    }
    if need_upper && !column_bound_is_global(problem, col, domain::Side::Upper, 1) {
        out.push((cp::ColumnPremise::new(col, domain::Side::Upper, 1), weight));
    }
}

/// Finds the tightest static valid VUB entry `variable <= factor * binary + offset` for
/// `col` in [`structure::VubTable`] (minimum `|factor|`, tie-breaking by offset, binary, and
/// insertion order).
#[must_use]
pub fn vub_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Option<&'a structure::VubEntry> {
    vubs.entries_of(col)
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            v.variable == col
                && v.binary != col
                && v.factor != 0
                && structure::is_valid_at(v.validity, level, lineage)
        })
        .min_by(|(li, lv), (ri, rv)| {
            lv.factor
                .unsigned_abs()
                .cmp(&rv.factor.unsigned_abs())
                .then_with(|| lv.offset.cmp(&rv.offset))
                .then_with(|| lv.binary.cmp(&rv.binary))
                .then_with(|| li.cmp(ri))
        })
        .map(|(_, v)| v)
}

/// Returns all valid VUB entries `variable <= factor * binary + offset` for `col` ordered
/// deterministically by ascending LP slack `(factor * y_val + offset - x_val)`, breaking ties by
/// canonical `(binary, |factor|, offset, index)`.
#[must_use]
pub fn ranked_vubs_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Vec<&'a structure::VubEntry> {
    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
    let mut ranked: Vec<(
        u8,
        f64,
        column::Id,
        u128,
        i128,
        usize,
        &'a structure::VubEntry,
    )> = vubs
        .entries_of(col)
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            v.variable == col
                && v.binary != col
                && v.factor != 0
                && structure::is_valid_at(v.validity, level, lineage)
        })
        .map(|(idx, v)| {
            let y_val = point.get(v.binary.slot()).copied().unwrap_or(0.0);
            let slack = (v.factor as f64) * y_val + (v.offset as f64) - x_val;
            let (tier, key_slack) = if !slack.is_finite() {
                (2_u8, f64::INFINITY)
            } else if slack < -1e-6 {
                (1_u8, -slack)
            } else {
                (0_u8, slack.max(0.0))
            };
            (
                tier,
                key_slack,
                v.binary,
                v.factor.unsigned_abs(),
                v.offset,
                idx,
                v,
            )
        })
        .collect();

    ranked.sort_by(|l, r| {
        l.0.cmp(&r.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
            .then_with(|| l.5.cmp(&r.5))
    });

    ranked.into_iter().map(|entry| entry.6).collect()
}

/// Finds the valid VUB entry for `col` with smallest current LP slack (breaking ties
/// deterministically by canonical binary column, factor magnitude, offset, and insertion index).
#[must_use]
pub fn tightest_vub_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Option<&'a structure::VubEntry> {
    ranked_vubs_of_col(vubs, col, point, level, lineage)
        .into_iter()
        .next()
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
type DerivedVubPremise = (Vec<(cp::RowPremise, i128)>, validity::Validity);
type DerivedVubMap = BTreeMap<DerivedVubKey, DerivedVubPremise>;
type DerivedImpPremiseMap = BTreeMap<DerivedVubKey, (cp::ColumnPremise, validity::Validity)>;

/// Work budget, mutable spend accumulator, and cancellation token for deriving VUB indices.
#[non_exhaustive]
pub struct DerivedWorkMeter<'a> {
    /// Maximum allowed cumulative work units.
    pub budget: u64,
    /// Shared cumulative work counter incremented by derivation scans.
    pub work: &'a mut u64,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a clock::CancelToken>,
}

impl<'a> DerivedWorkMeter<'a> {
    /// Creates a [`DerivedWorkMeter`] from budget, shared counter, and optional cancel token.
    #[must_use]
    pub const fn new(
        budget: u64,
        work: &'a mut u64,
        cancel: Option<&'a clock::CancelToken>,
    ) -> Self {
        Self {
            budget,
            work,
            cancel,
        }
    }
}

/// Dynamically derived two-variable VUB/VLB tables paired with exact support row premises.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct DerivedVubIndex {
    /// Extracted VUB entries (`variable <= factor * binary + offset`) indexed by target column.
    pub table: structure::VubTable,
    /// Extracted VLB entries (`variable >= factor * binary + offset`) indexed by target column.
    pub vlb_table: structure::VubTable,
    premises: DerivedVubMap,
    vlb_premises: DerivedVubMap,
    imp_premises: DerivedImpPremiseMap,
}

impl DerivedVubIndex {
    /// Extracts valid `var <= factor * bin + offset` (VUB) and `var >= factor * bin + offset`
    /// (VLB) entries from two-variable base inequalities, including binary-binary and
    /// non-divisible rows.
    #[must_use]
    pub fn from_bases(
        problem: &problem::Problem,
        col_sides: &[exact::BoundSides],
        scope_validity: validity::Validity,
        lineage: Option<&space_node::Lineage>,
        bases: &[BaseInequality],
    ) -> Self {
        let mut work = 0_u64;
        Self::from_bases_budgeted(
            problem,
            col_sides,
            SeparationScope::root(scope_validity, objective::LevelId::new(0)).with_lineage(lineage),
            bases,
            DerivedWorkMeter::new(u64::MAX, &mut work, None),
        )
        .unwrap_or_default()
    }

    /// Extracts valid two-variable VUB and VLB entries from `bases` under `meter`.
    #[must_use]
    pub fn from_bases_budgeted(
        problem: &problem::Problem,
        col_sides: &[exact::BoundSides],
        scope: SeparationScope<'_>,
        bases: &[BaseInequality],
        meter: DerivedWorkMeter<'_>,
    ) -> Option<Self> {
        let mut table = structure::VubTable::new();
        let mut vlb_table = structure::VubTable::new();
        let mut premises: DerivedVubMap = BTreeMap::new();
        let mut vlb_premises: DerivedVubMap = BTreeMap::new();

        'bases: for (idx, base) in bases.iter().enumerate() {
            if clock::CancelToken::any_cancelled(meter.cancel) {
                return None;
            }
            if *meter.work >= meter.budget {
                break;
            }
            if idx.is_multiple_of(8) {
                *meter.work = meter.work.saturating_add(1);
            }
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
            let pairs: [(column::Id, i128, column::Id, i128); 2];
            let pair_count = match (b0, b1) {
                (true, false) => {
                    pairs = [(c0, a0, c1, a1), (c0, 0, c1, 0)];
                    1_usize
                }
                (false, true) => {
                    pairs = [(c1, a1, c0, a0), (c0, 0, c1, 0)];
                    1_usize
                }
                (true, true) => {
                    pairs = [(c0, a0, c1, a1), (c1, a1, c0, a0)];
                    2_usize
                }
                (false, false) => continue,
            };
            let upper = base.derivation.upper();

            for &(bin, a_bin, var, a_var) in pairs.iter().take(pair_count) {
                let Some(abs_var) = a_var.checked_abs() else {
                    continue;
                };
                if abs_var == 0 || a_bin == 0 {
                    continue;
                }
                let is_divisible = upper % abs_var == 0 && a_bin % abs_var == 0;
                if !is_divisible && !is_global_binary_column(problem, bin) {
                    continue;
                }
                let Some(scaled_rows) = scale_vub_rows_ceil(&base.rows, abs_var) else {
                    continue;
                };
                // One ordered-map probe or insert plus the scaled premise rows copied into it;
                // a pair the remaining budget cannot pay for ends the build, keeping the pairs
                // already recorded, so the meter never passes its budget.
                let record_ops = u64::try_from(scaled_rows.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(1);
                if meter.work.saturating_add(record_ops) > meter.budget {
                    break 'bases;
                }
                *meter.work = meter.work.saturating_add(record_ops);
                let Some(validity) = (if is_global_binary_column(problem, bin) {
                    Some(base.validity)
                } else {
                    join_validity(base.validity, scope.validity, scope.lineage)
                }) else {
                    continue;
                };

                if a_var > 0 {
                    let Some(u0) = ceil_div_i128(upper, abs_var) else {
                        continue;
                    };
                    let Some(u1) = upper
                        .checked_sub(a_bin)
                        .and_then(|n| ceil_div_i128(n, abs_var))
                    else {
                        continue;
                    };
                    let Some(factor) = u1.checked_sub(u0) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, bin, factor, u0);
                    if premises.contains_key(&key) {
                        continue;
                    }
                    table.insert(structure::VubEntry {
                        variable: var,
                        binary: bin,
                        factor,
                        offset: u0,
                        validity,
                    });
                    premises.insert(key, (scaled_rows, base.validity));
                } else {
                    let Some(neg_upper) = upper.checked_neg() else {
                        continue;
                    };
                    let l0 = neg_upper.div_euclid(abs_var);
                    let Some(l1_num) = a_bin.checked_sub(upper) else {
                        continue;
                    };
                    let l1 = l1_num.div_euclid(abs_var);
                    let Some(factor) = l1.checked_sub(l0) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, bin, factor, l0);
                    if vlb_premises.contains_key(&key) {
                        continue;
                    }
                    vlb_table.insert(structure::VubEntry {
                        variable: var,
                        binary: bin,
                        factor,
                        offset: l0,
                        validity,
                    });
                    vlb_premises.insert(key, (scaled_rows, base.validity));
                }
            }
        }

        Some(Self {
            table,
            vlb_table,
            premises,
            vlb_premises,
            imp_premises: BTreeMap::new(),
        })
    }

    /// Merges static formulation [`structure::VubTable`] entries into `self.table` without
    /// duplicating `(variable, binary, factor, offset)` records already extracted from base rows,
    /// indexing any missing static VUB row premises in a single linear pass over `problem`.
    pub fn merge_vub_table(&mut self, problem: &problem::Problem, vubs: &structure::VubTable) {
        let mut work = 0_u64;
        let _ = self.merge_vub_table_budgeted(problem, vubs, u64::MAX, &mut work, None);
    }

    /// Metered version of [`Self::merge_vub_table`] bounded by `work_budget` and `cancel`.
    pub fn merge_vub_table_budgeted(
        &mut self,
        problem: &problem::Problem,
        vubs: &structure::VubTable,
        work_budget: u64,
        work: &mut u64,
        cancel: Option<&clock::CancelToken>,
    ) -> Option<()> {
        let mut missing_by_pair: BTreeMap<(column::Id, column::Id), Vec<structure::VubEntry>> =
            BTreeMap::new();
        // Existing table records keyed by `(variable, binary, factor, offset)`, seeded once per
        // variable on first touch so each duplicate test is one ordered lookup rather than a scan
        // over every record already held for that variable.
        let mut held: BTreeMap<DerivedVubKey, Vec<validity::Validity>> = BTreeMap::new();
        let mut seeded: BTreeSet<column::Id> = BTreeSet::new();
        for (idx, vub) in iter_all_vubs(problem, vubs).enumerate() {
            if clock::CancelToken::any_cancelled(cancel) {
                return None;
            }
            if *work >= work_budget {
                break;
            }
            if idx.is_multiple_of(8) {
                *work = work.saturating_add(1);
            }
            let key = (vub.variable, vub.binary, vub.factor, vub.offset);
            let already_present = self.premises.contains_key(&key) || {
                if seeded.insert(vub.variable) {
                    // Seeding copies each held record once, at the per-8-element rate this
                    // meter charges for its other passes; the lookup below rides on the
                    // per-record charge above, like the premise lookup beside it.
                    let existing_entries = self.table.entries_of(vub.variable);
                    *work = work.saturating_add(
                        u64::try_from(existing_entries.len().div_ceil(8)).unwrap_or(u64::MAX),
                    );
                    for existing in existing_entries {
                        held.entry((
                            existing.variable,
                            existing.binary,
                            existing.factor,
                            existing.offset,
                        ))
                        .or_default()
                        .push(existing.validity);
                    }
                }
                held.get(&key)
                    .is_some_and(|scopes| scopes.contains(&vub.validity))
            };
            if !already_present {
                self.table.insert(*vub);
                held.entry(key).or_default().push(vub.validity);
            }
            if !self.premises.contains_key(&key) {
                missing_by_pair
                    .entry((vub.variable, vub.binary))
                    .or_default()
                    .push(*vub);
            }
        }
        if missing_by_pair.is_empty() || *work >= work_budget {
            return Some(());
        }

        // Index missing static VUB row premises in a single pass over 2-variable linear constraints.
        let prob_val = problem.validity();
        for (idx, (cid, con)) in problem.constraints().iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) {
                return None;
            }
            if *work >= work_budget {
                break;
            }
            if idx.is_multiple_of(8) {
                *work = work.saturating_add(1);
            }
            let constraint::ConstraintKind::Linear(lin) = con.kind() else {
                continue;
            };
            if lin.terms().len() != 2 {
                continue;
            }
            let (Some(&(c0, a0)), Some(&(c1, a1))) = (lin.terms().first(), lin.terms().get(1))
            else {
                continue;
            };
            let (lo_opt, hi_opt) = lin.range().bounds();
            for (var, ax_i64, bin, ab_i64) in [(c0, a0, c1, a1), (c1, a1, c0, a0)] {
                let Some(cands) = missing_by_pair.get(&(var, bin)) else {
                    continue;
                };
                let ax = i128::from(ax_i64);
                let ab = i128::from(ab_i64);
                for &vub in cands {
                    let key = (vub.variable, vub.binary, vub.factor, vub.offset);
                    if self.premises.contains_key(&key) {
                        continue;
                    }
                    if ax > 0
                        && let Some(hi) = hi_opt
                        && let Some(expected_ab) =
                            ax.checked_mul(vub.factor).and_then(i128::checked_neg)
                        && let Some(expected_hi) = ax.checked_mul(vub.offset)
                        && ab == expected_ab
                        && i128::from(hi) == expected_hi
                        && let Ok(div_i64) = i64::try_from(ax)
                        && let Ok(val_i64) = i64::try_from(vub.offset)
                    {
                        self.premises.insert(
                            key,
                            (
                                vec![(
                                    cp::RowPremise::problem(
                                        cid,
                                        domain::Side::Upper,
                                        div_i64,
                                        val_i64,
                                    ),
                                    1,
                                )],
                                prob_val,
                            ),
                        );
                    } else if ax < 0
                        && let Some(lo) = lo_opt
                        && let Some(neg_ax) = ax.checked_neg()
                        && let Some(expected_ab) = neg_ax.checked_mul(vub.factor)
                        && let Some(expected_lo) = ax.checked_mul(vub.offset)
                        && ab == expected_ab
                        && i128::from(lo) == expected_lo
                        && let Some(neg_offset) = vub.offset.checked_neg()
                        && let Ok(div_i64) = i64::try_from(neg_ax)
                        && let Ok(val_i64) = i64::try_from(neg_offset)
                    {
                        self.premises.insert(
                            key,
                            (
                                vec![(
                                    cp::RowPremise::problem(
                                        cid,
                                        domain::Side::Lower,
                                        div_i64,
                                        val_i64,
                                    ),
                                    1,
                                )],
                                prob_val,
                            ),
                        );
                    }
                }
            }
        }

        Some(())
    }

    /// Seeds binary-to-bound VUB/VLB entries and column-premise metadata from
    /// [`structure::ImplicationTable`] under `meter`.
    pub fn seed_implications(
        &mut self,
        model: ModelContext<'_>,
        col_sides: &[exact::BoundSides],
        scope: SeparationScope<'_>,
        meter: DerivedWorkMeter<'_>,
    ) -> Option<u64> {
        let problem = model.problem;
        let st = model.structure;
        let mut ops = 0_u64;
        type ValidityOrdKey = (u8, u32, validity::Region);

        fn validity_ord_key(v: validity::Validity) -> ValidityOrdKey {
            let (kind, level) = match v.reach() {
                validity::Reach::AllLevels => (0, 0),
                validity::Reach::Level(id) => (1, id.get()),
                validity::Reach::After(id) => (2, id.get()),
            };

            (kind, level, v.region())
        }

        let mut seen_vub: BTreeSet<(DerivedVubKey, ValidityOrdKey)> =
            iter_all_vubs(problem, &self.table)
                .map(|e| {
                    (
                        (e.variable, e.binary, e.factor, e.offset),
                        validity_ord_key(e.validity),
                    )
                })
                .collect();
        let mut seen_vlb: BTreeSet<(DerivedVubKey, ValidityOrdKey)> =
            iter_all_vubs(problem, &self.vlb_table)
                .map(|e| {
                    (
                        (e.variable, e.binary, e.factor, e.offset),
                        validity_ord_key(e.validity),
                    )
                })
                .collect();

        for (idx, edge) in st.implications.edges().iter().enumerate() {
            if clock::CancelToken::any_cancelled(meter.cancel) {
                return None;
            }
            if *meter.work >= meter.budget {
                break;
            }
            ops = ops.saturating_add(1);
            if idx.is_multiple_of(4) {
                *meter.work = meter.work.saturating_add(1);
            }
            if !structure::is_valid_at(edge.validity, scope.level, scope.lineage) {
                continue;
            }
            let Some((trig_col, trig_on_one)) = edge_implied_binary_trigger(edge) else {
                continue;
            };
            if !is_binary_column(problem, col_sides, trig_col) {
                continue;
            }
            let var = edge.implied.column;
            if var == trig_col {
                continue;
            }
            let Some(sides) = col_sides.get(var.slot()) else {
                continue;
            };
            let Some(mut joined) = join_validity(edge.validity, scope.validity, scope.lineage)
            else {
                continue;
            };
            if !is_global_binary_column(problem, trig_col) {
                let Some(local_joined) = join_validity(joined, scope.validity, scope.lineage)
                else {
                    continue;
                };
                joined = local_joined;
            }
            match edge.implied.side {
                domain::Side::Upper => {
                    let Some(glob_u) = sides.exact_upper() else {
                        continue;
                    };
                    if edge.implied.value >= glob_u {
                        continue;
                    }
                    if !column_bound_is_global(problem, var, domain::Side::Upper, glob_u) {
                        let Some(local_joined) =
                            join_validity(joined, scope.validity, scope.lineage)
                        else {
                            continue;
                        };
                        joined = local_joined;
                    }
                    let u_imp = i128::from(edge.implied.value);
                    let u_glob = i128::from(glob_u);
                    let Some((factor, offset)) = (if trig_on_one {
                        u_imp.checked_sub(u_glob).map(|f| (f, u_glob))
                    } else {
                        u_glob.checked_sub(u_imp).map(|f| (f, u_imp))
                    }) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, trig_col, factor, offset);
                    if seen_vub.insert((key, validity_ord_key(joined))) {
                        self.table.insert(structure::VubEntry {
                            variable: var,
                            binary: trig_col,
                            factor,
                            offset,
                            validity: joined,
                        });
                    }
                    self.imp_premises.entry(key).or_insert((
                        cp::ColumnPremise::new(var, domain::Side::Upper, glob_u),
                        edge.validity,
                    ));
                }
                domain::Side::Lower => {
                    let Some(glob_l) = sides.exact_lower() else {
                        continue;
                    };
                    if edge.implied.value <= glob_l {
                        continue;
                    }
                    if !column_bound_is_global(problem, var, domain::Side::Lower, glob_l) {
                        let Some(local_joined) =
                            join_validity(joined, scope.validity, scope.lineage)
                        else {
                            continue;
                        };
                        joined = local_joined;
                    }
                    let l_imp = i128::from(edge.implied.value);
                    let l_glob = i128::from(glob_l);
                    let Some((factor, offset)) = (if trig_on_one {
                        l_imp.checked_sub(l_glob).map(|f| (f, l_glob))
                    } else {
                        l_glob.checked_sub(l_imp).map(|f| (f, l_imp))
                    }) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, trig_col, factor, offset);
                    if seen_vlb.insert((key, validity_ord_key(joined))) {
                        self.vlb_table.insert(structure::VubEntry {
                            variable: var,
                            binary: trig_col,
                            factor,
                            offset,
                            validity: joined,
                        });
                    }
                }
            }
        }

        Some(ops.div_ceil(4))
    }

    /// Returns `true` when either the VUB or VLB derived table contains at least one entry.
    #[must_use]
    pub fn has_any(&self, problem: &problem::Problem) -> bool {
        iter_all_vubs(problem, &self.table).next().is_some()
            || iter_all_vubs(problem, &self.vlb_table).next().is_some()
    }

    fn lookup(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(&[(cp::RowPremise, i128)], validity::Validity)> {
        self.premises
            .get(&(vub.variable, vub.binary, vub.factor, vub.offset))
            .map(|(rows, val)| (rows.as_slice(), *val))
    }

    fn lookup_vlb(
        &self,
        vlb: structure::VubEntry,
    ) -> Option<(&[(cp::RowPremise, i128)], validity::Validity)> {
        self.vlb_premises
            .get(&(vlb.variable, vlb.binary, vlb.factor, vlb.offset))
            .map(|(rows, val)| (rows.as_slice(), *val))
    }

    fn lookup_implication(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(cp::ColumnPremise, validity::Validity)> {
        self.imp_premises
            .get(&(vub.variable, vub.binary, vub.factor, vub.offset))
            .copied()
    }
}

/// Searches `bases` for an exact single-row support inequality proving `x <= factor * b + offset`.
#[must_use]
pub fn find_vub_row_premise(
    env: &SeparationEnv<'_>,
    bases: &[BaseInequality],
    vub: structure::VubEntry,
) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
    if let Some(derived) = env.derived_vubs {
        return derived.lookup(vub).map(|(rows, val)| (rows.to_vec(), val));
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
            && let Some(expected_ab) = ax.checked_mul(vub.factor).and_then(i128::checked_neg)
            && let Some(expected_hi) = ax.checked_mul(vub.offset)
            && ab == expected_ab
            && i128::from(hi) == expected_hi
            && let Ok(div_i64) = i64::try_from(ax)
            && let Ok(val_i64) = i64::try_from(vub.offset)
        {
            return Some((
                vec![(
                    cp::RowPremise::problem(cid, domain::Side::Upper, div_i64, val_i64),
                    1,
                )],
                env.model.problem.validity(),
            ));
        }
        if ax < 0
            && let (Some(lo), _) = lin.range().bounds()
            && let Some(neg_ax) = ax.checked_neg()
            && let Some(expected_ab) = neg_ax.checked_mul(vub.factor)
            && let Some(expected_lo) = ax.checked_mul(vub.offset)
            && ab == expected_ab
            && i128::from(lo) == expected_lo
            && let Some(neg_offset) = vub.offset.checked_neg()
            && let Ok(div_i64) = i64::try_from(neg_ax)
            && let Ok(val_i64) = i64::try_from(neg_offset)
        {
            return Some((
                vec![(
                    cp::RowPremise::problem(cid, domain::Side::Lower, div_i64, val_i64),
                    1,
                )],
                env.model.problem.validity(),
            ));
        }
    }

    None
}

fn ceil_div_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }
    let q = num.div_euclid(den);
    let r = num.rem_euclid(den);
    if r == 0 { Some(q) } else { q.checked_add(1) }
}

fn scale_vub_rows_ceil(
    rows: &[(cp::RowPremise, i128)],
    divisor: i128,
) -> Option<Vec<(cp::RowPremise, i128)>> {
    if divisor <= 0 {
        return None;
    }
    if divisor == 1 {
        return Some(rows.to_vec());
    }
    if let [
        (
            cp::RowPremise::Problem {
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
        let scaled = ceil_div_i128(rhs128, divisor)?;
        if let (Ok(div_i64), Ok(val_i64)) = (i64::try_from(divisor), i64::try_from(scaled)) {
            return Some(vec![(
                cp::RowPremise::problem(*constraint, *side, div_i64, val_i64),
                1,
            )]);
        }
    }

    None
}

/// Divides exact single-row VUB premise weights by integer variable coefficient `divisor > 1`.
#[must_use]
pub fn scale_vub_rows(
    rows: &[(cp::RowPremise, i128)],
    divisor: i128,
) -> Option<Vec<(cp::RowPremise, i128)>> {
    if divisor <= 0 {
        return None;
    }
    if divisor == 1 {
        return Some(rows.to_vec());
    }
    if let [
        (
            cp::RowPremise::Problem {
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
                cp::RowPremise::problem(*constraint, *side, div_i64, val_i64),
                1,
            )]);
        }
    }

    None
}

/// Converts [`exact::Derivation`] into [`cut::Cut`] using `env`'s relaxation bounds and fallback
/// VUB/VLB substitution when exact remainder absorption is required.
#[must_use]
pub fn finalize_cut_with_fallback(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    bases: &[BaseInequality],
    proof: cp::CutProof,
) -> Option<cut::Cut> {
    deriv.build_cut_with_fallback(
        slot,
        exact::FallbackContext {
            problem: env.model.problem,
            bound_sides: env.relaxation.col_sides,
            lineage: env.scope.lineage,
            certified: env.certified,
        },
        proof,
        |col, side| lookup_remainder_sub(env, bases, col, side),
    )
}

/// Converts [`exact::Derivation`] into [`cut::Cut`] bounded by `max_dynamism`, using exact VUB/VLB
/// remainder substitution for unbounded columns when needed.
#[must_use]
pub fn finalize_cut_bounded_dynamism_with_fallback(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    bases: &[BaseInequality],
    proof: cp::CutProof,
    max_dynamism: u128,
) -> Option<cut::Cut> {
    deriv.build_cut_bounded_dynamism_with_fallback(
        slot,
        exact::FallbackContext {
            problem: env.model.problem,
            bound_sides: env.relaxation.col_sides,
            lineage: env.scope.lineage,
            certified: env.certified,
        },
        proof,
        max_dynamism,
        |col, side| lookup_remainder_sub(env, bases, col, side),
    )
}

pub(crate) fn lookup_remainder_sub(
    env: &SeparationEnv<'_>,
    bases: &[BaseInequality],
    col: column::Id,
    side: domain::Side,
) -> Option<exact::RemainderSub> {
    if side == domain::Side::Upper {
        for &vub in env.vubs().entries_of(col) {
            if vub.factor == 0
                || !structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
                || !is_binary_column(env.model.problem, env.relaxation.col_sides, vub.binary)
            {
                continue;
            }
            let Some((rows, row_val)) = find_vub_row_premise(env, bases, vub) else {
                continue;
            };
            let Some(val) = join_validity(vub.validity, row_val, env.scope.lineage) else {
                continue;
            };
            let mut col_premises = Vec::new();
            push_local_binary_premises(
                env.model.problem,
                vub.binary,
                vub.factor < 0,
                vub.factor.abs(),
                &mut col_premises,
            );
            return Some(exact::RemainderSub {
                side: domain::Side::Upper,
                binary: vub.binary,
                factor: vub.factor,
                offset: vub.offset,
                row_premises: rows,
                col_premises,
                validity: val,
            });
        }
    } else if let Some(vlbs) = env.vlbs() {
        for &vlb in vlbs.entries_of(col) {
            if vlb.factor == 0
                || !structure::is_valid_at(vlb.validity, env.scope.level, env.scope.lineage)
                || !is_binary_column(env.model.problem, env.relaxation.col_sides, vlb.binary)
            {
                continue;
            }
            let Some((rows, row_val)) = env.derived_vlb_premise(vlb) else {
                continue;
            };
            let Some(val) = join_validity(vlb.validity, row_val, env.scope.lineage) else {
                continue;
            };
            let mut col_premises = Vec::new();
            push_local_binary_premises(
                env.model.problem,
                vlb.binary,
                vlb.factor < 0,
                vlb.factor.abs(),
                &mut col_premises,
            );
            return Some(exact::RemainderSub {
                side: domain::Side::Lower,
                binary: vlb.binary,
                factor: vlb.factor,
                offset: vlb.offset,
                row_premises: rows,
                col_premises,
                validity: val,
            });
        }
    }

    for base in bases {
        let mut iter = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (iter.next(), iter.next(), iter.next()) else {
            continue;
        };
        let (a_var, bin, a_bin) = if c0 == col {
            (a0, c1, a1)
        } else if c1 == col {
            (a1, c0, a0)
        } else {
            continue;
        };
        if !is_binary_column(env.model.problem, env.relaxation.col_sides, bin) {
            continue;
        }
        let mut col_premises = Vec::new();
        match (side, a_var) {
            (domain::Side::Upper, 1) => {
                // `col + a_bin * bin <= upper` => `col <= (-a_bin) * bin + upper`.
                let factor = a_bin.checked_neg()?;
                push_local_binary_premises(
                    env.model.problem,
                    bin,
                    factor < 0,
                    factor.abs(),
                    &mut col_premises,
                );
                return Some(exact::RemainderSub {
                    side: domain::Side::Upper,
                    binary: bin,
                    factor,
                    offset: base.derivation.upper(),
                    row_premises: base.rows.clone(),
                    col_premises,
                    validity: base.validity,
                });
            }
            (domain::Side::Lower, -1) => {
                // `-col + a_bin * bin <= upper` => `col >= a_bin * bin - upper`.
                let offset = base.derivation.upper().checked_neg()?;
                push_local_binary_premises(
                    env.model.problem,
                    bin,
                    a_bin < 0,
                    a_bin.abs(),
                    &mut col_premises,
                );
                return Some(exact::RemainderSub {
                    side: domain::Side::Lower,
                    binary: bin,
                    factor: a_bin,
                    offset,
                    row_premises: base.rows.clone(),
                    col_premises,
                    validity: base.validity,
                });
            }
            _ => {}
        }
    }

    None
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
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure};

    use crate::cuts::{exact, separate};

    #[test]
    fn row_coverage_matches_the_pairwise_scan_across_member_counts() {
        let lit = |c: u32, one: bool| {
            let polarity = if one {
                structure::BinaryPolarity::One
            } else {
                structure::BinaryPolarity::Zero
            };
            structure::BinaryLiteral::new(column::Id::new(c), polarity)
        };
        for width in [1_u32, 2, 3, 16, 129] {
            let row: Vec<column::Id> = (0..width).map(|c| column::Id::new(c * 3)).collect();
            for count in [0_u32, 1, 2, 5, width] {
                let mut members: Vec<structure::BinaryLiteral> = (0..count.min(width))
                    .map(|k| lit(k * 3, k % 2 == 0))
                    .collect();
                // A repeated column under the other polarity is still covered.
                members.extend(members.first().map(|m| lit(m.column.get(), false)));
                let want = members.iter().all(|m| row.contains(&m.column));
                assert!(want);
                assert_eq!(
                    separate::row_covers_members(&members, row.iter().copied()),
                    want
                );
                members.push(lit(width * 3 + 1, true));
                assert!(!separate::row_covers_members(&members, row.iter().copied()));
            }
        }
    }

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

    #[test]
    fn tightest_vub_of_col_prefers_smallest_lp_slack_with_deterministic_ties() {
        let mut table = structure::VubTable::new();
        let x = column::Id::new(0);
        let y_loose = column::Id::new(1);
        let y_tight = column::Id::new(2);
        let y_tie = column::Id::new(3);
        let global = structure::global_validity();

        table.insert(structure::VubEntry {
            variable: x,
            binary: y_loose,
            factor: 100,
            offset: 0,
            validity: global,
        });
        table.insert(structure::VubEntry {
            variable: x,
            binary: y_tight,
            factor: -10,
            offset: 10,
            validity: global,
        });
        table.insert(structure::VubEntry {
            variable: x,
            binary: y_tie,
            factor: 10,
            offset: 0,
            validity: global,
        });

        // At x = 6, y_loose = 0.5 (slack 44), y_tight = 0.4 (slack 0), y_tie = 0.6 (slack 0):
        // y_tight comes before y_tie by canonical binary column Id (2 < 3).
        let point = [6.0, 0.5, 0.4, 0.6];
        let picked =
            separate::tightest_vub_of_col(&table, x, &point, objective::LevelId::new(0), None)
                .expect("tightest VUB");
        assert_eq!(picked.binary, y_tight);
        assert_eq!(picked.factor, -10);
    }

    #[test]
    fn derived_vub_index_handles_binary_binary_non_divisible_vlb_and_structure_merge() {
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let x = b.add_continuous(0, 100).expect("x");
        // Binary-binary VUB/VLB: y0 - y1 <= 0  =>  y0 <= y1 and y1 >= y0.
        b.add_linear_domain(
            vec![(y0, 1), (y1, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("bin_bin");
        // Non-divisible VUB: 2*x - 3*y0 <= 5  =>  x <= 1*y0 + 3 (ceil(5/2)=3, ceil(8/2)=4).
        b.add_linear_domain(
            vec![(x, 2), (y0, -3)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("non_div_vub");
        // Non-divisible VLB: -2*x + 3*y1 <= -1  =>  x >= 2*y1 + 0 (floor(1/2)=0, floor(4/2)=2).
        b.add_linear_domain(
            vec![(x, -2), (y1, 3)],
            domain::Range::AtMost(-1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("non_div_vlb");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let mut derived =
            separate::DerivedVubIndex::from_bases(&prob, &col_sides, prob.validity(), None, &bases);

        let mut st = structure::Structure::new();
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y1,
            factor: 10,
            offset: 0,
            validity: prob.validity(),
        });
        // Also insert an existing derived entry to confirm merge deduplicates cleanly.
        st.vubs.insert(structure::VubEntry {
            variable: y0,
            binary: y1,
            factor: 1,
            offset: 0,
            validity: prob.validity(),
        });
        derived.merge_vub_table(&prob, &st.vubs);

        assert_eq!(derived.table.entries_of(y0).len(), 1);
        assert_eq!(derived.table.entries_of(x).len(), 2);
        assert!(
            derived
                .table
                .entries_of(x)
                .iter()
                .any(|e| e.binary == y0 && e.factor == 1 && e.offset == 3)
        );
        assert_eq!(derived.vlb_table.entries_of(y1).len(), 1);
        assert_eq!(derived.vlb_table.entries_of(x).len(), 1);
        assert!(
            derived
                .vlb_table
                .entries_of(x)
                .iter()
                .any(|e| e.binary == y1 && e.factor == 2 && e.offset == 0)
        );

        let point = [0.5_f64, 0.5_f64, 1.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let vub_x = derived
            .table
            .entries_of(x)
            .iter()
            .find(|e| e.binary == y0)
            .copied()
            .expect("vub_x");
        assert!(separate::find_vub_row_premise(&env, &bases, vub_x).is_some());
        let vlb_x = *derived.vlb_table.entries_of(x).first().expect("vlb_x");
        assert!(env.derived_vlb_premise(vlb_x).is_some());
    }

    #[test]
    fn find_vub_row_premise_handles_negative_ax_lower_bound_and_remainder_sub() {
        let mut b = builder::Builder::new();
        let bin = b.add_binary().expect("bin");
        let x_free = b
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .expect("x_free"),
            )
            .expect("x_free_col");
        // `-2 * x_free + 10 * bin >= -20`  =>  `x_free <= 5 * bin + 10` (Lower bound row with ax < 0).
        let r0 = b
            .add_linear_domain(
                vec![(x_free, -2), (bin, 10)],
                domain::Range::AtLeast(-20),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(bin, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut st = structure::Structure::new();
        let vub_entry = structure::VubEntry {
            variable: x_free,
            binary: bin,
            factor: 5,
            offset: 10,
            validity: prob.validity(),
        };
        st.vubs.insert(vub_entry);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 1.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );

        let (premises, _) = separate::find_vub_row_premise(&env, &[], vub_entry)
            .expect("negative ax lower premise");
        assert_eq!(
            premises,
            vec![(
                milp_model::kernel::cut_proof::RowPremise::problem(r0, domain::Side::Lower, 2, -10),
                1
            )]
        );

        let sub = separate::lookup_remainder_sub(&env, &[], x_free, domain::Side::Upper)
            .expect("remainder sub");
        assert_eq!(sub.binary, bin);
        assert_eq!(sub.factor, 5);
        assert_eq!(sub.offset, 10);

        let proof = milp_model::kernel::cut_proof::CutProof::combined(
            prob.validity(),
            milp_model::kernel::cut_proof::CombinedProof::new(
                vec![(
                    milp_model::kernel::cut_proof::RowPremise::problem(
                        r0,
                        domain::Side::Lower,
                        2,
                        -10,
                    ),
                    1,
                )],
                Vec::new(),
                1,
                milp_model::kernel::cut_proof::RoundMode::Exact,
            ),
        );
        let deriv =
            exact::Derivation::new(vec![(x_free, 1), (bin, 1_000_000)], 1_000_000).expect("deriv");
        let cut = separate::finalize_cut_bounded_dynamism_with_fallback(
            &deriv,
            milp_model::kernel::cut::SeparatorSlot::Mir,
            &env,
            &[],
            proof,
            16,
        )
        .expect("fallback substitution succeeds on unbounded column");
        assert!(cut.dynamism().is_some_and(|d| d <= 16));
    }
}

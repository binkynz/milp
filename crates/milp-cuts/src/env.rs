//! Shared separation environment, provenance helpers, and exact cut finalization.
//!
//! Collects canonical exact `a^T x <= rhs` inequalities via [`collect_base_inequalities`] while isolating
//! binary-literal, scope-joining, remainder-substitution, and cut-finalization helpers shared
//! across all cutting-plane families.

mod bases;
pub(crate) mod remainder;

use std::collections::BTreeMap;

use milp_core::problem::{self, column, constraint, objective};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, util};
use milp_model::kernel::{cut, cut_proof as cp, structure};
use milp_model::policy;

pub use self::bases::{
    ActiveCutSnapshot, BaseInequality, BaseSlices, SupportBaseLookup, collect_base_inequalities,
    collect_cut_bases,
};
use crate::families::flow::twin;
use crate::families::mir::cycle;
use crate::{exact, settings, vub};

/// Checks whether a column has binary `{0, 1}` exact bounds at the current relaxation.
#[must_use]
pub fn is_binary_domain(col: &column::Column, sides: exact::BoundSides) -> bool {
    col.integrality() == column::Integrality::Integer
        && sides.exact_lower() == Some(0)
        && sides.exact_upper() == Some(1)
}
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

    /// Value of `col` at the relaxation point, `0.0` for a column outside it.
    pub(crate) fn value(&self, col: column::Id) -> f64 {
        self.point.get(col.slot()).copied().unwrap_or(0.0)
    }

    /// Whether `cut` has finite efficacy of at least `min_efficacy` at the relaxation point.
    pub(crate) fn is_separated_by(&self, cut: &cut::Cut, min_efficacy: f64) -> bool {
        let efficacy = cut.efficacy(self.point);
        efficacy.is_finite() && efficacy >= min_efficacy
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
    /// Whether the relaxation bounds rest on a symmetry-breaking step.
    sym_tainted: bool,
}

impl<'a> SeparationScope<'a> {
    /// Creates a scope with explicit `validity` and `level` (`lineage = None`).
    #[must_use]
    pub const fn root(validity: validity::Validity, level: objective::LevelId) -> Self {
        Self::guarded(
            validity::ValidityGuard::from_authorized(validity, false),
            level,
        )
    }

    /// Creates a scope whose cuts inherit the symmetry taint of `guard` (`lineage = None`).
    #[must_use]
    pub const fn guarded(guard: validity::ValidityGuard, level: objective::LevelId) -> Self {
        Self {
            validity: guard.validity(),
            level,
            lineage: None,
            sym_tainted: guard.is_sym_tainted(),
        }
    }

    /// Guards a `validity` derived inside this scope, carrying over the scope's symmetry taint.
    #[must_use]
    pub const fn guard(&self, validity: validity::Validity) -> validity::ValidityGuard {
        validity::ValidityGuard::from_authorized(validity, self.sym_tainted)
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
    derived_vubs: Option<&'a vub::DerivedVubIndex>,
    /// Twin capacity rows of the formulation, once a root round has indexed them.
    twins: Option<&'a twin::TwinIndex>,
    /// Potential rows of the formulation, once a root round has indexed them.
    cycles: Option<cycle::RoundCycles<'a>>,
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
            twins: None,
            cycles: None,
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
    pub const fn with_derived_vubs(mut self, derived_vubs: &'a vub::DerivedVubIndex) -> Self {
        self.derived_vubs = Some(derived_vubs);
        self
    }

    /// Attaches the twin capacity rows of the formulation.
    #[must_use]
    pub(crate) const fn with_twins(mut self, twins: Option<&'a twin::TwinIndex>) -> Self {
        self.twins = twins;
        self
    }

    /// Attaches the potential rows of the formulation.
    #[must_use]
    pub(crate) const fn with_cycles(mut self, cycles: Option<cycle::RoundCycles<'a>>) -> Self {
        self.cycles = cycles;
        self
    }

    pub(crate) const fn cycles(&self) -> Option<cycle::RoundCycles<'a>> {
        self.cycles
    }

    pub(crate) const fn twins(&self) -> Option<&'a twin::TwinIndex> {
        self.twins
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

    /// Returns the attached [`vub::DerivedVubIndex`] when populated.
    #[must_use]
    pub const fn derived_vubs(&self) -> Option<&'a vub::DerivedVubIndex> {
        self.derived_vubs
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

    /// Whether this pass must stop: `work` used up the budget or cancellation was signaled.
    pub(crate) fn must_stop(&self, work: u64) -> bool {
        work >= self.control.budget || self.is_cancelled()
    }

    /// Whether `col` is an integer variable with exact `{0, 1}` relaxation bounds.
    pub(crate) fn is_binary(&self, col: column::Id) -> bool {
        is_binary_column(self.model.problem, self.relaxation.col_sides, col)
    }

    /// Total value of `lits` at the relaxation point.
    pub(crate) fn literal_sum(&self, lits: &[structure::BinaryLiteral]) -> f64 {
        lits.iter()
            .map(|&lit| literal_value(lit, self.relaxation.point))
            .sum()
    }

    /// Value of `col` when its exact relaxation bounds coincide.
    pub(crate) fn fixed_value(&self, col: column::Id) -> Option<i64> {
        self.relaxation.col_sides.get(col.slot())?.fixed_value()
    }

    /// Shifts every column of nonzero coefficient to its nearer bound, or returns `None` when one
    /// has no bounds.
    pub(crate) fn shifted_integers(
        &self,
        coeffs: BTreeMap<column::Id, i128>,
    ) -> Option<Vec<exact::shifted::ShiftedIntVar>> {
        coeffs
            .into_iter()
            .filter(|&(_, coeff)| coeff != 0)
            .map(|(col, coeff)| {
                let sides = self.relaxation.col_sides.get(col.slot())?;
                exact::shifted::ShiftedIntVar::new(
                    col,
                    sides.exact_lower(),
                    sides.exact_upper(),
                    coeff,
                    self.relaxation.value(col),
                )
            })
            .collect()
    }

    /// Whether a fact of the given `validity` holds at the active level and node.
    pub(crate) fn is_active(&self, validity: validity::Validity) -> bool {
        structure::is_valid_at(validity, self.scope.level, self.scope.lineage)
    }

    /// Joins `validity` with the validity of the active scope.
    pub(crate) fn join_scope(&self, validity: validity::Validity) -> Option<validity::Validity> {
        join_validity(validity, self.scope.validity, self.scope.lineage)
    }

    /// Joins `validity` with the active scope unless every one of `cols` is globally binary.
    pub(crate) fn join_scope_unless_binary(
        &self,
        validity: validity::Validity,
        mut cols: impl Iterator<Item = column::Id>,
    ) -> Option<validity::Validity> {
        if cols.all(|col| is_global_binary_column(self.model.problem, col)) {
            return Some(validity);
        }
        self.join_scope(validity)
    }
}

/// Execution completion status of a separator call.
///
/// Separators themselves report only [`SeparationStatus::Completed`] or
/// [`SeparationStatus::Cancelled`]; whoever sized the pass tells a finished scan from a truncated
/// one through [`SeparationStatus::within_budget`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SeparationStatus {
    /// Separator returned without observing cancellation.
    Completed,
    /// Separator spent its whole work budget, so finding nothing says nothing about the family.
    BudgetExhausted,
    /// Separator halted cleanly upon observing cancellation.
    Cancelled,
}

impl SeparationStatus {
    /// Refines [`SeparationStatus::Completed`] into [`SeparationStatus::BudgetExhausted`] when the
    /// pass spent at least `budget`.
    #[must_use]
    pub const fn within_budget(self, work: u64, budget: u64) -> Self {
        match self {
            Self::Completed if work >= budget => Self::BudgetExhausted,
            _ => self,
        }
    }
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

/// Rewrites `sum members <= 1` over raw columns, returning its terms and right-hand side.
pub(crate) fn clique_row(
    members: &[structure::BinaryLiteral],
) -> Option<(Vec<(column::Id, i128)>, i128)> {
    let mut terms = Vec::with_capacity(members.len());
    let mut upper = 1_i128;
    for &lit in members {
        let (term, constant) = literal_restore(lit, 1)?;
        upper = upper.checked_sub(constant)?;
        terms.push(term);
    }

    Some((terms, upper))
}

/// Row premises proving an implication about `lit`, with their validity joined to `validity`.
///
/// Without a usable `support` row the premises are empty, which only an uncertified run accepts.
pub(crate) fn implication_rows(
    env: &SeparationEnv<'_>,
    lookup: Option<&SupportBaseLookup<'_>>,
    support: Option<constraint::Id>,
    lit: structure::BinaryLiteral,
    validity: validity::Validity,
) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
    if let (Some(lookup), Some(support_id)) = (lookup, support)
        && let Some((rows, row_val)) = lookup.row_premises_from_support(env, support_id, &[lit])
        && !rows.is_empty()
    {
        let joined = join_validity(validity, row_val, env.scope.lineage)?;
        return Some((rows, joined));
    }

    (!env.is_certified_vipr()).then(|| (Vec::new(), validity))
}

/// Row premises with every weight multiplied by `factor`.
pub(crate) fn scaled_rows(
    rows: &[(cp::RowPremise, i128)],
    factor: i128,
) -> Option<Vec<(cp::RowPremise, i128)>> {
    rows.iter()
        .map(|&(premise, weight)| Some((premise, weight.checked_mul(factor)?)))
        .collect()
}

/// Returns `true` when `col` exists in `problem` and is an integer variable.
pub(crate) fn is_integer_column(problem: &problem::Problem, col: column::Id) -> bool {
    problem
        .columns()
        .get(col)
        .is_some_and(|c| c.integrality() == column::Integrality::Integer)
}

/// Returns `true` when `col` exists in `problem` and is a continuous variable.
pub(crate) fn is_continuous_column(problem: &problem::Problem, col: column::Id) -> bool {
    problem
        .columns()
        .get(col)
        .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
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

    is_binary_domain(cdef, *sides)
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

/// Converts [`exact::Derivation`] into [`cut::Cut`] using `env`'s relaxation bounds and fallback
/// VUB/VLB substitution when exact remainder absorption is required.
#[must_use]
pub fn finalize_cut_with_fallback(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    bases: BaseSlices<'_>,
    proof: cp::CutProof,
) -> Option<cut::Cut> {
    deriv.build_cut_with_fallback(
        slot,
        exact::FallbackContext {
            problem: env.model.problem,
            bound_sides: env.relaxation.col_sides,
            lineage: env.scope.lineage,
            node_validity: Some(env.scope.validity),
            certified: env.certified,
        },
        proof,
        |col, side| remainder::lookup_remainder_sub(env, bases, col, side),
    )
}

/// Finalizes `deriv` without base substitutions, keeping the cut only when its efficacy at the
/// relaxation point is at least `min_efficacy`.
pub(crate) fn finalize_separated(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    proof: cp::CutProof,
    min_efficacy: f64,
) -> Option<cut::Cut> {
    finalize_cut_with_fallback(deriv, slot, env, BaseSlices::default(), proof)
        .filter(|cut| env.relaxation.is_separated_by(cut, min_efficacy))
}

/// Inputs for [`finalize_repaired`] when repairing a high-dynamism derivation via tiny-term
/// relaxation and checked premise rescaling.
pub struct RepairContext<'a> {
    /// Column exact lower/upper bound sides used to relax tiny terms.
    pub bound_sides: &'a [exact::BoundSides],
    /// Pre-collected canonical base inequalities used for VUB/VLB remainder substitution.
    pub bases: BaseSlices<'a>,
    /// Maximum allowed coefficient dynamism after relaxation.
    pub max_dynamism: u128,
    /// Scope validity of the derivation.
    pub validity: validity::Validity,
    /// Row premises of the combined derivation.
    pub row_premises: Vec<(cp::RowPremise, i128)>,
    /// Existing column premises of the combined derivation.
    pub col_premises: Vec<(cp::ColumnPremise, i128)>,
    /// Exact divisor applied to the combined inequality.
    pub divisor: i128,
    /// Rounding mode of the combined derivation.
    pub round_mode: cp::RoundMode,
}

/// Attempts exact tiny-term relaxation under `repair.max_dynamism`, rescales every newly consumed
/// column bound premise by `repair.divisor` using checked multiplication, and finalizes the
/// repaired inequality through [`finalize_cut_with_fallback`].
#[must_use]
pub fn finalize_repaired(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    repair: RepairContext<'_>,
    work: &mut u64,
) -> Option<cut::Cut> {
    let (repaired_deriv, extra_col_premises) =
        deriv.relax_tiny_terms(repair.bound_sides, repair.max_dynamism)?;
    *work = work
        .saturating_add(exact::merge_ops(repaired_deriv.len()))
        .saturating_add(util::sat_u64(repaired_deriv.len()));
    let mut repaired_cols = repair.col_premises;
    repaired_cols.reserve(extra_col_premises.len());
    let mut validity = repair.validity;
    for (col_prem, weight) in extra_col_premises {
        if weight != 0
            && !column_bound_is_global(
                env.model.problem,
                col_prem.column,
                col_prem.side,
                col_prem.value,
            )
        {
            validity = join_validity(validity, env.scope.validity, env.scope.lineage)?;
        }
        let scaled = weight.checked_mul(repair.divisor)?;
        repaired_cols.push((col_prem, scaled));
    }
    let repaired_proof = cp::CutProof::combined(
        env.scope.guard(validity),
        cp::CombinedProof::new(
            repair.row_premises,
            repaired_cols,
            repair.divisor,
            repair.round_mode,
        ),
    );
    finalize_cut_with_fallback(&repaired_deriv, slot, env, repair.bases, repaired_proof)
}

/// Attempts exact tiny-term relaxation under `max_dynamism` for a non-VIPR derivation without a
/// combined proof, joining `env.scope.validity` whenever any relaxed column bound is non-global.
#[must_use]
pub(crate) fn finalize_repaired_uncertified(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    bound_sides: &[exact::BoundSides],
    max_dynamism: u128,
    mut validity: validity::Validity,
    work: &mut u64,
) -> Option<cut::Cut> {
    let (repaired_deriv, extra_col_premises) = deriv.relax_tiny_terms(bound_sides, max_dynamism)?;
    *work = work
        .saturating_add(exact::merge_ops(repaired_deriv.len()))
        .saturating_add(util::sat_u64(repaired_deriv.len()));
    for (col_prem, weight) in extra_col_premises {
        if weight != 0
            && !column_bound_is_global(
                env.model.problem,
                col_prem.column,
                col_prem.side,
                col_prem.value,
            )
        {
            validity = join_validity(validity, env.scope.validity, env.scope.lineage)?;
        }
    }
    let repaired_proof = cp::CutProof::uncertified(env.scope.guard(validity));
    finalize_cut_with_fallback(
        &repaired_deriv,
        slot,
        env,
        BaseSlices::default(),
        repaired_proof,
    )
}

/// Converts [`exact::Derivation`] into [`cut::Cut`] bounded by `max_dynamism`, using exact VUB/VLB
/// remainder substitution for unbounded columns when needed.
#[must_use]
pub fn finalize_cut_bounded_dynamism_with_fallback(
    deriv: &exact::Derivation,
    slot: cut::SeparatorSlot,
    env: &SeparationEnv<'_>,
    bases: BaseSlices<'_>,
    proof: cp::CutProof,
    max_dynamism: u128,
) -> Option<cut::Cut> {
    deriv.build_cut_bounded_dynamism_with_fallback(
        slot,
        exact::FallbackContext {
            problem: env.model.problem,
            bound_sides: env.relaxation.col_sides,
            lineage: env.scope.lineage,
            node_validity: Some(env.scope.validity),
            certified: env.certified,
        },
        proof,
        max_dynamism,
        |col, side| remainder::lookup_remainder_sub(env, bases, col, side),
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
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::{cut, cut_proof as cp, structure};

    use crate::{env, exact};

    #[test]
    fn only_completed_passes_that_spent_their_budget_are_exhausted() {
        assert_eq!(
            env::SeparationStatus::Completed.within_budget(7, 8),
            env::SeparationStatus::Completed
        );
        assert_eq!(
            env::SeparationStatus::Completed.within_budget(8, 8),
            env::SeparationStatus::BudgetExhausted
        );
        assert_eq!(
            env::SeparationStatus::Completed.within_budget(9, 8),
            env::SeparationStatus::BudgetExhausted
        );
        assert_eq!(
            env::SeparationStatus::Completed.within_budget(0, 0),
            env::SeparationStatus::BudgetExhausted
        );
        assert_eq!(
            env::SeparationStatus::Cancelled.within_budget(9, 8),
            env::SeparationStatus::Cancelled
        );
    }

    #[test]
    fn finalize_repaired_scales_relaxed_column_premises_by_divisor() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(2, 10).expect("x1");
        let _r0 = b
            .add_linear_domain(
                vec![(x0, 1000), (x1, 3)],
                domain::Range::AtMost(1006),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [1.0_f64, 2.0_f64];
        let env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &st),
            super::RelaxationState::new(&col_sides, &row_sides, &point),
            super::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let deriv = exact::Derivation::raw_exact(vec![(x0, 1000), (x1, 3)], 1006).expect("deriv");
        let mut work = 0_u64;
        let repaired = super::finalize_repaired(
            &deriv,
            cut::SeparatorSlot::Mir,
            &env,
            super::RepairContext {
                bound_sides: &col_sides,
                bases: super::BaseSlices::default(),
                max_dynamism: 100,
                validity: prob.validity(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                divisor: 7,
                round_mode: cp::RoundMode::Exact,
            },
            &mut work,
        )
        .expect("repaired cut");

        assert!(work > 0);
        assert_eq!(repaired.terms(), &[(x0, 1)]);
        assert_eq!(repaired.upper(), 1);
        let expected_premises = vec![(cp::ColumnPremise::new(x1, domain::Side::Lower, 2), 3 * 7)];
        assert!(
            matches!(&repaired.proof().evidence, cp::ProofEvidence::Combined(c)
                if c.divisor == 7_000 && c.columns == expected_premises),
            "expected Combined proof with divisor 7000 (7 * gcd 1000) and scaled column premise {expected_premises:?}, got {:?}",
            repaired.proof().evidence
        );
    }

    #[test]
    fn finalize_repaired_rejects_divisor_scaling_overflow() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(1, 10).expect("x1");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [1.0_f64, 1.0_f64];
        let env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &st),
            super::RelaxationState::new(&col_sides, &row_sides, &point),
            super::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let deriv = exact::Derivation::raw_exact(vec![(x0, 1000), (x1, 3)], 1003).expect("deriv");
        let mut work = 0_u64;
        let result = super::finalize_repaired(
            &deriv,
            cut::SeparatorSlot::Gomory,
            &env,
            super::RepairContext {
                bound_sides: &col_sides,
                bases: super::BaseSlices::default(),
                max_dynamism: 100,
                validity: prob.validity(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                divisor: i128::MAX,
                round_mode: cp::RoundMode::Exact,
            },
            &mut work,
        );
        assert!(result.is_none());
    }

    #[test]
    fn finalize_repaired_joins_local_validity_when_relaxing_tiny_terms() {
        use milp_core::space::{node as space_node, validity};

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let _r0 = b
            .add_linear_domain(
                vec![(x0, 1000), (x1, 3)],
                domain::Range::AtMost(1006),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let mut local_sides = exact::read_col_bound_sides(&prob);
        if let Some(slot) = local_sides.get_mut(x1.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(1, 10).expect("local x1"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [1.0_f64, 1.0_f64];
        let deriv = exact::Derivation::raw_exact(vec![(x0, 1000), (x1, 3)], 1006).expect("deriv");

        // Subtree scope downgrades repair.validity from Global to local_val.
        let root_id = space_node::NodeId::new(0, 0);
        let child_id = space_node::NodeId::new(0, 1);
        let local_val = validity::Validity::below(child_id);
        let root_lin = space_node::Lineage::root(root_id);
        let lineage = space_node::Lineage::below(&root_lin, child_id);
        let local_env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &st),
            super::RelaxationState::new(&local_sides, &row_sides, &point),
            super::SeparationScope::root(local_val, objective::LevelId::new(0))
                .with_lineage(Some(&lineage)),
        );
        let mut work = 0_u64;
        let repaired = super::finalize_repaired(
            &deriv,
            cut::SeparatorSlot::Mir,
            &local_env,
            super::RepairContext {
                bound_sides: &local_sides,
                bases: super::BaseSlices::default(),
                max_dynamism: 100,
                validity: prob.validity(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                divisor: 1,
                round_mode: cp::RoundMode::Exact,
            },
            &mut work,
        )
        .expect("repaired local cut");
        assert_eq!(repaired.validity(), local_val);
        assert_ne!(repaired.validity().region(), validity::Region::Global);

        // Root scope with level-scoped validity narrows an AllLevels proof to the root's Reach
        // (preserving Region::Global because root-tightened bounds hold across the entire tree
        // at that level/cutoff).
        let root_level_val =
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();
        let root_env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &st),
            super::RelaxationState::new(&local_sides, &row_sides, &point),
            super::SeparationScope::root(root_level_val, objective::LevelId::new(0)),
        );
        let mut g_work = 0_u64;
        let root_repaired = super::finalize_repaired(
            &deriv,
            cut::SeparatorSlot::Mir,
            &root_env,
            super::RepairContext {
                bound_sides: &local_sides,
                bases: super::BaseSlices::default(),
                max_dynamism: 100,
                validity: prob.validity(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                divisor: 1,
                round_mode: cp::RoundMode::Exact,
            },
            &mut g_work,
        )
        .expect("root-level bound repair should narrow reach");
        assert_eq!(root_repaired.validity(), root_level_val);
    }

    #[test]
    fn lookup_remainder_sub_joins_local_validity_in_all_three_branches() {
        use milp_core::problem::column;
        use milp_core::space::{node as space_node, validity};

        let mut b = builder::Builder::new();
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
        // Globally [0, 5], NOT binary; locally restricted to [0, 1].
        let b_loc = b.add_integer(0, 5).expect("b_loc");
        let r_vub = b
            .add_linear_domain(
                vec![(x_free, 1), (b_loc, -5)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r_vub");
        let r_vlb = b
            .add_linear_domain(
                vec![(x_free, -1), (b_loc, 2)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r_vlb");
        b.add_level(
            objective::Sense::Minimize,
            [(b_loc, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut local_sides = exact::read_col_bound_sides(&prob);
        if let Some(slot) = local_sides.get_mut(b_loc.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(0, 1).expect("local binary"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = super::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let root_id = space_node::NodeId::new(0, 0);
        let child_id = space_node::NodeId::new(0, 1);
        let sibling_id = space_node::NodeId::new(0, 2);
        let local_val = validity::Validity::below(child_id);
        let sibling_val = validity::Validity::below(sibling_id);
        let root_lin = space_node::Lineage::root(root_id);
        let lineage = space_node::Lineage::below(&root_lin, child_id);
        let point = [1.0_f64, 0.5_f64];

        let mut st = structure::Structure::new();
        st.vubs.insert(structure::VubEntry {
            variable: x_free,
            binary: b_loc,
            factor: 5,
            offset: 0,
            validity: prob.validity(),
        });
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &local_sides,
            local_val,
            Some(&lineage),
            super::BaseSlices::new(&bases),
        );

        let local_env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &st),
            super::RelaxationState::new(&local_sides, &row_sides, &point),
            super::SeparationScope::root(local_val, objective::LevelId::new(0))
                .with_lineage(Some(&lineage)),
        )
        .with_derived_vubs(&derived);

        // Branch 1: VUB path joins local scope validity.
        let vub_sub = super::remainder::lookup_remainder_sub(
            &local_env,
            super::BaseSlices::default(),
            x_free,
            domain::Side::Upper,
        )
        .expect("vub sub");
        assert_eq!(vub_sub.validity, local_val);

        // Branch 2: VLB path joins local scope validity.
        let vlb_sub = super::remainder::lookup_remainder_sub(
            &local_env,
            super::BaseSlices::default(),
            x_free,
            domain::Side::Lower,
        )
        .expect("vlb sub");
        assert_eq!(vlb_sub.validity, local_val);

        // Branch 3: `bases` fallback joins local scope validity and skips sibling bases.
        let empty_st = structure::Structure::new();
        let fallback_env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &empty_st),
            super::RelaxationState::new(&local_sides, &row_sides, &point),
            super::SeparationScope::root(local_val, objective::LevelId::new(0))
                .with_lineage(Some(&lineage)),
        );
        let sibling_base = super::BaseInequality {
            derivation: exact::Derivation::raw_exact(vec![(x_free, 1), (b_loc, -3)], 0)
                .expect("sib deriv"),
            rows: vec![(cp::RowPremise::problem(r_vub, domain::Side::Upper, 1, 0), 1)],
            validity: sibling_val,
        };
        let global_base = super::BaseInequality {
            derivation: exact::Derivation::raw_exact(vec![(x_free, 1), (b_loc, -5)], 0)
                .expect("glob deriv"),
            rows: vec![(cp::RowPremise::problem(r_vub, domain::Side::Upper, 1, 0), 1)],
            validity: prob.validity(),
        };
        let global_vlb_base = super::BaseInequality {
            derivation: exact::Derivation::raw_exact(vec![(x_free, -1), (b_loc, 2)], 0)
                .expect("glob vlb deriv"),
            rows: vec![(cp::RowPremise::problem(r_vlb, domain::Side::Upper, 1, 0), 1)],
            validity: prob.validity(),
        };
        let fb_up = super::remainder::lookup_remainder_sub(
            &fallback_env,
            super::BaseSlices::new(&[sibling_base, global_base.clone()]),
            x_free,
            domain::Side::Upper,
        )
        .expect("fallback upper");
        assert_eq!(fb_up.factor, 5);
        assert_eq!(fb_up.validity, local_val);

        let fb_lo = super::remainder::lookup_remainder_sub(
            &fallback_env,
            super::BaseSlices::new(&[global_vlb_base]),
            x_free,
            domain::Side::Lower,
        )
        .expect("fallback lower");
        assert_eq!(fb_lo.factor, 2);
        assert_eq!(fb_lo.validity, local_val);

        // Under root-level scoped validity, all three branches narrow AllLevels to root's Reach
        // while preserving Region::Global.
        let root_level_val =
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();
        let root_derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &local_sides,
            root_level_val,
            None,
            super::BaseSlices::new(&bases),
        );
        let root_env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &st),
            super::RelaxationState::new(&local_sides, &row_sides, &point),
            super::SeparationScope::root(root_level_val, objective::LevelId::new(0)),
        )
        .with_derived_vubs(&root_derived);
        assert_eq!(
            super::remainder::lookup_remainder_sub(
                &root_env,
                super::BaseSlices::default(),
                x_free,
                domain::Side::Upper
            )
            .expect("root vub sub")
            .validity,
            root_level_val
        );
        assert_eq!(
            super::remainder::lookup_remainder_sub(
                &root_env,
                super::BaseSlices::default(),
                x_free,
                domain::Side::Lower
            )
            .expect("root vlb sub")
            .validity,
            root_level_val
        );
        let root_fb_env = super::SeparationEnv::new(
            super::ModelContext::new(&prob, &empty_st),
            super::RelaxationState::new(&local_sides, &row_sides, &point),
            super::SeparationScope::root(root_level_val, objective::LevelId::new(0)),
        );
        assert_eq!(
            super::remainder::lookup_remainder_sub(
                &root_fb_env,
                super::BaseSlices::new(&[global_base]),
                x_free,
                domain::Side::Upper
            )
            .expect("root fallback sub")
            .validity,
            root_level_val
        );
    }
}

//! Shared separation environment, provenance helpers, and exact cut finalization.
//!
//! Collects canonical exact `a^T x <= rhs` inequalities via [`collect_base_inequalities`] while isolating
//! binary-literal, scope-joining, remainder-substitution, and cut-finalization helpers shared
//! across all cutting-plane families.

mod bases;

use std::collections::BTreeMap;

use milp_core::problem::{self, column, objective};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain};
use milp_model::kernel::{cut, cut_proof as cp, structure};
use milp_model::policy;

pub use self::bases::{
    ActiveCutSnapshot, BaseInequality, SupportBaseLookup, collect_base_inequalities,
    collect_cut_bases,
};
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
    derived_vubs: Option<&'a vub::DerivedVubIndex>,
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
    pub const fn with_derived_vubs(mut self, derived_vubs: &'a vub::DerivedVubIndex) -> Self {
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

/// Inputs for [`finalize_repaired`] when repairing a high-dynamism derivation via tiny-term
/// relaxation and checked premise rescaling.
pub struct RepairContext<'a> {
    /// Column exact lower/upper bound sides used to relax tiny terms.
    pub bound_sides: &'a [exact::BoundSides],
    /// Pre-collected canonical base inequalities used for VUB/VLB remainder substitution.
    pub bases: &'a [BaseInequality],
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
        .saturating_add(u64::try_from(repaired_deriv.len()).unwrap_or(u64::MAX));
    let mut repaired_cols = repair.col_premises;
    repaired_cols.reserve(extra_col_premises.len());
    for (col_prem, weight) in extra_col_premises {
        let scaled = weight.checked_mul(repair.divisor)?;
        repaired_cols.push((col_prem, scaled));
    }
    let repaired_proof = cp::CutProof::combined(
        repair.validity,
        cp::CombinedProof::new(
            repair.row_premises,
            repaired_cols,
            repair.divisor,
            repair.round_mode,
        ),
    );
    finalize_cut_with_fallback(&repaired_deriv, slot, env, repair.bases, repaired_proof)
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
            let Some((rows, row_val)) = vub::find_vub_row_premise(env, bases, vub) else {
                continue;
            };
            let Some(val) = join_validity(vub.validity, row_val, env.scope.lineage) else {
                continue;
            };
            let Some(vub_mag) = vub.factor.checked_abs() else {
                continue;
            };
            let mut col_premises = Vec::new();
            push_local_binary_premises(
                env.model.problem,
                vub.binary,
                vub.factor < 0,
                vub_mag,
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
            let Some(vlb_mag) = vlb.factor.checked_abs() else {
                continue;
            };
            let mut col_premises = Vec::new();
            push_local_binary_premises(
                env.model.problem,
                vlb.binary,
                vlb.factor < 0,
                vlb_mag,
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
                let mag = factor.checked_abs()?;
                push_local_binary_premises(
                    env.model.problem,
                    bin,
                    factor < 0,
                    mag,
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
                let mag = a_bin.checked_abs()?;
                push_local_binary_premises(
                    env.model.problem,
                    bin,
                    a_bin < 0,
                    mag,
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
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::{cut, cut_proof as cp, structure};

    use crate::exact;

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
                bases: &[],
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
                bases: &[],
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
}

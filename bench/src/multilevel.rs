//! Deterministic multi-objective OR benchmark generator and exact verifier for
//! `milp-bench run --suite multilevel`.
//!
//! Generates 22 feasible multi-level instances across 6 canonical OR families (4 variants each of
//! `block_assign_part`, `fac_cap_minmax`, `sparse_bundle_setpack`, and `multi_knap_fixed`, plus
//! 3 variants each of `cond_card_cover` and `wide_sparse_assign`, spanning 417–9,020 variables
//! and 2–8 lexicographic levels) using `SplitMix64`, supports deterministic row/column
//! permutation, solves via `milp::model`, and independently verifies outcomes.

mod assign_cover;
mod knapsack_wide;
mod run;

use std::num::NonZeroU64;
use std::time::Duration;

use milp::options;

const SUITE_SEED: u64 = 0x9b6e_34a7_52d1_8f03;

/// Variable integrality and finite interval domain in a [`SpecModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecVarKind {
    /// Binary `0..=1` variable.
    Binary,
    /// Bounded integer variable `lo..=hi`.
    Integer(i64, i64),
    /// Bounded continuous variable `lo..=hi`.
    Continuous(i64, i64),
}

/// Column definition inside a [`SpecModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecVar {
    /// Variable integrality and bounds.
    pub kind: SpecVarKind,
}

/// Exact integer row activity range inside a [`SpecModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecRange {
    /// `lhs == rhs`.
    Equal(i64),
    /// `lhs >= rhs`.
    AtLeast(i64),
    /// `lhs <= rhs`.
    AtMost(i64),
}

/// Linear constraint inside a [`SpecModel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecRow {
    /// Canonical `(column_index, coefficient)` pairs.
    pub terms: Vec<(usize, i64)>,
    /// Allowed integer activity range.
    pub range: SpecRange,
}

/// Indicator activation value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecActiveOn {
    /// Triggered when `binary_col == 0`.
    Zero,
    /// Triggered when `binary_col == 1`.
    One,
}

/// Indicator implication `binary_col == on => sum terms in range`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecIndicator {
    /// Binary trigger column index.
    pub binary_col: usize,
    /// Trigger value (`Zero` or `One`).
    pub on: SpecActiveOn,
    /// Consequent linear constraint terms.
    pub terms: Vec<(usize, i64)>,
    /// Consequent activity range.
    pub range: SpecRange,
}

/// Lexicographic hold tolerance rule on a [`SpecLevel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecHold {
    /// Enforce exact optimal value hold.
    Exact,
    /// Relative degradation allowance `num / den`.
    Relative(i64, i64),
    /// Absolute degradation allowance `num / den`.
    Absolute(i64, i64),
}

/// One minimized lexicographic priority level and optional per-level option overrides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecLevel {
    /// Canonical `(column_index, coefficient)` pairs (minimized).
    pub terms: Vec<(usize, i64)>,
    /// Downstream hold tolerance rule.
    pub hold: SpecHold,
    /// Optional per-level work cap override.
    pub work_limit: Option<u64>,
    /// Whether to apply `UnsettledPolicy::DropHold` on this level.
    pub drop_hold_unsettled: bool,
}

/// Canonical solver-independent representation of a generated multi-level MIP instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecModel {
    /// Columns in canonical index order.
    pub cols: Vec<SpecVar>,
    /// Linear constraints in canonical row order.
    pub rows: Vec<SpecRow>,
    /// Native indicator constraints.
    pub indicators: Vec<SpecIndicator>,
    /// Lexicographic objective levels in priority order.
    pub levels: Vec<SpecLevel>,
    /// Primary tie-break preferences `(column_index, +1 max / -1 min)`.
    pub ties: Vec<(usize, i8)>,
}

impl SpecModel {
    pub(super) fn new() -> Self {
        Self {
            cols: Vec::new(),
            rows: Vec::new(),
            indicators: Vec::new(),
            levels: Vec::new(),
            ties: Vec::new(),
        }
    }

    pub(super) fn push_bin(&mut self) -> usize {
        let idx = self.cols.len();
        self.cols.push(SpecVar {
            kind: SpecVarKind::Binary,
        });
        idx
    }

    pub(super) fn push_int(&mut self, lo: i64, hi: i64) -> usize {
        let idx = self.cols.len();
        self.cols.push(SpecVar {
            kind: SpecVarKind::Integer(lo, hi),
        });
        idx
    }

    pub(super) fn push_real(&mut self, lo: i64, hi: i64) -> usize {
        let idx = self.cols.len();
        self.cols.push(SpecVar {
            kind: SpecVarKind::Continuous(lo, hi),
        });
        idx
    }

    pub(super) fn push_row(&mut self, terms: Vec<(usize, i64)>, range: SpecRange) {
        self.rows.push(SpecRow {
            terms: canonical_terms(terms),
            range,
        });
    }

    pub(super) fn push_indicator(
        &mut self,
        binary_col: usize,
        on: SpecActiveOn,
        terms: Vec<(usize, i64)>,
        range: SpecRange,
    ) {
        self.indicators.push(SpecIndicator {
            binary_col,
            on,
            terms: canonical_terms(terms),
            range,
        });
    }

    pub(super) fn push_level(&mut self, level: SpecLevel) {
        self.levels.push(SpecLevel {
            terms: canonical_terms(level.terms),
            ..level
        });
    }
}

/// One deterministically generated multi-objective benchmark instance.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultilevelInstance {
    /// Canonical instance identifier.
    pub name: String,
    /// OR structural family name (`block_assign_part`, `fac_cap_minmax`,
    /// `sparse_bundle_setpack`, `multi_knap_fixed`, `cond_card_cover`, or `wide_sparse_assign`).
    pub family: &'static str,
    /// Canonical permutation-ready formulation specification.
    pub spec: SpecModel,
}

/// Request parameters for executing one [`MultilevelInstance`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct MultilevelRunRequest {
    /// Deterministic work-unit budget per instance.
    pub work_limit: u64,
    /// Optional branch-and-bound node limit overriding work-unit budgets (`1` = root only).
    pub node_limit: Option<NonZeroU64>,
    /// Number of parallel solver worker threads (`>= 1`).
    pub threads: u16,
    /// Base solver configuration.
    pub options: options::Options,
    /// Optional per-instance wall-clock safety net.
    pub timeout: Option<Duration>,
    /// Optional deterministic row/column permutation index.
    pub permutation: Option<u32>,
    /// Optional per-component deterministic ablation overrides.
    pub ablation: Option<milp_model::ablation::AblationOverrides>,
}

pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    pub(super) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

        z ^ (z >> 31)
    }

    pub(super) fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = u128::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(1);
        let rem = u128::from(self.next_u64()) % span;
        let delta = i128::try_from(rem).unwrap_or(0);

        i64::try_from(i128::from(lo) + delta).unwrap_or(lo)
    }

    pub(super) fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        if lo >= hi {
            return lo;
        }
        let span = u64::try_from(hi - lo + 1).unwrap_or(1);
        let rem = self.next_u64() % span;

        lo + usize::try_from(rem).unwrap_or(0)
    }

    pub(super) fn coin(&mut self, num: u64, den: u64) -> bool {
        den > 0 && (self.next_u64() % den) < num
    }

    pub(super) fn shuffle(&mut self, values: &mut [usize]) {
        for i in (1..values.len()).rev() {
            let bound = u64::try_from(i.saturating_add(1)).unwrap_or(u64::MAX);
            let j = usize::try_from(self.next_u64() % bound).unwrap_or(0);
            values.swap(i, j);
        }
    }
}

fn hash_name(name: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in name.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn canonical_terms(raw: Vec<(usize, i64)>) -> Vec<(usize, i64)> {
    let mut map = std::collections::BTreeMap::new();
    for (col, coeff) in raw {
        if coeff != 0 {
            let entry = map.entry(col).or_insert(0_i64);
            *entry = entry.saturating_add(coeff);
        }
    }
    map.into_iter().filter(|&(_, c)| c != 0).collect()
}

/// Generates the canonical 22-instance deterministic multi-objective benchmark suite across all 6
/// general OR families (`block_assign_part`, `fac_cap_minmax`, `sparse_bundle_setpack`,
/// `multi_knap_fixed`, `cond_card_cover`, `wide_sparse_assign`).
#[must_use]
pub fn generate_suite() -> Vec<MultilevelInstance> {
    let mut rng = SplitMix64::new(SUITE_SEED);
    let mut suite = Vec::with_capacity(22);

    for variant in 0..4 {
        suite.push(assign_cover::gen_block_assign_part(&mut rng, variant));
    }
    for variant in 0..4 {
        suite.push(assign_cover::gen_fac_cap_minmax(&mut rng, variant));
    }
    for variant in 0..4 {
        suite.push(assign_cover::gen_sparse_bundle_setpack(&mut rng, variant));
    }
    for variant in 0..4 {
        suite.push(knapsack_wide::gen_multi_knap_fixed(&mut rng, variant));
    }
    for variant in 0..3 {
        suite.push(knapsack_wide::gen_cond_card_cover(&mut rng, variant));
    }
    for variant in 0..3 {
        suite.push(knapsack_wide::gen_wide_sparse_assign(&mut rng, variant));
    }

    suite
}

/// Deterministically permutes columns, linear rows, indicators, and objectives of `inst` for
/// seed index `perm_idx` (`0` returns `inst` unchanged).
#[must_use]
pub fn permute_instance(inst: &MultilevelInstance, perm_idx: u32) -> MultilevelInstance {
    if perm_idx == 0 {
        return inst.clone();
    }

    let seed = hash_name(&inst.name)
        .wrapping_add(u64::from(perm_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ 0xbf58_476d_1ce4_e5b9;
    let mut rng = SplitMix64::new(seed);
    let src = &inst.spec;
    let ncols = src.cols.len();
    let nrows = src.rows.len();

    let mut new_to_old_col: Vec<usize> = (0..ncols).collect();
    rng.shuffle(&mut new_to_old_col);
    let mut old_to_new_col = vec![0_usize; ncols];
    for (new_slot, &old_slot) in new_to_old_col.iter().enumerate() {
        if let Some(dst) = old_to_new_col.get_mut(old_slot) {
            *dst = new_slot;
        }
    }

    let mut new_to_old_row: Vec<usize> = (0..nrows).collect();
    rng.shuffle(&mut new_to_old_row);

    let cols = new_to_old_col
        .iter()
        .filter_map(|&old| src.cols.get(old).copied())
        .collect();
    let rows = new_to_old_row
        .iter()
        .filter_map(|&old| src.rows.get(old))
        .map(|row| SpecRow {
            terms: remap_terms(&row.terms, &old_to_new_col),
            range: row.range,
        })
        .collect();
    let indicators = src
        .indicators
        .iter()
        .map(|ind| SpecIndicator {
            binary_col: old_to_new_col
                .get(ind.binary_col)
                .copied()
                .unwrap_or(ind.binary_col),
            on: ind.on,
            terms: remap_terms(&ind.terms, &old_to_new_col),
            range: ind.range,
        })
        .collect();
    let levels = src
        .levels
        .iter()
        .map(|lvl| SpecLevel {
            terms: remap_terms(&lvl.terms, &old_to_new_col),
            ..*lvl
        })
        .collect();
    let ties = src
        .ties
        .iter()
        .filter_map(|&(c, sign)| old_to_new_col.get(c).map(|&nc| (nc, sign)))
        .collect();

    MultilevelInstance {
        name: inst.name.clone(),
        family: inst.family,
        spec: SpecModel {
            cols,
            rows,
            indicators,
            levels,
            ties,
        },
    }
}

fn remap_terms(terms: &[(usize, i64)], old_to_new_col: &[usize]) -> Vec<(usize, i64)> {
    let remapped = terms
        .iter()
        .filter_map(|&(col, coeff)| old_to_new_col.get(col).map(|&nc| (nc, coeff)))
        .collect();
    canonical_terms(remapped)
}

/// Solves and independently verifies one multi-level OR benchmark instance.
#[must_use]
pub fn run_instance(inst: &MultilevelInstance, req: &MultilevelRunRequest) -> crate::BenchRow {
    run::run_instance(inst, req)
}

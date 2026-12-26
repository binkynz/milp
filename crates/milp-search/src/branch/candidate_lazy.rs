//! Deterministic lazy-constraint separation (`Fractional` and `IntegralOnly`), owned-column
//! completion, and presolve coordinate crushing.
//!
//! Lazy families report their effort through [`lazy::Meter`]; every reported unit is charged to
//! the caller's [`clock::DetClock`], because lazy checks decide candidate acceptance and add
//! rows that steer the search.

use std::collections::BTreeMap;

use milp_core::problem::{self, column, constraint};
use milp_core::space::{self, lazy, validity};
use milp_core::{clock, domain, row_origin, util};
use milp_cuts::pool;
use milp_model::kernel::{cut, cut_proof};
use milp_model::lp_bridge::session;
use milp_presolve::postsolve;

use crate::branch::{self, state};
use crate::merged_runs;

/// Aggregated result of projecting original-space lazy rows into [`cut::Cut`] instances.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct LazyCutsBatch {
    /// Canonical `<=` cutting planes ready for [`pool::CutPool`] and [`session::LpSession`].
    pub cuts: Vec<cut::Cut>,
    /// `true` iff a lazy row reduced to an infeasible empty constant constraint.
    pub proved_infeasible: bool,
    /// `true` iff at least one lazy row could not be represented as canonical `<=` `i64` cuts
    /// (unmapped presolve elimination, `i64::MIN` negation overflow, or degenerate `Cut::new`).
    pub unrepresentable: bool,
}

/// Effect of applying lazy rows into `CutPool` and `LpSession`.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum LazyCutApplyOutcome {
    /// Cuts admitted into the pool and appended to the LP session.
    Applied {
        /// Pool references appended during this pass.
        applied_refs: Vec<row_origin::RowRef>,
        /// Cuts newly emitted cleanly for epoch synchronization.
        newly_minted_cuts: Vec<cut::Cut>,
        /// Number of lazy cut rows actually appended to the LP session.
        appended_rows: usize,
    },
    /// At least one crushed lazy row proved the subproblem infeasible or was rejected.
    ProvedInfeasible,
    /// Zero rows could be emitted because every non-tautological row was unrepresentable.
    Unrepresentable,
}

/// Aggregated outcome of separating fractional lazy constraints at a relaxation iterate.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LazySeparationOutcome {
    /// Violated original-space rows emitted in canonical `(lazy::Id, row_order)` order.
    pub rows: Vec<(lazy::Id, constraint::LinearConstraint)>,
    /// Deterministic callback work reported through [`lazy::Meter`] and charged to the caller's clock.
    pub spent_units: u64,
    /// Diagnostic entry count reported by callbacks.
    pub reported_entries: u64,
}

/// Aggregated outcome of verifying an original-space integral point against all registered lazy families.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazyIntegralVerdict {
    /// `true` iff every registered [`lazy::LazyFamily`] accepted the integral candidate.
    pub held: bool,
    /// Original-space linear constraints separated by refusing families.
    pub rows: Vec<(lazy::Id, constraint::LinearConstraint)>,
    /// Deterministic callback work reported through [`lazy::Meter`] and charged to the caller's clock.
    pub spent_units: u64,
    /// Diagnostic entry count reported by callbacks.
    pub reported_entries: u64,
}

/// Result of crushing an original-space lazy [`constraint::LinearConstraint`] onto working coordinates.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CrushLazyOutcome {
    /// Reduced-space integer linear row `(terms, range)`.
    Crushed {
        /// Canonical sorted nonzero `(column::Id, coeff)` pairs in reduced coordinates.
        terms: Vec<(column::Id, i64)>,
        /// Adjusted activity [`domain::Range`] after folding fixed columns.
        range: domain::Range,
    },
    /// Every reduced term vanished and the remaining constant satisfied `range`.
    Tautological,
    /// Every reduced term vanished and the remaining constant violated `range`, closing the subproblem.
    Infeasible,
    /// At least one original column underwent a non-trivially invertible presolve elimination or overflow.
    Unmapped,
}

/// Stateless coordinator invoking registered [`lazy::LazyFamily`] callbacks and charging the
/// work they report to the caller's deterministic clock.
pub struct LazyEvaluator;

impl LazyEvaluator {
    /// Returns `true` if `prob` declares at least one family capable of fractional separation.
    #[must_use]
    pub fn has_fractional_families(prob: &problem::Problem) -> bool {
        prob.families()
            .listed()
            .iter()
            .any(|f| f.capabilities() == lazy::Capabilities::Fractional)
    }

    /// Invokes fractional separation across all [`lazy::Capabilities::Fractional`] families
    /// in ascending [`lazy::Id`] order, charging the work the families report through their
    /// [`lazy::Meter`] to `clock` as [`clock::CounterFamily::Cut`] units.
    #[must_use]
    pub fn separate_fractional(
        prob: &problem::Problem,
        relaxed_original: &space::Relaxed,
        clock: &mut clock::DetClock,
    ) -> LazySeparationOutcome {
        let mut out = LazySeparationOutcome::default();
        let mut meter = lazy::Meter::new();
        let mut scratch = Vec::new();

        for family in prob.families().listed() {
            if family.capabilities() != lazy::Capabilities::Fractional {
                continue;
            }
            scratch.clear();
            family.separate(relaxed_original, &mut scratch, &mut meter);
            let fid = family.id();
            for row in scratch.drain(..) {
                out.rows.push((fid, row));
            }
        }
        out.spent_units = meter.spent();
        out.reported_entries = meter.reported();
        charge_meter(clock, clock::CounterFamily::Cut, &meter);

        out
    }

    /// Evaluates every registered lazy family's exact integral feasibility predicate against
    /// `original_point`, charging the reported [`lazy::Meter`] work to `clock` as
    /// [`clock::CounterFamily::Propagation`] units.
    #[must_use]
    pub fn check_integral(
        prob: &problem::Problem,
        original_point: &space::Point,
        clock: &mut clock::DetClock,
    ) -> LazyIntegralVerdict {
        let mut meter = lazy::Meter::new();
        let mut rows = Vec::new();
        let mut held = true;

        for family in prob.families().listed() {
            match family.check(original_point, &mut meter) {
                lazy::Verdict::Holds => {}
                lazy::Verdict::Violated { rows: fam_rows } => {
                    held = false;
                    let fid = family.id();
                    for row in fam_rows {
                        rows.push((fid, row));
                    }
                }
            }
        }
        charge_meter(clock, clock::CounterFamily::Propagation, &meter);

        LazyIntegralVerdict {
            held,
            rows,
            spent_units: meter.spent(),
            reported_entries: meter.reported(),
        }
    }

    /// Projects an original-space [`constraint::LinearConstraint`] onto presolved coordinates
    /// using [`postsolve::Postsolve::column_fates`].
    ///
    /// A row over a column of a parallel run has no image, as the reduced problem keeps only the
    /// sum of the run. `merged_flags` marks the representatives of `postsolve_map`, as computed
    /// once per batch by [`lazy_rows_to_cuts`].
    #[must_use]
    pub fn crush_linear_constraint(
        linear: &constraint::LinearConstraint,
        postsolve_map: &postsolve::Postsolve,
        merged_flags: &[bool],
    ) -> CrushLazyOutcome {
        let Some(fates) = postsolve_map.column_fates() else {
            let terms = linear.terms();
            if terms.iter().all(|&(_, coeff)| coeff == 0) {
                let (lo_opt, hi_opt) = linear.range().bounds();
                let holds_lo = lo_opt.is_none_or(|l| l <= 0);
                let holds_hi = hi_opt.is_none_or(|h| 0 <= h);
                return if holds_lo && holds_hi {
                    CrushLazyOutcome::Tautological
                } else {
                    CrushLazyOutcome::Infeasible
                };
            }
            return CrushLazyOutcome::Crushed {
                terms: terms.to_vec(),
                range: linear.range(),
            };
        };

        let mut merged: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut fixed_const = 0_i128;

        for &(orig_col, coeff) in linear.terms() {
            if coeff == 0 {
                continue;
            }
            let (Some(&fate), Some(false)) = (
                fates.get(orig_col.slot()),
                merged_flags.get(orig_col.slot()),
            ) else {
                return CrushLazyOutcome::Unmapped;
            };
            match fate {
                postsolve::Fate::Kept(red_col) => {
                    let entry = merged.entry(red_col).or_insert(0);
                    let Some(next) = entry.checked_add(i128::from(coeff)) else {
                        return CrushLazyOutcome::Unmapped;
                    };
                    *entry = next;
                }
                postsolve::Fate::Fixed { value, .. } => {
                    let Some(prod) = i128::from(coeff).checked_mul(i128::from(value)) else {
                        return CrushLazyOutcome::Unmapped;
                    };
                    let Some(next) = fixed_const.checked_add(prod) else {
                        return CrushLazyOutcome::Unmapped;
                    };
                    fixed_const = next;
                }
                _ => return CrushLazyOutcome::Unmapped,
            }
        }

        let (lo_opt, hi_opt) = linear.range().bounds();
        let lo_adj = lo_opt.and_then(|l| i128::from(l).checked_sub(fixed_const));
        let hi_adj = hi_opt.and_then(|h| i128::from(h).checked_sub(fixed_const));
        if (lo_opt.is_some() && lo_adj.is_none()) || (hi_opt.is_some() && hi_adj.is_none()) {
            return CrushLazyOutcome::Unmapped;
        }

        let mut terms = Vec::with_capacity(merged.len());
        for (col, coeff128) in merged {
            if coeff128 == 0 {
                continue;
            }
            let Ok(coeff64) = i64::try_from(coeff128) else {
                return CrushLazyOutcome::Unmapped;
            };
            if !domain::Coefficient::admits(i128::from(coeff64)) {
                return CrushLazyOutcome::Unmapped;
            }
            terms.push((col, coeff64));
        }

        if terms.is_empty() {
            let holds_lo = lo_adj.is_none_or(|l| l <= 0);
            let holds_hi = hi_adj.is_none_or(|h| 0 <= h);
            return if holds_lo && holds_hi {
                CrushLazyOutcome::Tautological
            } else {
                CrushLazyOutcome::Infeasible
            };
        }

        let Some(range) = build_range_i128(lo_adj, hi_adj) else {
            return CrushLazyOutcome::Unmapped;
        };

        CrushLazyOutcome::Crushed { terms, range }
    }
}

/// [`merged_runs::representatives`] of every original column, empty for an identity map.
fn merged_flags(postsolve_map: &postsolve::Postsolve) -> Vec<bool> {
    postsolve_map.column_fates().map_or_else(Vec::new, |fates| {
        merged_runs::representatives(postsolve_map, fates.len())
    })
}

fn build_range_i128(lo: Option<i128>, hi: Option<i128>) -> Option<domain::Range> {
    match (lo, hi) {
        (Some(l), Some(h)) if l > h => None,
        (Some(l), Some(h)) if l == h => Some(domain::Range::Equal(i64::try_from(l).ok()?)),
        (Some(l), Some(h)) => {
            domain::Range::between(i64::try_from(l).ok()?, i64::try_from(h).ok()?).ok()
        }
        (Some(l), None) => Some(domain::Range::AtLeast(i64::try_from(l).ok()?)),
        (None, Some(h)) => Some(domain::Range::AtMost(i64::try_from(h).ok()?)),
        (None, None) => None,
    }
}

/// Projects original-space separated lazy inequalities onto reduced problem coordinates and
/// wraps each linear inequality side into a valid canonical [`cut::Cut`].
#[must_use]
pub fn lazy_rows_to_cuts(
    rows: &[(lazy::Id, constraint::LinearConstraint)],
    postsolve_map: &postsolve::Postsolve,
    validity: validity::Validity,
) -> LazyCutsBatch {
    let mut batch = LazyCutsBatch::default();
    let merged = merged_flags(postsolve_map);

    for (_, row) in rows {
        match LazyEvaluator::crush_linear_constraint(row, postsolve_map, &merged) {
            CrushLazyOutcome::Infeasible => {
                batch.proved_infeasible = true;
                return batch;
            }
            CrushLazyOutcome::Tautological => {}
            CrushLazyOutcome::Unmapped => {
                batch.unrepresentable = true;
            }
            CrushLazyOutcome::Crushed { terms, range } => {
                if !push_range_as_cuts(&terms, range, validity, &mut batch.cuts) {
                    batch.unrepresentable = true;
                }
            }
        }
    }

    batch
}

/// Inserts crushed lazy rows into `pool` and appends them directly into active `lp` session.
pub fn apply_lazy_rows_to_lp(
    rows: &[(lazy::Id, constraint::LinearConstraint)],
    ctx: &state::LevelContext,
    pool: &mut pool::CutPool,
    lp: &mut session::LpSession,
    generation: u64,
    clock: &mut clock::DetClock,
) -> Result<LazyCutApplyOutcome, branch::BranchError> {
    let _ = generation;
    let batch = lazy_rows_to_cuts(rows, &ctx.problems.postsolve, ctx.objective.base_validity);
    if batch.proved_infeasible {
        return Ok(LazyCutApplyOutcome::ProvedInfeasible);
    }
    if batch.cuts.is_empty() && batch.unrepresentable {
        return Ok(LazyCutApplyOutcome::Unrepresentable);
    }

    let generated_count = util::sat_u64(batch.cuts.len());
    if generated_count > 0 {
        clock.record(clock::CounterFamily::Cut, generated_count);
    }
    let mut applied_refs = Vec::with_capacity(batch.cuts.len());
    let mut newly_minted_cuts = Vec::with_capacity(batch.cuts.len());
    let mut appended_rows = 0_usize;

    for c in batch.cuts {
        let terms = c.terms().to_vec();
        let upper = c.upper();
        let is_global = c.validity().region() == validity::Region::Global;
        let Some(inserted_ref) = pool.insert(c.clone()) else {
            // Keep CutPool and LpSession synchronized: never append untracked rows on pool-full.
            continue;
        };
        if is_global {
            lp.append_global_integer_row(&terms, domain::Range::AtMost(upper))
                .map_err(branch::BranchError::Session)?;
            newly_minted_cuts.push(c);
        } else {
            lp.append_integer_row(&terms, domain::Range::AtMost(upper))
                .map_err(branch::BranchError::Session)?;
        }
        pool.mark_active(inserted_ref.row_ref);
        applied_refs.push(inserted_ref.row_ref);
        appended_rows = appended_rows.saturating_add(1);
    }

    Ok(LazyCutApplyOutcome::Applied {
        applied_refs,
        newly_minted_cuts,
        appended_rows,
    })
}

/// Returns `true` when `c` is a crushed lazy constraint, so heuristic cut dynamism filters do not
/// drop exact lazy rows.
#[must_use]
pub(crate) fn is_exact_lazy_cut(c: &cut::Cut) -> bool {
    matches!(c.proof().evidence, cut_proof::ProofEvidence::Lazy)
}

fn push_range_as_cuts(
    terms: &[(column::Id, i64)],
    range: domain::Range,
    validity: validity::Validity,
    out: &mut Vec<cut::Cut>,
) -> bool {
    let (lo, hi) = range.bounds();
    let upper_cut = match hi {
        Some(u) => match build_single_upper_cut(terms, u, validity) {
            Some(c) => Some(c),
            None => return false,
        },
        None => None,
    };
    let lower_cut = match lo {
        Some(l) => {
            let Some(neg_l) = l.checked_neg() else {
                return false;
            };
            let mut neg_terms = Vec::with_capacity(terms.len());
            for &(col, coeff) in terms {
                let Some(neg_c) = coeff.checked_neg() else {
                    return false;
                };
                neg_terms.push((col, neg_c));
            }
            match build_single_upper_cut(&neg_terms, neg_l, validity) {
                Some(c) => Some(c),
                None => return false,
            }
        }
        None => None,
    };
    if let Some(c) = upper_cut {
        out.push(c);
    }
    if let Some(c) = lower_cut {
        out.push(c);
    }

    true
}

fn build_single_upper_cut(
    terms: &[(column::Id, i64)],
    upper: i64,
    validity: validity::Validity,
) -> Option<cut::Cut> {
    let guard = validity::ValidityGuard::from_authorized(validity, false);
    let proof = cut_proof::CutProof::lazy(guard);

    cut::Cut::new(cut::SeparatorSlot::Cglp, terms.to_vec(), upper, proof)
}

/// Charges the work a lazy family reported through `meter` to `clock` under `family`, so
/// user callbacks are priced like any other search work.
fn charge_meter(clock: &mut clock::DetClock, family: clock::CounterFamily, meter: &lazy::Meter) {
    let spent = meter.spent();
    if spent > 0 {
        clock.record(family, spent);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{self, lazy, node as space_node};
    use milp_core::{clock, domain};
    use milp_cuts::pool;
    use milp_exact::number;
    use milp_model::kernel::conflict;
    use milp_model::policy;
    use milp_presolve::{postsolve, record};

    use crate::branch::{candidate_lazy, state, store, worker};

    #[test]
    fn lazy_cuts_never_claim_to_be_rank_one() {
        let cut = super::build_single_upper_cut(
            &[(column::Id::new(0), 1)],
            1,
            milp_model::kernel::structure::global_validity(),
        )
        .expect("cut");

        assert!(!cut.proof().is_rank_one());
        assert!(!cut.vipr_metadata().is_rank_one);
        assert!(candidate_lazy::is_exact_lazy_cut(&cut));
    }

    struct RejectGreaterThanOne {
        x: column::Id,
        support: [column::Id; 1],
    }

    impl lazy::LazyFamily for RejectGreaterThanOne {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(0)
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &[]
        }

        fn check(&self, pt: &space::Point, meter: &mut lazy::Meter) -> lazy::Verdict {
            meter.charge(25);
            meter.report(1);
            let val = pt.value(self.x).unwrap_or(0);
            if val > 1 {
                let row =
                    constraint::LinearConstraint::new(vec![(self.x, 1)], domain::Range::AtMost(1));
                lazy::Verdict::Violated { rows: vec![row] }
            } else {
                lazy::Verdict::Holds
            }
        }

        fn complete(&self, pt: &space::Point, _meter: &mut lazy::Meter) -> Option<space::Point> {
            Some(pt.clone())
        }

        fn separate(
            &self,
            _point: &space::Relaxed,
            _out: &mut Vec<constraint::LinearConstraint>,
            _meter: &mut lazy::Meter,
        ) {
        }

        fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
            None
        }
    }

    #[test]
    fn lazy_callbacks_charge_reported_meter_work_to_search_clock() {
        let mut mb = builder::Builder::new();
        let x = mb.add_integer(0, 5).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let base_prob = mb.build().unwrap();
        let fam = Arc::new(RejectGreaterThanOne { x, support: [x] });
        let prob = base_prob
            .with_families(lazy::Families::new(vec![fam]))
            .unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let ticks_before = clk.spent_sub_ticks();

        let pt_bad = space::Point::new(vec![3]);
        let verdict = candidate_lazy::LazyEvaluator::check_integral(&prob, &pt_bad, &mut clk);

        assert!(!verdict.held);
        assert_eq!(verdict.rows.len(), 1);
        assert_eq!(verdict.spent_units, 25);
        assert_eq!(clk.family_count(clock::CounterFamily::Propagation), 25);
        assert!(clk.spent_sub_ticks() > ticks_before);

        let cr = candidate_lazy::LazyEvaluator::crush_linear_constraint(
            &verdict.rows.first().unwrap().1,
            &postsolve::Postsolve::identity(),
            &[],
        );
        assert!(matches!(
            cr,
            candidate_lazy::CrushLazyOutcome::Crushed { .. }
        ));
    }

    struct CutXAtLeastOne {
        x: column::Id,
        support: [column::Id; 1],
    }

    impl lazy::LazyFamily for CutXAtLeastOne {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(1)
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &[]
        }

        fn check(&self, pt: &space::Point, meter: &mut lazy::Meter) -> lazy::Verdict {
            meter.charge(10);
            if pt.value(self.x).unwrap_or(0) < 1 {
                lazy::Verdict::Violated {
                    rows: vec![constraint::LinearConstraint::new(
                        vec![(self.x, 1)],
                        domain::Range::AtLeast(1),
                    )],
                }
            } else {
                lazy::Verdict::Holds
            }
        }

        fn complete(&self, pt: &space::Point, _meter: &mut lazy::Meter) -> Option<space::Point> {
            Some(pt.clone())
        }

        fn separate(
            &self,
            _point: &space::Relaxed,
            _out: &mut Vec<constraint::LinearConstraint>,
            _meter: &mut lazy::Meter,
        ) {
        }

        fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
            None
        }
    }

    /// `x` stands for the run `x + y`, whose sum is kept or fixed at `3`; `z` is its own column.
    #[test]
    fn rows_over_a_merged_run_have_no_image() {
        let (x, y, z) = (column::Id::new(0), column::Id::new(1), column::Id::new(2));
        let fixing = record::Fixing::SingletonRow;
        let absorbed = record::Record::ColumnsMerged {
            into: x,
            absorbed: y,
        };
        for (rep, absorbed_fate, reduced_to_orig) in [
            (
                postsolve::Fate::Kept(y),
                postsolve::Fate::Merged { into: y, upper: 3 },
                vec![z, x],
            ),
            (
                postsolve::Fate::Fixed { value: 3, fixing },
                postsolve::Fate::MergedEliminated { rep: x, upper: 3 },
                vec![z],
            ),
        ] {
            let ps = postsolve::Postsolve::from_map(
                postsolve::PostsolveMap {
                    orig_cols: 3,
                    reduced_cols: reduced_to_orig.len(),
                    col_fates: vec![rep, absorbed_fate, postsolve::Fate::Kept(x)],
                    row_fates: Vec::new(),
                    reduced_to_orig,
                    substitutions: Vec::new(),
                    transforms: Vec::new(),
                    obj_offsets: Vec::new(),
                    runs: Vec::new(),
                },
                vec![absorbed.clone()],
            );
            let merged = super::merged_flags(&ps);
            let crush = |col| {
                let row =
                    constraint::LinearConstraint::new(vec![(col, 1)], domain::Range::AtMost(1));
                candidate_lazy::LazyEvaluator::crush_linear_constraint(&row, &ps, &merged)
            };
            for member in [x, y] {
                assert!(matches!(
                    crush(member),
                    candidate_lazy::CrushLazyOutcome::Unmapped
                ));
            }
            assert!(matches!(
                crush(z),
                candidate_lazy::CrushLazyOutcome::Crushed { terms, .. } if terms == [(x, 1)]
            ));
        }
    }

    #[test]
    fn worker_rejects_invalid_integral_candidate_via_lazy_callback_and_reenqueues_with_cut() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 3).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let base = mb.build().unwrap();
        let fam = Arc::new(CutXAtLeastOne {
            x: x0,
            support: [x0],
        });
        let prob = Arc::new(base.with_families(lazy::Families::new(vec![fam])).unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip = policy::MipPolicy::default();

        let mut w = crate::branch::test_helpers::worker_from_context(
            &ctx,
            mip,
            clock::WorkerId::MAIN,
            7,
            0,
        )
        .unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(64);
        let root_id = space_node::NodeId::new(0, 0);
        let mut root = store::StoredNode::new(
            root_id,
            store::NodeTreeMeta {
                depth: 0,
                generation: 0,
                lineage: space_node::Lineage::root(root_id),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: None,
                estimate: number::Rational::zero(),
                parent_lp_obj: None,
            },
            Vec::new(),
        );
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: None,
        };
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
            stop_sub_ticks: None,
        };

        let step1 = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
        let mut child = match step1.kind {
            worker::NodeStepKind::LazyReenqueue { child } => child,
            other => panic!("expected LazyReenqueue on lazy violation, got {other:?}"),
        };
        assert_eq!(step1.emitted_cuts.len(), 1);

        let step2 = worker::run_node_step(&spec, &mut child, &mut w, &mut tables).unwrap();
        match step2.kind {
            worker::NodeStepKind::IntegralAccepted { incumbent, .. } => {
                assert_eq!(incumbent.candidate.original_point.value(x0), Some(1));
                assert_eq!(
                    incumbent.candidate.active_value,
                    number::Rational::from(1_i128)
                );
            }
            other => panic!("expected IntegralAccepted after lazy cut, got {other:?}"),
        }
    }

    #[test]
    fn lazy_row_crushes_equality_into_two_canonical_upper_cuts() {
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let row =
            constraint::LinearConstraint::new(vec![(x0, 1), (x1, 1)], domain::Range::Equal(3));
        let batch = candidate_lazy::lazy_rows_to_cuts(
            &[(lazy::Id::new(0), row)],
            &postsolve::Postsolve::identity(),
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff(),
        );
        assert!(!batch.proved_infeasible);
        assert!(!batch.unrepresentable);
        assert_eq!(batch.cuts.len(), 2);
        assert_eq!(batch.cuts.first().unwrap().upper(), 3);
        assert_eq!(batch.cuts.get(1).unwrap().upper(), -3);
    }

    #[test]
    fn lazy_row_i64_min_range_and_cancel_cut_report_unrepresentable_without_half_emit() {
        let x0 = column::Id::new(0);
        let validity =
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();

        for range in [
            domain::Range::Equal(i64::MIN),
            domain::Range::between(i64::MIN, 5).unwrap(),
        ] {
            let row = constraint::LinearConstraint::new(vec![(x0, 1)], range);
            let batch = candidate_lazy::lazy_rows_to_cuts(
                &[(lazy::Id::new(0), row)],
                &postsolve::Postsolve::identity(),
                validity,
            );
            assert!(!batch.proved_infeasible);
            assert!(batch.unrepresentable);
            assert!(
                batch.cuts.is_empty(),
                "must not half-emit upper cut when lower half overflows i64::MIN"
            );
        }

        // With identity postsolve (column_fates == None), duplicate cancelling terms hit Cut::new == None.
        let cancelling =
            constraint::LinearConstraint::new(vec![(x0, 1), (x0, -1)], domain::Range::AtMost(1));
        let batch_cancel = candidate_lazy::lazy_rows_to_cuts(
            &[(lazy::Id::new(0), cancelling)],
            &postsolve::Postsolve::identity(),
            validity,
        );
        assert!(batch_cancel.unrepresentable);
        assert!(batch_cancel.cuts.is_empty());
    }

    #[test]
    fn apply_lazy_rows_does_not_append_untracked_rows_when_cut_pool_is_full() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 3).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip = policy::MipPolicy::default();
        let mut w = crate::branch::test_helpers::worker_from_context(
            &ctx,
            mip,
            clock::WorkerId::MAIN,
            11,
            0,
        )
        .unwrap();
        let mut cpool = pool::CutPool::with_capacity(1);
        let blocker_row =
            constraint::LinearConstraint::new(vec![(x0, 1)], domain::Range::AtMost(2));
        let blocker = candidate_lazy::lazy_rows_to_cuts(
            &[(lazy::Id::new(0), blocker_row)],
            &postsolve::Postsolve::identity(),
            ctx.objective.base_validity,
        )
        .cuts
        .pop()
        .unwrap();
        let blocker_ref = cpool.insert(blocker).unwrap();
        cpool.mark_active(blocker_ref.row_ref);
        cpool.mark_sticky(blocker_ref.row_ref);

        let extra_row = constraint::LinearConstraint::new(vec![(x0, 1)], domain::Range::AtLeast(1));
        let lp_mark_before = w.relaxation.lp.dynamic_cut_mark();
        let out = candidate_lazy::apply_lazy_rows_to_lp(
            &[(lazy::Id::new(1), extra_row)],
            &ctx,
            &mut cpool,
            &mut w.relaxation.lp,
            0,
            &mut w.runtime.clock,
        )
        .unwrap();
        assert_eq!(w.relaxation.lp.dynamic_cut_mark(), lp_mark_before);
        match out {
            candidate_lazy::LazyCutApplyOutcome::Applied {
                applied_refs,
                newly_minted_cuts,
                appended_rows,
            } => {
                assert!(applied_refs.is_empty());
                assert!(newly_minted_cuts.is_empty());
                assert_eq!(appended_rows, 0);
            }
            other => panic!("expected Applied with 0 appended_rows, got {other:?}"),
        }

        let unrep_row =
            constraint::LinearConstraint::new(vec![(x0, 1)], domain::Range::Equal(i64::MIN));
        let unrep_out = candidate_lazy::apply_lazy_rows_to_lp(
            &[(lazy::Id::new(2), unrep_row)],
            &ctx,
            &mut cpool,
            &mut w.relaxation.lp,
            0,
            &mut w.runtime.clock,
        )
        .unwrap();
        assert!(matches!(
            unrep_out,
            candidate_lazy::LazyCutApplyOutcome::Unrepresentable
        ));
    }
}

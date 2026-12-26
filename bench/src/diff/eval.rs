//! Pair matching, win/loss comparisons, and permutation aggregation for `milp-bench diff`.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_traits::ToPrimitive as _;

use super::gate;

type RowKey = (String, String, usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjectiveSense {
    Minimise,
    Maximise,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ComparisonOutcome {
    Win,
    Loss,
    Tie,
}

#[derive(Default)]
struct IntegralAcc {
    count: usize,
    base_sum: f64,
    cand_sum: f64,
    log_sum: f64,
    better: usize,
    same: usize,
    worse: usize,
}

impl IntegralAcc {
    fn record(&mut self, base: Option<f64>, cand: Option<f64>) {
        const SHIFT: f64 = 1e-3;
        const TIE_TOL: f64 = 1e-8;
        let (Some(b), Some(c)) = (base, cand) else {
            return;
        };
        self.count += 1;
        self.base_sum += b;
        self.cand_sum += c;
        self.log_sum += ((c + SHIFT) / (b + SHIFT)).ln();
        if c + TIE_TOL < b {
            self.better += 1;
        } else if c > b + TIE_TOL {
            self.worse += 1;
        } else {
            self.same += 1;
        }
    }

    fn finish(&self) -> super::IntegralComparison {
        if self.count == 0 {
            return super::IntegralComparison {
                common: 0,
                mean_base: 0.0,
                mean_cand: 0.0,
                geomean_ratio: 1.0,
                better: 0,
                same: 0,
                worse: 0,
            };
        }
        let n = self.count as f64;
        super::IntegralComparison {
            common: self.count,
            mean_base: self.base_sum / n,
            mean_cand: self.cand_sum / n,
            geomean_ratio: (self.log_sum / n).exp(),
            better: self.better,
            same: self.same,
            worse: self.worse,
        }
    }
}

#[derive(Default)]
struct TreeAcc {
    progress_count: usize,
    base_progress_sum: f64,
    cand_progress_sum: f64,
    error_count: usize,
    base_error_sum: f64,
    cand_error_sum: f64,
    error_better: usize,
    error_same: usize,
    error_worse: usize,
}

impl TreeAcc {
    fn record(&mut self, b: &crate::BenchRow, c: &crate::BenchRow) {
        const TIE_TOL: f64 = 1e-8;
        if let (Some(bp), Some(cp)) = (b.anytime.tree_progress_final, c.anytime.tree_progress_final)
        {
            self.progress_count += 1;
            self.base_progress_sum += bp;
            self.cand_progress_sum += cp;
        }
        if let (Some(be), Some(ce)) = (b.anytime.tree_estimate_error, c.anytime.tree_estimate_error)
        {
            self.error_count += 1;
            self.base_error_sum += be;
            self.cand_error_sum += ce;
            if ce + TIE_TOL < be {
                self.error_better += 1;
            } else if ce > be + TIE_TOL {
                self.error_worse += 1;
            } else {
                self.error_same += 1;
            }
        }
    }

    fn finish(&self) -> super::TreeEstimateComparison {
        let (mean_base_progress, mean_cand_progress) = if self.progress_count > 0 {
            let n = self.progress_count as f64;
            (self.base_progress_sum / n, self.cand_progress_sum / n)
        } else {
            (0.0, 0.0)
        };
        let (mean_base_error, mean_cand_error) = if self.error_count > 0 {
            let n = self.error_count as f64;
            (self.base_error_sum / n, self.cand_error_sum / n)
        } else {
            (0.0, 0.0)
        };
        super::TreeEstimateComparison {
            progress_common: self.progress_count,
            mean_base_progress,
            mean_cand_progress,
            error_common: self.error_count,
            mean_base_error,
            mean_cand_error,
            error_better: self.error_better,
            error_same: self.error_same,
            error_worse: self.error_worse,
        }
    }
}

#[derive(Default)]
pub(super) struct PairAccumulator<'a> {
    pub(super) paired_labels: Vec<String>,
    pub(super) paired_base: Vec<&'a crate::BenchRow>,
    pub(super) paired_cand: Vec<&'a crate::BenchRow>,
    pub(super) gains: Vec<String>,
    pub(super) losses: Vec<String>,
    pub(super) flips: Vec<String>,
    pub(super) wall_log_sum: f64,
    pub(super) wall_pairs: usize,
    pub(super) common_exact_count: usize,
    pub(super) common_exact_base_ms: u128,
    pub(super) common_exact_cand_ms: u128,
    pub(super) common_exact_log_sum: f64,
    pub(super) dual_wl: super::WinLossComparison,
    pub(super) primal_wl: super::WinLossComparison,
    pub(super) gap_pairs: usize,
    pub(super) base_gap_sum: f64,
    pub(super) cand_gap_sum: f64,
    pub(super) gap_log_sum: f64,
    pub(super) dual_gap_pairs: usize,
    pub(super) base_dual_gap_sum: f64,
    pub(super) cand_dual_gap_sum: f64,
    pub(super) dual_gap_log_sum: f64,
    pub(super) base_work_sum: u128,
    pub(super) cand_work_sum: u128,
    pub(super) work_log_sum: f64,
    pub(super) work_pairs: usize,
    pub(super) level_gap_pairs: usize,
    pub(super) level_gap_log_sum: f64,
    pub(super) cand_root_heur_sum: f64,
    pub(super) cand_root_heur_count: usize,
    pub(super) cand_root_lp_sum: f64,
    pub(super) cand_root_lp_count: usize,
    gap_integral: IntegralAcc,
    primal_integral: IntegralAcc,
    tree_acc: TreeAcc,
    pub(super) saw_perm_suffix: bool,
    pub(super) perm_groups:
        BTreeMap<(String, String), Vec<(&'a crate::BenchRow, &'a crate::BenchRow)>>,
}

pub(super) fn evaluate_diff_impl(
    base_rows: &[crate::BenchRow],
    cand_rows: &[crate::BenchRow],
    gate_kind: super::Gate,
    explicit_budget: Option<u64>,
) -> Result<super::DiffSummary, crate::BenchError> {
    let base_idx = index_rows(base_rows);
    let cand_idx = index_rows(cand_rows);
    let mut acc = PairAccumulator::default();

    for (key, b) in &base_idx.rows {
        let Some(c) = cand_idx.rows.get(key) else {
            continue;
        };
        let id_key = (key.0.clone(), key.1.clone());
        let repeated = base_idx.counts.get(&id_key).copied().unwrap_or(0) > 1
            || cand_idx.counts.get(&id_key).copied().unwrap_or(0) > 1;
        let label = if repeated {
            format!("{}/{}#{}", key.0, key.1, key.2)
        } else {
            format!("{}/{}", key.0, key.1)
        };
        acc.record_pair(&label, b, c);
    }

    if acc.paired_base.is_empty() {
        return Err(crate::BenchError::Ledger(
            "no overlapping instances between base and candidate ledgers".to_owned(),
        ));
    }

    let base_counts = super::SummaryCounts::tally(&acc.paired_base);
    let cand_counts = super::SummaryCounts::tally(&acc.paired_cand);
    let geomean_wall_ratio = exp_mean(acc.wall_log_sum, acc.wall_pairs);
    let common_exact_geomean_ratio = exp_mean(acc.common_exact_log_sum, acc.common_exact_count);
    let gap = build_gap_comparison(&acc);
    let published_dual_gap = build_dual_gap_comparison(&acc);
    let has_multi_perm = acc.saw_perm_suffix || acc.perm_groups.values().any(|g| g.len() > 1);
    let permutation_summary = if has_multi_perm {
        build_permutation_summary(&acc.perm_groups)
    } else {
        Vec::new()
    };
    let anytime = build_anytime_comparison(&acc);
    let budget_overruns = collect_budget_overruns(
        &acc.paired_labels,
        &acc.paired_base,
        &acc.paired_cand,
        explicit_budget,
    );

    let all_cand_wrong = cand_rows.iter().filter(|r| r.is_wrong()).count();
    let all_cand_timeout = cand_rows
        .iter()
        .filter(|r| r.outcome.verdict == "timeout" || r.outcome.status == "timeout")
        .count();
    let gate_inputs = gate::GateInputs {
        acc: &acc,
        base_counts: &base_counts,
        cand_counts: &cand_counts,
        gap: &gap,
        published_dual_gap: &published_dual_gap,
        anytime: &anytime,
        has_multi_perm: !permutation_summary.is_empty(),
        all_cand_wrong,
        all_cand_timeout,
    };
    let gate_failures = gate::evaluate_gate(gate_kind, &gate_inputs);

    Ok(super::DiffSummary {
        paired: base_counts.total,
        base_counts,
        cand_counts,
        geomean_wall_ratio,
        common_exact: super::ExactComparison {
            count: acc.common_exact_count,
            base_ms: acc.common_exact_base_ms,
            cand_ms: acc.common_exact_cand_ms,
            geomean_ratio: common_exact_geomean_ratio,
        },
        dual_wl: acc.dual_wl,
        primal_wl: acc.primal_wl,
        gap,
        published_dual_gap,
        anytime,
        permutation_summary,
        findings: super::DiffFindings {
            gains: acc.gains,
            losses: acc.losses,
            flips: acc.flips,
            budget_overruns,
            gate_failures,
        },
    })
}

fn exp_mean(log_sum: f64, count: usize) -> f64 {
    if count > 0 {
        (log_sum / (count as f64)).exp()
    } else {
        1.0
    }
}

fn build_gap_comparison(acc: &PairAccumulator<'_>) -> super::GapComparison {
    if acc.gap_pairs == 0 {
        return super::GapComparison {
            common: 0,
            mean_base_gap: 0.0,
            mean_cand_gap: 0.0,
            geomean_gap_ratio: 1.0,
        };
    }
    let n = acc.gap_pairs as f64;
    super::GapComparison {
        common: acc.gap_pairs,
        mean_base_gap: acc.base_gap_sum / n,
        mean_cand_gap: acc.cand_gap_sum / n,
        geomean_gap_ratio: (acc.gap_log_sum / n).exp(),
    }
}

fn build_dual_gap_comparison(acc: &PairAccumulator<'_>) -> super::DualGapComparison {
    if acc.dual_gap_pairs == 0 {
        return super::DualGapComparison {
            common: 0,
            mean_base_gap: 0.0,
            mean_cand_gap: 0.0,
            geomean_ratio: 1.0,
        };
    }
    let n = acc.dual_gap_pairs as f64;
    super::DualGapComparison {
        common: acc.dual_gap_pairs,
        mean_base_gap: acc.base_dual_gap_sum / n,
        mean_cand_gap: acc.cand_dual_gap_sum / n,
        geomean_ratio: (acc.dual_gap_log_sum / n).exp(),
    }
}

fn build_anytime_comparison(acc: &PairAccumulator<'_>) -> super::AnytimeComparison {
    super::AnytimeComparison {
        base_work: acc.base_work_sum,
        cand_work: acc.cand_work_sum,
        geomean_work_ratio: exp_mean(acc.work_log_sum, acc.work_pairs),
        level_gap_common: acc.level_gap_pairs,
        level_adjusted_gap_ratio: exp_mean(acc.level_gap_log_sum, acc.level_gap_pairs),
        cand_mean_root_heur_pct: (acc.cand_root_heur_count > 0)
            .then(|| acc.cand_root_heur_sum / (acc.cand_root_heur_count as f64)),
        cand_mean_root_lp_pct: (acc.cand_root_lp_count > 0)
            .then(|| acc.cand_root_lp_sum / (acc.cand_root_lp_count as f64)),
        gap_integral: acc.gap_integral.finish(),
        primal_integral: acc.primal_integral.finish(),
        tree_estimate: acc.tree_acc.finish(),
    }
}

pub(super) fn compute_relative_gap_str(obj_str: &str, bnd_str: &str) -> Option<f64> {
    let obj = parse_row_number(obj_str)?;
    let bnd = parse_row_number(bnd_str)?;
    Some((obj - bnd).abs() / obj.abs().max(1.0)).filter(|v| v.is_finite())
}

impl<'a> PairAccumulator<'a> {
    fn record_pair(&mut self, label: &str, b: &'a crate::BenchRow, c: &'a crate::BenchRow) {
        self.paired_labels.push(label.to_owned());
        self.paired_base.push(b);
        self.paired_cand.push(c);

        if strip_perm_suffix(&b.id.instance).is_some() {
            self.saw_perm_suffix = true;
        }
        let base_inst = base_instance_name(&b.id.instance).to_owned();
        self.perm_groups
            .entry((b.id.suite.clone(), base_inst))
            .or_default()
            .push((b, c));

        self.record_wall_and_bounds(b, c);
        self.record_anytime(b, c);
        self.record_rank_change(label, b, c);
    }

    fn record_wall_and_bounds(&mut self, b: &crate::BenchRow, c: &crate::BenchRow) {
        let ratio_ln = (((c.stats.wall_ms as f64) + 10.0) / ((b.stats.wall_ms as f64) + 10.0)).ln();
        self.wall_log_sum += ratio_ln;
        self.wall_pairs += 1;

        if b.outcome.verdict == "exact" && c.outcome.verdict == "exact" {
            self.common_exact_count += 1;
            self.common_exact_base_ms = self.common_exact_base_ms.saturating_add(b.stats.wall_ms);
            self.common_exact_cand_ms = self.common_exact_cand_ms.saturating_add(c.stats.wall_ms);
            self.common_exact_log_sum += ratio_ln;
        }

        let sense = infer_sense(b, c);
        if let (Some(b_bnd), Some(c_bnd)) = (
            parse_row_number(&b.outcome.bound),
            parse_row_number(&c.outcome.bound),
        ) {
            self.dual_wl.common += 1;
            match compare_dual_bound(b_bnd, c_bnd, sense) {
                ComparisonOutcome::Win => self.dual_wl.wins += 1,
                ComparisonOutcome::Loss => self.dual_wl.losses += 1,
                ComparisonOutcome::Tie => {}
            }
            if let Some(opt_val) = parse_published_optimal(&b.outcome.published)
                .or_else(|| parse_published_optimal(&c.outcome.published))
            {
                let denom = opt_val.abs().max(1.0);
                let b_dgap = (opt_val - b_bnd).abs() / denom;
                let c_dgap = (opt_val - c_bnd).abs() / denom;
                if b_dgap.is_finite() && c_dgap.is_finite() {
                    self.dual_gap_pairs += 1;
                    self.base_dual_gap_sum += b_dgap;
                    self.cand_dual_gap_sum += c_dgap;
                    self.dual_gap_log_sum += ((c_dgap + 0.01) / (b_dgap + 0.01)).ln();
                }
            }
        }
        if let (Some(b_obj), Some(c_obj)) = (
            parse_row_number(&b.outcome.objective),
            parse_row_number(&c.outcome.objective),
        ) {
            self.primal_wl.common += 1;
            match compare_primal_objective(b_obj, c_obj, sense) {
                ComparisonOutcome::Win => self.primal_wl.wins += 1,
                ComparisonOutcome::Loss => self.primal_wl.losses += 1,
                ComparisonOutcome::Tie => {}
            }
        }
        if let (Some(b_gap), Some(c_gap)) = (row_relative_gap(b), row_relative_gap(c)) {
            self.gap_pairs += 1;
            self.base_gap_sum += b_gap;
            self.cand_gap_sum += c_gap;
            self.gap_log_sum += ((c_gap + 0.01) / (b_gap + 0.01)).ln();
        }
    }

    fn record_anytime(&mut self, b: &crate::BenchRow, c: &crate::BenchRow) {
        self.base_work_sum = self.base_work_sum.saturating_add(u128::from(b.stats.work));
        self.cand_work_sum = self.cand_work_sum.saturating_add(u128::from(c.stats.work));
        let b_work_s = (b.stats.work as f64) + 1000.0;
        let c_work_s = (c.stats.work as f64) + 1000.0;
        self.work_log_sum += (c_work_s / b_work_s).ln();
        self.work_pairs += 1;

        if let Some((b_eff, c_eff)) = level_adjusted_pair_gaps(b, c) {
            self.level_gap_pairs += 1;
            self.level_gap_log_sum += ((c_eff + 0.01) / (b_eff + 0.01)).ln();
        }
        if let Some(p) = c.anytime.root_heur_pct {
            self.cand_root_heur_sum += p;
            self.cand_root_heur_count += 1;
        }
        if let Some(p) = c.anytime.root_lp_pct {
            self.cand_root_lp_sum += p;
            self.cand_root_lp_count += 1;
        }
        self.gap_integral
            .record(b.anytime.gap_integral, c.anytime.gap_integral);
        self.primal_integral
            .record(b.anytime.primal_integral, c.anytime.primal_integral);
        self.tree_acc.record(b, c);
    }

    fn record_rank_change(&mut self, label: &str, b: &crate::BenchRow, c: &crate::BenchRow) {
        if let Some(flip_msg) = detect_flip(label, b, c) {
            self.flips.push(flip_msg);
        }

        let b_rank = row_rank(b);
        let c_rank = row_rank(c);
        if c_rank > b_rank {
            self.gains.push(format!(
                "  + {label}: {}/{} -> {}/{} ({}ms -> {}ms)",
                b.outcome.status,
                b.outcome.verdict,
                c.outcome.status,
                c.outcome.verdict,
                b.stats.wall_ms,
                c.stats.wall_ms
            ));
        } else if c_rank < b_rank {
            self.losses.push(format!(
                "  - {label}: {}/{} -> {}/{} ({}ms -> {}ms)",
                b.outcome.status,
                b.outcome.verdict,
                c.outcome.status,
                c.outcome.verdict,
                b.stats.wall_ms,
                c.stats.wall_ms
            ));
        }
    }
}

struct IndexedRows<'a> {
    rows: BTreeMap<RowKey, &'a crate::BenchRow>,
    counts: BTreeMap<(String, String), usize>,
}

fn index_rows(rows: &[crate::BenchRow]) -> IndexedRows<'_> {
    let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut indexed: BTreeMap<RowKey, &crate::BenchRow> = BTreeMap::new();
    for row in rows {
        let id_key = (row.id.suite.clone(), row.id.instance.clone());
        let occ = counts.entry(id_key.clone()).or_insert(0);
        indexed.insert((id_key.0, id_key.1, *occ), row);
        *occ += 1;
    }
    IndexedRows {
        rows: indexed,
        counts,
    }
}

fn strip_perm_suffix(instance: &str) -> Option<&str> {
    let (base, suffix) = instance.rsplit_once("#p")?;
    if !base.is_empty() && !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
        Some(base)
    } else {
        None
    }
}

fn base_instance_name(instance: &str) -> &str {
    strip_perm_suffix(instance).unwrap_or(instance)
}

fn build_permutation_summary(
    groups: &BTreeMap<(String, String), Vec<(&crate::BenchRow, &crate::BenchRow)>>,
) -> Vec<super::PermutationInstanceAggregate> {
    groups
        .iter()
        .map(|((suite, instance), pairs)| {
            let count = pairs.len();
            let base_rows: Vec<&crate::BenchRow> = pairs.iter().map(|(b, _)| *b).collect();
            let cand_rows: Vec<&crate::BenchRow> = pairs.iter().map(|(_, c)| *c).collect();
            let b_counts = super::SummaryCounts::tally(&base_rows);
            let c_counts = super::SummaryCounts::tally(&cand_rows);
            let denom = count.max(1) as f64;
            let base_wall_sum: u128 = base_rows.iter().map(|r| r.stats.wall_ms).sum();
            let cand_wall_sum: u128 = cand_rows.iter().map(|r| r.stats.wall_ms).sum();

            super::PermutationInstanceAggregate {
                suite: suite.clone(),
                instance: instance.clone(),
                count,
                base_proven: b_counts.proven,
                cand_proven: c_counts.proven,
                base_inc: b_counts.inc,
                cand_inc: c_counts.inc,
                base_bnd: b_counts.bnd,
                cand_bnd: c_counts.bnd,
                base_mean_wall_ms: (base_wall_sum as f64) / denom,
                cand_mean_wall_ms: (cand_wall_sum as f64) / denom,
                base_mean_gap: mean_relative_gap(&base_rows),
                cand_mean_gap: mean_relative_gap(&cand_rows),
            }
        })
        .collect()
}

fn mean_relative_gap(rows: &[&crate::BenchRow]) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for row in rows {
        if let Some(gap) = row_relative_gap(row) {
            sum += gap;
            count += 1;
        }
    }
    if count > 0 {
        Some(sum / (count as f64))
    } else {
        None
    }
}

fn parse_row_number(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "-" {
        return None;
    }
    if let Some((num_str, den_str)) = trimmed.split_once('/') {
        if let (Ok(num), Ok(den)) = (
            num_str.trim().parse::<num_bigint::BigInt>(),
            den_str.trim().parse::<num_bigint::BigInt>(),
        ) && den != num_bigint::BigInt::from(0)
        {
            return num_rational::BigRational::new(num, den)
                .to_f64()
                .filter(|v| v.is_finite());
        }
        let num = num_str.trim().parse::<f64>().ok()?;
        let den = den_str.trim().parse::<f64>().ok()?;
        let val = num / den;
        return val.is_finite().then_some(val);
    }
    trimmed.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_published_optimal(raw: &str) -> Option<f64> {
    raw.trim().strip_prefix("opt:").and_then(parse_row_number)
}

fn infer_sense(base: &crate::BenchRow, cand: &crate::BenchRow) -> ObjectiveSense {
    let pair_sense = |row: &crate::BenchRow| -> Option<ObjectiveSense> {
        if row.is_wrong() {
            return None;
        }
        let obj = parse_row_number(&row.outcome.objective)?;
        let bnd = parse_row_number(&row.outcome.bound)?;
        let tol = 1e-9 * obj.abs().max(bnd.abs()).max(1.0);
        if obj > bnd + tol {
            Some(ObjectiveSense::Minimise)
        } else if bnd > obj + tol {
            Some(ObjectiveSense::Maximise)
        } else {
            None
        }
    };
    if let Some(s) = pair_sense(base).or_else(|| pair_sense(cand)) {
        return s;
    }

    let pub_val = parse_published_optimal(&base.outcome.published)
        .or_else(|| parse_published_optimal(&cand.outcome.published));
    if let Some(pv) = pub_val {
        let tol = 1e-6 * pv.abs().max(1.0);
        for row in [base, cand] {
            if row.is_wrong() {
                continue;
            }
            if let Some(bnd) = parse_row_number(&row.outcome.bound) {
                if bnd > pv + tol {
                    return ObjectiveSense::Maximise;
                }
                if bnd < pv - tol {
                    return ObjectiveSense::Minimise;
                }
            }
            if let Some(obj) = parse_row_number(&row.outcome.objective) {
                if obj < pv - tol {
                    return ObjectiveSense::Maximise;
                }
                if obj > pv + tol {
                    return ObjectiveSense::Minimise;
                }
            }
        }
    }

    ObjectiveSense::Minimise
}

fn row_relative_gap(row: &crate::BenchRow) -> Option<f64> {
    if let Some(gap) = row.anytime.rel_gap {
        return gap.is_finite().then_some(gap);
    }
    if row.id.suite == "multilevel"
        || (row.anytime.levels_done > 0 && row.outcome.status != "optimal")
    {
        return None;
    }

    compute_relative_gap_str(&row.outcome.objective, &row.outcome.bound)
}

fn level_adjusted_pair_gaps(b: &crate::BenchRow, c: &crate::BenchRow) -> Option<(f64, f64)> {
    let b_gap = row_relative_gap(b);
    let c_gap = row_relative_gap(c);
    match c.anytime.levels_done.cmp(&b.anytime.levels_done) {
        Ordering::Equal => match (b_gap, c_gap) {
            (Some(bg), Some(cg)) => Some((bg, cg)),
            _ => None,
        },
        Ordering::Greater => Some((b_gap.unwrap_or(1.0), 0.0)),
        Ordering::Less => Some((0.0, c_gap.unwrap_or(1.0))),
    }
}

fn compare_dual_bound(base_bnd: f64, cand_bnd: f64, sense: ObjectiveSense) -> ComparisonOutcome {
    let tol = 1e-6 * base_bnd.abs().max(1.0);
    match sense {
        ObjectiveSense::Minimise => {
            if cand_bnd > base_bnd + tol {
                ComparisonOutcome::Win
            } else if cand_bnd < base_bnd - tol {
                ComparisonOutcome::Loss
            } else {
                ComparisonOutcome::Tie
            }
        }
        ObjectiveSense::Maximise => {
            if cand_bnd < base_bnd - tol {
                ComparisonOutcome::Win
            } else if cand_bnd > base_bnd + tol {
                ComparisonOutcome::Loss
            } else {
                ComparisonOutcome::Tie
            }
        }
    }
}

fn compare_primal_objective(
    base_obj: f64,
    cand_obj: f64,
    sense: ObjectiveSense,
) -> ComparisonOutcome {
    let tol = 1e-6 * base_obj.abs().max(1.0);
    match sense {
        ObjectiveSense::Minimise => {
            if cand_obj < base_obj - tol {
                ComparisonOutcome::Win
            } else if cand_obj > base_obj + tol {
                ComparisonOutcome::Loss
            } else {
                ComparisonOutcome::Tie
            }
        }
        ObjectiveSense::Maximise => {
            if cand_obj > base_obj + tol {
                ComparisonOutcome::Win
            } else if cand_obj < base_obj - tol {
                ComparisonOutcome::Loss
            } else {
                ComparisonOutcome::Tie
            }
        }
    }
}

fn detect_flip(label: &str, base: &crate::BenchRow, cand: &crate::BenchRow) -> Option<String> {
    let base_inf = base.outcome.status == "infeasible";
    let cand_inf = cand.outcome.status == "infeasible";
    let base_feas = matches!(
        base.outcome.status.as_str(),
        "optimal" | "feasible" | "unbounded"
    );
    let cand_feas = matches!(
        cand.outcome.status.as_str(),
        "optimal" | "feasible" | "unbounded"
    );
    if (base_inf && cand_feas) || (cand_inf && base_feas) {
        return Some(format!(
            "  ! {label}: feasibility flip {} -> {}",
            base.outcome.status, cand.outcome.status
        ));
    }

    let base_opt = base.outcome.status == "optimal" && base.outcome.objective != "-";
    let cand_opt = cand.outcome.status == "optimal" && cand.outcome.objective != "-";
    if base_opt && cand_opt && base.outcome.objective != cand.outcome.objective {
        return Some(format!(
            "  ! {label}: optimal objective flip {} -> {}",
            base.outcome.objective, cand.outcome.objective
        ));
    }

    None
}

fn row_rank(row: &crate::BenchRow) -> i32 {
    if row.is_wrong() {
        return -2;
    }
    match row.outcome.verdict.as_str() {
        "exact" | "pass" => 4,
        "open" => {
            let has_inc = row.outcome.objective != "-" && !row.outcome.objective.is_empty();
            let has_bnd = row.outcome.bound != "-" && !row.outcome.bound.is_empty();
            match (has_inc, has_bnd) {
                (true, true) => 3,
                (true, false) => 2,
                (false, true) => 1,
                (false, false) => 0,
            }
        }
        "timeout" => -1,
        _ => 0,
    }
}

fn parse_detail_budget(detail: &str) -> Option<u64> {
    let trimmed = detail.trim();
    for prefix in ["work_limit:", "budget:"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest
                .split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse::<u64>()
                .ok()
                .filter(|&b| b > 0);
        }
    }
    None
}

fn is_budget_overrun(row: &crate::BenchRow, budget: u64) -> bool {
    if budget == 0 {
        return false;
    }
    let allowance = (budget / 20).max(1);
    if row.stats.work <= budget.saturating_add(allowance) {
        return false;
    }
    let non_root_lp_overrun = row.anytime.root_lp_pct.is_some_and(|pct| pct < 95.0);
    row.stats.nodes > 0 || non_root_lp_overrun
}

fn format_overrun(label: &str, side: &str, row: &crate::BenchRow, budget: u64) -> String {
    let ratio = (row.stats.work as f64) / (budget as f64);
    let root_lp = row
        .anytime
        .root_lp_pct
        .map_or_else(|| "-".to_owned(), |p| format!("{p:.1}%"));
    format!(
        "  ! {label} [{side}]: work={} > budget={} ({ratio:.2}x, nodes={}, root_lp={root_lp})",
        row.stats.work, budget, row.stats.nodes
    )
}

fn collect_budget_overruns(
    labels: &[String],
    base: &[&crate::BenchRow],
    cand: &[&crate::BenchRow],
    explicit_budget: Option<u64>,
) -> Vec<String> {
    let mut out = Vec::new();
    for ((label, b), c) in labels.iter().zip(base).zip(cand) {
        if let Some(b_budget) = explicit_budget.or_else(|| parse_detail_budget(&b.outcome.detail))
            && is_budget_overrun(b, b_budget)
        {
            out.push(format_overrun(label, "base", b, b_budget));
        }
        if let Some(c_budget) = explicit_budget.or_else(|| parse_detail_budget(&c.outcome.detail))
            && is_budget_overrun(c, c_budget)
        {
            out.push(format_overrun(label, "cand", c, c_budget));
        }
    }
    out
}

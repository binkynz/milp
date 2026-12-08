//! Paired benchmark ledger comparison (`milp-bench diff`) and Netlib/MIPLIB regression gates.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive as _;

/// Aggregate summary counters across a paired set of benchmark rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SummaryCounts {
    /// Total rows tallied.
    pub total: usize,
    /// Rows with `verdict == "exact"`.
    pub exact: usize,
    /// Rows with `verdict == "exact"` or `"pass"`.
    pub proven: usize,
    /// Rows with a finite primal objective.
    pub inc: usize,
    /// Rows with a finite dual bound.
    pub bnd: usize,
    /// Rows with `verdict == "wrong"` or `"error"`.
    pub wrong: usize,
    /// Rows with `timeout` status/verdict.
    pub timeout: usize,
    /// Cumulative settled lexicographic levels across rows.
    pub levels_done: usize,
}

impl SummaryCounts {
    /// Creates zeroed [`SummaryCounts`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total: 0,
            exact: 0,
            proven: 0,
            inc: 0,
            bnd: 0,
            wrong: 0,
            timeout: 0,
            levels_done: 0,
        }
    }

    fn tally(rows: &[&crate::BenchRow]) -> Self {
        let mut c = Self {
            total: rows.len(),
            ..Self::new()
        };
        for r in rows {
            if r.outcome.verdict == "exact" {
                c.exact += 1;
            }
            if matches!(r.outcome.verdict.as_str(), "exact" | "pass") {
                c.proven += 1;
            }
            if r.anytime.has_incumbent
                || (r.outcome.objective != "-" && !r.outcome.objective.is_empty())
            {
                c.inc += 1;
            }
            if r.outcome.bound != "-" && !r.outcome.bound.is_empty() {
                c.bnd += 1;
            }
            if r.is_wrong() {
                c.wrong += 1;
            }
            if r.outcome.verdict == "timeout" || r.outcome.status == "timeout" {
                c.timeout += 1;
            }
            c.levels_done = c.levels_done.saturating_add(r.anytime.levels_done);
        }
        c
    }
}

/// Parses a unified benchmark TSV ledger file into [`crate::BenchRow`] entries.
pub fn read_tsv(path: &Path) -> Result<Vec<crate::BenchRow>, crate::BenchError> {
    let text = fs::read_to_string(path).map_err(|source| crate::BenchError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("suite\t") {
            saw_header = true;
            continue;
        }
        rows.push(crate::BenchRow::parse_tsv_line(line, idx + 1)?);
    }

    Ok(rows)
}

/// Regression gate applied by [`evaluate_diff`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gate {
    /// Report paired metrics without asserting a suite gate.
    #[default]
    None,
    /// Enforce Netlib exact-count and no-loss regression checks.
    Netlib,
    /// Enforce MIPLIB proven/incumbent/bounded/wrong regression checks (zero incumbent drop).
    Miplib,
    /// Enforce MIPLIB regression checks allowing up to `max_inc_drop` lost incumbents.
    MiplibWithIncDrop {
        /// Maximum allowed drop in incumbent count.
        max_inc_drop: usize,
    },
    /// Enforce panel regression checks (hard-fails on `wrong > 0`, `proven` drop, or `bnd` drop;
    /// allows up to `max_inc_drop` lost incumbents only when `proven` strictly increases or
    /// `dual_wl.wins > dual_wl.losses` and `gap.geomean_gap_ratio < 0.99`).
    Panel {
        /// Maximum allowed drop in incumbent count when compensated by proven/dual/gap gains.
        max_inc_drop: usize,
    },
    /// Enforce smooth aggregate low-budget regression gate across permutations.
    LowBudget,
}

/// Wall-clock timing comparison over instances verified `exact` in both ledgers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExactComparison {
    /// Number of paired instances verified `exact` in both ledgers.
    pub count: usize,
    /// Total base wall-clock milliseconds across commonly exact instances.
    pub base_ms: u128,
    /// Total candidate wall-clock milliseconds across commonly exact instances.
    pub cand_ms: u128,
    /// Shifted geometric mean wall-clock ratio across commonly exact instances.
    pub geomean_ratio: f64,
}

/// Paired win/loss tally over common bounded or incumbent instances.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinLossComparison {
    /// Number of paired instances where both base and candidate reported a finite numeric value.
    pub common: usize,
    /// Number of paired instances where candidate strictly improved over baseline beyond tolerance.
    pub wins: usize,
    /// Number of paired instances where candidate strictly regressed from baseline beyond tolerance.
    pub losses: usize,
}

impl WinLossComparison {
    /// Number of common instances within the tie tolerance.
    #[must_use]
    pub const fn ties(&self) -> usize {
        self.common.saturating_sub(self.wins + self.losses)
    }
}

/// Relative optimality-gap comparison across paired rows having both objective and bound in both
/// base and candidate ledgers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GapComparison {
    /// Number of paired rows having finite objective and bound in both ledgers.
    pub common: usize,
    /// Arithmetic mean relative gap `|obj - bnd| / max(1.0, |obj|)` across baseline pairs.
    pub mean_base_gap: f64,
    /// Arithmetic mean relative gap `|obj - bnd| / max(1.0, |obj|)` across candidate pairs.
    pub mean_cand_gap: f64,
    /// Shifted geometric mean gap ratio `(cand_gap + 0.01) / (base_gap + 0.01)` across common pairs.
    pub geomean_gap_ratio: f64,
}

/// Aggregate deterministic work, level-adjusted gap, and root phase-share comparison.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnytimeComparison {
    /// Total baseline deterministic work units across paired rows.
    pub base_work: u128,
    /// Total candidate deterministic work units across paired rows.
    pub cand_work: u128,
    /// Shifted geometric mean work ratio `(cand + 1000) / (base + 1000)` across paired rows.
    pub geomean_work_ratio: f64,
    /// Number of comparable pairs contributing to `level_adjusted_gap_ratio`.
    pub level_gap_common: usize,
    /// Level-adjusted shifted geometric mean relative gap ratio across comparable pairs.
    pub level_adjusted_gap_ratio: f64,
    /// Mean root heuristic work share (%) on candidate rows with phase telemetry.
    pub cand_mean_root_heur_pct: Option<f64>,
    /// Mean root LP work share (%) on candidate rows with phase telemetry.
    pub cand_mean_root_lp_pct: Option<f64>,
}

/// Per-instance aggregation across multi-permutation paired rows.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PermutationInstanceAggregate {
    /// Benchmark suite (`"netlib"` or `"miplib"`).
    pub suite: String,
    /// Base instance name (with any `#p<k>` permutation suffix stripped).
    pub instance: String,
    /// Number of paired permutation rows aggregated for this instance.
    pub count: usize,
    /// Baseline rows verified `exact` or `pass`.
    pub base_proven: usize,
    /// Candidate rows verified `exact` or `pass`.
    pub cand_proven: usize,
    /// Baseline rows with a finite primal objective.
    pub base_inc: usize,
    /// Candidate rows with a finite primal objective.
    pub cand_inc: usize,
    /// Baseline rows with a finite dual bound.
    pub base_bnd: usize,
    /// Candidate rows with a finite dual bound.
    pub cand_bnd: usize,
    /// Mean baseline wall-clock milliseconds across the paired permutations.
    pub base_mean_wall_ms: f64,
    /// Mean candidate wall-clock milliseconds across the paired permutations.
    pub cand_mean_wall_ms: f64,
    /// Mean baseline relative gap across baseline permutations having both objective and bound.
    pub base_mean_gap: Option<f64>,
    /// Mean candidate relative gap across candidate permutations having both objective and bound.
    pub cand_mean_gap: Option<f64>,
}

/// Gains, losses, objective/feasibility flips, and gate violations collected by [`evaluate_diff`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiffFindings {
    /// Formatted outcome improvements from base to candidate.
    pub gains: Vec<String>,
    /// Formatted outcome regressions from base to candidate.
    pub losses: Vec<String>,
    /// Formatted objective/status flips detected between base and candidate.
    pub flips: Vec<String>,
    /// Descriptions of violated gate assertions, empty when passing.
    pub gate_failures: Vec<String>,
}

/// Summary of a paired ledger comparison.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct DiffSummary {
    /// Number of paired rows present in both ledgers.
    pub paired: usize,
    /// Aggregate outcome counts for the base ledger across paired rows.
    pub base_counts: SummaryCounts,
    /// Aggregate outcome counts for the candidate ledger across paired rows.
    pub cand_counts: SummaryCounts,
    /// Shifted geometric mean wall-clock ratio (`(cand + 10ms) / (base + 10ms)`) over paired rows.
    pub geomean_wall_ratio: f64,
    /// Timing and count breakdown over instances verified `exact` in both ledgers.
    pub common_exact: ExactComparison,
    /// Dual-bound win/loss tally over common bounded rows.
    pub dual_wl: WinLossComparison,
    /// Primal-objective win/loss tally over common incumbent rows.
    pub primal_wl: WinLossComparison,
    /// Relative gap comparison over rows with both objective and bound in both ledgers.
    pub gap: GapComparison,
    /// Aggregate deterministic work, level-adjusted gap, and root phase-share telemetry.
    pub anytime: AnytimeComparison,
    /// Per-instance multi-permutation aggregation in sorted `(suite, instance)` order (empty for
    /// single-permutation ledgers without repeated `(suite, instance)` keys).
    pub permutation_summary: Vec<PermutationInstanceAggregate>,
    /// Per-instance gains, losses, flips, and gate violations.
    pub findings: DiffFindings,
}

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
struct PairAccumulator<'a> {
    paired_base: Vec<&'a crate::BenchRow>,
    paired_cand: Vec<&'a crate::BenchRow>,
    gains: Vec<String>,
    losses: Vec<String>,
    flips: Vec<String>,
    wall_log_sum: f64,
    wall_pairs: usize,
    common_exact_count: usize,
    common_exact_base_ms: u128,
    common_exact_cand_ms: u128,
    common_exact_log_sum: f64,
    dual_wl: WinLossComparison,
    primal_wl: WinLossComparison,
    gap_pairs: usize,
    base_gap_sum: f64,
    cand_gap_sum: f64,
    gap_log_sum: f64,
    base_work_sum: u128,
    cand_work_sum: u128,
    work_log_sum: f64,
    work_pairs: usize,
    level_gap_pairs: usize,
    level_gap_log_sum: f64,
    cand_root_heur_sum: f64,
    cand_root_heur_count: usize,
    cand_root_lp_sum: f64,
    cand_root_lp_count: usize,
    saw_perm_suffix: bool,
    perm_groups: BTreeMap<(String, String), Vec<(&'a crate::BenchRow, &'a crate::BenchRow)>>,
}

/// Evaluates paired benchmark rows and optional regression gate checks.
pub fn evaluate_diff(
    base_rows: &[crate::BenchRow],
    cand_rows: &[crate::BenchRow],
    gate: Gate,
) -> Result<DiffSummary, crate::BenchError> {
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

    let base_counts = SummaryCounts::tally(&acc.paired_base);
    let cand_counts = SummaryCounts::tally(&acc.paired_cand);
    let geomean_wall_ratio = if acc.wall_pairs > 0 {
        (acc.wall_log_sum / (acc.wall_pairs as f64)).exp()
    } else {
        1.0
    };
    let common_exact_geomean_ratio = if acc.common_exact_count > 0 {
        (acc.common_exact_log_sum / (acc.common_exact_count as f64)).exp()
    } else {
        1.0
    };
    let gap = if acc.gap_pairs > 0 {
        let n = acc.gap_pairs as f64;
        GapComparison {
            common: acc.gap_pairs,
            mean_base_gap: acc.base_gap_sum / n,
            mean_cand_gap: acc.cand_gap_sum / n,
            geomean_gap_ratio: (acc.gap_log_sum / n).exp(),
        }
    } else {
        GapComparison {
            common: 0,
            mean_base_gap: 0.0,
            mean_cand_gap: 0.0,
            geomean_gap_ratio: 1.0,
        }
    };

    let has_multi_perm = acc.saw_perm_suffix || acc.perm_groups.values().any(|g| g.len() > 1);
    let permutation_summary = if has_multi_perm {
        build_permutation_summary(&acc.perm_groups)
    } else {
        Vec::new()
    };

    let anytime = AnytimeComparison {
        base_work: acc.base_work_sum,
        cand_work: acc.cand_work_sum,
        geomean_work_ratio: if acc.work_pairs > 0 {
            (acc.work_log_sum / (acc.work_pairs as f64)).exp()
        } else {
            1.0
        },
        level_gap_common: acc.level_gap_pairs,
        level_adjusted_gap_ratio: if acc.level_gap_pairs > 0 {
            (acc.level_gap_log_sum / (acc.level_gap_pairs as f64)).exp()
        } else {
            1.0
        },
        cand_mean_root_heur_pct: (acc.cand_root_heur_count > 0)
            .then(|| acc.cand_root_heur_sum / (acc.cand_root_heur_count as f64)),
        cand_mean_root_lp_pct: (acc.cand_root_lp_count > 0)
            .then(|| acc.cand_root_lp_sum / (acc.cand_root_lp_count as f64)),
    };

    let all_cand_wrong = cand_rows.iter().filter(|r| r.is_wrong()).count();
    let all_cand_timeout = cand_rows
        .iter()
        .filter(|r| r.outcome.verdict == "timeout" || r.outcome.status == "timeout")
        .count();
    let gate_failures = evaluate_gate(
        gate,
        &acc,
        &base_counts,
        &cand_counts,
        &gap,
        &anytime,
        (all_cand_wrong, all_cand_timeout),
    );

    Ok(DiffSummary {
        paired: base_counts.total,
        base_counts,
        cand_counts,
        geomean_wall_ratio,
        common_exact: ExactComparison {
            count: acc.common_exact_count,
            base_ms: acc.common_exact_base_ms,
            cand_ms: acc.common_exact_cand_ms,
            geomean_ratio: common_exact_geomean_ratio,
        },
        dual_wl: acc.dual_wl,
        primal_wl: acc.primal_wl,
        gap,
        anytime,
        permutation_summary,
        findings: DiffFindings {
            gains: acc.gains,
            losses: acc.losses,
            flips: acc.flips,
            gate_failures,
        },
    })
}

/// Executes `milp-bench diff <base.tsv> <cand.tsv> [--gate-netlib|--gate-miplib|--gate-panel|--gate-low-budget]`.
pub fn run_diff(args: crate::DiffArgs) -> Result<ExitCode, crate::BenchError> {
    if args.max_inc_drop.is_some() && !args.gate_miplib && !args.gate_panel {
        return Err(crate::BenchError::InvalidArg(
            "--max-inc-drop requires --gate-miplib or --gate-panel".to_owned(),
        ));
    }

    let base_rows = read_tsv(&args.base)?;
    let cand_rows = read_tsv(&args.cand)?;
    let gate = if args.gate_netlib {
        Gate::Netlib
    } else if args.gate_miplib {
        match args.max_inc_drop {
            Some(n) if n > 0 => Gate::MiplibWithIncDrop { max_inc_drop: n },
            _ => Gate::Miplib,
        }
    } else if args.gate_panel {
        Gate::Panel {
            max_inc_drop: args.max_inc_drop.unwrap_or(1),
        }
    } else if args.gate_low_budget {
        Gate::LowBudget
    } else {
        Gate::None
    };
    let summary = evaluate_diff(&base_rows, &cand_rows, gate)?;

    print_diff_summary(&summary, base_rows.len(), cand_rows.len());

    if !summary.findings.gate_failures.is_empty() {
        for reason in &summary.findings.gate_failures {
            eprintln!("REGRESSION: {reason}");
        }
        return Ok(ExitCode::FAILURE);
    }

    Ok(ExitCode::SUCCESS)
}

impl<'a> PairAccumulator<'a> {
    fn record_pair(&mut self, label: &str, b: &'a crate::BenchRow, c: &'a crate::BenchRow) {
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

        let b_ms = (b.stats.wall_ms as f64) + 10.0;
        let c_ms = (c.stats.wall_ms as f64) + 10.0;
        let ratio_ln = (c_ms / b_ms).ln();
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
) -> Vec<PermutationInstanceAggregate> {
    groups
        .iter()
        .map(|((suite, instance), pairs)| {
            let count = pairs.len();
            let base_rows: Vec<&crate::BenchRow> = pairs.iter().map(|(b, _)| *b).collect();
            let cand_rows: Vec<&crate::BenchRow> = pairs.iter().map(|(_, c)| *c).collect();
            let b_counts = SummaryCounts::tally(&base_rows);
            let c_counts = SummaryCounts::tally(&cand_rows);
            let denom = count.max(1) as f64;
            let base_wall_sum: u128 = base_rows.iter().map(|r| r.stats.wall_ms).sum();
            let cand_wall_sum: u128 = cand_rows.iter().map(|r| r.stats.wall_ms).sum();

            PermutationInstanceAggregate {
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

fn evaluate_gate(
    gate: Gate,
    acc: &PairAccumulator<'_>,
    base_counts: &SummaryCounts,
    cand_counts: &SummaryCounts,
    gap: &GapComparison,
    anytime: &AnytimeComparison,
    (all_cand_wrong, all_cand_timeout): (usize, usize),
) -> Vec<String> {
    let mut gate_failures = Vec::new();
    for flip in &acc.flips {
        if gate != Gate::None {
            gate_failures.push(format!("status/objective flip detected: {}", flip.trim()));
        }
    }

    match gate {
        Gate::None => {}
        Gate::Netlib => {
            if all_cand_wrong > 0 {
                gate_failures.push(format!(
                    "netlib gate: candidate has {all_cand_wrong} wrong/error rows"
                ));
            }
            if cand_counts.exact < base_counts.exact {
                gate_failures.push(format!(
                    "netlib gate: exact count regressed {} -> {}",
                    base_counts.exact, cand_counts.exact
                ));
            }
            for (b, c) in acc.paired_base.iter().zip(&acc.paired_cand) {
                if b.outcome.verdict == "exact" && c.outcome.verdict != "exact" {
                    gate_failures.push(format!(
                        "netlib gate: {}/{} lost exact verdict ({} -> {})",
                        b.id.suite, b.id.instance, b.outcome.verdict, c.outcome.verdict
                    ));
                } else if !matches!(b.outcome.verdict.as_str(), "unsolved" | "unrepresentable")
                    && c.outcome.verdict == "unsolved"
                {
                    gate_failures.push(format!(
                        "netlib gate: {}/{} regressed to unsolved ({} -> {})",
                        b.id.suite, b.id.instance, b.outcome.verdict, c.outcome.verdict
                    ));
                }
            }
        }
        Gate::Miplib => check_miplib_counts(
            &mut gate_failures,
            "miplib gate",
            all_cand_wrong,
            base_counts,
            cand_counts,
            0,
        ),
        Gate::MiplibWithIncDrop { max_inc_drop } => check_miplib_counts(
            &mut gate_failures,
            "miplib gate",
            all_cand_wrong,
            base_counts,
            cand_counts,
            max_inc_drop,
        ),
        Gate::Panel { max_inc_drop } => {
            check_miplib_counts(
                &mut gate_failures,
                "panel gate",
                all_cand_wrong,
                base_counts,
                cand_counts,
                max_inc_drop,
            );
            let inc_drop = base_counts.inc.saturating_sub(cand_counts.inc);
            if inc_drop > 0 && inc_drop <= max_inc_drop {
                let proven_increased = cand_counts.proven > base_counts.proven;
                let dual_and_gap_improved =
                    acc.dual_wl.wins > acc.dual_wl.losses && gap.geomean_gap_ratio < 0.99;
                if !proven_increased && !dual_and_gap_improved {
                    gate_failures.push(format!(
                        "panel gate: incumbent count dropped {} -> {} without compensating improvement (proven {} -> {}, Dual W/L={}/{}, geomean_gap_ratio={:.4}x)",
                        base_counts.inc,
                        cand_counts.inc,
                        base_counts.proven,
                        cand_counts.proven,
                        acc.dual_wl.wins,
                        acc.dual_wl.losses,
                        gap.geomean_gap_ratio,
                    ));
                }
            }
        }
        Gate::LowBudget => {
            if all_cand_wrong > 0 {
                gate_failures.push(format!(
                    "low-budget gate: candidate has {all_cand_wrong} wrong/error rows"
                ));
            }
            if all_cand_timeout > 0 {
                gate_failures.push(format!(
                    "low-budget gate: candidate has {all_cand_timeout} timeout rows"
                ));
            }
            if cand_counts.inc < base_counts.inc {
                gate_failures.push(format!(
                    "low-budget gate: aggregate has_incumbent dropped {} -> {}",
                    base_counts.inc, cand_counts.inc
                ));
            }
            if cand_counts.levels_done < base_counts.levels_done {
                gate_failures.push(format!(
                    "low-budget gate: aggregate levels_done dropped {} -> {}",
                    base_counts.levels_done, cand_counts.levels_done
                ));
            }
            if anytime.level_gap_common > 0 && anytime.level_adjusted_gap_ratio > 1.01 {
                gate_failures.push(format!(
                    "low-budget gate: aggregate optimality gap regressed (level_adjusted_gap_ratio={:.4}x > 1.01x)",
                    anytime.level_adjusted_gap_ratio
                ));
            }
            let improved_progress = cand_counts.levels_done > base_counts.levels_done
                || (anytime.level_gap_common > 0 && anytime.level_adjusted_gap_ratio < 0.99);
            if anytime.geomean_work_ratio > 1.02 && !improved_progress {
                gate_failures.push(format!(
                    "low-budget gate: aggregate deterministic work regressed (geomean_work_ratio={:.4}x > 1.02x)",
                    anytime.geomean_work_ratio
                ));
            }
        }
    }

    gate_failures
}

fn check_miplib_counts(
    gate_failures: &mut Vec<String>,
    label: &str,
    all_cand_wrong: usize,
    base_counts: &SummaryCounts,
    cand_counts: &SummaryCounts,
    max_inc_drop: usize,
) {
    if all_cand_wrong > 0 {
        gate_failures.push(format!(
            "{label}: candidate has {all_cand_wrong} wrong/error rows"
        ));
    }
    if cand_counts.proven < base_counts.proven {
        gate_failures.push(format!(
            "{label}: proven count regressed {} -> {}",
            base_counts.proven, cand_counts.proven
        ));
    }
    let inc_drop = base_counts.inc.saturating_sub(cand_counts.inc);
    if inc_drop > max_inc_drop {
        if max_inc_drop == 0 {
            gate_failures.push(format!(
                "{label}: incumbent count regressed {} -> {}",
                base_counts.inc, cand_counts.inc
            ));
        } else {
            gate_failures.push(format!(
                "{label}: incumbent count regressed {} -> {} (drop {inc_drop} > max {max_inc_drop})",
                base_counts.inc, cand_counts.inc
            ));
        }
    }
    if cand_counts.bnd < base_counts.bnd {
        gate_failures.push(format!(
            "{label}: bounded count regressed {} -> {}",
            base_counts.bnd, cand_counts.bnd
        ));
    }
}

fn print_diff_summary(summary: &DiffSummary, base_total: usize, cand_total: usize) {
    println!(
        "paired: {} instances (base={}, cand={})",
        summary.paired, base_total, cand_total
    );
    println!(
        "base: exact={} proven={} inc={} bnd={} levels_done={} wrong={} timeout={}",
        summary.base_counts.exact,
        summary.base_counts.proven,
        summary.base_counts.inc,
        summary.base_counts.bnd,
        summary.base_counts.levels_done,
        summary.base_counts.wrong,
        summary.base_counts.timeout
    );
    println!(
        "cand: exact={} proven={} inc={} bnd={} levels_done={} wrong={} timeout={}",
        summary.cand_counts.exact,
        summary.cand_counts.proven,
        summary.cand_counts.inc,
        summary.cand_counts.bnd,
        summary.cand_counts.levels_done,
        summary.cand_counts.wrong,
        summary.cand_counts.timeout
    );
    println!(
        "geomean_wall_ratio (shifted +10ms): {:.4}x",
        summary.geomean_wall_ratio
    );
    let common_ratio = if summary.common_exact.base_ms > 0 {
        (summary.common_exact.cand_ms as f64) / (summary.common_exact.base_ms as f64)
    } else {
        1.0
    };
    println!(
        "common_exact_ms: n={} base={}ms cand={}ms ratio={:.4}x geomean_ratio={:.4}x",
        summary.common_exact.count,
        summary.common_exact.base_ms,
        summary.common_exact.cand_ms,
        common_ratio,
        summary.common_exact.geomean_ratio
    );
    println!(
        "Dual W/L={}/{} (common={} ties={})",
        summary.dual_wl.wins,
        summary.dual_wl.losses,
        summary.dual_wl.common,
        summary.dual_wl.ties()
    );
    println!(
        "Primal W/L={}/{} (common={} ties={})",
        summary.primal_wl.wins,
        summary.primal_wl.losses,
        summary.primal_wl.common,
        summary.primal_wl.ties()
    );
    println!(
        "geomean_gap_ratio (shifted +0.01): {:.4}x (n={}, mean_base_gap={:.4}, mean_cand_gap={:.4})",
        summary.gap.geomean_gap_ratio,
        summary.gap.common,
        summary.gap.mean_base_gap,
        summary.gap.mean_cand_gap
    );
    let root_heur_str = summary
        .anytime
        .cand_mean_root_heur_pct
        .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}%"));
    let root_lp_str = summary
        .anytime
        .cand_mean_root_lp_pct
        .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}%"));
    println!(
        "anytime: geomean_work_ratio={:.4}x level_gap_ratio={:.4}x (n={}) cand_root_heur_pct={} cand_root_lp_pct={}",
        summary.anytime.geomean_work_ratio,
        summary.anytime.level_adjusted_gap_ratio,
        summary.anytime.level_gap_common,
        root_heur_str,
        root_lp_str,
    );

    if !summary.permutation_summary.is_empty() {
        let n_inst = summary.permutation_summary.len();
        let total_rows: usize = summary.permutation_summary.iter().map(|p| p.count).sum();
        let base_proven: usize = summary
            .permutation_summary
            .iter()
            .map(|p| p.base_proven)
            .sum();
        let cand_proven: usize = summary
            .permutation_summary
            .iter()
            .map(|p| p.cand_proven)
            .sum();
        println!(
            "per_instance (multi-perm, instances={n_inst}, rows={total_rows}, proven={base_proven}/{total_rows}->{cand_proven}/{total_rows}):"
        );
        for inst in &summary.permutation_summary {
            let base_gap_str = inst
                .base_mean_gap
                .map_or_else(|| "-".to_owned(), |g| format!("{g:.4}"));
            let cand_gap_str = inst
                .cand_mean_gap
                .map_or_else(|| "-".to_owned(), |g| format!("{g:.4}"));
            println!(
                "  {}/{}: n={} proven={}/{}->{}/{} inc={}/{}->{}/{} bnd={}/{}->{}/{} mean_wall_ms={:.1}->{:.1} mean_gap={}->{}",
                inst.suite,
                inst.instance,
                inst.count,
                inst.base_proven,
                inst.count,
                inst.cand_proven,
                inst.count,
                inst.base_inc,
                inst.count,
                inst.cand_inc,
                inst.count,
                inst.base_bnd,
                inst.count,
                inst.cand_bnd,
                inst.count,
                inst.base_mean_wall_ms,
                inst.cand_mean_wall_ms,
                base_gap_str,
                cand_gap_str,
            );
        }
    }

    if !summary.findings.gains.is_empty() {
        println!("gains ({}):", summary.findings.gains.len());
        for line in &summary.findings.gains {
            println!("{line}");
        }
    }
    if !summary.findings.losses.is_empty() {
        println!("losses ({}):", summary.findings.losses.len());
        for line in &summary.findings.losses {
            println!("{line}");
        }
    }
    if !summary.findings.flips.is_empty() {
        println!("flips ({}):", summary.findings.flips.len());
        for line in &summary.findings.flips {
            println!("{line}");
        }
    }
}

fn parse_row_number(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "-" {
        return None;
    }
    if let Some((num_str, den_str)) = trimmed.split_once('/') {
        if let (Ok(num), Ok(den)) = (
            num_str.trim().parse::<BigInt>(),
            den_str.trim().parse::<BigInt>(),
        ) && den != BigInt::from(0)
        {
            return BigRational::new(num, den)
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

fn parse_published_number(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("opt:") {
        return parse_row_number(rest);
    }
    if let Some(rest) = trimmed.strip_prefix("best:") {
        return parse_row_number(rest);
    }
    if matches!(trimmed, "" | "-" | "inf" | "unbd" | "unkn") {
        return None;
    }
    parse_row_number(trimmed)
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

    let pub_val = parse_published_number(&base.outcome.published)
        .or_else(|| parse_published_number(&cand.outcome.published));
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

pub(crate) fn compute_relative_gap_str(obj_str: &str, bnd_str: &str) -> Option<f64> {
    let obj = parse_row_number(obj_str)?;
    let bnd = parse_row_number(bnd_str)?;
    Some((obj - bnd).abs() / obj.abs().max(1.0))
}

fn row_relative_gap(row: &crate::BenchRow) -> Option<f64> {
    if row.anytime.rel_gap.is_some() {
        return row.anytime.rel_gap;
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
        std::cmp::Ordering::Equal => match (b_gap, c_gap) {
            (Some(bg), Some(cg)) => Some((bg, cg)),
            _ => None,
        },
        std::cmp::Ordering::Greater => Some((b_gap.unwrap_or(1.0), 0.0)),
        std::cmp::Ordering::Less => Some((0.0, c_gap.unwrap_or(1.0))),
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

#[cfg(test)]
mod tests {
    use crate::diff;

    fn row(name: &str, status: &str, verdict: &str, wall_ms: u128) -> crate::BenchRow {
        crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "netlib".to_owned(),
                instance: name.to_owned(),
                group: "netlib".to_owned(),
                rows: 10,
                cols: 10,
            },
            outcome: crate::BenchOutcome {
                status: status.to_owned(),
                verdict: verdict.to_owned(),
                objective: "-".to_owned(),
                bound: "-".to_owned(),
                published: "-".to_owned(),
                check: "none".to_owned(),
                detail: "-".to_owned(),
            },
            stats: crate::BenchStats {
                work: 0,
                nodes: 0,
                pivots: 0,
                wall_ms,
            },
            anytime: crate::BenchAnytime {
                levels_done: usize::from(matches!(status, "optimal" | "infeasible" | "unbounded")),
                has_incumbent: false,
                root_heur_pct: None,
                root_lp_pct: None,
                rel_gap: None,
            },
        }
    }

    #[test]
    fn netlib_gate_tracks_common_exact_and_allows_unrepresentable_to_unsolved() {
        let base = vec![
            row("afiro", "optimal", "exact", 100),
            row("ken-18", "unrepresentable", "unrepresentable", 500),
        ];
        let cand = vec![
            row("afiro", "optimal", "exact", 50),
            row("ken-18", "unsolved", "unsolved", 2000),
        ];
        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::Netlib).unwrap();
        assert_eq!(summary.common_exact.count, 1);
        assert_eq!(summary.common_exact.base_ms, 100);
        assert_eq!(summary.common_exact.cand_ms, 50);
        assert!(summary.findings.gate_failures.is_empty());
    }

    #[test]
    fn netlib_gate_rejects_lost_exact_wrong_and_objective_flips() {
        let mut opt = row("afiro", "optimal", "exact", 10);
        opt.outcome.objective = "-464.753".to_owned();
        let base = vec![opt];
        let cand_lost = vec![row("afiro", "unsolved", "unsolved", 10)];
        let summary_lost = diff::evaluate_diff(&base, &cand_lost, diff::Gate::Netlib).unwrap();
        assert!(!summary_lost.findings.gate_failures.is_empty());

        let cand_wrong = vec![row("afiro", "optimal", "wrong", 10)];
        let summary_wrong = diff::evaluate_diff(&base, &cand_wrong, diff::Gate::Netlib).unwrap();
        assert!(!summary_wrong.findings.gate_failures.is_empty());

        let mut flip = row("afiro", "optimal", "exact", 10);
        flip.outcome.objective = "-460.0".to_owned();
        let cand_flip = vec![flip];
        let summary_flip = diff::evaluate_diff(&base, &cand_flip, diff::Gate::Netlib).unwrap();
        assert_eq!(summary_flip.findings.flips.len(), 1);
        assert!(!summary_flip.findings.gate_failures.is_empty());
    }

    fn miplib_row(
        name: &str,
        status: &str,
        verdict: &str,
        obj: &str,
        bnd: &str,
        published: &str,
        wall_ms: u128,
    ) -> crate::BenchRow {
        crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "miplib".to_owned(),
                instance: name.to_owned(),
                group: "mixed".to_owned(),
                rows: 100,
                cols: 200,
            },
            outcome: crate::BenchOutcome {
                status: status.to_owned(),
                verdict: verdict.to_owned(),
                objective: obj.to_owned(),
                bound: bnd.to_owned(),
                published: published.to_owned(),
                check: if obj == "-" { "none" } else { "met" }.to_owned(),
                detail: "-".to_owned(),
            },
            stats: crate::BenchStats {
                work: 1000,
                nodes: 10,
                pivots: 0,
                wall_ms,
            },
            anytime: crate::BenchAnytime {
                levels_done: usize::from(matches!(status, "optimal" | "infeasible" | "unbounded")),
                has_incumbent: obj != "-",
                root_heur_pct: Some(10.0),
                root_lp_pct: Some(25.0),
                rel_gap: None,
            },
        }
    }

    #[test]
    fn dual_primal_wl_and_gap_handle_minimise_maximise_and_tolerances() {
        let base = vec![
            // Minimise rational/sci: obj=100, bnd=80 -> gap = 0.2
            miplib_row(
                "m1",
                "feasible",
                "open",
                "10000/100",
                "8.0e1",
                "opt:90",
                100,
            ),
            // Minimise within tol (1e-6 * 100 = 1e-4): tie on both dual and primal
            miplib_row("m2", "feasible", "open", "100", "90", "opt:95", 100),
            // Minimise regression on dual & primal
            miplib_row("m3", "feasible", "open", "100", "80", "opt:90", 100),
            // Maximise (bnd > obj): obj=90, bnd=110 -> gap = 20/90 = 2/9
            miplib_row("max1", "feasible", "open", "90", "110", "opt:100", 100),
            // Maximise bound-only using published=opt:100 (bnd=120 > 100 => Maximise)
            miplib_row("max2", "unknown", "open", "-", "120", "opt:100", 100),
        ];
        let cand = vec![
            // m1: obj=95 (primal win), bnd=85 (dual win) -> gap = 10/95
            miplib_row("m1", "feasible", "open", "95", "85", "opt:90", 90),
            // m2: within 1e-6 tolerance -> tie
            miplib_row(
                "m2",
                "feasible",
                "open",
                "100.00005",
                "89.99995",
                "opt:95",
                100,
            ),
            // m3: obj=105 (primal loss), bnd=75 (dual loss) -> gap = 30/105
            miplib_row("m3", "feasible", "open", "105", "75", "opt:90", 110),
            // max1: obj=95 (primal win in max), bnd=105 (dual win in max) -> gap = 10/95
            miplib_row("max1", "feasible", "open", "95", "105", "opt:100", 80),
            // max2: bnd=115 < 120 (dual win in max)
            miplib_row("max2", "unknown", "open", "-", "115", "opt:100", 80),
        ];

        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::None).unwrap();
        assert_eq!(summary.dual_wl.common, 5);
        assert_eq!(summary.dual_wl.wins, 3);
        assert_eq!(summary.dual_wl.losses, 1);
        assert_eq!(summary.dual_wl.ties(), 1);

        assert_eq!(summary.primal_wl.common, 4);
        assert_eq!(summary.primal_wl.wins, 2);
        assert_eq!(summary.primal_wl.losses, 1);
        assert_eq!(summary.primal_wl.ties(), 1);

        assert_eq!(summary.gap.common, 4);
        let base_gaps = [0.2_f64, 0.1, 0.2, 20.0 / 90.0];
        let cand_gaps = [
            10.0 / 95.0,
            (100.00005 - 89.99995) / 100.00005,
            30.0 / 105.0,
            10.0 / 95.0,
        ];
        let expected_mean_base: f64 = base_gaps.iter().sum::<f64>() / 4.0;
        let expected_mean_cand: f64 = cand_gaps.iter().sum::<f64>() / 4.0;
        let expected_geo = (base_gaps
            .iter()
            .zip(cand_gaps.iter())
            .map(|(b, c)| ((c + 0.01) / (b + 0.01)).ln())
            .sum::<f64>()
            / 4.0)
            .exp();
        assert!((summary.gap.mean_base_gap - expected_mean_base).abs() < 1e-12);
        assert!((summary.gap.mean_cand_gap - expected_mean_cand).abs() < 1e-12);
        assert!((summary.gap.geomean_gap_ratio - expected_geo).abs() < 1e-12);
    }

    #[test]
    fn multi_permutation_aggregation_handles_suffixes_and_duplicate_rows() {
        let base = vec![
            miplib_row(
                "binkar10_1#p0",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                100,
            ),
            miplib_row(
                "binkar10_1#p1",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                200,
            ),
            miplib_row("air05", "feasible", "open", "200", "150", "opt:180", 300),
            miplib_row("air05", "unknown", "open", "-", "140", "opt:180", 500),
        ];
        let cand = vec![
            miplib_row(
                "binkar10_1#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                80,
            ),
            miplib_row(
                "binkar10_1#p1",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                120,
            ),
            miplib_row("air05", "optimal", "pass", "180", "180", "opt:180", 200),
            miplib_row("air05", "feasible", "open", "190", "160", "opt:180", 400),
        ];

        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::None).unwrap();
        assert_eq!(summary.paired, 4);
        assert_eq!(summary.permutation_summary.len(), 2);

        let air = summary.permutation_summary.first().unwrap();
        assert_eq!(air.instance, "air05");
        assert_eq!(air.count, 2);
        assert_eq!(air.base_proven, 0);
        assert_eq!(air.cand_proven, 1);
        assert_eq!(air.base_inc, 1);
        assert_eq!(air.cand_inc, 2);
        assert_eq!(air.base_bnd, 2);
        assert_eq!(air.cand_bnd, 2);
        assert!((air.base_mean_wall_ms - 400.0).abs() < 1e-9);
        assert!((air.cand_mean_wall_ms - 300.0).abs() < 1e-9);
        assert!((air.base_mean_gap.unwrap() - 0.25).abs() < 1e-9);
        assert!((air.cand_mean_gap.unwrap() - (30.0 / 190.0) / 2.0).abs() < 1e-9);

        let bink = summary.permutation_summary.get(1).unwrap();
        assert_eq!(bink.instance, "binkar10_1");
        assert_eq!(bink.count, 2);
        assert_eq!(bink.base_proven, 1);
        assert_eq!(bink.cand_proven, 2);
        assert!((bink.base_mean_wall_ms - 150.0).abs() < 1e-9);
        assert!((bink.cand_mean_wall_ms - 100.0).abs() < 1e-9);
    }

    #[test]
    fn miplib_gate_respects_max_inc_drop_and_backwards_compatibility() {
        let base = vec![
            miplib_row("a", "feasible", "open", "110", "90", "opt:100", 100),
            miplib_row("b", "feasible", "open", "110", "90", "opt:100", 100),
        ];
        let cand_drop_1 = vec![
            miplib_row("a", "unknown", "open", "-", "90", "opt:100", 100),
            miplib_row("b", "feasible", "open", "110", "90", "opt:100", 100),
        ];
        let cand_drop_2 = vec![
            miplib_row("a", "unknown", "open", "-", "90", "opt:100", 100),
            miplib_row("b", "unknown", "open", "-", "90", "opt:100", 100),
        ];

        assert!(
            !diff::evaluate_diff(&base, &cand_drop_1, diff::Gate::Miplib)
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );
        assert!(
            diff::evaluate_diff(
                &base,
                &cand_drop_1,
                diff::Gate::MiplibWithIncDrop { max_inc_drop: 1 },
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );
        assert!(
            !diff::evaluate_diff(
                &base,
                &cand_drop_2,
                diff::Gate::MiplibWithIncDrop { max_inc_drop: 1 },
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );
    }

    #[test]
    fn panel_gate_enforces_hard_checks_and_compensating_criteria() {
        let base = vec![
            miplib_row("a", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("b", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];

        // Case 1: 1 inc dropped, proven strictly increased (0 -> 1) => PASS
        let cand_proven_up = vec![
            miplib_row("a", "unknown", "open", "-", "80", "opt:100", 100),
            miplib_row("b", "optimal", "pass", "100", "100", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            diff::evaluate_diff(
                &base,
                &cand_proven_up,
                diff::Gate::Panel { max_inc_drop: 1 }
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );

        // Case 2: 1 inc dropped, proven unchanged, dual_wl wins > losses AND geomean_gap_ratio < 0.99 => PASS
        let cand_dual_gap = vec![
            miplib_row("a", "unknown", "open", "-", "85", "opt:100", 100),
            miplib_row("b", "feasible", "open", "110", "95", "opt:100", 100),
            miplib_row("c", "feasible", "open", "110", "95", "opt:100", 100),
        ];
        let res_ok =
            diff::evaluate_diff(&base, &cand_dual_gap, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap();
        assert!(res_ok.dual_wl.wins > res_ok.dual_wl.losses);
        assert!(res_ok.gap.geomean_gap_ratio < 0.99);
        assert!(res_ok.findings.gate_failures.is_empty());

        // Case 3: 1 inc dropped, proven unchanged, geomean_gap_ratio < 0.99, but dual_wl ties (wins == losses) => FAIL
        let cand_no_dual = vec![
            miplib_row("a", "unknown", "open", "-", "80", "opt:100", 100),
            miplib_row("b", "feasible", "open", "105", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "105", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_no_dual, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );

        // Case 4: 1 inc dropped, dual_wl wins > losses, but geomean_gap_ratio >= 0.99 => FAIL
        let cand_no_gap = vec![
            miplib_row("a", "unknown", "open", "-", "81", "opt:100", 100),
            miplib_row("b", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_no_gap, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );

        // Case 5: bnd dropped even with proven increased => FAIL
        let cand_bnd_drop = vec![
            miplib_row("a", "unknown", "open", "-", "-", "opt:100", 100),
            miplib_row("b", "optimal", "pass", "100", "100", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_bnd_drop, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );

        // Case 6: wrong > 0 => FAIL
        let cand_wrong = vec![
            miplib_row("a", "optimal", "wrong", "100", "100", "opt:100", 100),
            miplib_row("b", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_wrong, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );
    }

    fn low_budget_row(
        name: &str,
        status: &str,
        verdict: &str,
        work: u64,
        levels_done: usize,
        has_incumbent: bool,
        rel_gap: Option<f64>,
    ) -> crate::BenchRow {
        crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "multilevel".to_owned(),
                instance: name.to_owned(),
                group: "block_assign_part".to_owned(),
                rows: 200,
                cols: 500,
            },
            outcome: crate::BenchOutcome {
                status: status.to_owned(),
                verdict: verdict.to_owned(),
                objective: if has_incumbent { "100" } else { "-" }.to_owned(),
                bound: if rel_gap.is_some() { "80" } else { "-" }.to_owned(),
                published: "levels:3".to_owned(),
                check: if has_incumbent { "met" } else { "none" }.to_owned(),
                detail: format!("levels={levels_done}/3"),
            },
            stats: crate::BenchStats {
                work,
                nodes: 12,
                pivots: 0,
                wall_ms: 40,
            },
            anytime: crate::BenchAnytime {
                levels_done,
                has_incumbent,
                root_heur_pct: Some(12.0),
                root_lp_pct: Some(20.0),
                rel_gap,
            },
        }
    }

    #[test]
    fn low_budget_gate_aggregates_across_permutations_and_rejects_regressions() {
        let base = vec![
            low_budget_row("instA#p0", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];

        // Single-seed incumbent flip compensated by another permutation/instance => PASS.
        let cand_smooth = vec![
            low_budget_row("instA#p0", "feasible", "open", 500_000, 1, true, Some(0.18)),
            low_budget_row(
                "instA#p1",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.22),
            ),
            low_budget_row("instB#p0", "feasible", "open", 500_000, 2, true, Some(0.10)),
        ];
        let ok = diff::evaluate_diff(&base, &cand_smooth, diff::Gate::LowBudget).unwrap();
        assert!(ok.findings.gate_failures.is_empty());

        // Aggregate drop in levels_done => FAIL.
        let cand_lvl_drop = vec![
            low_budget_row("instA#p0", "feasible", "open", 500_000, 0, true, Some(0.20)),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let lvl_fail = diff::evaluate_diff(&base, &cand_lvl_drop, diff::Gate::LowBudget).unwrap();
        assert!(!lvl_fail.findings.gate_failures.is_empty());

        // Aggregate drop in has_incumbent => FAIL.
        let cand_inc_drop = vec![
            low_budget_row(
                "instA#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.20),
            ),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let inc_fail = diff::evaluate_diff(&base, &cand_inc_drop, diff::Gate::LowBudget).unwrap();
        assert!(!inc_fail.findings.gate_failures.is_empty());

        // Timeout => FAIL.
        let cand_timeout = vec![
            low_budget_row(
                "instA#p0",
                "timeout",
                "timeout",
                500_000,
                1,
                true,
                Some(0.20),
            ),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let to_fail = diff::evaluate_diff(&base, &cand_timeout, diff::Gate::LowBudget).unwrap();
        assert!(!to_fail.findings.gate_failures.is_empty());

        // Aggregate work regression without compensating progress => FAIL.
        let cand_slow = vec![
            low_budget_row("instA#p0", "feasible", "open", 650_000, 1, true, Some(0.20)),
            low_budget_row("instA#p1", "feasible", "open", 650_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                650_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let slow_fail = diff::evaluate_diff(&base, &cand_slow, diff::Gate::LowBudget).unwrap();
        assert!(!slow_fail.findings.gate_failures.is_empty());
    }
}

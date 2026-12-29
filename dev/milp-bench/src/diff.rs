//! Paired [`Ledger`] comparison (`Ledger::diff`) and typed regression [`Gate`] checks.

use std::collections::BTreeMap;
use std::fmt;

use milp_core::util::{u64_to_f64, usize_to_u64};
use milp_exact::decimal::Decimal;

use crate::ledger::{Counts, Ledger, Row, Status, SuiteTag, Verdict};

/// Soundness disagreement detected between paired terminal rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Flip {
    /// Two terminal runs reported different statuses.
    Status {
        /// Instance identifier (`suite/name`).
        instance: String,
        /// Baseline status.
        base: Status,
        /// Candidate status.
        cand: Status,
    },
    /// Two optimal runs disagreed on the exact objective value.
    Objective {
        /// Instance identifier (`suite/name`).
        instance: String,
        /// Baseline objective literal.
        base: String,
        /// Candidate objective literal.
        cand: String,
    },
}

impl fmt::Display for Flip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Status {
                instance,
                base,
                cand,
            } => write!(f, "{instance}: status flip {base} -> {cand}"),
            Self::Objective {
                instance,
                base,
                cand,
            } => write!(f, "{instance}: objective flip {base} -> {cand}"),
        }
    }
}

/// Typed regression-gate violation returned by [`Gate::violations`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Violation {
    /// Status or objective flip between paired terminal runs.
    Flip(Flip),
    /// Candidate ledger contained `Wrong` or `Error` rows.
    CandidateWrong {
        /// Gate name.
        gate: &'static str,
        /// Number of wrong/error rows.
        count: usize,
    },
    /// Netlib exact count regressed.
    ExactRegressed {
        /// Baseline exact count.
        base: usize,
        /// Candidate exact count.
        cand: usize,
    },
    /// A paired Netlib instance lost its `Exact` verdict.
    LostExact {
        /// Instance identifier (`suite/name`).
        instance: String,
        /// Candidate verdict.
        cand: Verdict,
    },
    /// A paired Netlib instance regressed to `Unsolved` or `Open`.
    RegressedToUnsolved {
        /// Instance identifier (`suite/name`).
        instance: String,
        /// Baseline verdict.
        base: Verdict,
        /// Candidate verdict.
        cand: Verdict,
    },
    /// MIPLIB proven count regressed.
    ProvenRegressed {
        /// Baseline proven count.
        base: usize,
        /// Candidate proven count.
        cand: usize,
    },
    /// MIPLIB dual-bound count regressed.
    BoundRegressed {
        /// Baseline bounded count.
        base: usize,
        /// Candidate bounded count.
        cand: usize,
    },
    /// MIPLIB incumbent count dropped beyond `allowed`.
    IncumbentDropped {
        /// Baseline incumbent count.
        base: usize,
        /// Candidate incumbent count.
        cand: usize,
        /// Maximum allowed drop.
        allowed: usize,
    },
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flip(flip) => write!(f, "flip detected: {flip}"),
            Self::CandidateWrong { gate, count } => {
                write!(f, "{gate} gate: candidate has {count} wrong/error rows")
            }
            Self::ExactRegressed { base, cand } => {
                write!(f, "netlib gate: exact count regressed {base} -> {cand}")
            }
            Self::LostExact { instance, cand } => {
                write!(f, "netlib gate: {instance} lost exact verdict (-> {cand})")
            }
            Self::RegressedToUnsolved {
                instance,
                base,
                cand,
            } => write!(f, "netlib gate: {instance} regressed ({base} -> {cand})"),
            Self::ProvenRegressed { base, cand } => {
                write!(f, "miplib gate: proven count regressed {base} -> {cand}")
            }
            Self::BoundRegressed { base, cand } => {
                write!(f, "miplib gate: bounded count regressed {base} -> {cand}")
            }
            Self::IncumbentDropped {
                base,
                cand,
                allowed,
            } => write!(
                f,
                "miplib gate: incumbent count dropped {base} -> {cand} (allowed {allowed})"
            ),
        }
    }
}

/// Regression gate policy evaluated against a [`Diff`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gate {
    /// Report paired metrics without failing on regressions.
    #[default]
    None,
    /// Enforce Netlib exact-count, flip-free, and no-loss checks.
    Netlib,
    /// Enforce MIPLIB proven, bound, incumbent, and soundness checks.
    Miplib {
        /// Maximum allowed drop in incumbent count.
        max_inc_drop: usize,
    },
}

impl Gate {
    /// Returns all typed [`Violation`]s detected against `diff`.
    #[must_use]
    pub fn violations(&self, diff: &Diff) -> Vec<Violation> {
        let mut out = Vec::new();
        if *self != Self::None {
            for flip in &diff.flips {
                out.push(Violation::Flip(flip.clone()));
            }
        }
        match *self {
            Self::None => {}
            Self::Netlib => Self::check_netlib(diff, &mut out),
            Self::Miplib { max_inc_drop } => Self::check_miplib(diff, max_inc_drop, &mut out),
        }
        out
    }

    /// Prints any violations and panics if the gate fails.
    ///
    /// # Panics
    ///
    /// Panics when [`Self::violations`] is non-empty.
    pub fn assert(&self, diff: &Diff) {
        let violations = self.violations(diff);
        if !violations.is_empty() {
            println!("gate_failures:");
            for v in &violations {
                println!("  {v}");
            }
            panic!("{} regression gate violation(s)", violations.len());
        }
    }

    fn check_netlib(diff: &Diff, out: &mut Vec<Violation>) {
        if diff.all_cand_wrong > 0 {
            out.push(Violation::CandidateWrong {
                gate: "netlib",
                count: diff.all_cand_wrong,
            });
        }
        if diff.cand_counts.exact < diff.base_counts.exact {
            out.push(Violation::ExactRegressed {
                base: diff.base_counts.exact,
                cand: diff.cand_counts.exact,
            });
        }
        for (name, base, cand) in &diff.paired_verdicts {
            if *base == Verdict::Exact && *cand != Verdict::Exact {
                out.push(Violation::LostExact {
                    instance: name.clone(),
                    cand: *cand,
                });
            } else if !matches!(
                base,
                Verdict::Unsolved | Verdict::Open | Verdict::Unrepresentable
            ) && matches!(cand, Verdict::Unsolved | Verdict::Open)
            {
                out.push(Violation::RegressedToUnsolved {
                    instance: name.clone(),
                    base: *base,
                    cand: *cand,
                });
            }
        }
    }

    fn check_miplib(diff: &Diff, max_inc_drop: usize, out: &mut Vec<Violation>) {
        if diff.all_cand_wrong > 0 {
            out.push(Violation::CandidateWrong {
                gate: "miplib",
                count: diff.all_cand_wrong,
            });
        }
        if diff.cand_counts.proven < diff.base_counts.proven {
            out.push(Violation::ProvenRegressed {
                base: diff.base_counts.proven,
                cand: diff.cand_counts.proven,
            });
        }
        if diff.cand_counts.bnd < diff.base_counts.bnd {
            out.push(Violation::BoundRegressed {
                base: diff.base_counts.bnd,
                cand: diff.cand_counts.bnd,
            });
        }
        let inc_drop = diff.base_counts.inc.saturating_sub(diff.cand_counts.inc);
        if inc_drop > max_inc_drop {
            out.push(Violation::IncumbentDropped {
                base: diff.base_counts.inc,
                cand: diff.cand_counts.inc,
                allowed: max_inc_drop,
            });
        }
    }
}

/// Paired comparison summary produced by [`Ledger::diff`].
#[derive(Clone, Debug)]
pub struct Diff {
    /// Number of paired instances matched by `(suite, instance)`.
    pub paired: usize,
    /// Total rows in the baseline ledger.
    pub base_total: usize,
    /// Total rows in the candidate ledger.
    pub cand_total: usize,
    /// Total candidate rows with `Wrong` or `Error` verdicts (paired or unpaired).
    pub all_cand_wrong: usize,
    /// Baseline aggregate counts over paired rows.
    pub base_counts: Counts,
    /// Candidate aggregate counts over paired rows.
    pub cand_counts: Counts,
    /// Count of pairs where both runs are proven terminal.
    pub common_proven: usize,
    /// Sum of baseline deterministic work across common proven rows.
    pub common_base_work: u64,
    /// Sum of candidate deterministic work across common proven rows.
    pub common_cand_work: u64,
    /// Sum of baseline iterations across common proven rows.
    pub common_base_iters: u64,
    /// Sum of candidate iterations across common proven rows.
    pub common_cand_iters: u64,
    /// Shifted geometric mean ratio of candidate/baseline work (`+1_000` shift).
    pub geomean_work_ratio: f64,
    /// Shifted geometric mean ratio of candidate/baseline iterations (`+10` shift).
    pub geomean_iter_ratio: f64,
    /// Soundness flips (status or objective disagreements).
    pub flips: Vec<Flip>,
    /// Verdict transitions between baseline and candidate.
    pub transitions: Vec<String>,
    /// Largest deterministic work regressions.
    pub top_regressions: Vec<String>,
    /// Largest deterministic work improvements.
    pub top_improvements: Vec<String>,
    /// Verdict pairs `(label, base, cand)` for gate evaluation.
    pub paired_verdicts: Vec<(String, Verdict, Verdict)>,
}

impl Diff {
    fn index(rows: &[Row]) -> BTreeMap<(SuiteTag, String), &Row> {
        let mut map = BTreeMap::new();
        for row in rows {
            let _ = map.insert((row.id.suite, row.id.instance.clone()), row);
        }
        map
    }
}

impl Ledger {
    /// Computes a deterministic paired [`Diff`] against `candidate`, matching rows by
    /// `(suite, instance)`.
    #[must_use]
    pub fn diff(&self, candidate: &Self) -> Diff {
        let base_map = Diff::index(self.rows());
        let cand_map = Diff::index(candidate.rows());
        let mut paired_base = Vec::new();
        let mut paired_cand = Vec::new();
        for (key, brow) in &base_map {
            if let Some(crow) = cand_map.get(key) {
                paired_base.push(*brow);
                paired_cand.push(*crow);
            }
        }
        let mut acc = PairAcc::default();
        for (b, c) in paired_base.iter().zip(&paired_cand) {
            acc.record(b, c);
        }
        let (geomean_work_ratio, geomean_iter_ratio) = acc.ratios();
        let (top_regressions, top_improvements) = acc.top_deltas();
        Diff {
            paired: paired_base.len(),
            base_total: self.rows().len(),
            cand_total: candidate.rows().len(),
            all_cand_wrong: candidate.wrong_count(),
            base_counts: Counts::tally(paired_base),
            cand_counts: Counts::tally(paired_cand),
            common_proven: acc.common_count,
            common_base_work: acc.base_work,
            common_cand_work: acc.cand_work,
            common_base_iters: acc.base_iters,
            common_cand_iters: acc.cand_iters,
            geomean_work_ratio,
            geomean_iter_ratio,
            flips: acc.flips,
            transitions: acc.transitions,
            top_regressions,
            top_improvements,
            paired_verdicts: acc.paired_verdicts,
        }
    }
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "paired: {} instances (base={}, cand={})",
            self.paired, self.base_total, self.cand_total
        )?;
        for (label, c) in [("base", self.base_counts), ("cand", self.cand_counts)] {
            writeln!(
                f,
                "{label}: exact={} proven={} inc={} bnd={} unsolved={} unrep={} refused={} wrong={}",
                c.exact, c.proven, c.inc, c.bnd, c.unsolved, c.unrepresentable, c.refused, c.wrong
            )?;
        }
        write!(
            f,
            "common_proven: n={} work={} -> {} (geomean_ratio={:.4}x) iters={} -> {} \
             (geomean_ratio={:.4}x)",
            self.common_proven,
            self.common_base_work,
            self.common_cand_work,
            self.geomean_work_ratio,
            self.common_base_iters,
            self.common_cand_iters,
            self.geomean_iter_ratio
        )?;
        if !self.flips.is_empty() {
            writeln!(f, "\nflips:")?;
            for flip in &self.flips {
                writeln!(f, "  {flip}")?;
            }
        }
        for (title, items) in [
            ("transitions", &self.transitions),
            ("top_regressions", &self.top_regressions),
            ("top_improvements", &self.top_improvements),
        ] {
            if !items.is_empty() {
                writeln!(f, "\n{title}:")?;
                for item in items {
                    writeln!(f, "  {item}")?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct PairAcc {
    common_count: usize,
    base_work: u64,
    cand_work: u64,
    base_iters: u64,
    cand_iters: u64,
    work_log_sum: f64,
    iter_log_sum: f64,
    flips: Vec<Flip>,
    transitions: Vec<String>,
    work_deltas: Vec<(i128, String)>,
    paired_verdicts: Vec<(String, Verdict, Verdict)>,
}

impl PairAcc {
    fn record(&mut self, b: &Row, c: &Row) {
        let name = format!("{}/{}", b.id.suite, b.id.instance);
        self.paired_verdicts
            .push((name.clone(), b.outcome.verdict, c.outcome.verdict));
        if b.outcome.verdict != c.outcome.verdict {
            self.transitions.push(format!(
                "{name}: {} -> {}",
                b.outcome.verdict, c.outcome.verdict
            ));
        }
        if let Some(flip) = Self::detect_flip(&name, b, c) {
            self.flips.push(flip);
        }
        if b.is_proven() && c.is_proven() {
            self.common_count += 1;
            self.base_work = self.base_work.saturating_add(b.stats.work);
            self.cand_work = self.cand_work.saturating_add(c.stats.work);
            self.base_iters = self.base_iters.saturating_add(b.stats.iters);
            self.cand_iters = self.cand_iters.saturating_add(c.stats.iters);
            let bw = u64_to_f64(b.stats.work) + 1_000.0;
            let cw = u64_to_f64(c.stats.work) + 1_000.0;
            self.work_log_sum += (cw / bw).ln();
            let bi = u64_to_f64(b.stats.iters) + 10.0;
            let ci = u64_to_f64(c.stats.iters) + 10.0;
            self.iter_log_sum += (ci / bi).ln();
            let delta = i128::from(c.stats.work) - i128::from(b.stats.work);
            if delta != 0 {
                self.work_deltas.push((
                    delta,
                    format!(
                        "{name}: work {} -> {} (delta={delta:+})",
                        b.stats.work, c.stats.work
                    ),
                ));
            }
        }
    }

    fn ratios(&self) -> (f64, f64) {
        if self.common_count == 0 {
            return (1.0, 1.0);
        }
        let n = u64_to_f64(usize_to_u64(self.common_count));
        ((self.work_log_sum / n).exp(), (self.iter_log_sum / n).exp())
    }

    fn top_deltas(&self) -> (Vec<String>, Vec<String>) {
        let mut regs: Vec<_> = self.work_deltas.iter().filter(|(d, _)| *d > 0).collect();
        regs.sort_unstable_by_key(|(d, _)| std::cmp::Reverse(*d));
        let top_reg = regs.into_iter().take(5).map(|(_, s)| s.clone()).collect();

        let mut imps: Vec<_> = self.work_deltas.iter().filter(|(d, _)| *d < 0).collect();
        imps.sort_unstable_by_key(|(d, _)| *d);
        let top_imp = imps.into_iter().take(5).map(|(_, s)| s.clone()).collect();
        (top_reg, top_imp)
    }

    fn detect_flip(instance: &str, b: &Row, c: &Row) -> Option<Flip> {
        if b.outcome.status.is_terminal()
            && c.outcome.status.is_terminal()
            && b.outcome.status != c.outcome.status
        {
            return Some(Flip::Status {
                instance: instance.to_owned(),
                base: b.outcome.status,
                cand: c.outcome.status,
            });
        }
        if b.outcome.status == Status::Optimal
            && c.outcome.status == Status::Optimal
            && !Self::objectives_equal(&b.outcome.objective, &c.outcome.objective)
        {
            return Some(Flip::Objective {
                instance: instance.to_owned(),
                base: b.outcome.objective.clone(),
                cand: c.outcome.objective.clone(),
            });
        }
        None
    }

    fn objectives_equal(left: &str, right: &str) -> bool {
        if left == right {
            return true;
        }
        matches!(
            (left.parse::<Decimal>(), right.parse::<Decimal>()),
            (Ok(a), Ok(b)) if a == b
        )
    }
}

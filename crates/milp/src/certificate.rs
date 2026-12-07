//! Independently checkable proof certificates (VIPR 1.0 format).
//!
//! Solves executed via [`crate::model::Model::solve_certified`] record the exact derivations
//! underlying every bound and infeasibility claim across both single-worker and parallel
//! execution policies, attaching a [`Certificate`] to [`crate::solve::Outcome::certificate`].
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.
//!
#![cfg_attr(
    feature = "vipr",
    doc = "Use [`Certificate::write_vipr`] for single-level models, [`Certificate::write_dir`] for multi-level lexicographic models, and [`verify_vipr`] to independently check a written `.vipr` certificate in exact rational arithmetic."
)]
#![cfg_attr(
    not(feature = "vipr"),
    doc = "Enable Cargo feature `vipr` to write `.vipr` proof files, export multi-level proof directories, and run the built-in exact VIPR verifier."
)]

#[cfg(feature = "vipr")]
use std::collections::BTreeSet;
use std::fmt;
#[cfg(feature = "vipr")]
use std::fmt::Write as _;
#[cfg(feature = "vipr")]
use std::fs;
#[cfg(feature = "vipr")]
use std::path::Path;
#[cfg(feature = "vipr")]
use std::sync::Arc;

#[cfg(feature = "vipr")]
use sha2::Digest as _;
use thiserror::Error;

#[cfg(feature = "vipr")]
use milp_core::model::{column, level, problem};
#[cfg(feature = "vipr")]
use milp_core::{raw, scale};
#[cfg(feature = "vipr")]
use milp_exact::number;
#[cfg(feature = "vipr")]
use milp_format::vipr::checker as vipr_checker;

#[cfg(feature = "vipr")]
use crate::exact;
use crate::model;

/// Why a level (or entire solve) could not be certified.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UncertifiedReason {
    /// Proof recording was not requested for this solve.
    NotRequested,
    /// The level did not complete with a certifiable bound or infeasibility proof.
    NotProven,
    /// Proof size exceeded the configured [`crate::options::ProofMemoryLimit`].
    BudgetCapped,
    /// Lazy constraint families cannot be stated in a standalone VIPR problem.
    LazyFamilies,
    /// A reduction or hold effect was not representable in the certificate format.
    UnsupportedReduction,
    /// An internal proof-reconstruction check refused the derivation.
    Internal,
}

impl fmt::Display for UncertifiedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reason = match self {
            Self::NotRequested => "proof recording was not requested",
            Self::NotProven => {
                "level did not complete with a certifiable bound or infeasibility proof"
            }
            Self::BudgetCapped => "proof size exceeded the configured proof memory limit",
            Self::LazyFamilies => {
                "lazy constraint families cannot be stated in a standalone VIPR problem"
            }
            Self::UnsupportedReduction => {
                "reduction or hold effect is not representable in the certificate format"
            }
            Self::Internal => "internal proof-reconstruction check refused the derivation",
        };

        f.write_str(reason)
    }
}

/// Certification status of a single lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelCertification {
    /// This level has a complete, self-contained exact proof ready to write.
    Certified,
    /// This level could not be certified for the stated reason.
    Uncertified(UncertifiedReason),
}

/// Errors returned when exporting or verifying a [`Certificate`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CertificateError {
    /// The certificate (or one of its levels) is not certified.
    #[error("certificate is not available: {0}")]
    Uncertified(UncertifiedReason),
    /// `write_vipr` was called on a multi-level model; use `write_dir` instead.
    #[error(
        "single-file VIPR export requires a single-level model; use write_dir for multi-level models"
    )]
    MultiLevelRequiresDirectory,
    /// Independent exact VIPR verification rejected the proof text.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[error("VIPR proof verification failed: {reason}")]
    VerificationFailed {
        /// Diagnostic message from the independent VIPR checker.
        reason: String,
    },
    /// Underlying filesystem I/O error while writing or reading proof files.
    #[error("I/O error writing certificate: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone)]
pub(crate) struct CertifiedLevelData {
    pub(crate) status: Result<(), UncertifiedReason>,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_bytes: Option<Vec<u8>>,
    #[cfg(feature = "vipr")]
    pub(crate) value: Option<exact::Rational>,
    #[cfg(feature = "vipr")]
    pub(crate) bound: Option<exact::Rational>,
}

#[cfg(feature = "vipr")]
#[derive(Clone)]
pub(crate) struct CertificateContext {
    pub(crate) problem: Arc<problem::MipProblem>,
    pub(crate) senses: Vec<model::Sense>,
    pub(crate) rescale: Option<Arc<scale::Rescale>>,
    pub(crate) names: Vec<Option<String>>,
    pub(crate) cap_bytes: u64,
}

/// Proof certificate produced by [`crate::model::Model::solve_certified`].
///
/// Inspect certification status with [`Certificate::is_certified`] and
/// [`Certificate::level_status`].
#[derive(Clone)]
pub struct Certificate {
    levels: Vec<CertifiedLevelData>,
    #[cfg(feature = "vipr")]
    context: Option<CertificateContext>,
}

impl fmt::Debug for Certificate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Certificate")
            .field("certified", &self.is_certified())
            .finish()
    }
}

impl Certificate {
    pub(crate) fn new(
        levels: Vec<CertifiedLevelData>,
        #[cfg(feature = "vipr")] context: Option<CertificateContext>,
    ) -> Self {
        Self {
            levels,
            #[cfg(feature = "vipr")]
            context,
        }
    }

    /// Returns `true` if every level in the model is certified.
    pub fn is_certified(&self) -> bool {
        !self.levels.is_empty() && self.levels.iter().all(|lvl| lvl.status.is_ok())
    }

    /// Returns the certification status of a specific lexicographic level.
    pub fn level_status(&self, level: model::LevelId) -> LevelCertification {
        match self.levels.get(level.index()) {
            Some(lvl) => match lvl.status {
                Ok(()) => LevelCertification::Certified,
                Err(reason) => LevelCertification::Uncertified(reason),
            },
            None => LevelCertification::Uncertified(UncertifiedReason::NotProven),
        }
    }

    /// Returns the first [`UncertifiedReason`] across levels, or `None` if all levels are certified.
    pub fn uncertified_reason(&self) -> Option<UncertifiedReason> {
        self.levels.iter().find_map(|lvl| lvl.status.err())
    }

    /// Writes a standalone VIPR 1.0 certificate file for a single-level model.
    ///
    /// Fails with [`CertificateError::MultiLevelRequiresDirectory`] if the model has more than one
    /// objective level, [`CertificateError::Uncertified`] if level 0 is not certified, or
    /// [`CertificateError::Io`] on filesystem failure.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn write_vipr(&self, path: impl AsRef<Path>) -> Result<(), CertificateError> {
        if self.levels.len() != 1 {
            return Err(CertificateError::MultiLevelRequiresDirectory);
        }
        let Some(level) = self.levels.first() else {
            return Err(CertificateError::Uncertified(UncertifiedReason::NotProven));
        };
        if let Err(reason) = level.status {
            return Err(CertificateError::Uncertified(reason));
        }
        let Some(bytes) = &level.vipr_bytes else {
            return Err(CertificateError::Uncertified(UncertifiedReason::NotProven));
        };
        if let Some(ref ctx) = self.context
            && u64::try_from(bytes.len()).unwrap_or(u64::MAX) > ctx.cap_bytes
        {
            return Err(CertificateError::Uncertified(
                UncertifiedReason::BudgetCapped,
            ));
        }

        fs::write(path.as_ref(), bytes)?;
        Ok(())
    }

    /// Writes a multi-level VIPR proof directory (`problem.txt`, `manifest.txt`, and
    /// `level-<i>.vipr` for each certified level).
    ///
    /// Fails with [`CertificateError::Uncertified`] if any level is uncertified or
    /// [`CertificateError::Io`] on filesystem failure.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub fn write_dir(&self, dir: impl AsRef<Path>) -> Result<(), CertificateError> {
        if let Some(reason) = self.uncertified_reason() {
            return Err(CertificateError::Uncertified(reason));
        }
        let Some(ref ctx) = self.context else {
            return Err(CertificateError::Uncertified(UncertifiedReason::Internal));
        };
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;

        let var_names = disambiguate_names(ctx.problem.columns().len(), &ctx.names);
        let problem_text = format_problem_statement(&ctx.problem, &ctx.senses, &var_names);
        fs::write(dir.join("problem.txt"), &problem_text)?;
        let problem_digest = sha256_hex(problem_text.as_bytes());

        let mut manifest = String::new();
        let _ = writeln!(manifest, "VIPR-MANIFEST 1");
        let _ = writeln!(manifest, "LEVELS {} COMPONENTS 1", self.levels.len());
        let _ = writeln!(manifest, "PROBLEM SHA256 {problem_digest}");
        let num_cols = ctx.problem.columns().len();
        let _ = write!(manifest, "COMPONENT 0 COLUMNS {num_cols}");
        for col in 0..num_cols {
            let _ = write!(manifest, " {col}");
        }
        manifest.push('\n');

        let mut prev_holds: Vec<HoldRecord> = Vec::new();
        let level_defs: Vec<(level::Id, level::Level)> = ctx
            .problem
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();

        for (idx, (lvl_data, (lvl_id, lvl_def))) in
            self.levels.iter().zip(level_defs.iter()).enumerate()
        {
            let Some(bytes) = &lvl_data.vipr_bytes else {
                return Err(CertificateError::Uncertified(UncertifiedReason::NotProven));
            };
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > ctx.cap_bytes {
                return Err(CertificateError::Uncertified(
                    UncertifiedReason::BudgetCapped,
                ));
            }
            let file_name = format!("level-{idx}.vipr");
            let file_path = dir.join(&file_name);
            fs::write(&file_path, bytes)?;
            let digest = sha256_hex(bytes);

            let sense = ctx
                .senses
                .get(idx)
                .copied()
                .unwrap_or(model::Sense::Minimize);
            let obj_rescale = ctx
                .rescale
                .as_deref()
                .and_then(|rs| rs.objectives().get(idx));
            let orig_constant = match obj_rescale {
                Some(rs) => rs.constant().to_string(),
                None => match sense {
                    model::Sense::Minimize => lvl_def.offset().to_string(),
                    model::Sense::Maximize => (-lvl_def.offset()).to_string(),
                },
            };
            let value_str = match &lvl_data.value {
                Some(v) => v.to_string(),
                None => String::from("none"),
            };
            let rtp = extract_rtp(bytes).unwrap_or_else(|| String::from("range -inf inf"));
            let proves_line = extract_last_der_line(bytes).unwrap_or(0);
            let proves_bound = match &lvl_data.bound {
                Some(b) => b.to_string(),
                None => String::from("none"),
            };
            let _ = writeln!(
                manifest,
                "LEVEL {idx} CONSTANT {orig_constant} VALUE {value_str} COMBINE sum FILE {file_name} SHA256 {digest} RTP {rtp}"
            );
            let _ = writeln!(
                manifest,
                "PROVES {idx} COMPONENT 0 LINE {proves_line} BOUND {proves_bound}"
            );

            for held in &prev_holds {
                let _ = writeln!(
                    manifest,
                    "HOLD {} COMPONENT 0 VALUE {} TOLERANCE {} LIMIT {} SIDE {} RULE {}",
                    held.level.slot(),
                    held.recorded,
                    held.tolerance,
                    held.limit,
                    held.side,
                    held.rule,
                );
            }

            if idx + 1 < self.levels.len()
                && let Some(ref val) = lvl_data.value
            {
                let obj_rescale = ctx
                    .rescale
                    .as_deref()
                    .and_then(|rs| rs.objectives().get(idx));
                let (limit, tol, side) =
                    compute_hold_summary(val, sense, lvl_def.rule(), obj_rescale);
                prev_holds.push(HoldRecord {
                    level: *lvl_id,
                    recorded: val.clone(),
                    tolerance: tol,
                    limit,
                    side: String::from(side),
                    rule: format_rule(lvl_def.rule()),
                });
            }
        }

        let _ = writeln!(manifest, "END");
        fs::write(dir.join("manifest.txt"), manifest)?;

        Ok(())
    }
}

/// Independently verifies a VIPR 1.0 certificate text line-by-line in exact rational arithmetic.
///
/// Implements the VIPR 1.0 checking rules from Kevin K. H. Cheung, Ambros Gleixner, and
/// Daniel E. Steffy (2017), "Verifying Integer Programming Results", IPCO 2017, LNCS 10328,
/// pp. 148-160.
#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub fn verify_vipr(text: &str) -> Result<(), CertificateError> {
    match vipr_checker::Checker::new(text).check() {
        vipr_checker::Verdict::Accepted => Ok(()),
        vipr_checker::Verdict::Rejected(reason) => {
            Err(CertificateError::VerificationFailed { reason })
        }
    }
}

#[cfg(feature = "vipr")]
struct HoldRecord {
    level: level::Id,
    recorded: exact::Rational,
    tolerance: exact::Rational,
    limit: exact::Rational,
    side: String,
    rule: String,
}

#[cfg(feature = "vipr")]
fn compute_hold_summary(
    recorded: &exact::Rational,
    sense: model::Sense,
    rule: level::Rule,
    rescale: Option<&scale::ObjectiveRescale>,
) -> (exact::Rational, exact::Rational, &'static str) {
    let rec_num = recorded.to_number();
    let tol_num = scale::ObjectiveRescale::rule_tolerance(rule, &rec_num)
        .unwrap_or_else(|_| number::Rational::zero());
    let effective_sense = rescale.map_or(sense, |obj_rescale| match obj_rescale.sense() {
        raw::RawSense::Minimize => model::Sense::Minimize,
        raw::RawSense::Maximize => model::Sense::Maximize,
    });
    let (limit_num, side) = match effective_sense {
        model::Sense::Minimize => (rec_num + &tol_num, "upper"),
        model::Sense::Maximize => (rec_num - &tol_num, "lower"),
    };

    (
        exact::Rational::from_number(limit_num),
        exact::Rational::from_number(tol_num),
        side,
    )
}

#[cfg(feature = "vipr")]
fn disambiguate_names(num_cols: usize, raw_names: &[Option<String>]) -> Vec<String> {
    let mut used: BTreeSet<String> = raw_names.iter().flatten().cloned().collect();
    let mut out = Vec::with_capacity(num_cols);
    for idx in 0..num_cols {
        if let Some(Some(explicit)) = raw_names.get(idx) {
            out.push(explicit.clone());
            continue;
        }
        let mut candidate = format!("x{idx}");
        while !used.insert(candidate.clone()) {
            candidate = format!("_{candidate}");
        }
        out.push(candidate);
    }

    out
}

#[cfg(feature = "vipr")]
fn format_rule(rule: level::Rule) -> String {
    match rule {
        level::Rule::Exact => String::from("exact"),
        level::Rule::Absolute { amount } => format!("absolute {amount}"),
        level::Rule::AbsoluteRatio {
            numerator,
            denominator,
        } => {
            if denominator == 1 {
                format!("absolute {numerator}")
            } else {
                format!("absolute {numerator}/{denominator}")
            }
        }
        level::Rule::Tolerance {
            numerator,
            denominator,
        } => format!("relative {numerator}/{denominator}"),
    }
}

#[cfg(feature = "vipr")]
fn format_problem_statement(
    problem: &problem::MipProblem,
    senses: &[model::Sense],
    var_names: &[String],
) -> String {
    let mut out = String::new();
    let levels: Vec<_> = problem.objectives().levels().collect();
    let _ = writeln!(out, "VIPR-PROBLEM 1");
    let _ = writeln!(out, "LEVELS {}", levels.len());
    for (idx, (_, lvl)) in levels.iter().enumerate() {
        let sense = senses.get(idx).copied().unwrap_or(model::Sense::Minimize);
        let (sense_str, sign, orig_const) = match sense {
            model::Sense::Minimize => ("min", 1_i128, lvl.offset()),
            model::Sense::Maximize => ("max", -1_i128, -lvl.offset()),
        };
        let terms = problem
            .objectives()
            .objective(lvl.objective())
            .map_or(&[][..], |o| o.terms());
        let _ = write!(
            out,
            "LEVEL {idx} CONSTANT {orig_const} RULE {} OBJ {sense_str} {}",
            format_rule(lvl.rule()),
            terms.len()
        );
        for &(col, coeff) in terms {
            let scaled = i128::from(coeff) * sign;
            let _ = write!(out, " {} {scaled}", col.slot());
        }
        out.push('\n');
    }

    let _ = writeln!(out, "VAR {}", var_names.len());
    for name in var_names {
        let _ = writeln!(out, "{name}");
    }
    let int_cols: Vec<usize> = problem
        .columns()
        .iter()
        .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
        .map(|(id, _)| id.slot())
        .collect();
    let _ = writeln!(out, "INT {}", int_cols.len());
    for col in int_cols {
        let _ = writeln!(out, "{col}");
    }

    let mut con_lines = Vec::new();
    for (col_id, col_def) in problem.columns().iter() {
        let slot = col_id.slot();
        if let column::Side::Finite(lo) = col_def.lower() {
            con_lines.push(format!("B{slot}L G {lo} 1 {slot} 1"));
        }
        if let column::Side::Finite(hi) = col_def.upper() {
            con_lines.push(format!("B{slot}U L {hi} 1 {slot} 1"));
        }
    }
    let bounds_count = con_lines.len();
    for (row_id, row_def) in problem.rows().iter() {
        let r_slot = row_id.slot();
        let terms_str: String = row_def.terms().iter().fold(
            format!("{}", row_def.terms().len()),
            |mut acc, &(c, v)| {
                let _ = write!(acc, " {} {v}", c.slot());
                acc
            },
        );
        let (lo, hi) = row_def.bounds();
        match (lo, hi) {
            (Some(l), Some(u)) if l == u => con_lines.push(format!("R{r_slot} E {l} {terms_str}")),
            (Some(l), Some(u)) => {
                con_lines.push(format!("R{r_slot}L G {l} {terms_str}"));
                con_lines.push(format!("R{r_slot}U L {u} {terms_str}"));
            }
            (Some(l), None) => con_lines.push(format!("R{r_slot} G {l} {terms_str}")),
            (None, Some(u)) => con_lines.push(format!("R{r_slot} L {u} {terms_str}")),
            (None, None) => {}
        }
    }
    let _ = writeln!(out, "CON {} {bounds_count}", con_lines.len());
    for line in con_lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "END");

    out
}

#[cfg(feature = "vipr")]
fn extract_rtp(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("RTP ") {
            return Some(rest.trim().to_owned());
        }
    }

    None
}

#[cfg(feature = "vipr")]
fn extract_last_der_line(bytes: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut con_count: u64 = 0;
    let mut der_count: u64 = 0;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("CON ") {
            let first = rest.split_whitespace().next()?;
            con_count = first.parse().ok()?;
        } else if let Some(rest) = trimmed.strip_prefix("DER ") {
            let first = rest.split_whitespace().next()?;
            der_count = first.parse().ok()?;
            break;
        }
    }

    der_count
        .checked_sub(1)
        .map(|off| con_count.saturating_add(off))
}

#[cfg(feature = "vipr")]
fn sha256_hex(bytes: &[u8]) -> String {
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "vipr")]
    use milp_core::model::level;
    #[cfg(feature = "vipr")]
    use milp_core::{raw, scale};
    #[cfg(feature = "vipr")]
    use milp_exact::number;

    use crate::certificate;
    #[cfg(feature = "vipr")]
    use crate::{exact, model};

    #[cfg(feature = "vipr")]
    #[test]
    fn compute_hold_summary_uses_exact_rational_tolerance_and_rescale_consistency() {
        let tol = level::Rule::Tolerance {
            numerator: 1,
            denominator: 10,
        };
        let recorded = exact::Rational::from(15);
        let obj_rescale = scale::ObjectiveRescale::new(
            raw::RawSense::Maximize,
            number::Rational::from(100),
            number::Rational::from(5),
        );

        let (limit, slack, side) = certificate::compute_hold_summary(
            &recorded,
            model::Sense::Maximize,
            tol,
            Some(&obj_rescale),
        );
        assert_eq!(slack, exact::Rational::new(3, 2).unwrap());
        assert_eq!(limit, exact::Rational::new(27, 2).unwrap());
        assert_eq!(side, "lower");

        // Verify exact equivalence with ObjectiveRescale::hold_limit in internal scaled coordinates.
        let y = obj_rescale.scale(&recorded.to_number());
        let y_limit = obj_rescale.hold_limit(tol, &y).unwrap();
        assert_eq!(
            exact::Rational::from_number(obj_rescale.unscale(&y_limit)),
            limit
        );

        let abs_int = level::Rule::AbsoluteRatio {
            numerator: 3,
            denominator: 1,
        };
        let abs_frac = level::Rule::AbsoluteRatio {
            numerator: 1,
            denominator: 4,
        };
        assert_eq!(certificate::format_rule(abs_int), "absolute 3");
        assert_eq!(certificate::format_rule(abs_frac), "absolute 1/4");
        let (frac_limit, frac_slack, frac_side) = certificate::compute_hold_summary(
            &recorded,
            model::Sense::Maximize,
            abs_frac,
            Some(&obj_rescale),
        );
        assert_eq!(frac_slack, exact::Rational::new(1, 4).unwrap());
        assert_eq!(frac_limit, exact::Rational::new(59, 4).unwrap());
        assert_eq!(frac_side, "lower");
    }

    #[test]
    fn certificate_error_uncertified_displays_human_readable_reason() {
        let reasons = [
            certificate::UncertifiedReason::NotRequested,
            certificate::UncertifiedReason::NotProven,
            certificate::UncertifiedReason::BudgetCapped,
            certificate::UncertifiedReason::LazyFamilies,
            certificate::UncertifiedReason::UnsupportedReduction,
            certificate::UncertifiedReason::Internal,
        ];

        for reason in reasons {
            let formatted = certificate::CertificateError::Uncertified(reason).to_string();
            assert!(formatted.starts_with("certificate is not available: "));
            assert!(!formatted.contains(&format!("{reason:?}")));
        }
    }
}

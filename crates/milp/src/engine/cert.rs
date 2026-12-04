//! Eager per-level exact VIPR 1.0 proof construction and disk export with SHA-256 manifest
//! digests and size-cap enforcement.
//!
//! # References
//!
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results.
//!   In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

#[cfg(feature = "vipr")]
use std::fmt::Write as _;
#[cfg(feature = "vipr")]
use std::fs;
#[cfg(feature = "vipr")]
use std::path::Path;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
#[cfg(feature = "vipr")]
use sha2::Digest as _;

use milp_core::certificate::{self as core_certificate, proof as core_proof};
use milp_core::control::memory;
use milp_core::lp::objective;
use milp_core::model::{level, problem, value};
use milp_core::space::hold;
use milp_search::certificate as outer_cert;
#[cfg(feature = "vipr")]
use milp_search::certificate::manifest::statement;
use milp_search::certificate::manifest::{levelled, uncertified, writing};
use milp_search::certificate::problem::{self as stated, mapped};
#[cfg(feature = "vipr")]
use milp_search::certificate::searching::proof;
use milp_search::certificate::searching::{self, collected};
#[cfg(feature = "vipr")]
use milp_search::lex::record;

use crate::engine::observer;
use crate::{certificate, model};

pub(crate) struct CertificateTrace<'a> {
    pub(crate) levelled: Option<&'a levelled::Levelled>,
    pub(crate) held: &'a [hold::Hold],
    pub(crate) witnesses: &'a observer::WitnessTable,
    #[cfg(feature = "vipr")]
    pub(crate) records: &'a [record::Record],
    pub(crate) opened_levels: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct BuiltCertificate {
    #[cfg(feature = "vipr")]
    base: Arc<problem::MipProblem>,
    #[cfg(feature = "vipr")]
    names: Vec<Option<String>>,
    levels: Vec<Result<ProvedLevel, certificate::UncertifiedReason>>,
    #[cfg(feature = "vipr")]
    cap: memory::Bytes,
}

impl BuiltCertificate {
    pub(crate) fn build(
        base: Arc<problem::MipProblem>,
        mdl: &model::Model,
        trace: CertificateTrace<'_>,
        cap: memory::Bytes,
    ) -> Self {
        let senses = mdl.senses();
        let names = mdl.names();
        let count = base.objectives().levels().count();
        let mut results = Vec::with_capacity(count);
        let mut held_limits: Vec<HeldLimit> = Vec::new();
        let mut hold_failed: Vec<bool> = vec![false; count];
        for (idx, (lvl_id, listed)) in base.objectives().levels().enumerate() {
            if let Some(h) = trace.held.iter().find(|h| h.level() == lvl_id) {
                #[cfg(feature = "vipr")]
                let recorded = trace
                    .records
                    .get(idx)
                    .and_then(|r| r.value())
                    .unwrap_or(h.limit());
                #[cfg(feature = "vipr")]
                let lvl_sense = senses.get(idx).copied().unwrap_or(model::Sense::Minimize);
                match h.limit().ceil().checked_sub(listed.offset()) {
                    Some(side) => {
                        held_limits.push(HeldLimit {
                            level: lvl_id,
                            #[cfg(feature = "vipr")]
                            sense: lvl_sense,
                            #[cfg(feature = "vipr")]
                            recorded,
                            #[cfg(feature = "vipr")]
                            limit: h.limit(),
                            side,
                            #[cfg(feature = "vipr")]
                            rule: listed.rule(),
                        });
                    }
                    None => {
                        if let Some(slot) = hold_failed.get_mut(idx) {
                            *slot = true;
                        }
                    }
                }
            }
        }

        for (idx, (lvl_id, listed)) in base.objectives().levels().enumerate() {
            if !base.families().is_empty() {
                results.push(Err(certificate::UncertifiedReason::LazyFamilies));
                continue;
            }
            let Some(levelled) = trace.levelled else {
                results.push(Err(certificate::UncertifiedReason::NotRequested));
                continue;
            };
            if hold_failed.iter().take(idx).any(|&failed| failed) {
                results.push(Err(certificate::UncertifiedReason::UnsupportedReduction));
                continue;
            }
            if idx >= trace.opened_levels {
                results.push(Err(certificate::UncertifiedReason::NotProven));
                continue;
            }
            let Some(segment) = levelled.segment(lvl_id) else {
                results.push(Err(certificate::UncertifiedReason::NotProven));
                continue;
            };
            let earlier_pairs: Vec<(level::Id, i128)> = held_limits
                .iter()
                .filter(|entry| entry.level < lvl_id)
                .map(|entry| (entry.level, entry.side))
                .collect();
            let lvl_sense = senses.get(idx).copied().unwrap_or(model::Sense::Minimize);
            let dir = match lvl_sense {
                model::Sense::Minimize => outer_cert::Direction::Minimise,
                model::Sense::Maximize => outer_cert::Direction::Maximise,
            };
            let Some(stated_problem) =
                stated::Problem::styled(&base, lvl_id, &earlier_pairs, dir, names)
            else {
                results.push(Err(certificate::UncertifiedReason::Internal));
                continue;
            };
            let collected_data = segment.collected();
            let moved = match Self::check_collected(&base, &stated_problem, collected_data) {
                Ok(m) => m,
                Err(reason) => {
                    results.push(Err(Self::map_reason(reason)));
                    continue;
                }
            };
            let mapped_id = mapped::Mapped::identity(base.rows().len(), base.columns().len());
            let grid = match objective::Integral::new(&base).holds(listed) {
                true => listed.grid(),
                false => None,
            };
            let to_rat = |v: value::Value| {
                BigRational::new(BigInt::from(v.numerator()), BigInt::from(v.denominator()))
            };
            let min_constant = BigRational::from_integer(BigInt::from(listed.offset()));
            let facade_level = model::LevelId::from_slot(lvl_id.get());
            let point = trace.witnesses.get(facade_level).map(|w| w.values());
            let incumbent = segment.cutoff().map(|cutoff| {
                let min_no_const = to_rat(cutoff) - &min_constant;
                match dir {
                    outer_cert::Direction::Minimise => min_no_const,
                    outer_cert::Direction::Maximise => -min_no_const,
                }
            });
            let outcome = match segment.proved() {
                Some(core_proof::Proven::Bound(bound)) => {
                    let min_with_const = to_rat(bound);
                    Some(match dir {
                        outer_cert::Direction::Minimise => min_with_const,
                        outer_cert::Direction::Maximise => -min_with_const,
                    })
                }
                Some(core_proof::Proven::Infeasible) | None => None,
            };
            let proved =
                searching::Searching::new(&stated_problem, &mapped_id, outer_cert::Rows::Read)
                    .prove(
                        (collected_data, point),
                        (incumbent, grid, outcome),
                        (&moved, Some(cap)),
                    );
            match proved {
                Ok((proof, _)) => {
                    let _ = (listed, &proof, lvl_sense);
                    let oversized = writing::Writing::new(
                        &stated_problem,
                        proof.derived(),
                        proof.claim(),
                        proof.solution(),
                    )
                    .byte_len()
                    .is_ok_and(|bytes| bytes > cap.get());
                    if oversized {
                        results.push(Err(certificate::UncertifiedReason::BudgetCapped));
                        continue;
                    }
                    #[cfg(feature = "vipr")]
                    let level_held: Vec<HeldLimit> = held_limits
                        .iter()
                        .filter(|entry| entry.level < lvl_id)
                        .copied()
                        .collect();
                    results.push(Ok(ProvedLevel {
                        #[cfg(feature = "vipr")]
                        problem: stated_problem,
                        #[cfg(feature = "vipr")]
                        proof,
                        #[cfg(feature = "vipr")]
                        sense: lvl_sense,
                        #[cfg(feature = "vipr")]
                        rule: listed.rule(),
                        #[cfg(feature = "vipr")]
                        held: level_held,
                        #[cfg(feature = "vipr")]
                        recorded_value: trace.records.get(idx).and_then(|r| r.value()),
                    }));
                }
                Err((reason, _)) => {
                    results.push(Err(Self::map_reason(reason)));
                }
            }
        }

        Self {
            #[cfg(feature = "vipr")]
            base,
            #[cfg(feature = "vipr")]
            names: names.to_vec(),
            levels: results,
            #[cfg(feature = "vipr")]
            cap,
        }
    }

    pub(crate) fn is_certified(&self) -> bool {
        !self.levels.is_empty() && self.levels.iter().all(Result::is_ok)
    }

    pub(crate) fn level_status(&self, level: model::LevelId) -> certificate::LevelCertification {
        match self.levels.get(level.index()) {
            Some(Ok(_)) => certificate::LevelCertification::Certified,
            Some(Err(reason)) => certificate::LevelCertification::Uncertified(*reason),
            None => certificate::LevelCertification::Uncertified(
                certificate::UncertifiedReason::NotProven,
            ),
        }
    }

    pub(crate) fn uncertified_reason(&self) -> Option<certificate::UncertifiedReason> {
        self.levels.iter().find_map(|r| r.as_ref().err().copied())
    }

    #[cfg(feature = "vipr")]
    pub(crate) fn write_vipr(&self, path: &Path) -> Result<(), certificate::CertificateError> {
        if self.levels.len() != 1 {
            return Err(certificate::CertificateError::MultiLevelRequiresDirectory);
        }
        let Some(level) = self.levels.first() else {
            return Err(certificate::CertificateError::Uncertified(
                certificate::UncertifiedReason::NotProven,
            ));
        };
        let proved = match level {
            Ok(p) => p,
            Err(reason) => return Err(certificate::CertificateError::Uncertified(*reason)),
        };
        let bytes = writing::Writing::new(
            &proved.problem,
            proved.proof.derived(),
            proved.proof.claim(),
            proved.proof.solution(),
        )
        .write(path)?;
        if bytes > self.cap.get() {
            let _ = fs::remove_file(path);
            return Err(certificate::CertificateError::Uncertified(
                certificate::UncertifiedReason::BudgetCapped,
            ));
        }

        Ok(())
    }

    #[cfg(feature = "vipr")]
    pub(crate) fn write_dir(&self, dir: &Path) -> Result<(), certificate::CertificateError> {
        if let Some(reason) = self.uncertified_reason() {
            return Err(certificate::CertificateError::Uncertified(reason));
        }
        let proved_levels: Vec<&ProvedLevel> = self
            .levels
            .iter()
            .map(|item| match item {
                Ok(p) => Ok(p),
                Err(reason) => Err(certificate::CertificateError::Uncertified(*reason)),
            })
            .collect::<Result<_, _>>()?;
        let Some(first_level_id) = self.base.objectives().levels().next().map(|(id, _)| id) else {
            return Err(certificate::CertificateError::Uncertified(
                certificate::UncertifiedReason::NotProven,
            ));
        };
        let Some(base_stated) = stated::Problem::styled(
            &self.base,
            first_level_id,
            &[],
            outer_cert::Direction::Minimise,
            &self.names,
        ) else {
            return Err(certificate::CertificateError::Uncertified(
                certificate::UncertifiedReason::Internal,
            ));
        };

        fs::create_dir_all(dir)?;
        let problem_text = Self::format_problem_statement(&base_stated, &proved_levels);
        fs::write(dir.join(statement::Statement::FILE), &problem_text)?;
        let problem_digest = Self::sha256_hex(problem_text.as_bytes());

        let mut manifest = String::new();
        let _ = writeln!(manifest, "VIPR-MANIFEST 1");
        let _ = writeln!(manifest, "LEVELS {} COMPONENTS 1", proved_levels.len());
        let _ = writeln!(manifest, "PROBLEM SHA256 {problem_digest}");
        let _ = write!(
            manifest,
            "COMPONENT 0 COLUMNS {}",
            self.base.columns().len()
        );
        for c in 0..self.base.columns().len() {
            let _ = write!(manifest, " {c}");
        }
        manifest.push('\n');

        for (idx, proved) in proved_levels.iter().enumerate() {
            let file_name = format!("level-{idx}.vipr");
            let file_path = dir.join(&file_name);
            let bytes = writing::Writing::new(
                &proved.problem,
                proved.proof.derived(),
                proved.proof.claim(),
                proved.proof.solution(),
            )
            .write(&file_path)?;
            if bytes > self.cap.get() {
                let _ = fs::remove_file(&file_path);
                return Err(certificate::CertificateError::Uncertified(
                    certificate::UncertifiedReason::BudgetCapped,
                ));
            }
            let digest = Self::sha256_hex(&fs::read(&file_path)?);
            let constant = proved.problem.constant();
            let value_str = match proved.recorded_value {
                Some(v) => Self::format_oriented(v, proved.sense),
                None => "none".to_owned(),
            };
            let _ = writeln!(
                manifest,
                "LEVEL {idx} CONSTANT {constant} VALUE {value_str} COMBINE sum FILE {file_name} SHA256 {digest} RTP {}",
                proved.proof.claim()
            );
            let _ = writeln!(
                manifest,
                "PROVES {idx} COMPONENT 0 LINE {} BOUND {}",
                proved.proof.line().get(),
                proved.proof.bound()
            );
            for held in &proved.held {
                let tol = held.limit.saturating_sub(held.recorded);
                let _ = writeln!(
                    manifest,
                    "HOLD {} COMPONENT 0 VALUE {} TOLERANCE {tol} LIMIT {} SIDE {} RULE {}",
                    held.level.slot(),
                    Self::format_oriented(held.recorded, held.sense),
                    Self::format_oriented(held.limit, held.sense),
                    held.side,
                    outer_cert::Ruling(held.rule)
                );
            }
        }
        let _ = writeln!(manifest, "END");
        fs::write(dir.join("manifest.txt"), manifest)?;

        Ok(())
    }

    #[cfg(feature = "vipr")]
    fn format_problem_statement(base: &stated::Problem, proved_levels: &[&ProvedLevel]) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "VIPR-PROBLEM 1");
        let _ = writeln!(out, "LEVELS {}", proved_levels.len());
        for (idx, proved) in proved_levels.iter().enumerate() {
            let sense_str = match proved.problem.sense() {
                outer_cert::Direction::Minimise => "min",
                outer_cert::Direction::Maximise => "max",
            };
            let _ = write!(
                out,
                "LEVEL {idx} CONSTANT {} RULE {} OBJ {sense_str} {}",
                proved.problem.constant(),
                outer_cert::Ruling(proved.rule),
                proved.problem.objective().len()
            );
            for (column, cost) in proved.problem.objective() {
                let _ = write!(out, " {column} {cost}");
            }
            out.push('\n');
        }
        let _ = writeln!(out, "VAR {}", base.names().len());
        for name in base.names() {
            let _ = writeln!(out, "{name}");
        }
        let _ = writeln!(out, "INT {}", base.integer().len());
        for column in base.integer() {
            let _ = writeln!(out, "{column}");
        }
        let _ = writeln!(out, "CON {} {}", base.constraints().len(), base.bounds());
        for constraint in base.constraints() {
            let _ = writeln!(out, "{constraint}");
        }
        let _ = writeln!(out, "END");

        out
    }

    #[cfg(feature = "vipr")]
    fn format_oriented(val: value::Value, sense: model::Sense) -> String {
        match sense {
            model::Sense::Minimize => val.to_string(),
            model::Sense::Maximize => match val.checked_neg() {
                Some(neg) => neg.to_string(),
                None => (-BigRational::new(
                    BigInt::from(val.numerator()),
                    BigInt::from(val.denominator()),
                ))
                .to_string(),
            },
        }
    }

    #[cfg(feature = "vipr")]
    fn sha256_hex(bytes: &[u8]) -> String {
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn check_collected(
        mip: &problem::MipProblem,
        stated_problem: &stated::Problem,
        collected_data: &collected::Collected,
    ) -> Result<Vec<(usize, BigRational)>, uncertified::Uncertified> {
        let moved = match collected_data.base() {
            Some(base) if base.len() != stated_problem.columns().len() => {
                return Err(uncertified::Uncertified::Reduced);
            }
            Some(base) => base
                .iter()
                .filter_map(|entry| {
                    let (_, own) = stated_problem.columns().get(entry.column.slot())?;
                    let engine = BigRational::from_integer(BigInt::from(entry.upper));
                    own.as_ref()
                        .is_some_and(|(_, own)| engine < *own)
                        .then_some((entry.column.slot(), engine))
                })
                .collect(),
            None => Vec::new(),
        };
        let own = |row, lvl| {
            mip.objectives()
                .level(lvl)
                .is_some_and(|listed| listed.row() == Some(row))
        };
        let effect = collected_data.readings().iter().any(|reading| {
            reading.ranges().iter().any(|(row, src)| match src {
                core_certificate::Source::Held(lvl) => !own(*row, *lvl),
                core_certificate::Source::Cap(_) => false,
            })
        });
        match effect {
            true => Err(uncertified::Uncertified::HoldEffect),
            false => Ok(moved),
        }
    }

    fn map_reason(reason: uncertified::Uncertified) -> certificate::UncertifiedReason {
        match reason {
            uncertified::Uncertified::Off => certificate::UncertifiedReason::NotRequested,
            uncertified::Uncertified::Unread | uncertified::Uncertified::Unclaimed => {
                certificate::UncertifiedReason::NotProven
            }
            uncertified::Uncertified::Size => certificate::UncertifiedReason::BudgetCapped,
            uncertified::Uncertified::Lazy => certificate::UncertifiedReason::LazyFamilies,
            uncertified::Uncertified::Reduced
            | uncertified::Uncertified::HoldEffect
            | uncertified::Uncertified::Cut
            | uncertified::Uncertified::Loosened => {
                certificate::UncertifiedReason::UnsupportedReduction
            }
            _ => certificate::UncertifiedReason::Internal,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct HeldLimit {
    level: level::Id,
    #[cfg(feature = "vipr")]
    sense: model::Sense,
    #[cfg(feature = "vipr")]
    recorded: value::Value,
    #[cfg(feature = "vipr")]
    limit: value::Value,
    side: i128,
    #[cfg(feature = "vipr")]
    rule: level::Rule,
}

#[derive(Clone, Debug)]
struct ProvedLevel {
    #[cfg(feature = "vipr")]
    problem: stated::Problem,
    #[cfg(feature = "vipr")]
    proof: proof::Proof,
    #[cfg(feature = "vipr")]
    sense: model::Sense,
    #[cfg(feature = "vipr")]
    rule: level::Rule,
    #[cfg(feature = "vipr")]
    held: Vec<HeldLimit>,
    #[cfg(feature = "vipr")]
    recorded_value: Option<value::Value>,
}

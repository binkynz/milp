//! Line-by-line exact verification loop with reusable scratch accumulators.

use std::collections::{BTreeMap, BTreeSet};

use num_traits::Zero as _;

use super::line;

/// Dense integrality flags, or `None` when the certificate declares too many variables to allocate
/// for up front.
fn integer_flags(integer: &BTreeSet<usize>, variables: usize) -> Option<Vec<bool>> {
    if variables > super::MAX_PREALLOC {
        return None;
    }
    let mut flags = vec![false; variables];
    for &col in integer {
        if let Some(slot) = flags.get_mut(col) {
            *slot = true;
        }
    }

    Some(flags)
}

/// Checks a stated solution against integrality and every constraint.
fn check_solution(
    point: &BTreeMap<usize, num_rational::BigRational>,
    lines: &[(super::ParsedLine, BTreeSet<usize>)],
    is_integer: Option<&[bool]>,
    integer: &BTreeSet<usize>,
) -> Result<(), String> {
    if point.iter().any(|(column, value)| {
        column_is_integer(*column, is_integer, integer) && !value.is_integer()
    }) {
        return Err("a solution is not integral".to_owned());
    }
    if let Some(at) = lines.iter().position(|(line, _)| !line.holds(point)) {
        return Err(format!("a solution violates constraint {at}"));
    }

    Ok(())
}

impl<'t> super::Checker<'t> {
    /// Parses and verifies the entire certificate in exact rational arithmetic.
    #[must_use]
    pub fn check(&self) -> super::Verdict {
        match self.checked() {
            Ok(()) => super::Verdict::Accepted,
            Err(why) => super::Verdict::Rejected(why),
        }
    }

    fn checked(&self) -> Result<(), String> {
        let mut words = super::Tokens::new(self.text);
        let super::ParsedProblem {
            variables: var_names,
            integer,
            sense,
            objective,
            constraints: axiom_lines,
        } = super::Checker::parse_header(&mut words)?;
        let variables = var_names.len();
        let constraints = axiom_lines.len();
        let mut lines: Vec<(super::ParsedLine, BTreeSet<usize>)> = axiom_lines
            .into_iter()
            .map(|line| (line, BTreeSet::new()))
            .collect();

        words.expect("RTP")?;
        let claim = match words.word()? {
            "infeas" => None,
            "range" => Some((words.end()?, words.end()?)),
            other => return Err(format!("relation {other}")),
        };
        if let Some((Some(lower), Some(upper))) = &claim
            && lower > upper
        {
            return Err("the claimed range is empty".to_owned());
        }

        let is_integer = integer_flags(&integer, variables);

        words.expect("SOL")?;
        let solutions = words.index()?;
        let mut best: Option<num_rational::BigRational> = None;
        for _ in 0..solutions {
            words.word()?;
            let point = super::Checker::terms(&mut words, variables)?;
            check_solution(&point, &lines, is_integer.as_deref(), &integer)?;
            let value = objective
                .iter()
                .filter_map(|(column, cost)| point.get(column).map(|at| cost * at))
                .fold(num_rational::BigRational::zero(), |total, term| {
                    total + term
                });
            best = Some(match best {
                Some(best)
                    if (sense == super::Sense::Minimise && best <= value)
                        || (sense == super::Sense::Maximise && best >= value) =>
                {
                    best
                }
                _ => value,
            });
        }

        words.expect("DER")?;
        let derived = words.index()?;
        let mut scratch = VerifyScratch::new(variables, lines.len(), derived > 0);
        for _ in 0..derived {
            let at = lines.len();
            let stated = super::Checker::constraint(&mut words, variables, &objective)?;
            let reason = super::Checker::read_reason(&mut words, &mut scratch.listed)?;
            let lifetime = words.signed()?;
            if lifetime < -1 {
                return Err(format!("derived line {at}: invalid lifetime {lifetime}"));
            }
            let assumed = super::Checker::verify_step(
                &lines,
                is_integer.as_deref(),
                &integer,
                at,
                &stated,
                reason,
                &mut scratch,
            )
            .map_err(|why| format!("derived line {at}: {why}"))?;
            lines.push((stated, assumed));
            scratch.seen_line.push(0);
        }
        if words.peek().is_some() {
            return Err("text after the last derived line".to_owned());
        }

        super::Checker::claimed(
            lines.get(constraints..).unwrap_or_default(),
            (sense, &objective),
            claim,
            best,
        )
    }

    fn claimed(
        lines: &[(super::ParsedLine, BTreeSet<usize>)],
        (sense, objective): (super::Sense, &BTreeMap<usize, num_rational::BigRational>),
        claim: Option<(
            Option<num_rational::BigRational>,
            Option<num_rational::BigRational>,
        )>,
        best: Option<num_rational::BigRational>,
    ) -> Result<(), String> {
        let mut free = lines
            .iter()
            .filter(|(_, assumed)| assumed.is_empty())
            .map(|(line, _)| line);
        let Some((lower, upper)) = claim else {
            return match free.any(super::ParsedLine::absurd) {
                true => Ok(()),
                false => Err("no derived line is an absurdity free of assumptions".to_owned()),
            };
        };
        let (proved, reached) = match sense {
            super::Sense::Minimise => (lower.map(|lower| (1, lower)), upper),
            super::Sense::Maximise => (upper.map(|upper| (-1, upper)), lower),
        };
        if let Some((sign, end)) = proved {
            let wanted = super::ParsedLine::new(sign, end, objective.clone());
            if !free.any(|line| line.dominates(&wanted)) {
                return Err("no derived line proves the claimed bound".to_owned());
            }
        }
        if let Some(end) = reached {
            let reaches = best.is_some_and(|best| match sense {
                super::Sense::Minimise => best <= end,
                super::Sense::Maximise => best >= end,
            });
            if !reaches {
                return Err("no solution reaches the claimed end".to_owned());
            }
        }

        Ok(())
    }

    fn verify_step(
        lines: &[(super::ParsedLine, BTreeSet<usize>)],
        is_integer: Option<&[bool]>,
        integer: &BTreeSet<usize>,
        at: usize,
        stated: &super::ParsedLine,
        reason: super::StepReason,
        scratch: &mut VerifyScratch,
    ) -> Result<BTreeSet<usize>, String> {
        match reason {
            super::StepReason::Asm => Ok(BTreeSet::from([at])),
            super::StepReason::Lin => super::Checker::combine_and_check(
                lines, is_integer, integer, at, stated, false, scratch,
            ),
            super::StepReason::Rnd => super::Checker::combine_and_check(
                lines, is_integer, integer, at, stated, true, scratch,
            ),
            super::StepReason::Uns { first, second } => {
                super::Checker::unsplit(lines, is_integer, integer, at, stated, (first, second))
            }
        }
    }

    fn combine_and_check(
        lines: &[(super::ParsedLine, BTreeSet<usize>)],
        is_integer: Option<&[bool]>,
        integer: &BTreeSet<usize>,
        at: usize,
        stated: &super::ParsedLine,
        round: bool,
        scratch: &mut VerifyScratch,
    ) -> Result<BTreeSet<usize>, String> {
        let line_stamp = scratch.next_line_stamp();
        scratch.acc.reset();
        let mut rhs = num_rational::BigRational::zero();
        let mut assumed = BTreeSet::new();
        let (mut positive, mut negative) = (false, false);

        for (index, multiplier) in &scratch.listed {
            if *index >= at {
                return Err(format!("line {index} read out of order or twice"));
            }
            let seen_slot = scratch
                .seen_line
                .get_mut(*index)
                .ok_or_else(|| format!("no line {index}"))?;
            if *seen_slot == line_stamp {
                return Err(format!("line {index} read out of order or twice"));
            }
            *seen_slot = line_stamp;
            let (read, set) = lines
                .get(*index)
                .ok_or_else(|| format!("no line {index}"))?;
            let kind = line::mult_kind(multiplier);
            match kind.sign() * read.sign().signum() {
                1 => positive = true,
                -1 => negative = true,
                _ => {}
            }
            if !matches!(kind, line::MultKind::Zero) {
                for (column, value) in read.terms() {
                    scratch.acc.add(*column, multiplier, kind, value)?;
                }
                if !read.rhs().is_zero() {
                    line::add_scaled(&mut rhs, multiplier, kind, read.rhs());
                }
            }
            if !set.is_empty() {
                assumed.extend(set.iter().copied());
            }
        }

        if positive && negative {
            return Err("the multipliers' signs do not agree with the lines' senses".to_owned());
        }
        let sign = match (positive, negative) {
            (true, _) => 1,
            (_, true) => -1,
            _ => 0,
        };

        if round {
            if !scratch
                .acc
                .all_integral(|col| column_is_integer(col, is_integer, integer))
            {
                return Err("the combination cannot be rounded".to_owned());
            }
            rhs = match sign {
                1 => rhs.ceil(),
                -1 => rhs.floor(),
                _ => return Err("the combination cannot be rounded".to_owned()),
            };
            if !scratch.acc.dominates(sign, &rhs, stated) {
                return Err("the rounded combination does not dominate it".to_owned());
            }
        } else if !scratch.acc.dominates(sign, &rhs, stated) {
            return Err("the combination does not dominate it".to_owned());
        }

        Ok(assumed)
    }

    fn unsplit(
        lines: &[(super::ParsedLine, BTreeSet<usize>)],
        is_integer: Option<&[bool]>,
        integer: &BTreeSet<usize>,
        at: usize,
        stated: &super::ParsedLine,
        ((i1, l1), (i2, l2)): ((usize, usize), (usize, usize)),
    ) -> Result<BTreeSet<usize>, String> {
        let read = |index: usize| {
            lines
                .get(index)
                .filter(|_| index < at)
                .ok_or_else(|| format!("no line {index} before it"))
        };
        let (first, second) = (read(i1)?, read(i2)?);
        let (left_entry, right_entry) = (read(l1)?, read(l2)?);
        if !left_entry.1.contains(&l1) || !right_entry.1.contains(&l2) {
            return Err("the split's references are not assumptions".to_owned());
        }
        let (left, right) = (&left_entry.0, &right_entry.0);
        if !first.0.dominates(stated) || !second.0.dominates(stated) {
            return Err("a side of the split does not dominate it".to_owned());
        }
        let (below, above) = match (left.sign(), right.sign()) {
            (-1, 1) => (left, right),
            (1, -1) => (right, left),
            _ => return Err("the split's assumptions are not opposite".to_owned()),
        };
        let one = num_rational::BigRational::from_integer(1.into());
        let integral = below.terms().iter().all(|(column, value)| {
            column_is_integer(*column, is_integer, integer) && value.is_integer()
        });
        if below.terms() != above.terms()
            || !integral
            || !below.rhs().is_integer()
            || *above.rhs() != below.rhs() + one
        {
            return Err("the split's assumptions are not a disjunction".to_owned());
        }
        let mut assumed: BTreeSet<usize> = first
            .1
            .iter()
            .copied()
            .filter(|index| *index != l1)
            .collect();
        assumed.extend(second.1.iter().copied().filter(|index| *index != l2));

        Ok(assumed)
    }
}

fn column_is_integer(col: usize, flags: Option<&[bool]>, fallback: &BTreeSet<usize>) -> bool {
    match flags {
        Some(slice) => slice.get(col).copied().unwrap_or(false),
        None => fallback.contains(&col),
    }
}

struct VerifyScratch {
    listed: Vec<(usize, num_rational::BigRational)>,
    seen_line: Vec<u64>,
    line_stamp: u64,
    acc: line::TermAcc,
}

impl VerifyScratch {
    fn new(variables: usize, initial_lines: usize, has_derived: bool) -> VerifyScratch {
        VerifyScratch {
            listed: Vec::new(),
            seen_line: if has_derived {
                vec![0; initial_lines]
            } else {
                Vec::new()
            },
            line_stamp: 0,
            acc: line::TermAcc::new(variables, has_derived),
        }
    }

    fn next_line_stamp(&mut self) -> u64 {
        if self.line_stamp == u64::MAX {
            self.seen_line.fill(0);
            self.line_stamp = 1;
        } else {
            self.line_stamp += 1;
        }
        self.line_stamp
    }
}

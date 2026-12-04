use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::model::{level, problem, value};
use milp_core::testing::lexicographic;
use milp_format::vipr::checker;
use milp_search::certificate as outer_cert;
use milp_search::certificate::manifest::{statement, uncertified};
use milp_search::lex::{self, record};

use crate::fixture;

// What a run's proofs came to: the levels it opened, those with a written proof, and those whose
// proof claims the level's enumerated value under the run's holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Checked {
    pub levels: usize,
    pub certified: usize,
    pub valued: usize,
}

impl Checked {
    pub fn add(self, other: Checked) -> Checked {
        Checked {
            levels: self.levels + other.levels,
            certified: self.certified + other.certified,
            valued: self.valued + other.valued,
        }
    }
}

// What a level's rule adds to a held value.
fn loosened(rule: level::Rule, value: value::Value) -> value::Value {
    let whole = value.integral().unwrap();
    value::Value::from(match rule {
        level::Rule::Exact => whole,
        level::Rule::Tolerance {
            numerator,
            denominator,
        } => whole + whole.abs() * i128::from(numerator) / i128::from(denominator),
        level::Rule::Absolute { amount } => whole + amount,
    })
}

// Every proof the run wrote is accepted by the exact checker, and claims nothing past the
// problem's enumerated values under the limits the run held: no point where there is one, a lower
// end above a level's least value or an upper end below it; where the run proved a level, its
// proof claims that value. Each later level's file states one hold line per earlier level and
// component, at the side its limit rounded up gives, the limit the value its rule loosens; each
// file's solution reaches the value the run left its level at, whatever a later level's looser
// hold allowed after it. The manifest is bound to the whole problem's statement beside it.
pub fn checked(name: &str, problem: &problem::MipProblem, proved: &fixture::Proved) -> Checked {
    let stated = statement::Statement::of(problem).unwrap();
    assert_eq!(
        std::fs::read_to_string(proved.dir.join(statement::Statement::FILE)).unwrap(),
        stated.to_string(),
        "{name}"
    );
    assert_eq!(
        proved.manifest.problem(),
        Some(stated.digest().as_str()),
        "{name}"
    );
    assert_eq!(
        proved.manifest.listings().len(),
        problem.objectives().levels().count(),
        "{name}"
    );
    let records = match &proved.end {
        lex::End::Solved { records, .. }
        | lex::End::Unsolved { records, .. }
        | lex::End::Infeasible { records }
        | lex::End::Stopped { records, .. } => records.clone(),
    };
    let mut limits: BTreeMap<usize, BTreeMap<usize, value::Value>> = BTreeMap::new();
    let mut checked = Checked::default();
    for listing in proved.manifest.listings() {
        let at = listing.level().slot();
        checked.levels += 1;
        for limit in listing.limits() {
            let earlier = problem.objectives().level(limit.level()).unwrap();
            assert_eq!(
                limit.side(),
                limit.limit().ceil() - earlier.offset(),
                "{name} level {at}: {limit}"
            );
            assert_eq!(
                limit.limit(),
                loosened(earlier.rule(), limit.value()),
                "{name} level {at}: {limit}"
            );
            limits
                .entry(limit.level().slot())
                .or_default()
                .insert(limit.component(), limit.limit());
        }
        let written = match listing.proved() {
            Ok(written) => written,
            // A level after the one that ended the run is not one of its levels.
            Err(uncertified::Uncertified::Unread) => {
                checked.levels -= 1;
                continue;
            }
            Err(_) => continue,
        };
        checked.certified += 1;
        let text = std::fs::read_to_string(proved.dir.join(&written.file)).unwrap();
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted,
            "{name} level {at}"
        );
        let holds = text.lines().filter(|line| line.starts_with("HOLD")).count();
        assert_eq!(holds, listing.limits().len(), "{name} level {at}");
        let listings = proved.manifest.listings();
        let given: Vec<Option<i128>> = (0..at)
            .map(|earlier| {
                let held = limits.get(&earlier)?;
                let combined = listings.get(earlier).map(|listing| listing.combination());
                match combined == Some(lex::Combination::Max) {
                    true => held.values().max().map(value::Value::ceil),
                    false => Some(held.values().map(value::Value::ceil).sum()),
                }
            })
            .collect();
        let least = lexicographic::Lexicographic::new(problem)
            .finals(&given)
            .map(|(least, _)| least);
        let constant = BigRational::from_integer(BigInt::from(listing.constant()));
        match (
            &written.claim,
            least.as_ref().and_then(|least| least.get(at)),
        ) {
            (outer_cert::Claim::Infeasible, None) => checked.valued += 1,
            (outer_cert::Claim::Infeasible, Some(least)) => {
                panic!("{name} level {at}: no point claimed where one is at {least}")
            }
            (outer_cert::Claim::Range(lower, upper), Some(least)) => {
                let least = BigRational::from_integer(BigInt::from(*least));
                let lower = lower.clone().map(|lower| lower + &constant);
                let upper = upper.clone().map(|upper| upper + &constant);
                if let (Some(upper), Some(value)) = (&upper, listing.value()) {
                    assert_eq!(
                        *upper,
                        BigRational::new(
                            BigInt::from(value.numerator()),
                            BigInt::from(value.denominator())
                        ),
                        "{name} level {at}: the solution is not at the level's value"
                    );
                }
                assert!(
                    lower.as_ref().is_none_or(|lower| *lower <= least),
                    "{name} level {at}: {lower:?} above {least}"
                );
                assert!(
                    upper.as_ref().is_none_or(|upper| *upper >= least),
                    "{name} level {at}: {upper:?} below {least}"
                );
                let proven = records
                    .get(at)
                    .is_some_and(|record| record.status() == record::Status::Proven);
                if proven && lower == Some(least.clone()) {
                    checked.valued += 1;
                }
            }
            (outer_cert::Claim::Range(..), None) => {
                panic!("{name} level {at}: a bound claimed where no point is")
            }
        }
    }

    checked
}

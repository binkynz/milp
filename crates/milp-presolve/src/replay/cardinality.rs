//! Cardinality reduction record replay helper.

use milp_core::problem;

use super::super::{record, working};
use super::{contradiction, ops};

fn matches_cardinality_contradiction(
    c: &record::Contradiction,
    constraint: problem::constraint::Id,
    fixed_ones: u32,
    max_sum: u32,
    rhs: u32,
) -> bool {
    matches!(
        c,
        record::Contradiction::Cardinality {
            constraint: c_id,
            min_sum,
            max_sum: c_max,
            rhs: c_rhs,
        } if *c_id == constraint && *min_sum == fixed_ones && *c_max == max_sum && *c_rhs == rhs
    )
}

pub(super) fn replay_cardinality_reduced_step(
    ws: &mut working::Working,
    constraint: problem::constraint::Id,
    records: &[record::Record],
    idx: usize,
    contradiction: Option<&record::Contradiction>,
) -> Result<Option<super::ReplayReport>, super::ReplayError> {
    let Some(k_idx) = ws
        .form
        .cardinalities
        .iter()
        .position(|card| card.live && card.orig_id == Some(constraint))
    else {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    };
    let Some(card) = ws.form.cardinalities.get(k_idx) else {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    };
    let sense = card.sense;
    let rhs = card.rhs;
    let cols_snapshot = card.columns.clone();

    let mut free_cols = Vec::with_capacity(cols_snapshot.len());
    let mut fixed_ones = 0_u32;
    let mut changed_members = false;
    for slot in cols_snapshot {
        match ws.fixed_value(slot) {
            Some(1) => {
                fixed_ones = fixed_ones.saturating_add(1);
                changed_members = true;
            }
            Some(0) => {
                changed_members = true;
            }
            Some(_) => {
                let col_id = problem::column::Id::new(slot);
                if let Some(c) = contradiction
                    && contradiction::is_same_contradiction_column(c, col_id)
                {
                    return Ok(Some(super::ReplayReport {
                        records_checked: idx.saturating_add(1),
                        minimal_dependency: ops::extract_dependency(
                            records,
                            idx.saturating_add(1),
                            c,
                        ),
                        contradiction_confirmed: true,
                    }));
                }
                return Err(super::ReplayError::InvalidRecord { index: idx });
            }
            None => free_cols.push(slot),
        }
    }
    let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
    let max_sum = fixed_ones.saturating_add(free_u32);
    if fixed_ones > rhs
        && matches!(
            sense,
            problem::constraint::CardinalitySense::AtMost
                | problem::constraint::CardinalitySense::Equal
        )
    {
        if let Some(c) = contradiction {
            if matches_cardinality_contradiction(c, constraint, fixed_ones, max_sum, rhs) {
                return Ok(Some(super::ReplayReport {
                    records_checked: idx.saturating_add(1),
                    minimal_dependency: ops::extract_dependency(records, idx.saturating_add(1), c),
                    contradiction_confirmed: true,
                }));
            }
            return Err(super::ReplayError::UnconfirmedContradiction(c.clone()));
        }
        return Err(super::ReplayError::InvalidRecord { index: idx });
    }
    let next_rhs = rhs.saturating_sub(fixed_ones);
    if free_u32 < next_rhs
        && matches!(
            sense,
            problem::constraint::CardinalitySense::AtLeast
                | problem::constraint::CardinalitySense::Equal
        )
    {
        if let Some(c) = contradiction {
            if matches_cardinality_contradiction(c, constraint, fixed_ones, max_sum, rhs) {
                return Ok(Some(super::ReplayReport {
                    records_checked: idx.saturating_add(1),
                    minimal_dependency: ops::extract_dependency(records, idx.saturating_add(1), c),
                    contradiction_confirmed: true,
                }));
            }
            return Err(super::ReplayError::UnconfirmedContradiction(c.clone()));
        }
        return Err(super::ReplayError::InvalidRecord { index: idx });
    }
    let is_forcing = match sense {
        problem::constraint::CardinalitySense::AtMost => next_rhs == 0 && free_u32 > 0,
        problem::constraint::CardinalitySense::AtLeast => free_u32 == next_rhs && free_u32 > 0,
        problem::constraint::CardinalitySense::Equal => {
            free_u32 > 0 && (next_rhs == 0 || free_u32 == next_rhs)
        }
    };
    if is_forcing {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    }
    let retire = match sense {
        problem::constraint::CardinalitySense::AtMost => next_rhs >= free_u32,
        problem::constraint::CardinalitySense::AtLeast => next_rhs == 0,
        problem::constraint::CardinalitySense::Equal => next_rhs == 0 && free_u32 == 0,
    };
    if !changed_members && !retire {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    }
    if changed_members {
        if let Some(card_mut) = ws.form.cardinalities.get_mut(k_idx) {
            card_mut.rhs = next_rhs;
        }
        ws.replace_cardinality_columns(k_idx, free_cols);
    }
    if retire {
        ws.retire_cardinality(k_idx);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::{clean, record, replay, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    fn origin(tag: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
    }

    #[test]
    fn forcing_cardinality_cannot_retire_with_unfixed_members_and_emits_after_fixings() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let card = b
            .add_cardinality(
                vec![x, y],
                problem::constraint::CardinalitySense::AtMost,
                0,
                origin(1),
            )
            .expect("card");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        assert!(matches!(
            replay::verify_replay(
                &prob,
                &[record::Record::CardinalityReduced { constraint: card }],
                None,
                &mut clk,
            ),
            Err(replay::ReplayError::InvalidRecord { index: 0 })
        ));

        // Producer with changed_members=true AND forcing emits ColumnFixed before CardinalityReduced.
        let mut b2 = problem::builder::Builder::new();
        let x2 = b2.add_binary().expect("x2");
        let y2 = b2.add_binary().expect("y2");
        let z2 = b2.add_binary().expect("z2");
        let card2 = b2
            .add_cardinality(
                vec![x2, y2, z2],
                problem::constraint::CardinalitySense::AtMost,
                1,
                origin(2),
            )
            .expect("card2");
        b2.objective(vec![(x2, 1), (y2, 1), (z2, 1)]).expect("obj");
        let prob2 = b2.build().expect("prob2");

        let mut clk2 = test_clock();
        let mut ws = working::Working::from_problem(&prob2, None, &mut clk2).expect("ws");
        assert_eq!(
            ws.fix_column(
                u32::try_from(z2.slot()).expect("z2"),
                1,
                record::Fixing::FixedInitially,
                None,
            ),
            working::BoundUpdate::Updated
        );
        assert!(clean::reduce_cardinalities(&mut ws, None, &mut clk2).expect("ok"));
        let card_pos = ws
            .log
            .records
            .iter()
            .position(|r| matches!(r, record::Record::CardinalityReduced { constraint } if *constraint == card2))
            .expect("card record");
        let fix_count = ws
            .log
            .records
            .iter()
            .take(card_pos)
            .filter(|r| matches!(r, record::Record::ColumnFixed { column, value: 0, .. } if *column == x2 || *column == y2))
            .count();
        assert_eq!(fix_count, 2);

        let mut rclk = test_clock();
        replay::verify_replay(&prob2, &ws.log.records, None, &mut rclk).expect("replay ok");
    }

    #[test]
    fn at_least_and_equal_cardinality_with_insufficient_free_cols_are_rejected() {
        for sense in [
            problem::constraint::CardinalitySense::AtLeast,
            problem::constraint::CardinalitySense::Equal,
        ] {
            let mut b = problem::builder::Builder::new();
            let x = b.add_binary().expect("x");
            let y = b.add_binary().expect("y");
            let card = b
                .add_cardinality(vec![x, y], sense, 2, origin(3))
                .expect("card");
            b.objective(vec![(x, 1), (y, 1)]).expect("obj");
            let prob = b.build().expect("prob");

            let records = [
                record::Record::ColumnFixed {
                    column: x,
                    value: 0,
                    fixing: record::Fixing::FixedInitially,
                    witness: None,
                },
                record::Record::CardinalityReduced { constraint: card },
            ];
            let mut clk = test_clock();
            assert!(matches!(
                replay::verify_replay(&prob, &records, None, &mut clk),
                Err(replay::ReplayError::InvalidRecord { index: 1 })
            ));
        }
    }

    #[test]
    fn cardinality_contradictions_confirm_and_terminate_replay() {
        // 1. AtMost / Equal with fixed_ones > rhs confirms matching Contradiction::Cardinality.
        for sense in [
            problem::constraint::CardinalitySense::AtMost,
            problem::constraint::CardinalitySense::Equal,
        ] {
            let mut b = problem::builder::Builder::new();
            let x = b.add_binary().expect("x");
            let y = b.add_binary().expect("y");
            let card = b
                .add_cardinality(vec![x, y], sense, 1, origin(10))
                .expect("card");
            b.objective(vec![(x, 1), (y, 1)]).expect("obj");
            let prob = b.build().expect("prob");

            let records = [
                record::Record::ColumnFixed {
                    column: x,
                    value: 1,
                    fixing: record::Fixing::FixedInitially,
                    witness: None,
                },
                record::Record::ColumnFixed {
                    column: y,
                    value: 1,
                    fixing: record::Fixing::FixedInitially,
                    witness: None,
                },
                record::Record::CardinalityReduced { constraint: card },
                record::Record::RowRemoved { row: card },
            ];
            let witness = record::Contradiction::Cardinality {
                constraint: card,
                min_sum: 2,
                max_sum: 2,
                rhs: 1,
            };
            let mut clk = test_clock();
            let rep = replay::verify_replay(&prob, &records, Some(&witness), &mut clk)
                .expect("matching cardinality contradiction must confirm");
            assert!(rep.contradiction_confirmed);
            assert_eq!(rep.records_checked, 3);
            assert!(rep.minimal_dependency.contains(&2));
        }

        // 2. AtLeast / Equal with free_u32 < next_rhs confirms matching Contradiction::Cardinality.
        for sense in [
            problem::constraint::CardinalitySense::AtLeast,
            problem::constraint::CardinalitySense::Equal,
        ] {
            let mut b = problem::builder::Builder::new();
            let x = b.add_binary().expect("x");
            let y = b.add_binary().expect("y");
            let card = b
                .add_cardinality(vec![x, y], sense, 2, origin(11))
                .expect("card");
            b.objective(vec![(x, 1), (y, 1)]).expect("obj");
            let prob = b.build().expect("prob");

            let records = [
                record::Record::ColumnFixed {
                    column: x,
                    value: 0,
                    fixing: record::Fixing::FixedInitially,
                    witness: None,
                },
                record::Record::CardinalityReduced { constraint: card },
            ];
            let witness = record::Contradiction::Cardinality {
                constraint: card,
                min_sum: 0,
                max_sum: 1,
                rhs: 2,
            };
            let mut clk = test_clock();
            let rep = replay::verify_replay(&prob, &records, Some(&witness), &mut clk)
                .expect("matching AtLeast/Equal cardinality contradiction must confirm");
            assert!(rep.contradiction_confirmed);
            assert_eq!(rep.records_checked, 2);
            assert!(rep.minimal_dependency.contains(&1));
        }

        // 3. Non-binary fixed member terminates immediately instead of continuing past trailing invalid record.
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let card = b
            .add_cardinality(
                vec![x],
                problem::constraint::CardinalitySense::AtMost,
                1,
                origin(12),
            )
            .expect("card");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        if let Some(bx) = ws.cols.boxes.get_mut(x.slot()) {
            *bx = milp_core::domain::Bounds::new(2, 2).expect("bounds");
        }
        let records = [
            record::Record::CardinalityReduced { constraint: card },
            record::Record::CardinalityReduced { constraint: card },
        ];
        let witness = record::Contradiction::Column {
            column: x,
            row: Some(card),
        };
        let rep =
            super::replay_cardinality_reduced_step(&mut ws, card, &records, 0, Some(&witness))
                .expect("ok")
                .expect("must return early ReplayReport");
        assert!(rep.contradiction_confirmed);
        assert_eq!(rep.records_checked, 1);
    }
}

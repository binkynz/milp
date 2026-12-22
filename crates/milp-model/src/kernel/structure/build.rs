//! Initial global structure extraction from a canonical kernel model.

use std::collections::BTreeSet;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint};

use super::extract;
use super::gub;
use crate::kernel::{model, trail};

impl super::Structure {
    /// Extracts initial cliques, GUBs, implications, VUBs, and global lock counts
    /// (including native indicator literals/payloads and cardinalities) while
    /// pricing extraction operations on `clock`.
    #[must_use]
    pub fn extract_from_model(km: &model::Model, clock: &mut clock::DetClock) -> Self {
        let mut out = Self {
            cliques: super::CliqueTable::new(),
            gubs: super::GubTable::new(),
            implications: super::ImplicationTable::new(),
            vubs: super::VubTable::new(),
            locks: super::LockTable::with_cols(km.num_cols()),
        };
        let root_validity = super::global_validity();
        let cols = km.columns();
        let mut seen_imps: BTreeSet<(
            column::Id,
            domain::Side,
            i64,
            column::Id,
            domain::Side,
            i64,
        )> = BTreeSet::new();

        let base_ops = u64::try_from(km.total_nnz())
            .unwrap_or(u64::MAX)
            .saturating_mul(64)
            .saturating_add(65_536);
        let cap_sub_ticks = clock
            .weights()
            .charge_for(clock::CounterFamily::Detection, base_ops)
            .max(1);
        let mut frame = clock.push_frame_sub_ticks(cap_sub_ticks);
        let clk = frame.clock_mut();

        for (slot, row) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(slot);
            // One op per term: the lock update and the unit-clique scan both touch it.
            clk.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            for term in terms {
                out.locks.lock_term(term.column, term.coeff, row.range);
            }
            if clk.is_frame_expired() {
                continue;
            }
            let is_unit_clique = if let Some((sense, members)) =
                extract::try_extract_unit_clique(terms, row.range, cols)
            {
                // Inserting sorts, dedups, and links every member into the column index.
                let inserted = members.len();
                let _ = out.cliques.insert(super::CliqueRecord {
                    members,
                    sense,
                    support: Some(row.id),
                    validity: root_validity,
                });
                clk.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(inserted.max(1)).unwrap_or(u64::MAX),
                );
                true
            } else {
                false
            };
            if terms.len() == 2 {
                extract::extract_two_var_vubs_and_implications(
                    extract::TwoVarRowContext {
                        terms,
                        range: row.range,
                        row_id: row.id,
                        cols,
                        is_unit_clique,
                        validity: root_validity,
                    },
                    &mut out,
                    &mut seen_imps,
                );
            }
        }

        // Indicator constraints lock both control literal and every payload term
        // so down/up-lock reductions cannot fix payload columns unsoundly.
        for (slot, ind) in km.indicators().iter().enumerate() {
            let terms = km.indicator_terms(slot);
            clk.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().saturating_add(1)).unwrap_or(u64::MAX),
            );
            out.locks.lock_both(ind.literal);
            for term in terms {
                match ind.mode {
                    constraint::IndicatorMode::If => {
                        out.locks.lock_term(term.column, term.coeff, ind.range);
                    }
                    constraint::IndicatorMode::OnlyIf | constraint::IndicatorMode::Iff | _ => {
                        out.locks.lock_both(term.column);
                    }
                }
            }
            if !clk.is_frame_expired()
                && terms.len() == 1
                && let Some(only) = terms.first()
            {
                let (lo, hi) = ind.range.bounds();
                let trig = trail::Literal::from_indicator(ind.literal, ind.active_on);
                if only.coeff == 1 && ind.mode.includes_if() {
                    if let Some(v) = lo {
                        extract::insert_unique_implication(
                            &mut out.implications,
                            &mut seen_imps,
                            super::ImplicationEdge {
                                trigger: trig,
                                implied: trail::Literal::lower(only.column, v),
                                support: Some(ind.id),
                                validity: root_validity,
                            },
                        );
                    }
                    if let Some(v) = hi {
                        extract::insert_unique_implication(
                            &mut out.implications,
                            &mut seen_imps,
                            super::ImplicationEdge {
                                trigger: trig,
                                implied: trail::Literal::upper(only.column, v),
                                support: Some(ind.id),
                                validity: root_validity,
                            },
                        );
                    }
                }
            }
        }

        for (slot, card) in km.cardinalities().iter().enumerate() {
            let cols_slice = km.cardinality_columns(slot);
            clk.record(
                clock::CounterFamily::Detection,
                u64::try_from(cols_slice.len().max(1)).unwrap_or(u64::MAX),
            );
            let card_range = card.sense.to_domain_range(card.rhs);
            for &col in cols_slice {
                out.locks.lock_term(col, 1, card_range);
            }
            if !clk.is_frame_expired()
                && card.rhs == 1
                && matches!(
                    card.sense,
                    constraint::CardinalitySense::AtMost | constraint::CardinalitySense::Equal
                )
            {
                let members = cols_slice
                    .iter()
                    .map(|&c| super::BinaryLiteral::new(c, super::BinaryPolarity::One))
                    .collect::<Vec<_>>();
                let sense = match card.sense {
                    constraint::CardinalitySense::Equal => super::CliqueSense::ExactlyOne,
                    _ => super::CliqueSense::AtMostOne,
                };
                if members.len() >= 2 {
                    let inserted = members.len();
                    let _ = out.cliques.insert(super::CliqueRecord {
                        members,
                        sense,
                        support: Some(card.id),
                        validity: root_validity,
                    });
                    clk.record(
                        clock::CounterFamily::Detection,
                        u64::try_from(inserted).unwrap_or(u64::MAX),
                    );
                }
            }
        }

        // Do not expand all cliques pairwise into `implications` here: `Propagation`
        // handles cliques natively via `cliques_of(col)`, and O(|C|^2) expansion inflates
        // propagation clock work across set-partitioning and assignment models.
        gub::extract_structure_gubs(km, &mut out, root_validity, clk);
        let _ = frame.finish();

        out
    }
}

//! Initial global structure extraction from a canonical kernel model.

use std::collections::BTreeSet;

use milp_core::clock;
use milp_core::problem::constraint;
use milp_core::space::validity;
use milp_core::util;

use super::extract;
use super::gub;
use crate::kernel::{model, trail};

impl super::Structure {
    /// Extracts initial cliques, GUBs, implications, VUBs, and global lock counts
    /// (including native indicator literals/payloads and cardinalities) while
    /// pricing extraction operations on `clock`.
    #[must_use]
    pub fn extract_from_model(km: &model::Model, clock: &mut clock::DetClock) -> Self {
        let base_ops = util::sat_u64(km.total_nnz())
            .saturating_mul(64)
            .saturating_add(65_536);
        let cap_sub_ticks = clock
            .weights()
            .charge_for(clock::CounterFamily::Detection, base_ops)
            .max(1);
        let mut frame = clock.push_frame_sub_ticks(cap_sub_ticks);
        let clk = frame.clock_mut();

        let mut build = Build {
            out: Self {
                cliques: super::CliqueTable::new(),
                gubs: super::GubTable::new(),
                implications: super::ImplicationTable::new(),
                vubs: super::VubTable::new(),
                locks: super::LockTable::with_cols(km.num_cols()),
            },
            seen_imps: BTreeSet::new(),
            validity: super::global_validity(),
        };
        build.add_linear_rows(km, clk);
        build.add_indicators(km, clk);
        build.add_cardinalities(km, clk);
        let Build {
            mut out, validity, ..
        } = build;

        // Do not expand all cliques pairwise into `implications` here: `Propagation`
        // handles cliques natively via `cliques_of(col)`, and O(|C|^2) expansion inflates
        // propagation clock work across set-partitioning and assignment models.
        gub::extract_structure_gubs(km, &mut out, validity, clk);
        let _ = frame.finish();

        out
    }
}

/// Structure under construction. Locks are always complete; the rest stops with the frame.
struct Build {
    out: super::Structure,
    seen_imps: BTreeSet<extract::ImplicationKey>,
    validity: validity::Validity,
}

impl Build {
    fn add_linear_rows(&mut self, km: &model::Model, clk: &mut clock::DetClock) {
        let cols = km.columns();
        for (slot, row) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(slot);
            // One op per term: the lock update and the unit-clique scan both touch it.
            clk.record(
                clock::CounterFamily::Detection,
                util::sat_u64(terms.len().max(1)),
            );
            for term in terms {
                self.out.locks.lock_term(term.column, term.coeff, row.range);
            }
            if clk.is_frame_expired() {
                continue;
            }
            let clique = extract::try_extract_unit_clique(terms, row.range, cols);
            let is_unit_clique = clique.is_some();
            if let Some((sense, members)) = clique {
                self.insert_clique(members, sense, row.id, clk);
            }
            if terms.len() == 2 {
                extract::extract_two_var_vubs_and_implications(
                    extract::TwoVarRowContext {
                        terms,
                        range: row.range,
                        row_id: row.id,
                        cols,
                        is_unit_clique,
                        validity: self.validity,
                    },
                    &mut self.out,
                    &mut self.seen_imps,
                );
            }
        }
    }

    /// Indicator constraints lock both control literal and every payload term
    /// so down/up-lock reductions cannot fix payload columns unsoundly.
    fn add_indicators(&mut self, km: &model::Model, clk: &mut clock::DetClock) {
        for (slot, ind) in km.indicators().iter().enumerate() {
            let terms = km.indicator_terms(slot);
            clk.record(
                clock::CounterFamily::Detection,
                util::sat_u64(terms.len().saturating_add(1)),
            );
            self.out.locks.lock_both(ind.literal);
            for term in terms {
                match ind.mode {
                    constraint::IndicatorMode::If => {
                        self.out.locks.lock_term(term.column, term.coeff, ind.range);
                    }
                    constraint::IndicatorMode::OnlyIf | constraint::IndicatorMode::Iff | _ => {
                        self.out.locks.lock_both(term.column);
                    }
                }
            }
            if clk.is_frame_expired() {
                continue;
            }
            if let [only] = terms
                && only.coeff == 1
                && ind.mode.includes_if()
            {
                let (lo, hi) = ind.range.bounds();
                let implied = [
                    lo.map(|v| trail::Literal::lower(only.column, v)),
                    hi.map(|v| trail::Literal::upper(only.column, v)),
                ];
                for implied in implied.into_iter().flatten() {
                    extract::insert_unique_implication(
                        &mut self.out.implications,
                        &mut self.seen_imps,
                        super::ImplicationEdge {
                            trigger: trail::Literal::from_indicator(ind.literal, ind.active_on),
                            implied,
                            support: Some(ind.id),
                            validity: self.validity,
                        },
                    );
                }
            }
        }
    }

    fn add_cardinalities(&mut self, km: &model::Model, clk: &mut clock::DetClock) {
        for (slot, card) in km.cardinalities().iter().enumerate() {
            let cols = km.cardinality_columns(slot);
            clk.record(
                clock::CounterFamily::Detection,
                util::sat_u64(cols.len().max(1)),
            );
            let card_range = card.sense.to_domain_range(card.rhs);
            for &col in cols {
                self.out.locks.lock_term(col, 1, card_range);
            }
            let sense = match card.sense {
                constraint::CardinalitySense::Equal => super::CliqueSense::ExactlyOne,
                constraint::CardinalitySense::AtMost => super::CliqueSense::AtMostOne,
                _ => continue,
            };
            if clk.is_frame_expired() || card.rhs != 1 || cols.len() < 2 {
                continue;
            }
            let members = cols
                .iter()
                .map(|&c| super::BinaryLiteral::new(c, super::BinaryPolarity::One))
                .collect();
            self.insert_clique(members, sense, card.id, clk);
        }
    }

    /// Inserting sorts, dedups, and links every member into the column index.
    fn insert_clique(
        &mut self,
        members: Vec<super::BinaryLiteral>,
        sense: super::CliqueSense,
        support: constraint::Id,
        clk: &mut clock::DetClock,
    ) {
        let ops = util::sat_u64(members.len().max(1));
        let _ = self.out.cliques.insert(super::CliqueRecord {
            members,
            sense,
            support: Some(support),
            validity: self.validity,
        });
        clk.record(clock::CounterFamily::Detection, ops);
    }
}

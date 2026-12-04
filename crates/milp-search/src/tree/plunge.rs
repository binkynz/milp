//! Plunging rule and child order in a plunge.
//!
//! # References
//!
//! - J. T. Linderoth, M. W. P. Savelsbergh (1999). A computational study of search strategies for mixed integer programming. INFORMS Journal on Computing 11(2):173-187.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use milp_core::certificate;
use milp_core::lp;
use milp_core::model::{ratio, value};
use milp_core::space::{change, node as core_node};

use crate::branch::pseudocost;
use crate::node::{self, bound, fork, queue};
use crate::tree::{self, approach, settings};

// The dive rule: after a branching, carry on into a child while its estimate is within the
// quotient of the gap between the least open bound and the incumbent's value. A child expected
// to reach the incumbent's value can at best tie, which the tie order decides node by node in
// best-bound order, so it is never dived into. With no incumbent there is no gap, and the dive
// goes on while the child is expected to be no worse than every open node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Plunge {
    quotient: ratio::Ratio,
    plunging: settings::Plunging,
}

impl Plunge {
    pub(crate) fn new(quotient: ratio::Ratio, plunging: settings::Plunging) -> Plunge {
        Plunge { quotient, plunging }
    }

    // An unknown estimate, or no other open node, gives no reason to stop; a setting off the
    // rule decides alone, and `Unheld` decides alone until the level holds an incumbent. Once the
    // tree turned depth-first the dive goes on into the child with no estimate test: only
    // `Never` and the tie guard still stop it.
    pub(crate) fn continues(
        &self,
        estimate: Option<f64>,
        least: Option<value::Value>,
        incumbent: Option<value::Value>,
        order: queue::Order,
    ) -> bool {
        if order == queue::Order::Newest {
            let tie = estimate
                .zip(incumbent)
                .is_some_and(|(estimate, incumbent)| estimate >= incumbent.approximate());
            return self.plunging != settings::Plunging::Never && !tie;
        }
        match self.plunging {
            settings::Plunging::Rule => {}
            settings::Plunging::Always => return true,
            settings::Plunging::Never => return false,
            settings::Plunging::Unheld if incumbent.is_none() => return true,
            settings::Plunging::Unheld => {}
        }
        let Some(estimate) = estimate else {
            return true;
        };
        if incumbent.is_some_and(|incumbent| estimate >= incumbent.approximate()) {
            return false;
        }

        match (least, incumbent) {
            (None, _) => true,
            (Some(least), None) => estimate <= least.approximate(),
            (Some(least), Some(incumbent)) => {
                let share = f64::from(self.quotient.numerator())
                    / f64::from(self.quotient.denominator().get());
                estimate
                    <= least.approximate() + incumbent.saturating_sub(least).approximate() * share
            }
        }
    }
}

// Plunging: after a branching, the dive goes on into one child while the plunge rule allows,
// with the engine's state held for the sibling; after a node with no children, into that
// sibling. Otherwise the next node is the best open one.
pub(crate) struct Dive<'d> {
    tree: &'d mut tree::Tree,
    pseudocosts: &'d pseudocost::Pseudocosts,
    rule: Plunge,
}

impl<'d> Dive<'d> {
    pub(crate) fn new(
        tree: &'d mut tree::Tree,
        pseudocosts: &'d pseudocost::Pseudocosts,
        rule: Plunge,
    ) -> Dive<'d> {
        Dive {
            tree,
            pseudocosts,
            rule,
        }
    }

    // Without an incumbent the up child leads towards a solution; with one, the child expected to
    // cost less goes first, the up child on equal estimates.
    pub(crate) fn branch(
        self,
        fork: &fork::Fork,
        lp: &mut lp::NodeLp,
        value: Option<value::Value>,
        sink: Option<&mut dyn certificate::Sink>,
    ) {
        let [up, down] = self.tree.children(fork);
        // A caller that writes a proof hears each branching, its children by id with the bound
        // that made each.
        if let Some(sink) = sink
            && let (Some(made_up), Some(made_down)) = (Dive::made(&up), Dive::made(&down))
        {
            let parent: Vec<core_node::NodeId> = up
                .lineage()
                .ids()
                .take(up.lineage().len().saturating_sub(1))
                .collect();
            sink.branched(&parent, [made_up, made_down]);
        }
        let down_first =
            value.is_some() && self.pseudocosts.expected(&down) < self.pseudocosts.expected(&up);
        let (preferred, other) = match down_first {
            true => (down, up),
            false => (up, down),
        };

        if !self.continues(&preferred, value) {
            self.tree.clear_current_fixpoint();
            self.tree.push(preferred);
            self.tree.push(other);
            return;
        }
        let parent = lp.mark();
        let (_, engine) = lp.parts();
        let hold = engine.hold();
        let key = other.key();
        self.tree.push(other);
        self.tree
            .dive(preferred, approach::Sibling::new(key, parent, hold));
    }

    pub(crate) fn follow(self, value: Option<value::Value>) {
        let Some(sibling) = self.tree.sibling() else {
            return;
        };

        if self.continues(sibling, value) {
            self.tree.resume();
        }
    }

    // A child's id and the branching that made it, on the problem's column.
    fn made(child: &node::Node) -> Option<(core_node::NodeId, change::Change)> {
        let change = child.own().next()?.change().problem();

        Some((child.id()?, change))
    }

    fn continues(&self, node: &node::Node, value: Option<value::Value>) -> bool {
        let least = self.tree.least().and_then(bound::Bound::known);

        self.rule.continues(
            self.pseudocosts.expected(node),
            least,
            value,
            self.tree.order(),
        )
    }
}

#[cfg(test)]
mod tests {
    use milp_core::model::{ratio, value};

    use crate::node::queue;
    use crate::tree::{plunge, settings};

    fn rule() -> plunge::Plunge {
        plunge::Plunge::new(ratio::Ratio::new(1, 4).unwrap(), settings::Plunging::Rule)
    }

    #[test]
    fn with_an_incumbent_the_dive_keeps_within_a_quarter_of_the_gap() {
        assert!(rule().continues(
            Some(12.5),
            Some(value::Value::from(10)),
            Some(value::Value::from(20)),
            queue::Order::Best
        ));
        assert!(!rule().continues(
            Some(12.6),
            Some(value::Value::from(10)),
            Some(value::Value::from(20)),
            queue::Order::Best
        ));
    }

    #[test]
    fn a_child_expected_to_tie_the_incumbent_is_never_dived_into() {
        assert!(!rule().continues(
            Some(20.0),
            Some(value::Value::from(20)),
            Some(value::Value::from(20)),
            queue::Order::Best
        ));
        assert!(!rule().continues(
            Some(20.0),
            None,
            Some(value::Value::from(20)),
            queue::Order::Best
        ));
    }

    #[test]
    fn without_an_incumbent_the_dive_follows_the_best_bound() {
        assert!(rule().continues(
            Some(10.0),
            Some(value::Value::from(10)),
            None,
            queue::Order::Best
        ));
        assert!(!rule().continues(
            Some(10.5),
            Some(value::Value::from(10)),
            None,
            queue::Order::Best
        ));
        assert!(rule().continues(Some(99.0), None, None, queue::Order::Best));
    }

    #[test]
    fn unheld_dives_into_every_child_until_an_incumbent_is_held_and_then_keeps_the_rule() {
        let unheld =
            plunge::Plunge::new(ratio::Ratio::new(1, 4).unwrap(), settings::Plunging::Unheld);

        assert!(unheld.continues(
            Some(10.5),
            Some(value::Value::from(10)),
            None,
            queue::Order::Best
        ));
        assert!(unheld.continues(
            Some(1e9),
            Some(value::Value::from(10)),
            None,
            queue::Order::Best
        ));
        assert!(unheld.continues(
            Some(12.5),
            Some(value::Value::from(10)),
            Some(value::Value::from(20)),
            queue::Order::Best
        ));
        assert!(!unheld.continues(
            Some(12.6),
            Some(value::Value::from(10)),
            Some(value::Value::from(20)),
            queue::Order::Best
        ));
        assert!(!unheld.continues(
            Some(20.0),
            Some(value::Value::from(20)),
            Some(value::Value::from(20)),
            queue::Order::Best
        ));
    }

    #[test]
    fn an_unknown_estimate_gives_no_reason_to_stop() {
        assert!(rule().continues(
            None,
            Some(value::Value::from(10)),
            Some(value::Value::from(11)),
            queue::Order::Best
        ));
    }

    // Once the tree turned depth-first the dive goes on whatever the gap, but never into a child
    // that can at best tie, and never under `Never`.
    #[test]
    fn after_the_switch_the_dive_goes_on_but_for_a_tie_and_never() {
        let newest = queue::Order::Newest;
        assert!(rule().continues(
            Some(19.0),
            Some(value::Value::from(10)),
            Some(value::Value::from(20)),
            newest
        ));
        assert!(rule().continues(Some(50.0), Some(value::Value::from(10)), None, newest));
        assert!(!rule().continues(
            Some(20.0),
            Some(value::Value::from(10)),
            Some(value::Value::from(20)),
            newest
        ));
        let never =
            plunge::Plunge::new(ratio::Ratio::new(1, 4).unwrap(), settings::Plunging::Never);
        assert!(!never.continues(
            Some(11.0),
            Some(value::Value::from(10)),
            Some(value::Value::from(20)),
            newest
        ));
    }
}

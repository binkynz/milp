//! Exhaustive and randomized checks of the hold and split state machine.
//!
//! The model drives the production [`HoldValidity`] next to an oracle that remembers, for every
//! guard, the full set of premises it was derived from. The oracle decides by definition which
//! transitions are legal and which guards are valid; the machine only keeps the deepest hold and
//! node and has to agree in every reachable state.

#![cfg(feature = "bigint")]
#![expect(
    clippy::unwrap_used,
    reason = "helpers of a test fail by panicking, like the tests themselves"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};

use milp_core::coord::NodeId;
use milp_core::space::hold::{Hold, HoldId};
use milp_core::space::validity::{HoldValidity, Premise, ValidityGuard};
use milp_core::space::{Error, LevelId};
use milp_exact::Rational;
use proptest::prelude::*;
use stateright::{Checker, Model, Property};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HoldRecord {
    level: u32,
    limit: i64,
    is_released: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct NodeRecord {
    parent: Option<NodeId>,
    is_withdrawn: bool,
}

/// Guard with everything it was derived from; the root is not a premise.
#[derive(Clone, Debug)]
struct Claim {
    guard: ValidityGuard,
    holds: BTreeSet<HoldId>,
    nodes: BTreeSet<NodeId>,
    has_symmetry: bool,
}

impl PartialEq for Claim {
    fn eq(&self, other: &Claim) -> bool {
        self.guard.hold() == other.guard.hold()
            && self.guard.node() == other.guard.node()
            && self.guard.is_symmetry_dependent() == other.guard.is_symmetry_dependent()
            && self.holds == other.holds
            && self.nodes == other.nodes
            && self.has_symmetry == other.has_symmetry
    }
}

impl Eq for Claim {}

impl Hash for Claim {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.guard.hold().hash(state);
        self.guard.node().hash(state);
        self.guard.is_symmetry_dependent().hash(state);
        self.holds.hash(state);
        self.nodes.hash(state);
        self.has_symmetry.hash(state);
    }
}

/// Machine, oracle, and the first broken transition rule.
#[derive(Clone, Debug)]
struct State {
    machine: HoldValidity,
    holds: BTreeMap<HoldId, HoldRecord>,
    nodes: BTreeMap<NodeId, NodeRecord>,
    claims: Vec<Claim>,
    history: Vec<Action>,
    violation: Option<&'static str>,
}

impl PartialEq for State {
    fn eq(&self, other: &State) -> bool {
        self.machine == other.machine
            && self.holds == other.holds
            && self.nodes == other.nodes
            && self.claims == other.claims
            && self.violation == other.violation
    }
}

impl Eq for State {}

impl Hash for State {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.machine.hash(state);
        self.holds.hash(state);
        self.nodes.hash(state);
        self.claims.hash(state);
        self.violation.hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Action {
    Hold { level: u32 },
    Tighten { hold: HoldId, limit: i64 },
    Release(HoldId),
    Split { parent: NodeId, child: NodeId },
    Invalidate(NodeId),
    Mint(Premise),
    Join { first: usize, second: usize },
}

/// Bounds of the explored space. Identifiers one past each bound are tried too and must be refused.
struct Bounds {
    level_count: u32,
    hold_count: u32,
    node_count: u64,
    claim_capacity: usize,
}

const FIRST_LIMIT: i64 = 2;

impl State {
    fn new() -> State {
        let root = NodeRecord {
            parent: None,
            is_withdrawn: false,
        };
        State {
            machine: HoldValidity::new(),
            holds: BTreeMap::new(),
            nodes: BTreeMap::from([(NodeId::ROOT, root)]),
            claims: Vec::new(),
            history: Vec::new(),
            violation: None,
        }
    }

    fn is_held(&self, hold: HoldId) -> bool {
        self.holds
            .get(&hold)
            .is_some_and(|record| !record.is_released)
    }

    /// Nodes from `node` up to the root, empty for an unknown node.
    fn path(&self, node: NodeId) -> Vec<NodeId> {
        let mut path = Vec::new();
        let mut next = Some(node);
        while let Some(node) = next {
            let Some(record) = self.nodes.get(&node) else {
                break;
            };
            path.push(node);
            next = record.parent;
        }
        path
    }

    fn is_live(&self, node: NodeId) -> bool {
        let path = self.path(node);
        !path.is_empty()
            && path.iter().all(|node| {
                self.nodes
                    .get(node)
                    .is_some_and(|record| !record.is_withdrawn)
            })
    }

    /// Whether every premise of a claim is in force.
    fn is_valid(&self, claim: &Claim) -> bool {
        claim.holds.iter().all(|&hold| self.is_held(hold))
            && claim.nodes.iter().all(|&node| self.is_live(node))
    }

    /// Whether a claim may be used at `node`: all its premises are met there.
    fn is_valid_at(&self, claim: &Claim, node: NodeId) -> bool {
        let path = self.path(node);
        self.is_valid(claim)
            && self.is_live(node)
            && claim.nodes.iter().all(|premise| path.contains(premise))
    }

    /// Decides by definition whether the machine has to accept `action`.
    fn is_legal(&self, action: Action) -> bool {
        match action {
            Action::Hold { level } => self
                .holds
                .values()
                .all(|record| record.is_released || record.level < level),
            Action::Tighten { hold, limit } => {
                self.is_held(hold)
                    && self
                        .holds
                        .get(&hold)
                        .is_some_and(|record| limit <= record.limit)
            }
            Action::Release(hold) | Action::Mint(Premise::Hold(hold)) => self.is_held(hold),
            Action::Split { parent, child } => {
                self.is_live(parent) && !self.nodes.contains_key(&child)
            }
            Action::Invalidate(node) => node != NodeId::ROOT && self.nodes.contains_key(&node),
            Action::Mint(Premise::Node(node)) => self.is_live(node),
            Action::Mint(Premise::Model | Premise::Symmetry) => true,
            Action::Join { first, second } => {
                let (Some(first), Some(second)) = (self.claims.get(first), self.claims.get(second))
                else {
                    return false;
                };
                // Some node has to lie below all nodes of both claims.
                self.is_valid(first)
                    && self.is_valid(second)
                    && self.nodes.keys().any(|&node| {
                        self.is_valid_at(first, node) && self.is_valid_at(second, node)
                    })
            }
        }
    }

    /// Applies an accepted action to the oracle.
    fn record(&mut self, action: Action, outcome: Outcome) {
        match (action, outcome) {
            (Action::Hold { level }, Outcome::Placed(hold)) => {
                let record = HoldRecord {
                    level,
                    limit: FIRST_LIMIT,
                    is_released: false,
                };
                if self.holds.insert(hold, record).is_some() {
                    self.violation.get_or_insert("a hold identifier was reused");
                }
            }
            (Action::Tighten { hold, limit }, _) => {
                self.holds.get_mut(&hold).unwrap().limit = limit;
            }
            (Action::Release(hold), _) => {
                let level = self.holds.get(&hold).unwrap().level;
                // Later levels were optimized under this hold, so they lose their meaning with it.
                for record in self.holds.values_mut() {
                    record.is_released |= record.level >= level;
                }
            }
            (Action::Split { parent, child }, _) => {
                let record = NodeRecord {
                    parent: Some(parent),
                    is_withdrawn: false,
                };
                self.nodes.insert(child, record);
            }
            (Action::Invalidate(node), _) => {
                self.nodes.get_mut(&node).unwrap().is_withdrawn = true;
            }
            (Action::Mint(premise), Outcome::Issued(guard)) => {
                let mut claim = Claim {
                    guard,
                    holds: BTreeSet::new(),
                    nodes: BTreeSet::new(),
                    has_symmetry: premise == Premise::Symmetry,
                };
                match premise {
                    Premise::Hold(hold) => {
                        claim.holds.insert(hold);
                    }
                    Premise::Node(node) if node != NodeId::ROOT => {
                        claim.nodes.insert(node);
                    }
                    Premise::Model | Premise::Node(_) | Premise::Symmetry => {}
                }
                self.claims.push(claim);
            }
            (Action::Join { first, second }, Outcome::Issued(guard)) => {
                let second = self.claims.get(second).unwrap().clone();
                // The result takes the place of its first operand, which keeps the space small;
                // paths that do not join keep the operand under observation.
                let claim = self.claims.get_mut(first).unwrap();
                claim.guard = guard;
                claim.holds.extend(second.holds);
                claim.nodes.extend(second.nodes);
                claim.has_symmetry |= second.has_symmetry;
            }
            _ => {
                self.violation
                    .get_or_insert("an action had the wrong outcome");
            }
        }
    }

    fn rebuild(&self) -> (HoldValidity, Vec<Claim>) {
        let mut machine = HoldValidity::new();
        let mut claims: Vec<Claim> = Vec::new();
        for &action in &self.history {
            let outcome = drive(&mut machine, &claims, action).unwrap();
            match (action, outcome) {
                (Action::Mint(premise), Outcome::Issued(guard)) => {
                    claims.push(Claim {
                        guard,
                        holds: BTreeSet::new(),
                        nodes: BTreeSet::new(),
                        has_symmetry: premise == Premise::Symmetry,
                    });
                }
                (Action::Join { first, .. }, Outcome::Issued(guard)) => {
                    claims.get_mut(first).unwrap().guard = guard;
                }
                _ => {}
            }
        }
        (machine, claims)
    }

    fn step(&self, action: Action) -> State {
        let (mut next_machine, mut next_claims) = self.rebuild();
        let (mut repeated_machine, repeated_claims) = self.rebuild();
        let outcome = drive(&mut next_machine, &next_claims, action);
        let repeat_outcome = drive(&mut repeated_machine, &repeated_claims, action);

        let mut next = self.clone();
        next.machine = next_machine;
        if !same_outcome(&repeat_outcome, &outcome) || repeated_machine != next.machine {
            next.violation
                .get_or_insert("a transition is not deterministic");
        }
        if outcome.is_ok() != self.is_legal(action) {
            next.violation
                .get_or_insert("the machine and the oracle disagree on a transition");
            return next;
        }
        for (claim, rebuilt) in next.claims.iter_mut().zip(next_claims.drain(..)) {
            claim.guard = rebuilt.guard;
        }
        match outcome {
            Ok(outcome) => {
                next.record(action, outcome);
                next.history.push(action);
            }
            Err(_) if next.machine != self.machine => {
                next.violation
                    .get_or_insert("a refused transition changed the state");
            }
            Err(_) => {}
        }
        let (before_machine, before_claims) = self.rebuild();
        let is_revived = before_claims
            .iter()
            .zip(&next.claims)
            .any(|(before, after)| {
                !before_machine.is_valid(&before.guard) && next.machine.is_valid(&after.guard)
            });
        if is_revived {
            next.violation
                .get_or_insert("an expired guard became valid again");
        }
        next
    }

    fn guards_match_their_premises(&self) -> bool {
        self.claims.iter().all(|claim| {
            let guard = &claim.guard;
            let has_no_premise =
                claim.holds.is_empty() && claim.nodes.is_empty() && !claim.has_symmetry;
            self.machine.is_valid(guard) == self.is_valid(claim)
                && self.machine.check(guard).is_ok() == self.is_valid(claim)
                && guard.is_symmetry_dependent() == claim.has_symmetry
                && guard.is_global() == has_no_premise
                && self.nodes.keys().all(|&node| {
                    self.machine.is_valid_at(guard, node) == self.is_valid_at(claim, node)
                })
        })
    }

    fn holds_match(&self) -> bool {
        let expected = self
            .holds
            .iter()
            .filter(|(_, record)| !record.is_released)
            .map(|(&id, record)| (id, record.level, Rational::from(record.limit)));
        self.machine
            .holds()
            .map(|(id, hold)| (id, hold.level.get(), hold.limit.clone()))
            .eq(expected)
    }
}

/// Compares outcomes ignoring machine instance IDs, which differ across rebuilt machines.
fn same_outcome(left: &Result<Outcome, Error>, right: &Result<Outcome, Error>) -> bool {
    match (left, right) {
        (Ok(Outcome::Done), Ok(Outcome::Done)) => true,
        (Ok(Outcome::Placed(a)), Ok(Outcome::Placed(b))) => a == b,
        (Ok(Outcome::Issued(a)), Ok(Outcome::Issued(b))) => {
            a.hold() == b.hold()
                && a.node() == b.node()
                && a.is_symmetry_dependent() == b.is_symmetry_dependent()
        }
        (Err(a), Err(b)) => a == b,
        _ => false,
    }
}

/// What an accepted action returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Done,
    Placed(HoldId),
    Issued(ValidityGuard),
}

fn drive(machine: &mut HoldValidity, claims: &[Claim], action: Action) -> Result<Outcome, Error> {
    match action {
        Action::Hold { level } => machine
            .hold(Hold {
                level: LevelId::new(level),
                limit: Rational::from(FIRST_LIMIT),
            })
            .map(Outcome::Placed),
        Action::Tighten { hold, limit } => machine
            .tighten(hold, Rational::from(limit))
            .map(|()| Outcome::Done),
        Action::Release(hold) => machine.release(hold).map(|()| Outcome::Done),
        Action::Split { parent, child } => machine.split(parent, child).map(|()| Outcome::Done),
        Action::Invalidate(node) => machine.invalidate(node).map(|()| Outcome::Done),
        Action::Mint(premise) => machine.mint(premise).map(Outcome::Issued),
        Action::Join { first, second } => {
            let guard = |index: usize| &claims.get(index).unwrap().guard;
            machine
                .join(guard(first), guard(second))
                .map(Outcome::Issued)
        }
    }
}

impl Model for Bounds {
    type State = State;
    type Action = Action;

    fn init_states(&self) -> Vec<State> {
        vec![State::new()]
    }

    fn actions(&self, state: &State, actions: &mut Vec<Action>) {
        let holds = || (0..=self.hold_count).map(HoldId::new);
        let nodes = || (0..=self.node_count).map(NodeId::new);
        if state.holds.len() < usize::try_from(self.hold_count).unwrap() {
            actions.extend((0..self.level_count).map(|level| Action::Hold { level }));
        }
        for hold in holds() {
            actions.push(Action::Release(hold));
            actions.extend([1, 3].map(|limit| Action::Tighten { hold, limit }));
        }
        for parent in nodes() {
            actions.push(Action::Invalidate(parent));
            let children = (0..self.node_count).map(NodeId::new);
            actions.extend(children.map(|child| Action::Split { parent, child }));
        }
        if state.claims.len() < self.claim_capacity {
            actions.extend([Premise::Model, Premise::Symmetry].map(Action::Mint));
            actions.extend(holds().map(|hold| Action::Mint(Premise::Hold(hold))));
            actions.extend(nodes().map(|node| Action::Mint(Premise::Node(node))));
        }
        for first in 0..state.claims.len() {
            let seconds = 0..state.claims.len();
            actions.extend(seconds.map(|second| Action::Join { first, second }));
        }
    }

    fn next_state(&self, last: &State, action: Action) -> Option<State> {
        Some(last.step(action))
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::always("transitions follow the rules", |_, state: &State| {
                state.violation.is_none()
            }),
            Property::always("guards match their premises", |_, state: &State| {
                state.guards_match_their_premises()
            }),
            Property::always("holds in force match", |_, state: &State| {
                state.holds_match()
            }),
            Property::sometimes("a joined guard expires", |_, state: &State| {
                let is_joined = |claim: &Claim| claim.holds.len() + claim.nodes.len() > 1;
                let mut claims = state.claims.iter();
                claims.any(|claim| is_joined(claim) && !state.machine.is_valid(&claim.guard))
            }),
            Property::sometimes("a guard outlives another", |_, state: &State| {
                let is_scoped = |claim: &&Claim| !claim.guard.is_global();
                let mut validity = state
                    .claims
                    .iter()
                    .filter(is_scoped)
                    .map(|claim| state.machine.is_valid(&claim.guard));
                validity.clone().any(|is_valid| is_valid) && validity.any(|is_valid| !is_valid)
            }),
        ]
    }
}

fn explore(bounds: Bounds) -> usize {
    let checker = bounds.checker().threads(1).spawn_bfs().join();
    checker.assert_properties();
    checker.unique_state_count()
}

#[test]
fn hold_transitions_are_sound() {
    let count = explore(Bounds {
        level_count: 2,
        hold_count: 3,
        node_count: 2,
        claim_capacity: 2,
    });
    assert!(count > 1_000, "only {count} states");
}

#[test]
fn node_transitions_are_sound() {
    let count = explore(Bounds {
        level_count: 1,
        hold_count: 1,
        node_count: 4,
        claim_capacity: 2,
    });
    assert!(count > 1_000, "only {count} states");
}

#[test]
fn joins_of_joins_are_sound() {
    let count = explore(Bounds {
        level_count: 2,
        hold_count: 2,
        node_count: 2,
        claim_capacity: 3,
    });
    assert!(count > 1_000, "only {count} states");
}

proptest! {
    /// Long random walks over a space too large to exhaust.
    #[test]
    fn random_walks_are_sound(
        choices in prop::collection::vec(any::<prop::sample::Index>(), 0..120),
    ) {
        let bounds = Bounds { level_count: 5, hold_count: 12, node_count: 16, claim_capacity: 24 };
        let mut state = State::new();
        for choice in choices {
            let mut actions = Vec::new();
            bounds.actions(&state, &mut actions);
            // Mostly legal steps, so that walks get somewhere; refusals are covered as well.
            let legal: Vec<_> = actions.iter().copied().filter(|&a| state.is_legal(a)).collect();
            let pool = if choice.index(8) == 0 { &actions } else { &legal };
            state = state.step(*choice.get(pool));
            prop_assert_eq!(state.violation, None);
            prop_assert!(state.guards_match_their_premises());
            prop_assert!(state.holds_match());
        }
    }
}

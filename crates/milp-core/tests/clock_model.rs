use milp_core::clock::{
    BudgetCap, ClockStack, CounterFamily, FamilyWeights, Ops, StopCap, Work, WorkMark,
};
use stateright::{Checker, Model, Property};

fn unit_weights() -> FamilyWeights {
    FamilyWeights::new([1; CounterFamily::COUNT])
}

fn effective_deadline_matches(stack: &ClockStack) -> bool {
    let expected = match (
        stack.current_budget_deadline(),
        stack.current_stop_deadline(),
    ) {
        (Some(b), Some(s)) => Some(b.min(s)),
        (b, s) => b.or(s),
    };
    stack.current_effective_deadline() == expected
        && stack.is_expired() == expected.is_some_and(|d| stack.now() >= d)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PrefixState {
    s1: ClockStack,
    s2: ClockStack,
    violation: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PrefixAction {
    Charge(u64),
    RecordNode,
    PushBudget(u64),
    PushStop(u64),
    Pop,
}

struct PrefixAndInheritanceModel {
    stop_l1: u64,
    stop_l2: u64,
    max_work: u64,
    max_depth: usize,
}

impl Model for PrefixAndInheritanceModel {
    type State = PrefixState;
    type Action = PrefixAction;

    fn init_states(&self) -> Vec<Self::State> {
        let mut s1 = ClockStack::new();
        let mut s2 = ClockStack::new();
        let _ = s1.push_frame(None, Some(StopCap::new(Work::new(self.stop_l1))));
        let _ = s2.push_frame(None, Some(StopCap::new(Work::new(self.stop_l2))));
        vec![PrefixState {
            s1,
            s2,
            violation: None,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if state.s1.now().get() < self.max_work {
            actions.push(PrefixAction::Charge(1));
            actions.push(PrefixAction::Charge(2));
            actions.push(PrefixAction::RecordNode);
        }
        if state.s1.depth() < self.max_depth {
            actions.push(PrefixAction::PushBudget(2));
            actions.push(PrefixAction::PushBudget(5));
            actions.push(PrefixAction::PushStop(3));
        }
        if state.s1.depth() > 1 {
            actions.push(PrefixAction::Pop);
        }
    }

    fn next_state(&self, last: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last.clone();
        let prev_now = last.s1.now();
        let prev_budget = last.s1.current_budget_deadline();
        let prev_stop = last.s1.current_stop_deadline();
        let weights = unit_weights();

        match action {
            PrefixAction::Charge(delta) => {
                next.s1.charge(Work::new(delta));
                next.s2.charge(Work::new(delta));
                if next.s1.now() < prev_now {
                    next.violation.get_or_insert("non-monotonic charge");
                }
            }
            PrefixAction::RecordNode => {
                let _ = next.s1.record(weights, CounterFamily::Node, Ops::new(1));
                let _ = next.s2.record(weights, CounterFamily::Node, Ops::new(1));
                if next.s1.now() < prev_now {
                    next.violation.get_or_insert("non-monotonic record");
                }
            }
            PrefixAction::PushBudget(cap) => {
                let _ = next
                    .s1
                    .push_frame(Some(BudgetCap::new(Work::new(cap))), None);
                let _ = next
                    .s2
                    .push_frame(Some(BudgetCap::new(Work::new(cap))), None);
                let bound = prev_now.saturating_add(Work::new(cap));
                let ok = match next.s1.current_budget_deadline() {
                    Some(nb) => nb <= bound && prev_budget.is_none_or(|pb| nb <= pb),
                    None => false,
                };
                if !ok || next.s1.current_stop_deadline() != prev_stop {
                    next.violation.get_or_insert("budget deadline inheritance");
                }
            }
            PrefixAction::PushStop(cap) => {
                let _ = next.s1.push_frame(None, Some(StopCap::new(Work::new(cap))));
                let _ = next.s2.push_frame(None, Some(StopCap::new(Work::new(cap))));
                let bound = prev_now.saturating_add(Work::new(cap));
                let ok = match next.s1.current_stop_deadline() {
                    Some(ns) => ns <= bound && prev_stop.is_none_or(|ps| ns <= ps),
                    None => false,
                };
                if !ok || next.s1.current_budget_deadline() != prev_budget {
                    next.violation.get_or_insert("stop deadline inheritance");
                }
            }
            PrefixAction::Pop => {
                let target = next.s1.depth().saturating_sub(1);
                next.s1.pop_to(target);
                next.s2.pop_to(target);
            }
        }

        if !effective_deadline_matches(&next.s1) || !effective_deadline_matches(&next.s2) {
            next.violation.get_or_insert("effective deadline mismatch");
        }
        if next.s1.now() < WorkMark::new(self.stop_l1) {
            let prefix_eq = next.s1.view().now() == next.s2.view().now()
                && next.s1.view().stats() == next.s2.view().stats()
                && next.s1.current_budget_deadline() == next.s2.current_budget_deadline()
                && next.s1.current_budget_remaining() == next.s2.current_budget_remaining()
                && next.s1.is_expired() == next.s2.is_expired();
            if !prefix_eq {
                next.violation.get_or_insert("prefix invariance before L1");
            }
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![Property::always(
            "prefix invariance, monotonicity, and deadline inheritance",
            |_, s: &PrefixState| s.violation.is_none(),
        )]
    }

    fn format_step(&self, _last: &Self::State, action: Self::Action) -> Option<String> {
        Some(format!("{action:?}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DummyState {
    stack: ClockStack,
    saved: Vec<ClockStack>,
    violation: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DummyAction {
    Charge(u64),
    RecordCut,
    PushBudget(u64),
    PushStop(u64),
    Pop,
    EnterDummy,
    ExitDummy,
}

struct DummyIsolationModel;

impl Model for DummyIsolationModel {
    type State = DummyState;
    type Action = DummyAction;

    fn init_states(&self) -> Vec<Self::State> {
        let mut s_empty = ClockStack::new();
        let mut s_charged = ClockStack::new();
        s_charged.charge(Work::new(3));
        let _ = s_charged.record(unit_weights(), CounterFamily::Node, Ops::new(2));

        let mut s_framed = ClockStack::new();
        let _ = s_framed.push_frame(
            Some(BudgetCap::new(Work::new(5))),
            Some(StopCap::new(Work::new(4))),
        );
        s_framed.charge(Work::new(2));

        let mut states = Vec::new();
        for mut stack in [s_empty, s_charged, s_framed] {
            let saved = vec![stack.clone()];
            let _ = stack.enter_dummy_lane();
            states.push(DummyState {
                stack,
                saved,
                violation: None,
            });
        }
        // Also ensure empty initial state has clean dummy depth check.
        s_empty = ClockStack::new();
        let _ = s_empty.push_frame(Some(BudgetCap::new(Work::new(10))), None);
        let saved = vec![s_empty.clone()];
        let _ = s_empty.enter_dummy_lane();
        states.push(DummyState {
            stack: s_empty,
            saved,
            violation: None,
        });
        states
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if !state.stack.is_in_dummy() {
            return;
        }
        if state.stack.now().get() < 2 {
            actions.push(DummyAction::Charge(1));
            actions.push(DummyAction::RecordCut);
        }
        if state.stack.depth() < 2 {
            actions.push(DummyAction::PushBudget(2));
            actions.push(DummyAction::PushStop(1));
        }
        if state.stack.depth() > 0 {
            actions.push(DummyAction::Pop);
        }
        if state.stack.dummy_depth() < 2 {
            actions.push(DummyAction::EnterDummy);
        }
        actions.push(DummyAction::ExitDummy);
    }

    fn next_state(&self, last: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last.clone();
        match action {
            DummyAction::Charge(delta) => next.stack.charge(Work::new(delta)),
            DummyAction::RecordCut => {
                let _ = next
                    .stack
                    .record(unit_weights(), CounterFamily::Cut, Ops::new(1));
            }
            DummyAction::PushBudget(cap) => {
                let _ = next
                    .stack
                    .push_frame(Some(BudgetCap::new(Work::new(cap))), None);
            }
            DummyAction::PushStop(cap) => {
                let _ = next
                    .stack
                    .push_frame(None, Some(StopCap::new(Work::new(cap))));
            }
            DummyAction::Pop => {
                let target = next.stack.depth().saturating_sub(1);
                next.stack.pop_to(target);
            }
            DummyAction::EnterDummy => {
                next.saved.push(next.stack.clone());
                let _ = next.stack.enter_dummy_lane();
            }
            DummyAction::ExitDummy => {
                let target = next.stack.dummy_depth().saturating_sub(1);
                next.stack.exit_dummy_to(target);
                match next.saved.pop() {
                    Some(expected) if next.stack == expected => {}
                    _ => {
                        next.violation.get_or_insert("dummy lane isolation broken");
                    }
                }
            }
        }
        if !effective_deadline_matches(&next.stack) {
            next.violation.get_or_insert("effective deadline mismatch");
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![Property::always(
            "dummy guard restores enclosing lane bit-for-bit",
            |_, s: &DummyState| s.violation.is_none(),
        )]
    }

    fn format_step(&self, _last: &Self::State, action: Self::Action) -> Option<String> {
        Some(format!("{action:?}"))
    }
}

#[test]
fn stateright_verifies_prefix_invariance_monotonicity_and_inheritance() {
    for (stop_l1, stop_l2) in [(2, 5), (3, 6)] {
        let model = PrefixAndInheritanceModel {
            stop_l1,
            stop_l2,
            max_work: stop_l1 + 2,
            max_depth: 3,
        };
        let checker = model.checker().threads(1).spawn_bfs().join();
        checker.assert_properties();
        assert!(checker.unique_state_count() > 50);
    }
}

#[test]
fn stateright_verifies_nested_dummy_guard_isolation() {
    let checker = DummyIsolationModel.checker().threads(1).spawn_bfs().join();
    checker.assert_properties();
    assert!(checker.unique_state_count() > 50);
}

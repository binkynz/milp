use std::hash::{Hash, Hasher};

use milp_core::clock::{
    BudgetCap, BudgetGuard, ClockStack, ClockView, CounterFamily, DummyGuard, FamilyWeights, Ops,
    StopCap, StopGuard, Work, WorkMark,
};
use stateright::{Checker, Model, Property};

fn unit_weights() -> FamilyWeights {
    FamilyWeights::new([1; CounterFamily::COUNT])
}

/// Abstract scope interface driving [`ClockStack`] exclusively through public RAII guards.
trait Scope {
    fn view(&self) -> ClockView<'_>;
    fn charge(&mut self, delta: Work);
    fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work;
    fn is_expired(&self) -> bool;
    fn budget_remaining(&self) -> Option<Work>;
    fn with_budget(&mut self, cap: BudgetCap, f: &mut dyn FnMut(&mut dyn Scope));
    fn with_stop(&mut self, cap: StopCap, f: &mut dyn FnMut(&mut dyn Scope));
    fn with_dummy(&mut self, f: &mut dyn FnMut(&mut dyn Scope));
}

impl Scope for ClockStack {
    fn view(&self) -> ClockView<'_> {
        ClockStack::view(self)
    }
    fn charge(&mut self, delta: Work) {
        ClockStack::charge(self, delta);
    }
    fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        ClockStack::record(self, weights, family, ops)
    }
    fn is_expired(&self) -> bool {
        ClockStack::is_expired(self)
    }
    fn budget_remaining(&self) -> Option<Work> {
        self.current_budget_remaining()
    }
    fn with_budget(&mut self, cap: BudgetCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_budget(cap);
        f(&mut guard);
    }
    fn with_stop(&mut self, cap: StopCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_stop(cap);
        f(&mut guard);
    }
    fn with_dummy(&mut self, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.enter_dummy();
        f(&mut guard);
    }
}

impl Scope for BudgetGuard<'_> {
    fn view(&self) -> ClockView<'_> {
        BudgetGuard::view(self)
    }
    fn charge(&mut self, delta: Work) {
        BudgetGuard::charge(self, delta);
    }
    fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        BudgetGuard::record(self, weights, family, ops)
    }
    fn is_expired(&self) -> bool {
        BudgetGuard::is_expired(self)
    }
    fn budget_remaining(&self) -> Option<Work> {
        Some(self.remaining())
    }
    fn with_budget(&mut self, cap: BudgetCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_budget(cap);
        f(&mut guard);
    }
    fn with_stop(&mut self, cap: StopCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_stop(cap);
        f(&mut guard);
    }
    fn with_dummy(&mut self, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.enter_dummy();
        f(&mut guard);
    }
}

impl Scope for StopGuard<'_> {
    fn view(&self) -> ClockView<'_> {
        StopGuard::view(self)
    }
    fn charge(&mut self, delta: Work) {
        StopGuard::charge(self, delta);
    }
    fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        StopGuard::record(self, weights, family, ops)
    }
    fn is_expired(&self) -> bool {
        self.is_stopped()
    }
    fn budget_remaining(&self) -> Option<Work> {
        None
    }
    fn with_budget(&mut self, cap: BudgetCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_budget(cap);
        f(&mut guard);
    }
    fn with_stop(&mut self, cap: StopCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_stop(cap);
        f(&mut guard);
    }
    fn with_dummy(&mut self, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.enter_dummy();
        f(&mut guard);
    }
}

impl Scope for DummyGuard<'_> {
    fn view(&self) -> ClockView<'_> {
        DummyGuard::view(self)
    }
    fn charge(&mut self, delta: Work) {
        DummyGuard::charge(self, delta);
    }
    fn record(&mut self, weights: FamilyWeights, family: CounterFamily, ops: Ops) -> Work {
        DummyGuard::record(self, weights, family, ops)
    }
    fn is_expired(&self) -> bool {
        false
    }
    fn budget_remaining(&self) -> Option<Work> {
        None
    }
    fn with_budget(&mut self, cap: BudgetCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_budget(cap);
        f(&mut guard);
    }
    fn with_stop(&mut self, cap: StopCap, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.push_stop(cap);
        f(&mut guard);
    }
    fn with_dummy(&mut self, f: &mut dyn FnMut(&mut dyn Scope)) {
        let mut guard = self.enter_dummy();
        f(&mut guard);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PrefixAction {
    Charge(u64),
    RecordNode,
    PushBudget(u64),
    PushStop(u64),
    Pop,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FrameSummary {
    budget: Option<WorkMark>,
    stop: Option<WorkMark>,
}

#[derive(Clone, Debug)]
struct PrefixState {
    now: WorkMark,
    node_ops: Ops,
    frames: Vec<FrameSummary>,
    violation: Option<&'static str>,
    history: Vec<PrefixAction>,
}

impl PartialEq for PrefixState {
    fn eq(&self, other: &PrefixState) -> bool {
        self.now == other.now
            && self.node_ops == other.node_ops
            && self.frames == other.frames
            && self.violation == other.violation
    }
}

impl Eq for PrefixState {}

impl Hash for PrefixState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.now.hash(state);
        self.node_ops.hash(state);
        self.frames.hash(state);
        self.violation.hash(state);
    }
}

#[derive(Clone, Copy)]
struct PrefixSnapshot {
    now: WorkMark,
    node_ops: Ops,
    budget_remaining: Option<Work>,
    is_expired: bool,
}

fn replay_prefix(
    scope: &mut dyn Scope,
    actions: &[PrefixAction],
    depth: usize,
    out: &mut Option<PrefixSnapshot>,
) -> usize {
    let mut i = 0;
    while i < actions.len() {
        let Some(&action) = actions.get(i) else {
            break;
        };
        i += 1;
        match action {
            PrefixAction::Charge(delta) => scope.charge(Work::new(delta)),
            PrefixAction::RecordNode => {
                let _ = scope.record(unit_weights(), CounterFamily::Node, Ops::new(1));
            }
            PrefixAction::PushBudget(cap) => {
                let mut consumed = 0;
                scope.with_budget(BudgetCap::new(Work::new(cap)), &mut |child| {
                    consumed =
                        replay_prefix(child, actions.get(i..).unwrap_or(&[]), depth + 1, out);
                });
                i += consumed;
            }
            PrefixAction::PushStop(cap) => {
                let mut consumed = 0;
                scope.with_stop(StopCap::new(Work::new(cap)), &mut |child| {
                    consumed =
                        replay_prefix(child, actions.get(i..).unwrap_or(&[]), depth + 1, out);
                });
                i += consumed;
            }
            PrefixAction::Pop => {
                if depth > 0 {
                    return i;
                }
            }
        }
    }
    if out.is_none() {
        *out = Some(PrefixSnapshot {
            now: scope.view().now(),
            node_ops: scope.view().ops(CounterFamily::Node),
            budget_remaining: scope.budget_remaining(),
            is_expired: scope.is_expired(),
        });
    }
    i
}

fn run_prefix(stop_root: u64, history: &[PrefixAction]) -> PrefixSnapshot {
    let mut stack = ClockStack::new();
    let mut snap = None;
    Scope::with_stop(
        &mut stack,
        StopCap::new(Work::new(stop_root)),
        &mut |child| {
            let _ = replay_prefix(child, history, 0, &mut snap);
        },
    );
    snap.unwrap_or(PrefixSnapshot {
        now: WorkMark::ZERO,
        node_ops: Ops::ZERO,
        budget_remaining: None,
        is_expired: false,
    })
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
        vec![PrefixState {
            now: WorkMark::ZERO,
            node_ops: Ops::ZERO,
            frames: vec![FrameSummary {
                budget: None,
                stop: Some(WorkMark::new(self.stop_l1)),
            }],
            violation: None,
            history: Vec::new(),
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if state.now.get() < self.max_work {
            actions.push(PrefixAction::Charge(1));
            actions.push(PrefixAction::Charge(2));
            actions.push(PrefixAction::RecordNode);
        }
        if state.frames.len() < self.max_depth {
            actions.push(PrefixAction::PushBudget(2));
            actions.push(PrefixAction::PushBudget(5));
            actions.push(PrefixAction::PushStop(3));
        }
        if state.frames.len() > 1 {
            actions.push(PrefixAction::Pop);
        }
    }

    fn next_state(&self, last: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last.clone();
        next.history.push(action);
        let prev_frame = last.frames.last().cloned().unwrap_or(FrameSummary {
            budget: None,
            stop: None,
        });
        match action {
            PrefixAction::Charge(delta) => next.now = next.now.saturating_add(Work::new(delta)),
            PrefixAction::RecordNode => {
                next.now = next.now.saturating_add(Work::new(1));
                next.node_ops = next.node_ops.saturating_add(Ops::new(1));
            }
            PrefixAction::PushBudget(cap) => {
                let own = last.now.saturating_add(Work::new(cap));
                let budget = Some(prev_frame.budget.map_or(own, |prev| prev.min(own)));
                next.frames.push(FrameSummary {
                    budget,
                    stop: prev_frame.stop,
                });
            }
            PrefixAction::PushStop(cap) => {
                let own = last.now.saturating_add(Work::new(cap));
                let stop = Some(prev_frame.stop.map_or(own, |prev| prev.min(own)));
                next.frames.push(FrameSummary {
                    budget: prev_frame.budget,
                    stop,
                });
            }
            PrefixAction::Pop => {
                let _ = next.frames.pop();
            }
        }

        let s1 = run_prefix(self.stop_l1, &next.history);
        let s2 = run_prefix(self.stop_l2, &next.history);
        if s1.now < last.now {
            next.violation.get_or_insert("non-monotonic advance");
        }
        let cur = next.frames.last().cloned().unwrap_or(FrameSummary {
            budget: None,
            stop: None,
        });
        let eff1 = match (cur.budget, cur.stop) {
            (Some(b), Some(s)) => Some(b.min(s)),
            (b, s) => b.or(s),
        };
        if s1.now != next.now || s1.node_ops != next.node_ops {
            next.violation.get_or_insert("view mismatch");
        }
        if s1.is_expired != eff1.is_some_and(|d| next.now >= d) {
            next.violation.get_or_insert("effective deadline mismatch");
        }
        if s1.now < WorkMark::new(self.stop_l1) {
            let prefix_eq = s1.now == s2.now
                && s1.node_ops == s2.node_ops
                && s1.budget_remaining == s2.budget_remaining
                && s1.is_expired == s2.is_expired;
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

#[derive(Clone, Debug)]
struct DummyState {
    dummy_depth: usize,
    frames: Vec<FrameSummary>,
    dummy_work: u64,
    cut_ops: Ops,
    violation: Option<&'static str>,
    history: Vec<DummyAction>,
}

impl PartialEq for DummyState {
    fn eq(&self, other: &DummyState) -> bool {
        self.dummy_depth == other.dummy_depth
            && self.frames == other.frames
            && self.dummy_work == other.dummy_work
            && self.cut_ops == other.cut_ops
            && self.violation == other.violation
    }
}

impl Eq for DummyState {}

impl Hash for DummyState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dummy_depth.hash(state);
        self.frames.hash(state);
        self.dummy_work.hash(state);
        self.cut_ops.hash(state);
        self.violation.hash(state);
    }
}

fn replay_dummy(
    scope: &mut dyn Scope,
    actions: &[DummyAction],
    in_dummy: bool,
    violation: &mut Option<&'static str>,
) -> usize {
    let mut i = 0;
    while i < actions.len() {
        let Some(&action) = actions.get(i) else {
            break;
        };
        i += 1;
        match action {
            DummyAction::Charge(delta) => scope.charge(Work::new(delta)),
            DummyAction::RecordCut => {
                let _ = scope.record(unit_weights(), CounterFamily::Cut, Ops::new(1));
            }
            DummyAction::PushBudget(cap) => {
                let mut consumed = 0;
                scope.with_budget(BudgetCap::new(Work::new(cap)), &mut |child| {
                    consumed =
                        replay_dummy(child, actions.get(i..).unwrap_or(&[]), in_dummy, violation);
                });
                i += consumed;
            }
            DummyAction::PushStop(cap) => {
                let mut consumed = 0;
                scope.with_stop(StopCap::new(Work::new(cap)), &mut |child| {
                    consumed =
                        replay_dummy(child, actions.get(i..).unwrap_or(&[]), in_dummy, violation);
                });
                i += consumed;
            }
            DummyAction::Pop => return i,
            DummyAction::EnterDummy => {
                let before_now = scope.view().now();
                let before_stats = *scope.view().stats();
                let mut consumed = 0;
                scope.with_dummy(&mut |child| {
                    consumed =
                        replay_dummy(child, actions.get(i..).unwrap_or(&[]), true, violation);
                });
                i += consumed;
                if scope.view().now() != before_now || *scope.view().stats() != before_stats {
                    violation.get_or_insert("dummy guard isolation broken");
                }
            }
            DummyAction::ExitDummy => {
                if in_dummy {
                    return i;
                }
            }
        }
    }
    i
}

struct DummyIsolationModel;

impl Model for DummyIsolationModel {
    type State = DummyState;
    type Action = DummyAction;

    fn init_states(&self) -> Vec<Self::State> {
        vec![DummyState {
            dummy_depth: 1,
            frames: Vec::new(),
            dummy_work: 0,
            cut_ops: Ops::ZERO,
            violation: None,
            history: vec![DummyAction::EnterDummy],
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if state.dummy_depth == 0 {
            return;
        }
        if state.dummy_work < 2 {
            actions.push(DummyAction::Charge(1));
            actions.push(DummyAction::RecordCut);
        }
        if state.frames.len() < 2 {
            actions.push(DummyAction::PushBudget(2));
            actions.push(DummyAction::PushStop(1));
        }
        if !state.frames.is_empty() {
            actions.push(DummyAction::Pop);
        }
        if state.dummy_depth < 2 {
            actions.push(DummyAction::EnterDummy);
        }
        actions.push(DummyAction::ExitDummy);
    }

    fn next_state(&self, last: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last.clone();
        next.history.push(action);
        match action {
            DummyAction::Charge(delta) => next.dummy_work = next.dummy_work.saturating_add(delta),
            DummyAction::RecordCut => {
                next.dummy_work = next.dummy_work.saturating_add(1);
                next.cut_ops = next.cut_ops.saturating_add(Ops::new(1));
            }
            DummyAction::PushBudget(cap) => next.frames.push(FrameSummary {
                budget: Some(WorkMark::new(next.dummy_work.saturating_add(cap))),
                stop: None,
            }),
            DummyAction::PushStop(cap) => next.frames.push(FrameSummary {
                budget: None,
                stop: Some(WorkMark::new(next.dummy_work.saturating_add(cap))),
            }),
            DummyAction::Pop => {
                let _ = next.frames.pop();
            }
            DummyAction::EnterDummy => next.dummy_depth += 1,
            DummyAction::ExitDummy => next.dummy_depth = next.dummy_depth.saturating_sub(1),
        }

        let mut stack = ClockStack::new();
        stack.charge(Work::new(3));
        let _ = stack.record(unit_weights(), CounterFamily::Node, Ops::new(2));
        let baseline = stack.clone();
        let mut violation = None;
        let _ = replay_dummy(&mut stack, &next.history, false, &mut violation);
        if next.dummy_depth == 0 && stack != baseline {
            violation.get_or_insert("enclosing lane not restored bit-for-bit");
        }
        next.violation = violation;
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

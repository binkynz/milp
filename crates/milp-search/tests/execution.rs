//! The execution a search runs on changes how long it takes, never what it does.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::{Arc, Barrier};
use std::thread;

use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::{domain, exec};
use milp_model::policy;
use milp_search as search;
use milp_search::SolveDriver as _;

#[derive(Default)]
struct Recorder(Vec<search::SearchEvent>);

impl search::SearchObserver for Recorder {
    fn on_event(&mut self, event: &search::SearchEvent) {
        self.0.push(event.clone());
    }
}

fn workers(count: u16) -> exec::WorkerCount {
    exec::WorkerCount::new(count).unwrap()
}

fn pool(threads: u16) -> exec::Execution {
    let config = exec::ThreadPoolConfig::new(workers(threads));

    exec::Execution::Pool {
        pool: exec::ThreadPool::new(config).unwrap(),
        workers: workers(threads),
    }
}

/// Equality rows over a sliding window of columns, met by a planted integer point: many pivots
/// and little fill, so its cold solve races.
fn staircase(rows: usize, columns: usize) -> problem::Problem {
    const PER_ROW: usize = 12;
    const WINDOW: usize = 100;

    let mut b = builder::Builder::new();
    let mut state = 12_345_u64;
    let mut draw = move |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % below
    };
    let columns: Vec<_> = (0..columns)
        .map(|_| {
            let column = column::Column::bounded(0, 20, column::Integrality::Continuous);
            (b.add_column(column.unwrap()).unwrap(), draw(21) as i64)
        })
        .collect();
    for row in 0..rows {
        let start = row * columns.len() / rows;
        let picked: BTreeMap<_, _> = (0..PER_ROW)
            .map(|_| {
                let at = (start + draw(WINDOW)) % columns.len();
                let &(id, value) = columns.get(at).unwrap();
                (id, (1 + draw(9) as i64, value))
            })
            .collect();
        let sum = picked.values().map(|&(coeff, value)| coeff * value).sum();
        b.add_linear_domain(
            picked
                .into_iter()
                .map(|(id, (coeff, _))| (id, coeff))
                .collect(),
            domain::Range::Equal(sum),
            constraint::Origin::Model(constraint::Tag::new(row as u32)),
        )
        .unwrap();
    }
    let cost: Vec<_> = columns
        .iter()
        .map(|&(id, _)| (id, 10 + draw(90) as i64))
        .collect();
    let hold = objective::HoldRule::exact();
    b.add_level(objective::Sense::Minimize, cost, 0_i64, hold)
        .unwrap();

    b.build().unwrap()
}

/// Two-row knapsack that takes a tree to close.
fn knapsack(items: i64) -> problem::Problem {
    let mut b = builder::Builder::new();
    let picks: Vec<_> = (0..items).map(|_| b.add_binary().unwrap()).collect();
    for row in 0..2 {
        let weigh = |at: i64| 20 + (at * at * 13 + at * (7 + row) + row) % 31;
        let total: i64 = (0..items).map(weigh).sum();
        b.add_linear_domain(
            picks
                .iter()
                .zip(0..)
                .map(|(&id, at)| (id, weigh(at)))
                .collect(),
            domain::Range::AtMost(total / 2),
            constraint::Origin::Model(constraint::Tag::new(row as u32)),
        )
        .unwrap();
    }
    let gain: Vec<_> = picks
        .iter()
        .zip(0..)
        .map(|(&id, at)| (id, 20 + (at * at * 17 + at * 5) % 29))
        .collect();
    let hold = objective::HoldRule::exact();
    b.add_level(objective::Sense::Maximize, gain, 0_i64, hold)
        .unwrap();

    b.build().unwrap()
}

fn solve(
    prob: &problem::Problem,
    execution: exec::Execution,
) -> (search::SolveOutcome, Vec<search::SearchEvent>) {
    let mip = policy::MipPolicy::default();
    let mut events = Recorder::default();
    let request = search::SearchRequest::new(prob, &mip, execution);
    let outcome = search::KernelSearchDriver::new()
        .solve(request, &mut events)
        .unwrap();

    (outcome, events.0)
}

#[test]
fn a_pure_lp_ends_the_same_on_any_execution() {
    let prob = staircase(300, 450);
    let (outcome, events) = solve(&prob, exec::Execution::Inline);
    assert_eq!(outcome.status, search::SolveStatus::Optimal);

    for execution in [exec::Execution::Dedicated(workers(2)), pool(2), pool(4)] {
        let (other, other_events) = solve(&prob, execution);
        assert_eq!(other.status, outcome.status);
        assert_eq!(other.levels, outcome.levels);
        assert_eq!(other.metrics, outcome.metrics);
        assert_eq!(other.witnesses, outcome.witnesses);
        assert_eq!(other_events, events);
    }
}

#[test]
fn solves_sharing_one_pool_do_not_disturb_each_other() {
    const SOLVES: usize = 4;

    let prob = Arc::new(knapsack(24));
    let shared = pool(2);
    let (alone, _) = solve(&prob, shared.clone());
    assert_eq!(alone.status, search::SolveStatus::Optimal);

    let start = Arc::new(Barrier::new(SOLVES));
    let handles: Vec<_> = (0..SOLVES)
        .map(|_| {
            let (prob, shared, start) = (Arc::clone(&prob), shared.clone(), Arc::clone(&start));
            thread::spawn(move || {
                start.wait();
                solve(&prob, shared).0
            })
        })
        .collect();
    for handle in handles {
        let outcome = handle.join().unwrap();
        assert_eq!(outcome.levels, alone.levels);
        assert_eq!(outcome.metrics, alone.metrics);
    }
}

#[test]
fn a_tree_reports_why_its_nodes_closed_the_same_on_every_run() {
    let prob = knapsack(30);
    for threads in [1, 4] {
        let (outcome, _) = solve(&prob, pool(threads));
        let closes = outcome.closes;
        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        assert!(closes.nodes.total() > 0);
        assert!(closes.nodes.total() <= outcome.metrics.nodes_processed());
        assert_eq!(solve(&prob, pool(threads)).0.closes, closes);
    }
}

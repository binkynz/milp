use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

use milp_core::control::work;
use milp_search::settings;

use crate::{event, fixture};

pub type Traces = Vec<(u64, Vec<(Vec<event::Event>, work::Units)>)>;

// Each component's events on the first level and the share of it the component was given, per
// budget, in increasing order: the members' events, with the seed and the improvement, which come
// only after them, left out. The seed runs once a level's members stop without a point and reads
// only the level and its holds, so a run that seeds is the members' run with that seed after it:
// the seed is asserted to come after every member's event and, at the first level, where nothing
// is held, to be the same under every budget that seeds the component. The improvement starts
// from the point the level ends with, so it differs between budgets, and is asserted only to come
// last.
pub fn traces(
    programs: &[fixture::Program],
    settings: &settings::Settings,
    budgets: &[u64],
) -> Traces {
    let name = &programs.first().unwrap().name;
    let mut seeds: BTreeMap<usize, (u64, Vec<event::Event>)> = BTreeMap::new();

    budgets
        .iter()
        .map(|units| {
            let components = fixture::run(programs, settings, *units)
                .into_iter()
                .enumerate()
                .map(|(index, (events, share))| {
                    let mut events: Vec<event::Event> =
                        events.into_iter().filter(|event| event.level() == 0).collect();
                    let at = events.iter().position(event::Event::after).unwrap_or(events.len());
                    let ended = events.split_off(at);
                    let polished = ended
                        .iter()
                        .position(|event| matches!(event, event::Event::Polished(..)))
                        .unwrap_or(ended.len());
                    let (seeded, improved) = ended.split_at(polished);
                    assert!(
                        seeded.iter().all(|event| matches!(event, event::Event::Seeded(..)))
                            && improved
                                .iter()
                                .all(|event| matches!(event, event::Event::Polished(..))),
                        "{name} component {index}: events after the seed under {units}"
                    );
                    if !seeded.is_empty() {
                        let (then, before) =
                            seeds.entry(index).or_insert((*units, seeded.to_vec()));
                        assert_eq!(
                            before.as_slice(),
                            seeded,
                            "{name} component {index}: the seed under {units} is not the one under {then}"
                        );
                    }
                    (events, share)
                })
                .collect();
            (*units, components)
        })
        .collect()
}

// The best incumbent among the events, ordered so that none is the worst.
fn best(events: &[event::Event]) -> (bool, i128) {
    events
        .iter()
        .filter_map(|event| match event {
            event::Event::Incumbent(_, value) => Some((false, *value)),
            _ => None,
        })
        .min()
        .unwrap_or((true, 0))
}

// Under every pair of consecutive budgets each component's first-level events under the smaller
// budget begin the larger's, so its incumbent never worsens, whenever the larger budget gave the
// component at least the share the smaller one did. A component's run depends only on its share,
// but its share is what the level has left after the components before it, and their overrun can
// grow by more than the larger budget's increase gives the component. Where the share fell, the
// run under the larger budget's smaller share must begin the other's instead. A pair that does
// neither is returned as an `unmet` line, which the tests compare with what they list. Returns a
// line per group of programs: the components, the events the largest budget's run raised on the
// first level, the pairs whose share fell and, of those, the ones whose incumbent worsened under
// the larger budget. Given settings to compare with, the line also says whether the largest
// budget's first-level events differ from theirs.
pub fn check(
    groups: &[Vec<fixture::Program>],
    settings: &settings::Settings,
    budgets: &[u64],
    beside: Option<&settings::Settings>,
) -> String {
    parallel(groups, |programs| {
        let name = &programs.first().unwrap().name;
        let traces = traces(programs, settings, budgets);
        let (mut fell, mut worse) = (0, 0);
        let mut unmet = String::new();
        for pair in traces.windows(2) {
            let [(smaller, before), (larger, after)] = pair else {
                continue;
            };
            assert_eq!(before.len(), after.len(), "{name} components");
            for (component, ((before, less), (after, more))) in before.iter().zip(after).enumerate()
            {
                let (begins, shorter) = match more < less {
                    true => (before.starts_with(after), "the smaller share"),
                    false => (after.starts_with(before), "the larger budget"),
                };
                if !begins {
                    eprintln!(
                        "{name} component {component}: {smaller} and {larger}\n{before:?}\n{after:?}"
                    );
                    writeln!(
                        unmet,
                        "unmet: {name} component {component}: {smaller} -> {larger}, {shorter}"
                    )
                    .unwrap();
                }
                if more < less {
                    fell += 1;
                    worse += usize::from(best(after) > best(before));
                }
            }
        }

        let (largest, last) = traces.last().unwrap();
        let events = |components: &[(Vec<event::Event>, work::Units)]| -> Vec<event::Event> {
            components
                .iter()
                .flat_map(|(events, _)| events.iter().copied())
                .collect()
        };
        let mut line = format!(
            "{name}: {} components, {} events, {fell} shares fell, {worse} incumbents worse",
            last.len(),
            events(last).len(),
        );
        if let Some(beside) = beside {
            let (_, other) = self::traces(programs, beside, &[*largest]).remove(0);
            write!(line, ", moved: {}", events(last) != events(&other)).unwrap();
        }
        line.push('\n');
        line.push_str(&unmet);
        line
    })
}

// The pairs of budgets under which a component's run did not begin the other's, as listed.
pub fn unmet(lines: &str) -> Vec<&str> {
    lines
        .lines()
        .filter_map(|line| line.strip_prefix("unmet: "))
        .collect()
}

// Whether any line of `lines` says its events moved.
pub fn moved(lines: &str) -> bool {
    lines.lines().any(|line| line.ends_with("moved: true"))
}

// Runs `check` on every item on as many threads as there are cores, one item at a time, and
// returns their lines in item order.
pub fn parallel<T: Sync>(items: &[T], check: impl Fn(&T) -> String + Sync) -> String {
    each(items, check).concat()
}

// Runs `run` on every item on as many threads as there are cores, one item at a time, and returns
// what each gave in item order.
pub fn each<T: Sync, R: Send>(items: &[T], run: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);

    let mut ran: Vec<(usize, R)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut ran = Vec::new();
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(at) else {
                            break;
                        };
                        ran.push((at, run(item)));
                    }
                    ran
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect()
    });
    ran.sort_by_key(|(at, _)| *at);
    ran.into_iter().map(|(_, ran)| ran).collect()
}

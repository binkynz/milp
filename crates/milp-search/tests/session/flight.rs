use milp_core::control::{job, work};
use milp_search::lex;

// Work in flight is work done and not yet charged. A run that owes no setup, as under the
// calibrated settings, which take every setup whole, ends with none in flight, with no limit and
// under every limit it does not stop at; a run the limit stops ends no further past the limit
// than the widest stretch of work between two of its checks and what it did after the last, its
// work in flight counted, all in the limit's units, and with at least the limit's work counted, so
// no work read twice stopped it short; and the widest stretch is at least the work of a run that
// checks once.
#[test]
fn a_run_ends_owing_nothing_in_flight_and_a_stop_within_its_widest_stretch() {
    let mut stopped = 0;
    for (program, _) in crate::job::programs() {
        let (_, free) = crate::job::run(&program, job::Job::new(work::Limit::Off, None));
        assert_eq!(free.in_flight(), work::Units::new(0), "{}", program.name);
        assert!(free.gap().checks() > 0, "{}", program.name);
        let (_, counted) = crate::job::run(&program, job::Job::new(crate::job::UNREACHED, None));
        let total = counted.gap().highest_measured().get();
        for units in (0..=total).step_by(256) {
            let context = format!("{} at {units} of {total}", program.name);
            let at = work::Limit::At(work::Units::new(units));
            let (end, job) = crate::job::run(&program, job::Job::new(at, None));
            match end {
                lex::End::Stopped { .. } => {
                    stopped += 1;
                    let gap = job.gap();
                    let done = job.measured_done().unwrap();
                    let trailing = done.less(gap.last_measured());
                    assert!(
                        done.get()
                            <= units.saturating_add(gap.widest_measured().add(trailing).get()),
                        "{context}: {} done past a widest stretch of {} and {} after",
                        done.get(),
                        gap.widest_measured().get(),
                        trailing.get()
                    );
                    assert!(
                        job.measured().get() >= units,
                        "{context}: stopped with {} counted",
                        job.measured().get()
                    );
                }
                lex::End::Solved { .. }
                | lex::End::Unsolved { .. }
                | lex::End::Infeasible { .. } => {
                    assert_eq!(job.in_flight(), work::Units::new(0), "{context}");
                }
            }
        }
    }
    assert!(stopped > 0, "{stopped}");
}

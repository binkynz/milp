// The lock-guided fixing and the construction after it lent a job: under `Off` they read as with
// none, under a limit that never stops they read the same in strides of one entry, and once the
// job has stopped they give no point, nor ask a child.

use std::cell::Cell;
use std::sync::Arc;

use milp_core::control::{job, stop, work};
use milp_search::heur::first::{self, fixing};
use milp_search::heur::{self, construction};

use super::first::{Enumerated, advance, held, rules};
use super::instance;

// The fixing under each narrowing and the construction, each lent the job given.
fn stages(capped: &Arc<first::Capped>, job: Option<&job::Job>) -> Vec<Box<dyn heur::Heuristic>> {
    let one = work::Units::new(1);
    let paced = (super::cap(), work::Weights::default());
    let lent = || (job.cloned(), work::Grain::new(one, one));
    let mut stages: Vec<Box<dyn heur::Heuristic>> = [
        rules(construction::Narrowing::Placed, 0, first::Ties::Bounds),
        rules(construction::Narrowing::Propagated, 10, first::Ties::Bounds),
        rules(construction::Narrowing::Placed, 10, first::Ties::Objective),
    ]
    .into_iter()
    .map(|rules| {
        Box::new(fixing::Fixing::new(
            Arc::clone(capped),
            rules,
            heur::Id::new(6),
            paced,
            lent(),
        )) as Box<dyn heur::Heuristic>
    })
    .collect();
    stages.push(Box::new(first::Constructed::new(
        Arc::clone(capped),
        heur::Id::new(7),
        paced,
        lent(),
    )));

    stages
}

#[test]
fn the_fixing_and_construction_lent_a_job_read_as_with_none_until_the_job_stops() {
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let capped = held(problem.clone());
        let none = Enumerated {
            instance: &instance,
            problem: &problem,
            calls: Cell::new(0),
        };
        let off = job::Job::new(work::Limit::Off, None);
        let far = job::Job::new(work::Limit::At(work::Units::new(u64::MAX / 2)), None);
        let stopped = job::Job::new(work::Limit::At(work::Units::new(1)), None);
        stopped.stop(stop::Cause::Limit);
        let alone = stages(&capped, None);
        let lent = [Some(&off), Some(&far), Some(&stopped)].map(|job| stages(&capped, job));
        let [off_stages, far_stages, stopped_stages] = lent;
        for (at, (((mut alone, mut off), mut far), mut stopped)) in alone
            .into_iter()
            .zip(off_stages)
            .zip(far_stages)
            .zip(stopped_stages)
            .enumerate()
        {
            let whole = advance(alone.as_mut(), &problem, &none);
            assert_eq!(
                advance(off.as_mut(), &problem, &none),
                whole,
                "seed {seed} stage {at} under Off"
            );
            assert_eq!(
                advance(far.as_mut(), &problem, &none),
                whole,
                "seed {seed} stage {at} in strides"
            );
            let (step, meter) = advance(stopped.as_mut(), &problem, &none);
            assert!(
                matches!(step, heur::Step::Failed(_)),
                "seed {seed} stage {at}: a point after the stop"
            );
            assert!(meter.spent() <= whole.1.spent(), "seed {seed} stage {at}");
        }
        assert_eq!(far.stopped(), None, "seed {seed}");
        assert_eq!(none.calls.get(), 0, "seed {seed}: a child with none asked");
    }
}

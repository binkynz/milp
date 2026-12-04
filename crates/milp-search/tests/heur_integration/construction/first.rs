// The first-point stages over the members' problem on the same tiny programs: the lock-guided
// fixing under each of its rules, the construction after it and each propagation dive.

use std::cell::Cell;
use std::sync::Arc;

use milp_core::control::{job, stop, work};
use milp_core::lp::domain;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem};
use milp_core::space::method;
use milp_search::heur::first::{self, dive, fixing};
use milp_search::heur::{self, candidate, construction};

use super::instance;

// A sub-solve by enumeration over the instance's points inside the child's boxes, counting its
// calls; it checks the child differs from the problem in narrower integer boxes alone.
pub struct Enumerated<'i> {
    pub instance: &'i instance::Instance,
    pub problem: &'i problem::MipProblem,
    pub calls: Cell<u32>,
}

impl method::SubSolve for Enumerated<'_> {
    fn solve(
        &self,
        child: &problem::MipProblem,
        _: work::Units,
        _: &mut work::Meter,
    ) -> method::SubSolveOutcome {
        self.calls.set(self.calls.get() + 1);
        assert_eq!(child.rows(), self.problem.rows());
        for ((_, narrow), (_, wide)) in child.columns().iter().zip(self.problem.columns().iter()) {
            assert_eq!(narrow.integrality(), wide.integrality());
            assert!(wide.bounds().lower() <= narrow.bounds().lower());
            assert!(narrow.bounds().upper() <= wide.bounds().upper());
            if narrow.bounds() != wide.bounds() {
                assert_eq!(narrow.integrality(), column::Integrality::Integer);
                assert_eq!(narrow.bounds().lower(), narrow.bounds().upper());
            }
        }
        self.instance
            .points()
            .into_iter()
            .find(|point| {
                self.instance.meets(point)
                    && child
                        .columns()
                        .iter()
                        .zip(point.values())
                        .all(|((_, listed), value)| {
                            listed.bounds().lower() <= *value && *value <= listed.bounds().upper()
                        })
            })
            .map_or(
                method::SubSolveOutcome::Infeasible,
                method::SubSolveOutcome::Found,
            )
    }
}

pub fn rules(
    narrowing: construction::Narrowing,
    backtracks: u64,
    ties: first::Ties,
) -> first::Rules {
    first::Rules {
        backtracks,
        narrowing,
        ties,
        child: None,
    }
}

// Every stage the members' problem runs, under the cap given.
fn stages(capped: &Arc<first::Capped>, cap: work::Units) -> Vec<Box<dyn heur::Heuristic>> {
    let paced = (cap, work::Weights::default());
    let mut stages: Vec<Box<dyn heur::Heuristic>> = [
        rules(construction::Narrowing::Placed, 0, first::Ties::Bounds),
        rules(construction::Narrowing::Propagated, 0, first::Ties::Bounds),
        rules(construction::Narrowing::Placed, 10, first::Ties::Bounds),
        rules(construction::Narrowing::Placed, 0, first::Ties::Objective),
    ]
    .into_iter()
    .map(|rules| {
        Box::new(fixing::Fixing::new(
            Arc::clone(capped),
            rules,
            heur::Id::new(6),
            paced,
            (None, work::Grain::new(cap, cap)),
        )) as Box<dyn heur::Heuristic>
    })
    .collect();
    stages.push(Box::new(first::Constructed::new(
        Arc::clone(capped),
        heur::Id::new(7),
        paced,
        (None, work::Grain::new(cap, cap)),
    )));
    for variant in first::Variant::ALL {
        stages.push(Box::new(dive::Dive::new(
            Arc::clone(capped),
            (variant, 10),
            heur::Id::new(8),
            paced,
            (None, work::Grain::new(cap, cap)),
        )));
    }

    stages
}

pub fn held(problem: problem::MipProblem) -> Arc<first::Capped> {
    let problem = Arc::new(problem);

    Arc::new(first::Capped::new(
        Arc::clone(&problem),
        problem,
        level::Id::new(0),
        (vec![], vec![]),
    ))
}

pub fn advance(
    stage: &mut dyn heur::Heuristic,
    problem: &problem::MipProblem,
    sub: &dyn method::SubSolve,
) -> (heur::Step<Vec<candidate::Candidate>>, work::Meter) {
    let domain = domain::Domain::new(vec![]);
    let slots = slots::Slots::new(None, None, None, None, None);
    let view = heur::View::new(problem, &domain, None, None, None, &slots, sub);
    let mut meter = work::Meter::default();
    let step = stage.advance(&view, &mut meter);

    (step, meter)
}

// Every stage runs whole in one call; a whole point it gives meets every box, row and record,
// and every point lies in the boxes, so an instance with no point gets no whole one; the stages
// together find a point on most instances that have one.
#[test]
fn every_whole_point_the_first_point_stages_give_meets_the_rows() {
    let (mut feasible, mut found) = (0, 0);
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let any = instance.points().iter().any(|point| instance.meets(point));
        feasible += usize::from(any);
        let capped = held(problem.clone());
        let none = Enumerated {
            instance: &instance,
            problem: &problem,
            calls: Cell::new(0),
        };
        let mut whole = false;
        for mut stage in stages(&capped, super::cap()) {
            let (step, _) = advance(stage.as_mut(), &problem, &none);
            match step {
                heur::Step::Done(candidates) => {
                    for candidate in candidates {
                        let point = match candidate {
                            candidate::Candidate::Complete(point) => {
                                assert!(instance.meets(&point), "seed {seed}: {point:?}");
                                whole = true;
                                point
                            }
                            candidate::Candidate::Integral(point) => point,
                            candidate::Candidate::Partial(point) => {
                                panic!("seed {seed}: a partial point {point:?}")
                            }
                        };
                        let inside = problem.columns().iter().zip(point.values()).all(
                            |((_, listed), value)| {
                                listed.bounds().lower() <= *value
                                    && *value <= listed.bounds().upper()
                            },
                        );
                        assert!(inside, "seed {seed}: {point:?} leaves a box");
                    }
                }
                heur::Step::Failed(_) => {}
                heur::Step::Yield => panic!("seed {seed}: a stage yielded"),
            }
        }
        assert_eq!(none.calls.get(), 0, "seed {seed}: a child with none asked");
        found += usize::from(whole);
    }

    assert!(found <= feasible);
    assert!(
        found * 10 >= feasible * 9,
        "found {found} of {feasible} instances with a point"
    );
}

// A smaller cap takes the same steps up to where it stops: a stage that ends with a point within
// the smaller cap gives the same point and is charged the same under the larger.
#[test]
fn a_smaller_cap_takes_the_same_steps_in_every_first_point_stage() {
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let capped = held(problem.clone());
        let none = Enumerated {
            instance: &instance,
            problem: &problem,
            calls: Cell::new(0),
        };
        let wide: Vec<_> = stages(&capped, super::cap())
            .into_iter()
            .map(|mut stage| advance(stage.as_mut(), &problem, &none))
            .collect();
        for units in [1_u64, 2, 3, 5, 8, 13] {
            let narrow = stages(&capped, work::Units::new(units));
            for (at, (mut stage, (whole, charged))) in narrow.into_iter().zip(&wide).enumerate() {
                let (built, meter) = advance(stage.as_mut(), &problem, &none);
                assert!(
                    meter.spent() <= charged.spent(),
                    "seed {seed} stage {at} under {units}"
                );
                if let heur::Step::Done(_) = built {
                    assert_eq!(&built, whole, "seed {seed} stage {at} under {units}");
                    assert_eq!(&meter, charged, "seed {seed} stage {at} under {units}");
                }
            }
        }
    }
}

// A dive lent a job reads as with none under `Off`, and under a limit that never stops it reads
// the same in strides of one entry, so it gives the same point charged the same; once the job has
// stopped it gives no point.
#[test]
fn a_dive_lent_a_job_reads_as_with_none_until_the_job_stops() {
    let one = work::Units::new(1);
    let dive = |capped: &Arc<first::Capped>, variant, job: Option<job::Job>| {
        dive::Dive::new(
            Arc::clone(capped),
            (variant, 10),
            heur::Id::new(8),
            (super::cap(), work::Weights::default()),
            (job, work::Grain::new(one, one)),
        )
    };
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let capped = held(problem.clone());
        let none = Enumerated {
            instance: &instance,
            problem: &problem,
            calls: Cell::new(0),
        };
        for variant in first::Variant::ALL {
            let alone = advance(&mut dive(&capped, variant, None), &problem, &none);
            let off = job::Job::new(work::Limit::Off, None);
            let lent = advance(&mut dive(&capped, variant, Some(off)), &problem, &none);
            assert_eq!(lent, alone, "seed {seed} {variant:?} under Off");
            let far = job::Job::new(work::Limit::At(work::Units::new(u64::MAX / 2)), None);
            let strided = advance(
                &mut dive(&capped, variant, Some(far.clone())),
                &problem,
                &none,
            );
            assert_eq!(strided, alone, "seed {seed} {variant:?} in strides");
            assert_eq!(far.stopped(), None, "seed {seed} {variant:?}");
            let stopped = job::Job::new(work::Limit::At(one), None);
            stopped.stop(stop::Cause::Limit);
            let (step, _) = advance(&mut dive(&capped, variant, Some(stopped)), &problem, &none);
            assert!(
                matches!(step, heur::Step::Failed(_)),
                "seed {seed} {variant:?}: a point after the stop"
            );
        }
    }
}

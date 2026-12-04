use std::collections::BTreeSet;

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::testing::rng;
use milp_search::bundle;
use milp_search::report::{self, document};

use super::{instance, oracle, run};

type Bundle = bundle::Bundle<Vec<Vec<i64>>, String>;

// This harness's own composition, as a caller writes it: the problem the core solve received,
// the points its acceptor refuses as the input, and the value it ends with as the result.
fn document(
    found: Option<i128>,
    bound: Option<proof::Proven>,
    work: work::Units,
) -> document::Document<String> {
    let status = match (found, bound) {
        (Some(_), _) => "optimal",
        (None, Some(proof::Proven::Infeasible)) => "infeasible",
        (None, _) => "unsolved",
    };

    document::Document::new(
        Vec::new(),
        String::new(),
        report::Summary {
            status: status.to_string(),
            levels: Vec::new(),
            work: report::Spent::of(work),
            nodes: 0,
            cuts: Vec::new(),
            heuristics: Vec::new(),
            methods: Vec::new(),
        },
        found.map(|value| value.to_string()),
    )
}

fn written(seed: u64) -> String {
    let instance = instance::Instance::draw(seed);
    let mut rng = rng::Rng::new(seed, 0x0BAD);
    let refused: BTreeSet<Vec<i64>> = instance
        .points()
        .into_iter()
        .filter(|_| rng.range(0, 2) == 0)
        .map(|point| point.values().to_vec())
        .collect();
    let (found, bound, work) = run::Run::new(
        instance.clone(),
        oracle::Oracle::new(instance.clone(), refused.clone()),
    )
    .worked();
    let bundle = Bundle {
        schema: Bundle::SCHEMA,
        revisions: Vec::new(),
        received: vec![bundle::Received::whole(&instance.problem()).unwrap()],
        budget: report::Spent::of(work::Units::new(u64::MAX)),
        interval: report::Spent::of(work::Units::new(1)),
        wall: report::Wall::Hidden,
        net: bundle::Net {
            deadline: bundle::Deadline::Off,
            firing: bundle::Firing::Quiet,
        },
        caller: refused.into_iter().collect(),
        document: document(found, bound, work),
        log: String::new(),
    };

    bundle.write().unwrap()
}

// The bundle read back, its problem rebuilt and solved again under the same composition.
fn replayed(text: &str) -> Result<(Bundle, document::Document<String>), bundle::Error> {
    let bundle = Bundle::read(text)?;
    let problem = bundle
        .received
        .first()
        .unwrap()
        .problem
        .as_ref()
        .unwrap()
        .rebuild()
        .unwrap();
    let instance = instance::Instance::of(&problem);
    let refused = bundle.caller.iter().cloned().collect();
    assert_eq!(instance.problem(), problem);

    let (found, bound, work) =
        run::Run::new(instance.clone(), oracle::Oracle::new(instance, refused)).worked();

    Ok((bundle, document(found, bound, work)))
}

#[test]
fn a_bundle_of_the_core_solve_replays_to_the_same_result() {
    for seed in 0..40 {
        let text = written(seed);
        let (bundle, document) = replayed(&text).unwrap();

        assert_eq!(document, bundle.document, "seed {seed}");
    }
}

#[test]
fn a_corrupted_bundle_of_the_core_solve_is_refused() {
    let text = written(3);
    let corrupted = text.replacen("\"lower\": ", "\"lower\": 1", 1);
    let refused = replayed(&corrupted).map(|_| ()).unwrap_err();

    assert_ne!(corrupted, text);
    assert!(
        matches!(refused, bundle::Error::Checksum { .. }),
        "{refused}"
    );
    assert!(refused.to_string().contains("corrupted"), "{refused}");
}

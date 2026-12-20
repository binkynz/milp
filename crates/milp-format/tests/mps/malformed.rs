use proptest::prelude::*;

use milp_core::scale;
use milp_format::mps;

use crate::{generate, text};

#[test]
fn rejects_malformed_files() {
    let cases = [
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1\n",
        "ROWS\n Q  COST\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  NOPE  1\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  one\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n XX BND X 1\nENDATA\n",
        "  stray data\nENDATA\n",
        "ROWS\n N  COST\n N  COST\nENDATA\n",
        "ROWS\n N\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1  COST\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    M  'MARKER'  'INTSTART'\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1e1001\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1.2.3\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n UP BND Y 1\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n UP BND\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n FR BND X one\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n FR BND X 1 2\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n UP BND X 1 2\nENDATA\n",
        "ROWS\n N  COST\nRHS\n    RHS  NOPE  1\nENDATA\n",
        "ROWS\n N  COST\nRANGES\n    RNG  COST\nENDATA\n",
        "OBJSENSE\n    UP\nENDATA\n",
        "OBJSENSE\n    MAX  MIN\nENDATA\n",
        "OBJSENSE MAX\n    MIN\nENDATA\n",
        "UNKNOWN\nENDATA\n",
        "NAME  X\nROWS\n N  COST\n",
        "",
    ];

    for text in cases {
        assert!(mps::Mps::parse(text).is_err(), "{text}");
    }
}

#[test]
fn refuses_to_scale_what_exceeds_exact_solver_limits() {
    let base = "ROWS\n N  COST\n L  LIM\nCOLUMNS\n    X  COST  1  LIM  1\nRHS\n    RHS  LIM  4\nBOUNDS\n UP BND X 3\nENDATA\n";
    let unscalable_cases = [
        base.replace("LIM  4", "LIM  1e30"),
        base.replace("LIM  4", "LIM  1e20"),
    ];

    let scaler = scale::ExactScaler::exact();
    let base_raw = mps::to_raw(&mps::Mps::parse(base).unwrap()).unwrap();
    assert!(scaler.scale(&base_raw, None).is_ok());

    for text in unscalable_cases {
        let parsed = mps::Mps::parse(&text).unwrap();
        let raw = mps::to_raw(&parsed);
        assert!(
            raw.is_err() || scaler.scale(&raw.unwrap(), None).is_err(),
            "{text}"
        );
    }
}

// Whatever the reader accepts writes and reads back to the same model; whatever it refuses is an
// error, never a panic.
fn accepted_round_trips(text: &str) -> Result<(), TestCaseError> {
    let Ok(parsed) = mps::Mps::parse(text) else {
        return Ok(());
    };
    let _ = mps::to_raw(&parsed);
    match parsed.text() {
        Ok(written) => prop_assert_eq!(mps::Mps::parse(&written).unwrap(), parsed),
        Err(error) => prop_assert!(false, "{error}"),
    }
    Ok(())
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(256))]

    #[test]
    fn arbitrary_bytes_never_panic(bytes in prop::collection::vec(any::<u8>(), 0..512)) {
        accepted_round_trips(&String::from_utf8_lossy(&bytes))?;
    }

    #[test]
    fn arbitrary_token_lines_never_panic(text in text::lines()) {
        accepted_round_trips(&text)?;
    }

    #[test]
    fn an_edited_file_never_panics(text in text::edited()) {
        accepted_round_trips(&text)?;
    }

    #[test]
    fn every_prefix_of_a_written_file_never_panics(model in generate::mps()) {
        if let Ok(text) = model.text() {
            for end in (0..=text.len()).filter(|&end| text.is_char_boundary(end)) {
                accepted_round_trips(text.get(..end).unwrap())?;
            }
        }
    }
}

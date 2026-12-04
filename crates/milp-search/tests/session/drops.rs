use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tracing::{field, span, subscriber};

// What a run's trace says, in order: a level opened, an incumbent taken, or the drop pass run,
// from the incumbent at the end of the level's passes (`"incumbent"`) or in their second run
// (`"again"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mark {
    Level,
    Incumbent,
    Drop(String),
}

// A subscriber that keeps the marks of the run it watches.
#[derive(Clone, Debug, Default)]
pub struct Drops {
    marks: Arc<Mutex<Vec<Mark>>>,
    next: Arc<AtomicU64>,
}

impl Drops {
    pub fn marks(&self) -> Vec<Mark> {
        self.marks.lock().unwrap().clone()
    }

    // How often the drop pass's second run came straight after its first, with no incumbent
    // taken between them: a run from where the first one started.
    pub fn repeated(&self) -> usize {
        self.marks()
            .windows(2)
            .filter(|pair| {
                matches!(pair, [Mark::Drop(first), Mark::Drop(then)]
                    if first == "incumbent" && then == "again")
            })
            .count()
    }
}

impl tracing::Subscriber for Drops {
    fn register_callsite(&self, _: &'static tracing::Metadata<'static>) -> subscriber::Interest {
        subscriber::Interest::sometimes()
    }

    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::INFO
    }

    fn new_span(&self, attributes: &span::Attributes<'_>) -> span::Id {
        let mut reading = Reading::default();
        attributes.record(&mut reading);
        let mark = match (attributes.metadata().name(), reading.pass.as_str()) {
            ("level", _) => Some(Mark::Level),
            ("polish", "drop") => Some(Mark::Drop(reading.from)),
            _ => None,
        };
        if let Some(mark) = mark {
            self.marks.lock().unwrap().push(mark);
        }

        span::Id::from_u64(self.next.fetch_add(1, Ordering::Relaxed) + 1)
    }

    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}

    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut reading = Reading::default();
        event.record(&mut reading);
        if reading.message == "incumbent" {
            self.marks.lock().unwrap().push(Mark::Incumbent);
        }
    }

    fn enter(&self, _: &span::Id) {}

    fn exit(&self, _: &span::Id) {}
}

#[derive(Default)]
struct Reading {
    message: String,
    pass: String,
    from: String,
}

impl field::Visit for Reading {
    fn record_debug(&mut self, field: &field::Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }

    fn record_str(&mut self, field: &field::Field, value: &str) {
        match field.name() {
            "pass" => self.pass = value.to_owned(),
            "from" => self.from = value.to_owned(),
            _ => {}
        }
    }
}

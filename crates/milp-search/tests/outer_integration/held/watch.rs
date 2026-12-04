use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tracing::{field, span, subscriber};

// A subscriber that counts the held-out family's switches, the rows each held out and its
// rounds, and enables every debug event and span, so the runs it watches compute the same
// readings.
#[derive(Clone, Debug, Default)]
pub struct Watch {
    switched: Arc<Mutex<Vec<u64>>>,
    rounds: Arc<AtomicU64>,
    next: Arc<AtomicU64>,
}

impl Watch {
    pub fn switched(&self) -> Vec<u64> {
        self.switched.lock().unwrap().clone()
    }

    pub fn rounds(&self) -> u64 {
        self.rounds.load(Ordering::Relaxed)
    }
}

impl tracing::Subscriber for Watch {
    fn register_callsite(&self, _: &'static tracing::Metadata<'static>) -> subscriber::Interest {
        subscriber::Interest::sometimes()
    }

    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::DEBUG
    }

    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(self.next.fetch_add(1, Ordering::Relaxed) + 1)
    }

    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}

    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut reading = Reading::default();
        event.record(&mut reading);
        match reading.message.as_str() {
            "switched" => self.switched.lock().unwrap().push(reading.held),
            "round" => {
                self.rounds.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    fn enter(&self, _: &span::Id) {}

    fn exit(&self, _: &span::Id) {}
}

#[derive(Default)]
struct Reading {
    message: String,
    held: u64,
}

impl field::Visit for Reading {
    fn record_debug(&mut self, field: &field::Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }

    fn record_u64(&mut self, field: &field::Field, value: u64) {
        if field.name() == "held" {
            self.held = value;
        }
    }
}

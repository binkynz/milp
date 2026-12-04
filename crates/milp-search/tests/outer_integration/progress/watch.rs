use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tracing::{field, span, subscriber};

// One progress check as its `tried` event reported it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tried {
    pub verdict: String,
    pub pivots: u64,
    pub work: u64,
}

// A subscriber that keeps every progress check's verdict, pivots and work, and enables every
// debug event and span, so the runs it watches compute the same readings.
#[derive(Clone, Debug, Default)]
pub struct Watch {
    tried: Arc<Mutex<Vec<Tried>>>,
    next: Arc<AtomicU64>,
}

impl Watch {
    pub fn tried(&self) -> Vec<Tried> {
        self.tried.lock().unwrap().clone()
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
        if reading.message == "tried" {
            self.tried.lock().unwrap().push(reading.tried);
        }
    }

    fn enter(&self, _: &span::Id) {}

    fn exit(&self, _: &span::Id) {}
}

#[derive(Default)]
struct Reading {
    message: String,
    tried: Tried,
}

impl field::Visit for Reading {
    fn record_debug(&mut self, field: &field::Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }

    fn record_str(&mut self, field: &field::Field, value: &str) {
        if field.name() == "verdict" {
            self.tried.verdict = value.to_owned();
        }
    }

    fn record_u64(&mut self, field: &field::Field, value: u64) {
        match field.name() {
            "pivots" => self.tried.pivots = value,
            "work" => self.tried.work = value,
            _ => {}
        }
    }
}

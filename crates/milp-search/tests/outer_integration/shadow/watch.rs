use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tracing::{field, span, subscriber};

use super::emptied;

// One proof the shadow read where a node or a child closed, as its event reported it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Proved {
    pub site: String,
    pub state: String,
    pub class: String,
    pub row: String,
    pub position: String,
    pub support: u64,
    pub clause: i64,
}

// A subscriber that keeps every proof and every emptied line the shadow read, and enables every debug event and span,
// so the runs it watches compute the same readings.
#[derive(Clone, Debug, Default)]
pub struct Watch {
    proved: Arc<Mutex<Vec<Proved>>>,
    emptied: Arc<Mutex<Vec<emptied::Emptied>>>,
    stored: Arc<AtomicU64>,
    next: Arc<AtomicU64>,
}

impl Watch {
    pub fn proved(&self) -> Vec<Proved> {
        self.proved.lock().unwrap().clone()
    }

    pub fn emptied(&self) -> Vec<emptied::Emptied> {
        self.emptied.lock().unwrap().clone()
    }

    // The nodes at which a kept row would have closed the node or tightened a bound.
    pub fn stored(&self) -> u64 {
        self.stored.load(Ordering::Relaxed)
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
            "conflict_proved" => self.proved.lock().unwrap().push(reading.proved),
            "conflict_emptied" => self.emptied.lock().unwrap().push(emptied::Emptied {
                kind: reading.kind,
                class: reading.proved.class,
                violated: reading.violated,
                position: reading.proved.position,
                row: reading.proved.row,
            }),
            "conflict_store" => {
                self.stored.fetch_add(1, Ordering::Relaxed);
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
    kind: String,
    violated: u64,
    proved: Proved,
}

impl field::Visit for Reading {
    fn record_debug(&mut self, field: &field::Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }

    fn record_str(&mut self, field: &field::Field, value: &str) {
        let value = value.to_owned();
        match field.name() {
            "site" => self.proved.site = value,
            "state" => self.proved.state = value,
            "class" => self.proved.class = value,
            "row" => self.proved.row = value,
            "position" => self.proved.position = value,
            "kind" => self.kind = value,
            _ => {}
        }
    }

    fn record_u64(&mut self, field: &field::Field, value: u64) {
        match field.name() {
            "support" => self.proved.support = value,
            "violated" => self.violated = value,
            _ => {}
        }
    }

    fn record_i64(&mut self, field: &field::Field, value: i64) {
        if field.name() == "clause" {
            self.proved.clause = value;
        }
    }
}
